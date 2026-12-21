"""Tests for decoupled ``io_concurrency`` and ``io_prefetch_bytes`` (#193)."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest

import netcdfrust
from netcdfrust._netcdfrust_rs import MfNcStore
from netcdfrust.budget import PlannerPolicy, resource_budget
from netcdfrust.dataset import read_var_vectorized
from netcdfrust.session import PlannedSession


def _write_chunked_mf_files(tmp_path: Path, n_files: int = 4) -> tuple[list[str], np.ndarray]:
    nc4 = pytest.importorskip("netCDF4")
    paths: list[str] = []
    parts: list[np.ndarray] = []
    for f_idx in range(n_files):
        p = tmp_path / f"part_{f_idx:02d}.nc"
        t_vals = np.arange(f_idx * 4, (f_idx + 1) * 4, dtype=np.int32)
        arr = (
            np.arange(4 * 16 * 16, dtype=np.float32).reshape(4, 16, 16)
            + np.float32(f_idx * 1000.0)
        )
        # Inject deterministic NaNs so parity also checks fill/NaN masks.
        arr[f_idx % 4, f_idx, 3] = np.nan
        with nc4.Dataset(p, "w", format="NETCDF4") as ds:
            ds.createDimension("time", None)
            ds.createDimension("lat", 16)
            ds.createDimension("lon", 16)
            vt = ds.createVariable("time", "i4", ("time",))
            vt.units = "days since 2020-01-01"
            vt[:] = t_vals
            vv = ds.createVariable(
                "temp",
                "f4",
                ("time", "lat", "lon"),
                chunksizes=(1, 16, 16),
                zlib=True,
                shuffle=True,
            )
            vv[:] = arr
        paths.append(str(p))
        parts.append(arr)
    return paths, np.concatenate(parts, axis=0)


def test_policy_budget_and_session_validation_and_precedence() -> None:
    with pytest.raises(ValueError):
        PlannerPolicy(default_io_concurrency=0)
    with pytest.raises(ValueError):
        PlannerPolicy(rotational_io_concurrency=0)
    with pytest.raises(ValueError):
        PlannerPolicy(default_io_prefetch_bytes=0)
    with pytest.raises(ValueError):
        PlannerPolicy(network_io_concurrency=0)
    with pytest.raises(ValueError):
        with resource_budget(io_concurrency=0):
            pass
    with pytest.raises(ValueError):
        with resource_budget(io_prefetch_bytes=0):
            pass

    policy = PlannerPolicy(rotational_io_concurrency=1, default_io_prefetch_bytes=8 * 1024 * 1024)
    sess = PlannedSession(
        max_mem="64MiB",
        num_threads=4,
        io_concurrency=2,
        io_prefetch_bytes="2MiB",
        policy=policy,
        available_bytes_override=512 * 1024 * 1024,
        alloc_cpus_override=8,
    )
    assert sess.io_concurrency == 2
    assert sess.io_prefetch_bytes == 2 * 1024 * 1024
    plan = sess.plan_multifile(12)
    assert plan["io_concurrency"] == 2
    assert plan["scan_workers"] == 2
    assert plan["io_prefetch_bytes"] == 2 * 1024 * 1024

    override = sess.plan_multifile(12, io_concurrency=1, io_prefetch_bytes="128KiB")
    assert override["io_concurrency"] == 1
    assert override["scan_workers"] == 1
    assert override["io_prefetch_bytes"] == 128 * 1024


def test_mf_decoupled_pipeline_bit_exact_parity_and_pickle(tmp_path: Path) -> None:
    paths, expected = _write_chunked_mf_files(tmp_path, n_files=4)

    fast = MfNcStore.open(
        paths,
        num_threads=4,
        policy=PlannerPolicy(auto_detect_storage_io=False),
    )
    assert fast.io_concurrency is None
    fast_arr = np.asarray(
        fast.read_concat_slice(
            "temp", 0, [4, 4, 4, 4], [("s", 0, 16, 1), ("s", 0, 16, 1), ("s", 0, 16, 1)]
        )
    )
    assert fast.plan_summary()["decoupled_pipeline_runs"] == 0
    np.testing.assert_array_equal(fast_arr, expected)

    decoupled = MfNcStore.open(
        paths,
        num_threads=4,
        io_concurrency=1,
        io_prefetch_bytes=4096,
        chunk_cache_bytes=0,
    )
    assert decoupled.io_concurrency == 1
    assert decoupled.io_prefetch_bytes == 4096
    assert decoupled.scan_workers == 1
    dec_arr = np.asarray(
        decoupled.read_concat_slice(
            "temp",
            0,
            [4, 4, 4, 4],
            [("s", 0, 16, 1), ("s", 0, 16, 1), ("s", 0, 16, 1)],
        )
    )
    summary = decoupled.plan_summary()
    assert summary["decoupled_pipeline_runs"] >= 1
    assert summary["io_concurrency"] == 1
    assert summary["io_prefetch_bytes"] == 4096
    np.testing.assert_array_equal(dec_arr, expected)

    with pytest.raises(ValueError):
        MfNcStore.open(paths, io_concurrency=0)
    with pytest.raises(ValueError):
        MfNcStore.open(paths, io_prefetch_bytes=0)

    with resource_budget(io_concurrency=1, io_prefetch_bytes="64KiB"):
        ds = netcdfrust.open_mfdataset(
            paths,
            concat_dim="time",
            combine="nested",
            num_threads=4,
            chunk_cache_bytes=0,
            decode_times=False,
        )
    got = ds["temp"].values
    np.testing.assert_array_equal(got, expected)

    # Confirm pickle roundtrip preserves io_concurrency / io_prefetch_bytes kwargs.
    backend = ds["temp"].variable._data
    while hasattr(backend, "array"):
        backend = backend.array
    state = backend.__getstate__()
    assert state["open_kwargs"]["io_concurrency"] == 1
    assert state["open_kwargs"]["io_prefetch_bytes"] == 64 * 1024
    restored = pickle.loads(pickle.dumps(backend))
    assert restored._store.io_concurrency == 1
    assert restored._store.io_prefetch_bytes == 64 * 1024


def test_offline_storage_policy_validation_and_planning() -> None:
    with pytest.raises(ValueError):
        PlannerPolicy(tape_io_concurrency=0)
    with pytest.raises(ValueError):
        PlannerPolicy(offline_storage_policy="unknown")  # type: ignore[arg-type]

    default_policy = PlannerPolicy()
    assert default_policy.offline_storage_policy == "sequential"
    assert default_policy.tape_io_concurrency == 1

    def _make_session(offline_policy: str, tape_conc: int = 1) -> PlannedSession:
        return PlannedSession(
            max_mem="128MiB",
            num_threads=8,
            policy=PlannerPolicy(
                offline_storage_policy=offline_policy,  # type: ignore[arg-type]
                tape_io_concurrency=tape_conc,
            ),
            available_bytes_override=512 * 1024 * 1024,
            alloc_cpus_override=8,
        )

    seq_plan = _make_session("sequential", 1).plan_multifile(
        10, io_concurrency=4, storage_medium="tape_or_offline"
    )
    assert seq_plan["storage_medium"] == "tape_or_offline"
    assert seq_plan["scan_workers"] == 1
    assert seq_plan["io_concurrency"] == 1
    assert seq_plan["io_prefetch_bytes"] <= 1024 * 1024
    assert seq_plan["warnings"] == []

    warn_plan = _make_session("warn_sequential", 2).plan_multifile(
        10, io_concurrency=4, storage_medium="tape_or_offline"
    )
    assert warn_plan["scan_workers"] == 1
    assert warn_plan["io_concurrency"] == 2
    assert any("tape/offline" in w for w in warn_plan["warnings"])

    with pytest.raises(OSError, match="fail_fast"):
        _make_session("fail_fast").plan_multifile(10, storage_medium="tape_or_offline")

    ssd_plan = _make_session("fail_fast").plan_multifile(10, storage_medium="solid_state")
    assert ssd_plan["storage_medium"] == "solid_state"
    assert ssd_plan["io_concurrency"] is None


def test_single_file_decoupled_pipeline_storage_medium_and_doctor(tmp_path: Path) -> None:
    nc4 = pytest.importorskip("netCDF4")
    path = tmp_path / "single_chunked.nc"
    rng = np.random.default_rng(42)
    expected = rng.standard_normal((8, 32, 32)).astype(np.float32)
    expected[2, 5, 7] = np.nan
    with nc4.Dataset(path, "w", format="NETCDF4") as ds:
        ds.createDimension("time", 8)
        ds.createDimension("lat", 32)
        ds.createDimension("lon", 32)
        vv = ds.createVariable(
            "temp", "f4", ("time", "lat", "lon"), chunksizes=(1, 16, 16), zlib=True, shuffle=True
        )
        vv[:] = expected

    with netcdfrust.open(
        path,
        num_threads=4,
        chunk_cache_bytes=0,
        policy=PlannerPolicy(auto_detect_storage_io=False),
    ) as fast_ds:
        assert fast_ds.storage_medium in {"solid_state", "rotational", "tape_or_offline", "unknown"}
        fast_arr = fast_ds["temp"][:]
        assert fast_ds.single_file_decoupled_runs == 0
        np.testing.assert_array_equal(fast_arr, expected)

    with resource_budget(io_concurrency=1, io_prefetch_bytes=1024, num_threads=4):
        with netcdfrust.open(path, chunk_cache_bytes=0) as dec_ds:
            dec_arr = dec_ds["temp"][:]
            assert dec_ds.single_file_decoupled_runs == 1
            np.testing.assert_array_equal(dec_arr, expected)
            dec_slice = dec_ds["temp"][1:7, :, :]
            assert dec_ds.single_file_decoupled_runs == 2
            np.testing.assert_array_equal(dec_slice, expected[1:7, :, :])
            # Multi-bucket outer selection must stay serialized and use decoupled pipeline.
            dec_outer = dec_ds["temp"][[0, 1, 4, 5], :, :]
            assert dec_ds.single_file_decoupled_runs == 6
            np.testing.assert_array_equal(dec_outer, expected[[0, 1, 4, 5], :, :])
            # 2D orthogonal outer selection spans 4 time x 2 lat chunk buckets = 8 reads.
            t_idx = np.array([0, 1, 4, 5])
            y_idx = np.array([2, 3, 18, 19])
            dec_outer_2d = dec_ds["temp"][t_idx, y_idx, :]
            assert dec_ds.single_file_decoupled_runs == 14
            np.testing.assert_array_equal(
                dec_outer_2d, expected[np.ix_(t_idx, y_idx, np.arange(32))]
            )
            # Multi-bucket vectorized selection (xarray path) must also honor io_concurrency=1.
            dec_vec = read_var_vectorized(
                dec_ds._handle, "temp", (8, 32, 32), "f4", (t_idx, y_idx, slice(None))
            )
            assert dec_ds.single_file_decoupled_runs == 18
            np.testing.assert_array_equal(dec_vec, expected[t_idx, y_idx, :])

    with pytest.raises(ValueError):
        netcdfrust.open(path, io_concurrency=0)
    with pytest.raises(ValueError):
        netcdfrust.open(path, io_prefetch_bytes=0)

    caps = netcdfrust.capabilities()
    assert caps["storage_medium_detection"] is True
    assert caps["single_file_decoupled_io"] is True
    assert caps["offline_storage_policy"] is True

    rep = netcdfrust.doctor()
    assert rep["storage_medium"]["supported"] is True
    assert rep["storage_medium"]["cwd_medium"] in {
        "solid_state",
        "rotational",
        "tape_or_offline",
        "unknown",
    }
    assert rep["storage_medium"]["offline_storage_policies"] == [
        "sequential",
        "warn_sequential",
        "fail_fast",
    ]
