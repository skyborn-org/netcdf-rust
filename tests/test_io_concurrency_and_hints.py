"""Tests for decoupled ``io_concurrency`` and ``io_prefetch_bytes`` (#193)."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest

import netcdfrust
from netcdfrust._netcdfrust_rs import MfNcStore
from netcdfrust.budget import PlannerPolicy, resource_budget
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
