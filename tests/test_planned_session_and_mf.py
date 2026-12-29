"""Tests for unified PlannedSession runtime and multi-file planner contracts."""

from __future__ import annotations

import os
import pathlib
import pickle
import subprocess
import sys
import types

import numpy as np
import pytest
import xarray as xr

import netcdfrust
from netcdfrust import _netcdfrust_rs as ext
from netcdfrust import session as nc_session
from netcdfrust import xarray_plugin
from netcdfrust.budget import PlannerPolicy

netCDF4 = pytest.importorskip("netCDF4")


def _write_nc4_timestep(
    path: pathlib.Path,
    time_value: float,
    offset: float,
    *,
    units: str = "days since 2024-01-01 00:00:00",
    ny: int = 4,
    nx: int = 6,
    chunksizes: tuple[int, int, int] = (1, 4, 6),
    include_static_coords: bool = True,
) -> np.ndarray:
    data = np.arange(ny * nx, dtype=np.float32).reshape(1, ny, nx) + offset
    with netCDF4.Dataset(path, "w", format="NETCDF4") as nc:
        nc.createDimension("time", 1)
        nc.createDimension("lat", ny)
        nc.createDimension("lon", nx)
        t = nc.createVariable("time", "f8", ("time",))
        t.units = units
        t.calendar = "proleptic_gregorian"
        t[:] = np.array([time_value], dtype=np.float64)
        if include_static_coords:
            lat = nc.createVariable("lat", "f4", ("lat",))
            lat[:] = np.arange(ny, dtype=np.float32) * 10.0
            lon = nc.createVariable("lon", "f4", ("lon",))
            lon[:] = np.arange(nx, dtype=np.float32) * 15.0
            elev = nc.createVariable("elevation", "f4", ("lat", "lon"))
            elev[:] = np.arange(ny * nx, dtype=np.float32).reshape(ny, nx)
        v = nc.createVariable("t2m", "f4", ("time", "lat", "lon"), chunksizes=chunksizes)
        v[:] = data
    return data


def test_lazy_session_exports_avoid_heavy_imports() -> None:
    code = (
        "import sys\n"
        "import netcdfrust\n"
        "from netcdfrust import session\n"
        "for name in ('PlannedSession', 'planned_session', 'get_active_session'):\n"
        "    assert hasattr(netcdfrust, name), name\n"
        "assert hasattr(session, 'detect_outer_dask_workers')\n"
        "assert hasattr(session, 'probe_rlimit_nofile')\n"
        "bad = [m for m in ('numpy', 'xarray', 'dask', 'pandas') if m in sys.modules]\n"
        "assert not bad, bad\n"
    )
    res = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr


def test_nested_thread_prevention_with_dask_detection_and_lease(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeClient:
        def nthreads(self) -> dict[str, int]:
            return {"worker-a": 2, "worker-b": 2}

    fake_dist = types.ModuleType("distributed")
    fake_dist.get_client = lambda: FakeClient()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "distributed", fake_dist)
    assert nc_session.detect_outer_dask_workers() == 4

    ledger = tmp_path / "ledger"
    with netcdfrust.CooperativeHostLease(64 * 1024 * 1024, reserved_cpus=2, ledger_dir=ledger):
        with netcdfrust.PlannedSession(
            max_mem="512 MiB",
            cooperative_ledger=ledger,
            alloc_cpus_override=10,
            physical_cpus_override=10,
            available_bytes_override=2 * 1024**3,
            total_bytes_override=4 * 1024**3,
            process_rss_bytes_override=64 * 1024**2,
        ) as sess:
            # 10 CPUs - 2 peer-lease CPUs => 8 budget CPUs; outer Dask = 4 => inner budget = 2.
            assert sess.budget_cpus == 8
            plan = sess.plan_multifile(12, rlimit_nofile=256)
            assert plan["outer_workers"] == 4
            assert plan["outer_workers"] * plan["file_workers"] * plan["inner_rayon_threads"] <= 8

            paths = [tmp_path / f"f{i}.nc" for i in range(6)]
            for i, p in enumerate(paths):
                _write_nc4_timestep(p, float(i), float(i * 10))
            store = ext.MfNcStore.open(
                [str(p) for p in paths],
                outer_workers=4,
                rlimit_nofile=256,
                session=sess.raw,
            )
            assert store.file_workers * store.inner_rayon_threads * 4 <= 8
            assert store.open_file_count == 0


def test_descriptor_cap_and_amortized_cache_across_520_files(tmp_path: pathlib.Path) -> None:
    n_files = 520
    paths: list[pathlib.Path] = []
    # Build one template NC4 file and hard-link/copy to keep fixture creation fast while
    # verifying 520 distinct path entries through MfNcStore.
    template = tmp_path / "template.nc"
    _write_nc4_timestep(template, 0.0, 1.0, ny=2, nx=3, chunksizes=(1, 2, 3), include_static_coords=False)
    payload = template.read_bytes()
    for idx in range(n_files):
        p = tmp_path / f"step_{idx:04d}.nc"
        p.write_bytes(payload)
        paths.append(p)

    with netcdfrust.PlannedSession(
        max_mem="16 MiB",
        alloc_cpus_override=32,
        available_bytes_override=1024**3,
        total_bytes_override=2 * 1024**3,
        process_rss_bytes_override=32 * 1024**2,
        policy=PlannerPolicy(auto_detect_storage_io=False),
    ) as sess:
        store = ext.MfNcStore.open(
            [str(p) for p in paths],
            chunk_cache_bytes=64 * 1024 * 1024,
            rlimit_nofile=64,
            scan_io_cap=4,
            session=sess.raw,
        )
        # Immediately after metadata scan, zero descriptors stay open.
        assert store.open_file_count == 0
        assert store.max_open_files == 32
        assert store.scan_workers == 4
        assert store.per_file_chunk_cache_bytes * store.max_open_files <= store.total_chunk_cache_bytes
        assert store.total_chunk_cache_bytes <= 4 * 1024 * 1024

        arr = np.asarray(
            store.read_concat_slice(
                "t2m", 0, [1] * n_files, [("s", 0, n_files, 1), ("s", None, None, 1), ("s", None, None, 1)]
            )
        )
        assert arr.shape == (n_files, 2, 3)
        assert arr[0, 0, 0] == 1.0
        assert arr[-1, -1, -1] == 6.0
        assert store.open_file_count <= store.max_open_files
        summary = store.plan_summary()
        assert summary["files_scanned"] == n_files
        assert summary["waves_executed"] >= 2


def test_single_pass_scan_skips_redundant_stat_and_reopen(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    specs = [
        ("part_c.nc", 2.0, 200.0),
        ("part_a.nc", 0.0, 0.0),
        ("part_b.nc", 1.0, 100.0),
    ]
    paths: list[pathlib.Path] = []
    for fname, tval, offset in specs:
        p = tmp_path / fname
        _write_nc4_timestep(p, tval, offset)
        paths.append(p)

    open_calls = 0
    real_mf_open = ext.MfNcStore.open
    opened_stores: list[ext.MfNcStore] = []

    def spy_open(*args: object, **kwargs: object) -> ext.MfNcStore:
        nonlocal open_calls
        open_calls += 1
        st = real_mf_open(*args, **kwargs)  # type: ignore[arg-type]
        opened_stores.append(st)
        return st

    stat_calls: list[object] = []
    real_stat = os.stat

    def spy_stat(path: object, *args: object, **kwargs: object) -> os.stat_result:
        stat_calls.append(path)
        return real_stat(path, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(ext.MfNcStore, "open", spy_open)
    monkeypatch.setattr(os, "stat", spy_stat)

    ds = netcdfrust.open_mfdataset(
        [str(p) for p in paths],
        combine="by_coords",
        data_vars="minimal",
        consolidate_chunks=True,
        target_chunk_bytes="512B",
    )
    try:
        assert open_calls == 1
        assert stat_calls == []
        vals = ds["t2m"].values
        assert vals[0, 0, 0] == 0.0
        assert vals[1, 0, 0] == 100.0
        assert vals[2, 0, 0] == 200.0
        np.testing.assert_array_equal(ds["lat"].values, np.array([0.0, 10.0, 20.0, 30.0], dtype=np.float32))
        np.testing.assert_array_equal(
            ds["lon"].values,
            np.array([0.0, 15.0, 30.0, 45.0, 60.0, 75.0], dtype=np.float32),
        )

        manifests = opened_stores[0].chunk_manifests()
        assert len(manifests) == 3
        assert manifests[0]["t2m"]["layout"] == "chunked"
        assert manifests[0]["t2m"]["chunk_count"] == 1

        elev_backend = ds["elevation"].variable._data.array
        assert isinstance(elev_backend, xarray_plugin.MfNcFileBackendArray)
        restored = pickle.loads(pickle.dumps(elev_backend))
        np.testing.assert_array_equal(
            restored[xr.core.indexing.BasicIndexer((slice(None), slice(None)))],
            np.arange(4 * 6, dtype=np.float32).reshape(4, 6),
        )
    finally:
        ds.close()


def test_preferred_chunks_consolidation_aligns_spatial_chunks_for_dask(
    tmp_path: pathlib.Path,
) -> None:
    pytest.importorskip("dask")
    n_files = 12
    paths: list[pathlib.Path] = []
    for idx in range(n_files):
        p = tmp_path / f"step_{idx:02d}.nc"
        _write_nc4_timestep(p, float(idx), float(idx * 100), ny=8, nx=12, chunksizes=(1, 4, 6))
        paths.append(p)

    with (
        netcdfrust.open_mfdataset(
            [str(p) for p in paths],
            combine="by_coords",
            data_vars="minimal",
            chunks={},
            consolidate_chunks=False,
        ) as ds_raw,
        netcdfrust.open_mfdataset(
            [str(p) for p in paths],
            combine="by_coords",
            data_vars="minimal",
            chunks={},
            consolidate_chunks=True,
            target_chunk_bytes=4 * 4 * 6 * 4,
        ) as ds_cons,
        netcdfrust.open_mfdataset(
            [str(p) for p in paths],
            combine="by_coords",
            data_vars="minimal",
            chunks="auto",
            target_chunk_bytes=4 * 4 * 6 * 4,
        ) as ds_auto,
    ):
        assert ds_raw["t2m"].encoding["preferred_chunks"] == {"time": 1, "lat": 4, "lon": 6}
        assert ds_cons["t2m"].encoding["preferred_chunks"] == {"time": 4, "lat": 4, "lon": 6}
        assert ds_auto["t2m"].encoding["preferred_chunks"] == {"time": 4, "lat": 4, "lon": 6}
        assert ds_cons["t2m"].chunksizes["lat"] == (4, 4)
        assert ds_cons["t2m"].chunksizes["lon"] == (6, 6)
        assert ds_cons["t2m"].chunksizes["time"] == (4, 4, 4)
        assert ds_cons["t2m"].data.npartitions < ds_raw["t2m"].data.npartitions
        np.testing.assert_array_equal(ds_cons["t2m"].compute().values, ds_raw["t2m"].compute().values)
        np.testing.assert_array_equal(ds_auto["t2m"].compute().values, ds_raw["t2m"].compute().values)


def test_storage_mode_cache_preemption_and_session_telemetry(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "storage_modes.nc"
    expected = _write_nc4_timestep(path, 0.0, 5.0, ny=4, nx=6, chunksizes=(1, 4, 6))

    for mode in ("auto", "file", "mmap", "block_cache"):
        with netcdfrust.open(path, storage_mode=mode, chunk_cache_preemption=0.25) as ds:
            assert ds._handle is not None
            assert ds._handle.storage_mode == mode
            cfg = ds._handle.chunk_cache_config()
            assert cfg is not None and cfg["preemption"] == 0.25
            np.testing.assert_array_equal(ds["t2m"][:], expected)

    with pytest.raises(ValueError, match="storage_mode"):
        netcdfrust.open(path, storage_mode="invalid_mode")
    with pytest.raises(ValueError, match="chunk_cache_preemption"):
        netcdfrust.open(path, chunk_cache_preemption=1.5)

    with netcdfrust.PlannedSession(
        max_mem="8 MiB",
        alloc_cpus_override=4,
        available_bytes_override=512 * 1024**2,
        total_bytes_override=1024**3,
        process_rss_bytes_override=32 * 1024**2,
    ) as sess:
        with sess.open_mfdataset([str(path)], combine="by_coords") as ds:
            np.testing.assert_array_equal(ds["t2m"].values, expected)
        assert nc_session.get_active_session() is sess
        assert netcdfrust.get_resource_budget() is not None
        tel = sess.telemetry()
        assert tel["planned_multifile_calls"] == 1
        assert tel["max_open_files_cap"] == 1
        assert tel["max_chunk_bytes_cap"] <= 2 * 1024**2
    assert nc_session.get_active_session() is None
    assert netcdfrust.get_resource_budget() is None


def test_plan_multifile_keeps_budget_num_workers_and_thread_safe_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import concurrent.futures

    from netcdfrust.budget import PlannerPolicy

    monkeypatch.delenv("DASK_NUM_WORKERS", raising=False)
    monkeypatch.setitem(sys.modules, "distributed", None)
    monkeypatch.setitem(sys.modules, "dask.distributed", None)
    monkeypatch.setitem(sys.modules, "dask", None)

    policy = PlannerPolicy(nofile_headroom_divisor=4)
    sess = netcdfrust.PlannedSession(
        num_workers=4,
        policy=policy,
        alloc_cpus_override=8,
        physical_cpus_override=8,
        available_bytes_override=2 * 1024**3,
        total_bytes_override=4 * 1024**3,
        process_rss_bytes_override=32 * 1024**2,
    )
    plan = sess.plan_multifile(16, rlimit_nofile=40)
    assert plan["outer_workers"] == 4
    assert plan["max_open_files"] == 10

    def _enter_and_exit(_: int) -> None:
        with sess:
            assert nc_session.get_active_session() is sess

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(_enter_and_exit, range(24)))
    assert nc_session.get_active_session() is None
