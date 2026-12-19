"""Tests for pure-Rust planner bindings, scoped Rayon threads, budgets, leases, and progress."""

from __future__ import annotations

import pathlib
import subprocess
import sys

import netCDF4
import numpy as np
import pytest
import xarray as xr

import netcdfrust
from netcdfrust import _netcdfrust_rs as ext
from netcdfrust import dataset as nc_dataset
from netcdfrust import xarray_plugin


def _write_sample_nc4(path: pathlib.Path) -> np.ndarray:
    arr = np.arange(64, dtype=np.float64).reshape(8, 8)
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("x", 8)
        nc.createDimension("y", 8)
        var = nc.createVariable("data", "f8", ("x", "y"), chunksizes=(4, 4))
        var[:] = arr
    return arr


def _write_sample_classic(path: pathlib.Path) -> np.ndarray:
    arr = np.arange(32, dtype=np.float32).reshape(4, 8)
    with netCDF4.Dataset(path, "w", format="NETCDF3_CLASSIC") as nc:
        nc.createDimension("x", 4)
        nc.createDimension("y", 8)
        var = nc.createVariable("vals", "f4", ("x", "y"))
        var[:] = arr
    return arr


def test_system_probes_and_worker_pool_planner() -> None:
    mem = netcdfrust.probe_system_memory()
    assert mem["total_bytes"] > 0
    assert mem["available_bytes"] > 0
    assert mem["logical_cpus"] >= 1
    assert mem["physical_cpus"] >= 1
    assert mem["numa_nodes"] >= 1
    assert isinstance(mem["probe_source"], str) and mem["probe_source"]

    topo = netcdfrust.probe_system_topology()
    assert set(topo) == {
        "logical_cpus",
        "allocation_cpus",
        "physical_cpus",
        "numa_nodes",
        "probe_source",
    }
    assert topo["physical_cpus"] >= 1

    plan = netcdfrust.plan_worker_pool(
        task_count=8,
        max_workers=4,
        threads_per_worker=2,
        max_mem_bytes=512 * 1024 * 1024,
    )
    assert plan["num_workers"] >= 1
    assert plan["rayon_threads_per_worker"] == 2
    assert plan["waves"] >= 1
    assert plan["env_recommendations"]["NETCDFRUST_NUM_THREADS"] == "2"


def test_scoped_threads_control() -> None:
    prev = netcdfrust.set_num_threads(2)
    try:
        assert netcdfrust.get_num_threads() == 2
        assert ext.current_scoped_threads() == 2
        assert ext.active_rayon_threads() == 2
        with netcdfrust.resource_budget(threads_per_worker=3):
            assert netcdfrust.get_num_threads() == 3
            assert netcdfrust.get_resource_budget() is not None
        assert netcdfrust.get_num_threads() == 2
    finally:
        ext.set_scoped_threads(prev)


def test_chunk_consolidation_rechunk_and_governors() -> None:
    consolidated = netcdfrust.consolidate_chunks(
        [100, 100],
        [10, 20],
        8,
        16_000,
    )
    assert len(consolidated) == 2
    assert consolidated[0] % 10 == 0
    assert consolidated[1] % 20 == 0
    assert consolidated[0] * consolidated[1] * 8 <= 16_000

    plan = netcdfrust.plan_streaming_rechunk(
        [64, 64, 64],
        4,
        source_chunks=[4, 64, 64],
        target_chunks=[64, 8, 8],
        max_mem_bytes=256 * 1024,
        auto_stream="always",
    )
    assert plan["should_stream"] is True
    assert plan["strategy"] in {"single_pass_wavefront", "multistage_rechunk"}
    assert len(plan["window_shape"]) == 3

    vert = netcdfrust.adjust_vertical_chunk_levels(
        current_window=8,
        total_extent=32,
        baseline_rss_bytes=100,
        current_rss_bytes=950,
        available_bytes=2_000,
        budget_bytes=1_000,
        per_slice_bytes=100,
        storage_chunk=4,
    )
    assert vert["action"] == "shrink"
    assert vert["next_window"] < 8

    batch = netcdfrust.adjust_batch_window(
        current_batch=[8, 16],
        align_chunks=[4, 4],
        domain_shape=[32, 32],
        baseline_rss_bytes=100,
        current_rss_bytes=950,
        available_bytes=2_000,
        budget_bytes=1_000,
        estimated_working_set_bytes=400,
    )
    assert batch["action"] == "shrink"
    assert batch["next_batch"][0] < 8

    gov = netcdfrust.LiveRssGovernor.from_plan(plan, [4, 64, 64], [64, 64, 64])
    step = gov.observe_and_adjust(
        plan["window_shape"],
        plan["process_rss_bytes"],
        max(1, plan["available_bytes"]),
        plan["estimated_working_set_bytes"],
    )
    assert step["action"] in {"hold", "shrink", "coalesce"}


def test_cooperative_host_lease_and_ledger(tmp_path: pathlib.Path) -> None:
    ledger = tmp_path / "ledger"
    with netcdfrust.CooperativeHostLease(4096, reserved_cpus=2, ledger_dir=ledger) as lease:
        assert lease.is_active is True
        assert lease.reserved_bytes == 4096
        assert lease.reserved_cpus == 2
        assert pathlib.Path(lease.path).is_file()
        snap = ext.read_cooperative_ledger(ledger_dir=ledger)
        assert snap["active_leases"] == 1
        assert snap["reserved_bytes"] == 4096
        assert snap["reserved_cpus"] == 2
    assert lease.is_active is False
    after = ext.read_cooperative_ledger(ledger_dir=ledger)
    assert after["active_leases"] == 0


def test_progress_reporter_formats_compact_line() -> None:
    with netcdfrust.ProgressReporter(
        label="read",
        codec_name="deflate",
        total_items=10,
        target_name="sample_dataset_very_long_filename.nc",
        mode="off",
    ) as rep:
        assert rep.effective_mode == "off"
        assert rep.is_enabled is False
        line = rep.format_line(5, items_total=10, raw_bytes=1024, encoded_bytes=512, elapsed_s=1.0)
        assert "5/10" in line
        assert "deflate" in line
        assert len(line.encode("utf-8")) <= 512
        rep.report(5, items_total=10, raw_bytes=1024)
        rep.finish(10, items_total=10, raw_bytes=2048)


def test_budget_forwarding_spy_and_max_read_bytes_enforcement(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    nc4_path = tmp_path / "budget_nc4.nc"
    classic_path = tmp_path / "budget_classic.nc"
    expected_nc4 = _write_sample_nc4(nc4_path)
    _write_sample_classic(classic_path)

    recorded: list[dict[str, object]] = []
    real_handle = ext.NcFileHandle

    class SpyHandle:
        @staticmethod
        def open(path: str, **kwargs: object) -> ext.NcFileHandle:
            recorded.append({"path": path, **kwargs})
            return real_handle.open(path, **kwargs)  # type: ignore[arg-type]

        @staticmethod
        def from_bytes(data: bytes, **kwargs: object) -> ext.NcFileHandle:
            recorded.append({"bytes": len(data), **kwargs})
            return real_handle.from_bytes(data, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(nc_dataset, "NcFileHandle", SpyHandle)
    monkeypatch.setattr(xarray_plugin, "NcFileHandle", SpyHandle)

    with netcdfrust.resource_budget(max_mem="1 MiB", threads_per_worker=2):
        with netcdfrust.open(nc4_path) as ds:
            assert ds._handle is not None
            assert ds._handle.num_threads == 2
            assert ds._handle.max_read_bytes == 524_288
            np.testing.assert_array_equal(ds["data"][:], expected_nc4)

        with xr.open_dataset(nc4_path, engine="netcdf-rust") as xds:
            np.testing.assert_array_equal(xds["data"].values, expected_nc4)

    assert len(recorded) == 2
    for call in recorded:
        assert call["num_threads"] == 2
        assert call["max_read_bytes"] == 524_288
        assert call["chunk_cache_bytes"] == 262_144

    # Environment variable thread override when no explicit budget/arg is active.
    recorded.clear()
    monkeypatch.delenv("NETCDFRUST_NUM_THREADS", raising=False)
    monkeypatch.setenv("SKYBORN_NUM_THREADS", "3")
    with netcdfrust.open(nc4_path) as ds:
        assert ds._handle is not None and ds._handle.num_threads == 3
    monkeypatch.setenv("NETCDFRUST_NUM_THREADS", "4")
    with netcdfrust.open(nc4_path) as ds:
        assert ds._handle is not None and ds._handle.num_threads == 4

    # Tight max_read_bytes must reject oversized reads on both Classic and NC4.
    monkeypatch.setattr(nc_dataset, "NcFileHandle", real_handle)
    with netcdfrust.open(classic_path, max_read_bytes=16) as ds:
        with pytest.raises(Exception, match=r"max_read_bytes|read limit"):
            _ = ds["vals"][:]
    with netcdfrust.open(nc4_path, max_read_bytes=16) as ds:
        with pytest.raises(Exception, match=r"max_read_bytes|read limit"):
            _ = ds["data"][:]


def test_lazy_exports_do_not_import_numpy_or_xarray() -> None:
    code = (
        "import sys\n"
        "import netcdfrust\n"
        "for name in (\n"
        "    'resource_budget', 'get_resource_budget', 'ResourceBudget',\n"
        "    'set_num_threads', 'get_num_threads', 'probe_system_memory',\n"
        "    'probe_system_topology', 'plan_worker_pool', 'consolidate_chunks',\n"
        "    'plan_streaming_rechunk', 'adjust_batch_window',\n"
        "    'adjust_vertical_chunk_levels', 'LiveRssGovernor',\n"
        "    'CooperativeHostLease', 'ProgressReporter',\n"
        "):\n"
        "    assert hasattr(netcdfrust, name), name\n"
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
