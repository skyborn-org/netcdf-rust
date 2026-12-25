"""Tests for process-level SharedChunkCache: cross-handle deduplication,
staleness prevention, resource_budget clamping, concurrency, and lazy imports."""

from __future__ import annotations

import concurrent.futures
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest

import netcdfrust
from netcdfrust import (
    SharedChunkCache,
    clear_shared_chunk_cache,
    compat,
    configure_shared_chunk_cache,
    invalidate_shared_chunk_cache,
    resource_budget,
    shared_chunk_cache_config,
    shared_chunk_cache_stats,
)


def _write_chunked_file(path: pathlib.Path, data: np.ndarray) -> None:
    with compat.Dataset(path, "w", format="NETCDF4") as ds:
        ds.createDimension("t", data.shape[0])
        ds.createDimension("y", data.shape[1])
        ds.createDimension("x", data.shape[2])
        var = ds.createVariable(
            "var",
            "f4",
            ("t", "y", "x"),
            chunksizes=(2, 8, 8),
            zlib=True,
            complevel=4,
            shuffle=True,
        )
        var[:] = data


def test_shared_chunk_cache_lazy_imports() -> None:
    code = (
        "import sys, netcdfrust\n"
        "_ = netcdfrust.SharedChunkCache\n"
        "bad = [m for m in ('numpy', 'xarray', 'dask', 'cupy', 'kvikio') if m in sys.modules]\n"
        "assert not bad, bad\n"
    )
    res = subprocess.run(
        [sys.executable, "-B", "-c", code], capture_output=True, text=True, check=False
    )
    assert res.returncode == 0, res.stderr


def test_shared_chunk_cache_deduplicates_across_handles_and_threads(
    tmp_path: pathlib.Path,
) -> None:
    nc_path = tmp_path / "shared_multi_handle.nc"
    expected = np.arange(8 * 16 * 16, dtype=np.float32).reshape(8, 16, 16)
    expected[1, 3, 5] = np.nan
    expected[6, 12, 14] = np.nan
    _write_chunked_file(nc_path, expected)

    prev_cfg = shared_chunk_cache_config()
    try:
        configure_shared_chunk_cache(max_bytes="32MiB", max_slots=1024, preemption=0.5)
        clear_shared_chunk_cache()
        s0 = shared_chunk_cache_stats()
        assert s0["entries"] == 0
        assert s0["current_bytes"] == 0
        assert s0["enabled"] is True

        # Handle 1 populates the shared cache (16 chunks = 4*2*2).
        with netcdfrust.open(nc_path) as ds1:
            arr1 = ds1["var"][:]
        np.testing.assert_array_equal(arr1, expected)
        s1 = shared_chunk_cache_stats()
        assert s1["entries"] == 16
        misses_after_first = s1["misses"]
        hits_after_first = s1["hits"]
        assert misses_after_first >= 16

        # Handle 2 opens the same file independently and hits every chunk with 0 extra misses.
        with netcdfrust.open(nc_path) as ds2:
            arr2 = ds2["var"][:]
        np.testing.assert_array_equal(arr2, expected)
        s2 = shared_chunk_cache_stats()
        assert s2["misses"] == misses_after_first
        assert s2["hits"] >= hits_after_first + 16

        # Concurrent multi-handle worker pool (Dask/DataLoader epoch pattern) shares hits safely.
        def _read_epoch(_epoch: int) -> np.ndarray:
            with netcdfrust.open(nc_path) as ds_worker:
                return ds_worker["var"][:]

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(_read_epoch, range(8)))
        for arr in results:
            np.testing.assert_array_equal(arr, expected)
        s3 = shared_chunk_cache_stats()
        assert s3["misses"] == misses_after_first
        assert s3["hits"] >= s2["hits"] + 8 * 16
    finally:
        configure_shared_chunk_cache(
            max_bytes=prev_cfg["max_bytes"],
            max_slots=prev_cfg["max_slots"],
            preemption=prev_cfg["preemption"],
        )
        clear_shared_chunk_cache()


def test_shared_chunk_cache_never_returns_stale_data_on_file_modification(
    tmp_path: pathlib.Path,
) -> None:
    nc_path = tmp_path / "mutable_file.nc"
    v1 = np.ones((4, 8, 8), dtype=np.float32) * 1.5
    v1[0, 0, 0] = np.nan
    v2 = np.ones((4, 8, 8), dtype=np.float32) * 42.25
    v2[3, 7, 7] = np.nan

    prev_cfg = shared_chunk_cache_config()
    try:
        configure_shared_chunk_cache(max_bytes="16MiB", max_slots=512)
        clear_shared_chunk_cache()

        _write_chunked_file(nc_path, v1)
        with netcdfrust.open(nc_path) as ds1:
            np.testing.assert_array_equal(ds1["var"][:], v1)

        # Atomic replacement (new inode) must never return stale cached chunks.
        tmp_rep = tmp_path / "replacement.nc"
        _write_chunked_file(tmp_rep, v2)
        os.replace(tmp_rep, nc_path)

        with netcdfrust.open(nc_path) as ds2:
            np.testing.assert_array_equal(ds2["var"][:], v2)

        # In-place modification via compat r+ must invalidate cached entries immediately.
        v3 = np.ones((4, 8, 8), dtype=np.float32) * -7.5
        with compat.Dataset(nc_path, "r+") as edit_ds:
            edit_ds["var"][:] = v3

        with netcdfrust.open(nc_path) as ds3:
            np.testing.assert_array_equal(ds3["var"][:], v3)

        # Explicit path invalidation evicts cached entries for the current inode of nc_path.
        misses_before = SharedChunkCache.stats()["misses"]
        evicted = invalidate_shared_chunk_cache(nc_path)
        assert evicted == 2
        with netcdfrust.open(nc_path) as ds4:
            np.testing.assert_array_equal(ds4["var"][:], v3)
        assert SharedChunkCache.stats()["misses"] >= misses_before + 2
    finally:
        configure_shared_chunk_cache(
            max_bytes=prev_cfg["max_bytes"],
            max_slots=prev_cfg["max_slots"],
            preemption=prev_cfg["preemption"],
        )
        clear_shared_chunk_cache()


def test_shared_chunk_cache_respects_resource_budget_and_validation(
    tmp_path: pathlib.Path,
) -> None:
    nc_path = tmp_path / "budget_eviction.nc"
    data = np.arange(8 * 16 * 16, dtype=np.float32).reshape(8, 16, 16)
    _write_chunked_file(nc_path, data)

    prev_cfg = shared_chunk_cache_config()
    try:
        configure_shared_chunk_cache(max_bytes="16MiB", max_slots=512)
        clear_shared_chunk_cache()

        # Populate 16 chunks of 512 B each (8192 B total).
        with netcdfrust.open(nc_path) as ds:
            _ = ds["var"][:]
        assert SharedChunkCache.stats()["current_bytes"] == 8192

        # Entering a tight resource_budget immediately clamps and evicts down to <= 4096 B
        # while allowing full 8192 B reads (open_read_fraction=0.5 of 16384 B).
        with resource_budget(max_mem=16384):
            cfg_in = SharedChunkCache.config()
            stats_in = SharedChunkCache.stats()
            assert cfg_in["budget_clamped_bytes"] == 4096
            assert cfg_in["effective_max_bytes"] == 4096
            assert stats_in["current_bytes"] <= 4096

            # Nested tighter explicit shared_chunk_cache_bytes=1024 clamps even further.
            with resource_budget(shared_chunk_cache_bytes=1024):
                assert SharedChunkCache.config()["effective_max_bytes"] == 1024
                assert SharedChunkCache.stats()["current_bytes"] <= 1024
                with netcdfrust.open(nc_path) as ds_inner:
                    np.testing.assert_array_equal(ds_inner["var"][:], data)
                assert SharedChunkCache.stats()["current_bytes"] <= 1024

            assert SharedChunkCache.config()["effective_max_bytes"] == 4096

        # Exiting restores the full configured limit.
        cfg_out = SharedChunkCache.config()
        assert cfg_out["budget_clamped_bytes"] is None
        assert cfg_out["effective_max_bytes"] == 16 * 1024 * 1024

        # Disabling with max_bytes=0 clears cache and bypasses insertion.
        configure_shared_chunk_cache(max_bytes=0)
        assert SharedChunkCache.stats()["enabled"] is False
        assert SharedChunkCache.stats()["entries"] == 0
        with netcdfrust.open(nc_path) as ds_disabled:
            np.testing.assert_array_equal(ds_disabled["var"][:], data)
        assert SharedChunkCache.stats()["entries"] == 0

        # Invalid configuration arguments raise ValueError.
        with pytest.raises(ValueError):
            configure_shared_chunk_cache(preemption=1.5)
        with pytest.raises(ValueError):
            configure_shared_chunk_cache(max_slots=0)
    finally:
        configure_shared_chunk_cache(
            max_bytes=prev_cfg["max_bytes"],
            max_slots=prev_cfg["max_slots"],
            preemption=prev_cfg["preemption"],
        )
        clear_shared_chunk_cache()


def test_shared_chunk_cache_security_isolation_and_write_path_invalidation(
    tmp_path: pathlib.Path,
) -> None:
    nc_path = tmp_path / "sec_and_writes.nc"
    v1 = np.ones((4, 8, 8), dtype=np.float32) * 3.0
    v2 = np.ones((4, 8, 8), dtype=np.float32) * 19.5
    v3 = np.ones((4, 8, 8), dtype=np.float32) * -4.25

    prev_cfg = shared_chunk_cache_config()
    try:
        configure_shared_chunk_cache(max_bytes="16MiB", max_slots=512)
        clear_shared_chunk_cache()

        _write_chunked_file(nc_path, v1)
        with netcdfrust.open(nc_path) as ds_default:
            np.testing.assert_array_equal(ds_default["var"][:], v1)
        s_after_default = shared_chunk_cache_stats()
        assert s_after_default["entries"] > 0

        # Non-default security policy must bypass SharedChunkCache completely.
        hits_before = s_after_default["hits"]
        with netcdfrust.open(nc_path, security="untrusted") as ds_untrusted:
            np.testing.assert_array_equal(ds_untrusted["var"][:], v1)
        assert shared_chunk_cache_stats()["hits"] == hits_before

        # Overwrite via compat.Dataset (atomic=True default) invalidates old inode entries.
        _write_chunked_file(nc_path, v2)
        with netcdfrust.open(nc_path) as ds_v2:
            np.testing.assert_array_equal(ds_v2["var"][:], v2)

        # Overwrite via write_netcdf_dataset (in-place atomic=False) invalidates cache.
        from netcdfrust import _netcdfrust_rs as _rs

        _rs.write_netcdf_dataset(
            str(nc_path),
            dims=[("t", 4), ("y", 8), ("x", 8)],
            vars=[
                {
                    "name": "var",
                    "dtype": "f4",
                    "dims": ["t", "y", "x"],
                    "shape": [4, 8, 8],
                    "data": v3.tobytes(order="C"),
                    "chunksizes": [2, 8, 8],
                    "deflate_level": 4,
                    "shuffle": True,
                }
            ],
            format="NETCDF4",
            atomic=False,
        )
        with netcdfrust.open(nc_path) as ds_v3:
            np.testing.assert_array_equal(ds_v3["var"][:], v3)
    finally:
        configure_shared_chunk_cache(
            max_bytes=prev_cfg["max_bytes"],
            max_slots=prev_cfg["max_slots"],
            preemption=prev_cfg["preemption"],
        )
        clear_shared_chunk_cache()
