"""Tests for pinned handle lifecycle, identity verification, pool isolation, and zero-stat Dask reads."""

from __future__ import annotations

import errno
import os
import pathlib
import pickle
import sys
import time

import netCDF4
import numpy as np
import pytest
import xarray as xr

import netcdfrust
from netcdfrust import xarray_plugin


def _write_nc4_layout_a(path: pathlib.Path, *, chunksizes: tuple[int, ...] | None = None) -> np.ndarray:
    data = np.arange(24, dtype=np.int16).reshape(6, 4)
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("x", 6)
        nc.createDimension("y", 4)
        var = nc.createVariable("x", "i2", ("x", "y"), chunksizes=chunksizes)
        var[:] = data
    return data


def _write_nc4_layout_b(path: pathlib.Path) -> None:
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("x", 3)
        nc.createDimension("z", 5)
        var = nc.createVariable("x", "f8", ("x",))
        var[:] = np.linspace(1.0, 3.0, 3)
        other = nc.createVariable("z", "f8", ("z",))
        other[:] = 0.0


def _ensure_distinct_mtime(path: pathlib.Path, prev_mtime_ns: int) -> None:
    st = os.stat(path)
    if st.st_mtime_ns == prev_mtime_ns:
        bumped = prev_mtime_ns + 1_000_000_000
        os.utime(path, ns=(st.st_atime_ns, bumped))


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX unlink-while-open semantics")
def test_unlink_after_open_keeps_pinned_handle_readable(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "ephemeral.nc"
    expected = _write_nc4_layout_a(path, chunksizes=(3, 2))
    with xr.open_dataset(path, engine="netcdf-rust") as ds:
        os.unlink(path)
        assert not path.exists()
        np.testing.assert_array_equal(ds["x"].values, expected)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX rename-over semantics")
def test_rename_over_preserves_original_inode_and_rejects_reopen(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "target.nc"
    tmp_new = tmp_path / "replacement.nc"
    expected = _write_nc4_layout_a(path, chunksizes=(3, 2))
    prev_mtime = os.stat(path).st_mtime_ns

    with xr.open_dataset(path, engine="netcdf-rust") as ds:
        _write_nc4_layout_b(tmp_new)
        _ensure_distinct_mtime(tmp_new, prev_mtime)
        os.replace(tmp_new, path)

        # Pinned descriptor still serves the original unlinked inode (slice keeps ds["x"] lazy).
        np.testing.assert_array_equal(ds["x"].isel(x=slice(0, 3)).values, expected[:3])

        # Once evicted from the cache, reopening detects the identity change.
        netcdfrust.clear_file_cache()
        with pytest.raises(OSError, match="file changed since open") as exc_info:
            _ = ds["x"].values
        assert exc_info.value.errno == errno.ESTALE


def test_overwrite_in_place_rejects_stale_reopen_after_eviction_or_pickle(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "overwrite.nc"
    _write_nc4_layout_a(path)
    prev_mtime = os.stat(path).st_mtime_ns

    with xr.open_dataset(path, engine="netcdf-rust") as ds:
        backend_arr: object = ds["x"].variable._data
        while hasattr(backend_arr, "array"):
            backend_arr = backend_arr.array
        assert isinstance(backend_arr, xarray_plugin.NetcdfRustBackendArray)
        pickled_arr = pickle.dumps(backend_arr)

        time.sleep(0.01)
        _write_nc4_layout_b(path)
        _ensure_distinct_mtime(path, prev_mtime)

        # Evicted store reopen must fail loudly instead of applying stale metadata.
        netcdfrust.clear_file_cache()
        with pytest.raises(OSError, match="file changed since open"):
            _ = ds["x"].values

        # Unpickled worker array must likewise verify identity before reading.
        restored = pickle.loads(pickled_arr)
        with pytest.raises(OSError, match="file changed since open"):
            _ = restored._getitem((slice(None), slice(None)))


def test_independent_max_open_files_and_close_isolation(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "shared.nc"
    expected = _write_nc4_layout_a(path, chunksizes=(3, 2))
    orig_global_limit = xarray_plugin._POOL.max_open_files

    store_a = xarray_plugin.NetcdfRustDataStore(path, max_open_files=2)
    store_b = xarray_plugin.NetcdfRustDataStore(path, max_open_files=7)
    try:
        assert xarray_plugin._POOL.max_open_files == orig_global_limit
        assert store_a._pool is not None and store_a._pool is not xarray_plugin._POOL
        assert store_b._pool is not None and store_b._pool is not store_a._pool
        assert store_a._pool.max_open_files == 2
        assert store_b._pool.max_open_files == 7

        store_a.close()
        assert store_b._pinned_handle is not None
        ds_b = xr.Dataset(*store_b.load())
        np.testing.assert_array_equal(ds_b["x"].values, expected)
    finally:
        store_a.close()
        store_b.close()

    # Shared global pool refcount: closing ds1 never evicts ds2's handle.
    ds1 = xr.open_dataset(path, engine="netcdf-rust")
    ds2 = xr.open_dataset(path, engine="netcdf-rust")
    try:
        ds1.close()
        assert len(xarray_plugin._POOL) >= 1
        np.testing.assert_array_equal(ds2["x"].values, expected)
    finally:
        ds1.close()
        ds2.close()


def test_dask_compute_makes_zero_os_stat_calls_after_open(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("dask")
    path = tmp_path / "chunked_dask.nc"
    expected = np.arange(16 * 12, dtype=np.float32).reshape(16, 12)
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("t", 16)
        nc.createDimension("x", 12)
        var = nc.createVariable("temp", "f4", ("t", "x"), chunksizes=(4, 4))
        var[:] = expected

    with xr.open_dataset(path, engine="netcdf-rust", chunks={}) as ds:
        stat_calls: list[object] = []
        real_stat = os.stat

        def spy_stat(target: object, *args: object, **kwargs: object) -> os.stat_result:
            stat_calls.append(target)
            return real_stat(target, *args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(os, "stat", spy_stat)
        monkeypatch.setattr(xarray_plugin.os, "stat", spy_stat)

        result = ds["temp"].compute().values
        assert stat_calls == [], f"unexpected os.stat calls during Dask compute: {stat_calls}"
        np.testing.assert_array_equal(result, expected)
