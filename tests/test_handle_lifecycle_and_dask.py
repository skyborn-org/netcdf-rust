"""Tests for pinned handle lifecycle, identity verification, pool isolation, and zero-stat Dask reads."""

from __future__ import annotations

import errno
import os
import pathlib
import pickle
import sys
import threading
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


def test_concurrent_reopen_and_close_never_pins_closed_store(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "race.nc"
    _write_nc4_layout_a(path, chunksizes=(3, 2))
    store = xarray_plugin.NetcdfRustDataStore(path)
    netcdfrust.clear_file_cache()
    assert store._pinned_handle is None

    # Deterministic interleaving: close() finishes while acquire_pinned() is in flight.
    entered_acquire = threading.Event()
    allow_return = threading.Event()
    real_acquire = xarray_plugin._POOL.acquire_pinned

    def paused_acquire(*args: object, **kwargs: object) -> object:
        result = real_acquire(*args, **kwargs)  # type: ignore[arg-type]
        entered_acquire.set()
        assert allow_return.wait(timeout=5.0)
        return result

    monkeypatch.setattr(xarray_plugin._POOL, "acquire_pinned", paused_acquire)
    errors: list[BaseException] = []

    def reopen_worker() -> None:
        try:
            store._require_handle()
        except BaseException as exc:
            errors.append(exc)

    reopen_thread = threading.Thread(target=reopen_worker)
    reopen_thread.start()
    assert entered_acquire.wait(timeout=5.0)

    store.close()
    allow_return.set()
    reopen_thread.join(timeout=5.0)

    assert not reopen_thread.is_alive()
    assert len(errors) == 1
    assert isinstance(errors[0], RuntimeError)
    assert "closed" in str(errors[0])
    assert store._closed is True
    assert store._pinned_handle is None
    assert store._handle_key is None
    assert len(xarray_plugin._POOL) == 0

    # Stress check without artificial pause across repeated reopen/close races.
    monkeypatch.setattr(xarray_plugin._POOL, "acquire_pinned", real_acquire)
    for _ in range(25):
        s = xarray_plugin.NetcdfRustDataStore(path)
        netcdfrust.clear_file_cache()
        barrier = threading.Barrier(2)

        def call_reopen(
            target: xarray_plugin.NetcdfRustDataStore = s, b: threading.Barrier = barrier
        ) -> None:
            b.wait()
            try:
                target._require_handle()
            except RuntimeError:
                pass

        def call_close(target: xarray_plugin.NetcdfRustDataStore = s, b: threading.Barrier = barrier) -> None:
            b.wait()
            target.close()

        t1 = threading.Thread(target=call_reopen)
        t2 = threading.Thread(target=call_close)
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        assert s._closed is True
        assert s._pinned_handle is None
        assert s._handle_key is None
        assert len(xarray_plugin._POOL) == 0


def test_reopen_interleaved_with_clear_file_cache_never_pins_evicted_handle(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "evict_race.nc"
    _write_nc4_layout_a(path, chunksizes=(3, 2))
    store = xarray_plugin.NetcdfRustDataStore(path)
    netcdfrust.clear_file_cache()
    assert store._pinned_handle is None

    real_acquire = xarray_plugin._POOL.acquire_pinned

    def acquire_then_clear(*args: object, **kwargs: object) -> object:
        result = real_acquire(*args, **kwargs)  # type: ignore[arg-type]
        # Evict immediately after acquire_pinned returns, before _reopen_handle resumes.
        netcdfrust.clear_file_cache()
        return result

    monkeypatch.setattr(xarray_plugin._POOL, "acquire_pinned", acquire_then_clear)
    handle = store._require_handle()
    assert handle is not None
    assert store._pinned_handle is None
    assert store._handle_key is None
    assert len(xarray_plugin._POOL) == 0

    monkeypatch.setattr(xarray_plugin._POOL, "acquire_pinned", real_acquire)
    reopened = store._require_handle()
    assert reopened is not None
    assert store._pinned_handle is reopened
    assert len(xarray_plugin._POOL) == 1
    store.close()
    assert len(xarray_plugin._POOL) == 0
