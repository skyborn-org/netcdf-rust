"""Domain contract tests for compat masked writes, encoding keys, xarray/mf kwargs, resource leaks, stubs, and benchmarks."""

from __future__ import annotations

import ast
import asyncio
import gc
import inspect
import pickle
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import netcdfrust as ncr
from netcdfrust import NetcdfCatalog, compat, dataframe, dataset, remote, xarray_plugin
from netcdfrust.budget import PlannerPolicy, resource_budget

netCDF4 = pytest.importorskip("netCDF4")
xr = pytest.importorskip("xarray")


def test_compat_and_write_masked_array_materialization(tmp_path: Path) -> None:
    p_staged = tmp_path / "masked_staged.nc"
    with compat.Dataset(p_staged, "w", format="NETCDF4") as ds:
        ds.createDimension("t", None)
        ds.createDimension("x", 4)
        ds.createDimension("y", 3)
        v_f = ds.createVariable("vf", "f4", ("t", "x"), fill_value=np.float32(-999.0))
        v_s = ds.createVariable("vs", "f4", ())
        v_c = ds.createVariable("vc", "S1", ("x",), fill_value=b"?")
        v_off = ds.createVariable("voff", "f4", ("x",), fill_value=np.float32(-888.0))
        v_off.set_auto_mask(False)

        ma_f = np.ma.masked_array(
            np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], dtype=np.float32),
            mask=[[False, True, False, False], [True, False, False, True]],
            fill_value=12345.0,
        )
        v_f[0:2, :] = ma_f
        v_s[()] = np.ma.masked
        v_c[:] = np.ma.masked_array(
            np.array([b"a", b"b", b"c", b"d"], dtype="S1"),
            mask=[False, True, False, False],
        )
        v_off[:] = np.ma.masked_array(
            np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32),
            mask=[False, True, False, False],
        )

    with compat.Dataset(p_staged, "r") as ds:
        ds.set_auto_mask(False)
        np.testing.assert_array_equal(
            ds["vf"][:],
            np.array([[1.0, -999.0, 3.0, 4.0], [-999.0, 6.0, 7.0, -999.0]], dtype=np.float32),
        )
        assert np.isclose(float(ds["vs"][()]), float(compat.default_fillvals["f4"]))
        np.testing.assert_array_equal(ds["vc"][:], np.array([b"a", b"?", b"c", b"d"], dtype="S1"))
        np.testing.assert_array_equal(ds["voff"][:], np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32))

    # In-place RMW, contiguous fast-path, and scalar writes in r+ mode
    p_rmw = tmp_path / "masked_rmw.nc"
    with compat.Dataset(p_rmw, "w", format="NETCDF4") as ds:
        ds.createDimension("x", 6)
        v1 = ds.createVariable("v1", "f4", ("x",), fill_value=np.float32(-777.0))
        v1[:] = np.arange(6, dtype=np.float32)
        v2 = ds.createVariable("v2", "f4", ("x",), fill_value=np.float32(-555.0))
        v2[:] = np.arange(6, dtype=np.float32)
        vs = ds.createVariable("vs", "f4", (), fill_value=np.float32(-333.0))
        vs[()] = np.float32(1.0)

    with compat.Dataset(p_rmw, "r+") as ds:
        # Contiguous slice fast-path
        ds["v1"][1:4] = np.ma.masked_array(
            np.array([10.0, 20.0, 30.0], dtype=np.float32),
            mask=[False, True, False],
        )
        # Strided RMW path
        ds["v2"][0:6:2] = np.ma.masked_array(
            np.array([100.0, 200.0, 300.0], dtype=np.float32),
            mask=[False, True, False],
        )
        # Scalar write
        ds["vs"][()] = np.ma.masked

    with compat.Dataset(p_rmw, "r") as ds:
        ds.set_auto_mask(False)
        np.testing.assert_array_equal(
            ds["v1"][:], np.array([0.0, 10.0, -777.0, 30.0, 4.0, 5.0], dtype=np.float32)
        )
        np.testing.assert_array_equal(
            ds["v2"][:], np.array([100.0, 1.0, -555.0, 3.0, 300.0, 5.0], dtype=np.float32)
        )
        assert float(ds["vs"][()]) == -333.0

    # write.to_netcdf / write.to_bytes with MaskedArray
    ma_w = np.ma.masked_array(
        np.array([1.0, 9999.0, 3.0], dtype=np.float32),
        mask=[False, True, False],
        fill_value=np.float32(-111.0),
    )
    p_write = tmp_path / "write_masked.nc"
    ncr.to_netcdf(
        {"dims": {"x": 3}, "vars": {"a": (("x",), ma_w), "b": (("x",), ma_w)}},
        p_write,
        encoding={"b": {"_FillValue": np.float32(-222.0)}},
    )
    with compat.Dataset(p_write, "r") as ds:
        ds.set_auto_mask(False)
        np.testing.assert_array_equal(ds["a"][:], np.array([1.0, -111.0, 3.0], dtype=np.float32))
        np.testing.assert_array_equal(ds["b"][:], np.array([1.0, -222.0, 3.0], dtype=np.float32))


def test_compat_unsigned_valid_min_max_range(tmp_path: Path) -> None:
    p = tmp_path / "unsigned_valid.nc"
    with netCDF4.Dataset(p, "w", format="NETCDF4") as nc:
        nc.createDimension("x", 4)
        v_rng = nc.createVariable("vr", "i1", ("x",))
        v_rng._Unsigned = "true"
        # Unsigned values: [128, 200, 250, 255] stored as signed int8
        v_rng[:] = np.array([128, 200, 250, 255], dtype=np.uint8).view(np.int8)
        v_rng.valid_range = np.array([-128, -6], dtype=np.int8)  # [128, 250] unsigned

        v_mm = nc.createVariable("vmm", "i1", ("x",))
        v_mm._Unsigned = "true"
        v_mm[:] = np.array([100, 150, 240, 255], dtype=np.uint8).view(np.int8)
        v_mm.valid_min = np.int8(-106)  # 150 unsigned
        v_mm.valid_max = np.int8(-16)  # 240 unsigned

    with compat.Dataset(p, "r") as ds:
        got_vr = ds["vr"][:]
        assert np.ma.isMaskedArray(got_vr)
        np.testing.assert_array_equal(got_vr.mask, [False, False, False, True])
        np.testing.assert_array_equal(got_vr.data[:3], [128, 200, 250])

        got_vmm = ds["vmm"][:]
        assert np.ma.isMaskedArray(got_vmm)
        np.testing.assert_array_equal(got_vmm.mask, [True, False, False, True])
        np.testing.assert_array_equal(got_vmm.data[1:3], [150, 240])


def test_filters_complevel_and_blosc2_xarray_encoding(tmp_path: Path) -> None:
    p = tmp_path / "filters_complevel.nc"
    with compat.Dataset(p, "w", format="NETCDF4") as ds:
        ds.createDimension("x", 16)
        vz = ds.createVariable("vz", "f4", ("x",), chunksizes=(8,), compression="zstd", complevel=7)
        vbz = ds.createVariable("vbz", "f4", ("x",), chunksizes=(8,), compression="bzip2", complevel=6)
        vbl = ds.createVariable(
            "vbl", "f4", ("x",), chunksizes=(8,), compression="blosc_lz4", complevel=5, blosc_shuffle=1
        )
        vb2 = ds.createVariable(
            "vb2", "f4", ("x",), chunksizes=(8,), compression="blosc2_zstd", complevel=4, blosc_shuffle=2
        )
        for v in (vz, vbz, vbl, vb2):
            v[:] = np.arange(16, dtype=np.float32)

        assert vz.filters() == {
            "zlib": False,
            "szip": False,
            "zstd": True,
            "bzip2": False,
            "blosc": False,
            "shuffle": True,
            "complevel": 7,
            "fletcher32": False,
        }
        assert vbz.filters() == {
            "zlib": False,
            "szip": False,
            "zstd": False,
            "bzip2": True,
            "blosc": False,
            "shuffle": True,
            "complevel": 6,
            "fletcher32": False,
        }
        assert vbl.filters() == {
            "zlib": False,
            "szip": False,
            "zstd": False,
            "bzip2": False,
            "blosc": True,
            "shuffle": False,
            "complevel": 5,
            "fletcher32": False,
        }
        assert vb2.filters() == {
            "zlib": False,
            "szip": False,
            "zstd": False,
            "bzip2": False,
            "blosc": True,
            "shuffle": False,
            "complevel": 4,
            "fletcher32": False,
        }

    with compat.Dataset(p, "r") as ds:
        assert ds["vz"].filters()["complevel"] == 7 and ds["vz"].filters()["zstd"] is True
        assert ds["vbz"].filters()["complevel"] == 6 and ds["vbz"].filters()["bzip2"] is True
        assert ds["vbl"].filters()["complevel"] == 5 and ds["vbl"].filters()["blosc"] is True
        assert ds["vb2"].filters()["complevel"] == 4 and ds["vb2"].filters()["blosc"] is True

    with xr.open_dataset(p, engine="netcdf-rust") as xds:
        assert xds["vb2"].encoding["blosc"] is True
        assert xds["vb2"].encoding["blosc_clevel"] == 4
        assert xds["vb2"].encoding["blosc_shuffle"] == 2
        assert "netcdf_rust_filters" not in xds["vb2"].encoding


def test_xarray_plugin_io_policy_safety_cache_and_pickle(tmp_path: Path) -> None:
    p = tmp_path / "groups_policy.nc"
    with netCDF4.Dataset(p, "w", format="NETCDF4") as nc:
        nc.createDimension("x", 4)
        nc.createVariable("root_v", "f4", ("x",))[:] = np.arange(4, dtype=np.float32)
        g = nc.createGroup("sub")
        g.createDimension("x", 4)
        g.createVariable("gv", "f4", ("x",))[:] = np.arange(10, 14, dtype=np.float32)

    pol_a = {"default_io_prefetch_bytes": 1024 * 1024, "auto_detect_storage_io": False}
    pol_b = {"auto_detect_storage_io": False, "default_io_prefetch_bytes": 1024 * 1024}
    pol_c = {"default_io_prefetch_bytes": 2048 * 1024, "auto_detect_storage_io": True}

    xarray_plugin.clear_file_cache()
    # Canonical frozen mapping keys prevent TypeError and collisions while sharing identical dicts
    s1 = xarray_plugin.NetcdfRustDataStore(
        p, io_concurrency=1, io_prefetch_bytes="256KiB", policy=pol_a, max_chunk_bytes=4096
    )
    s2 = xarray_plugin.NetcdfRustDataStore(
        p, io_concurrency=1, io_prefetch_bytes=256 * 1024, policy=pol_b, max_chunk_bytes=4096
    )
    s3 = xarray_plugin.NetcdfRustDataStore(
        p, io_concurrency=2, io_prefetch_bytes="512KiB", policy=pol_c, max_chunk_bytes=4096
    )
    try:
        assert s1._handle_key == s2._handle_key
        assert s1._handle_key != s3._handle_key
        assert s1._pinned_handle is s2._pinned_handle
        assert s1._pinned_handle is not s3._pinned_handle
    finally:
        s1.close()
        s2.close()
        s3.close()

    with resource_budget(
        io_concurrency=1,
        io_prefetch_bytes="128KiB",
        policy=PlannerPolicy(default_io_prefetch_bytes=512 * 1024),
    ):
        groups = xarray_plugin.NetcdfRustBackendEntrypoint().open_groups_as_dict(
            p,
            storage_mode="file",
            max_chunk_bytes=65536,
            max_object_header_bytes=65536,
            max_metadata_cache_bytes=65536,
            evict_on_close=True,
        )
        try:
            sub_arr = groups["/sub"]["gv"].variable._data
            while hasattr(sub_arr, "array"):
                sub_arr = sub_arr.array
            restored = pickle.loads(pickle.dumps(sub_arr))
            assert restored.datastore._io_concurrency == 1
            assert restored.datastore._io_prefetch_bytes == 128 * 1024
            assert restored.datastore._policy["default_io_prefetch_bytes"] == 512 * 1024
            assert restored.datastore._storage_mode == "file"
            assert restored.datastore._max_chunk_bytes == 65536
            assert restored.datastore._evict_on_close is True
            np.testing.assert_array_equal(groups["/sub"]["gv"].values, np.arange(10, 14, dtype=np.float32))
        finally:
            for gds in groups.values():
                gds.close()

    dt = ncr.open_datatree(
        p,
        io_concurrency=1,
        io_prefetch_bytes="64KiB",
        policy=pol_a,
        max_chunk_bytes=65536,
        storage_mode="file",
    )
    try:
        np.testing.assert_array_equal(dt["sub"]["gv"].values, np.arange(10, 14, dtype=np.float32))
    finally:
        dt.close()


def test_mf_open_kwargs_propagation_and_pickle(tmp_path: Path) -> None:
    paths: list[Path] = []
    for idx in range(2):
        fp = tmp_path / f"mf_{idx}.nc"
        with netCDF4.Dataset(fp, "w", format="NETCDF4") as nc:
            nc.createDimension("time", None)
            nc.createDimension("x", 4)
            v = nc.createVariable("temp", "f4", ("time", "x"))
            v[:] = np.full((2, 4), float(idx + 1), dtype=np.float32)
            g = nc.createGroup("grp")
            g.createDimension("time", None)
            g.createDimension("x", 4)
            gv = g.createVariable("gtemp", "f4", ("time", "x"))
            gv[:] = np.full((2, 4), float(idx + 10), dtype=np.float32)
        paths.append(fp)

    pol = {"default_io_prefetch_bytes": 256 * 1024, "auto_detect_storage_io": False}
    ds = ncr.open_mfdataset(
        paths,
        concat_dim="time",
        combine="nested",
        io_concurrency=1,
        io_prefetch_bytes="64KiB",
        policy=pol,
        max_chunk_bytes=65536,
        max_object_header_bytes=65536,
        max_metadata_cache_bytes=65536,
    )
    try:
        backend = ds["temp"].variable._data
        while hasattr(backend, "array"):
            backend = backend.array
        state = backend.__getstate__()
        assert state["open_kwargs"]["policy"]["default_io_prefetch_bytes"] == 256 * 1024
        assert state["open_kwargs"]["max_chunk_bytes"] == 65536
        restored = pickle.loads(pickle.dumps(backend))
        assert restored._store.io_concurrency == 1
        assert restored._store.io_prefetch_bytes == 64 * 1024
        assert ds["temp"].values.shape == (4, 4)
    finally:
        ds.close()

    dt = ncr.open_mfdatatree(
        paths,
        concat_dim="time",
        combine="nested",
        io_concurrency=1,
        io_prefetch_bytes="64KiB",
        policy=pol,
        max_chunk_bytes=65536,
    )
    try:
        g_backend = dt["grp"]["gtemp"].variable._data
        while hasattr(g_backend, "array"):
            g_backend = g_backend.array
        g_state = g_backend.__getstate__()
        assert g_state["open_kwargs"]["io_concurrency"] == 1
        assert g_state["open_kwargs"]["io_prefetch_bytes"] == 64 * 1024
        assert g_state["open_kwargs"]["policy"]["default_io_prefetch_bytes"] == 256 * 1024
        assert g_state["open_kwargs"]["max_chunk_bytes"] == 65536
        # Also verify _get_worker_store handles dict policy without TypeError
        from netcdfrust.mfdatatree import _get_worker_store

        wstore = _get_worker_store(tuple(str(p) for p in paths), g_state["open_kwargs"])
        assert wstore.io_concurrency == 1
        np.testing.assert_array_equal(dt["grp"]["gtemp"].values[:2], np.full((2, 4), 10.0, dtype=np.float32))
    finally:
        dt.close()

    with resource_budget(io_concurrency=1, io_prefetch_bytes="64KiB", policy=pol):
        with compat.MFDataset(paths) as mf:
            assert mf._store is not None
            assert mf._store.io_concurrency == 1
            assert mf._store.io_prefetch_bytes == 64 * 1024
            assert mf.variables["temp"][:].shape == (4, 4)


def test_h5netcdf_encoding_roundtrip_and_conflicts(tmp_path: Path) -> None:
    arr = np.arange(64, dtype=np.float32).reshape(8, 8)
    ds_in = xr.Dataset({"v_zstd": (("y", "x"), arr), "v_blosc": (("y", "x"), arr)})

    out_h5 = tmp_path / "h5_style.nc"
    ncr.to_netcdf(
        ds_in,
        out_h5,
        encoding={
            "v_zstd": {"zstd": True, "complevel": 3, "chunksizes": (4, 4)},
            "v_blosc": {"blosc": True, "blosc_clevel": 5, "blosc_shuffle": 1, "chunksizes": (4, 4)},
        },
    )
    with ncr.open(out_h5) as f:
        assert 32015 in [int(flt["id"]) for flt in f["v_zstd"].filters()]
        assert 32001 in [int(flt["id"]) for flt in f["v_blosc"].filters()]

    # Round-trip open_dataset -> to_netcdf & mfdatatree.to_netcdf (reads ds[vn].encoding)
    with xr.open_dataset(out_h5, engine="netcdf-rust") as opened:
        out_rt = tmp_path / "rt.nc"
        ncr.to_netcdf(
            opened,
            out_rt,
            encoding={k: dict(opened[k].encoding) for k in opened.data_vars},
        )
        with ncr.open(out_rt) as f:
            assert 32015 in [int(flt["id"]) for flt in f["v_zstd"].filters()]
            assert 32001 in [int(flt["id"]) for flt in f["v_blosc"].filters()]

        from netcdfrust import mfdatatree

        out_dt_rt = tmp_path / "dt_rt.nc"
        dt_in = xr.DataTree.from_dict({"/": opened})
        mfdatatree.datatree_to_netcdf(dt_in, out_dt_rt)
        with ncr.open(out_dt_rt) as f:
            assert 32015 in [int(flt["id"]) for flt in f["v_zstd"].filters()]
            assert 32001 in [int(flt["id"]) for flt in f["v_blosc"].filters()]
            assert "zstd" not in f["v_zstd"].attrs
            assert "blosc_clevel" not in f["v_blosc"].attrs

    from netcdfrust.mfdatatree import _STORAGE_ENC_KEYS, _extract_storage_spec

    assert {"zstd", "bzip2", "szip", "blosc", "blosc_clevel", "szip_pixels_per_block"} <= _STORAGE_ENC_KEYS
    spec_sz = _extract_storage_spec("v", {"szip": True, "szip_pixels_per_block": 16, "chunksizes": (4, 4)})
    assert spec_sz["compression"] == "szip" and spec_sz["blocksize"] == 16
    spec_bl = _extract_storage_spec(
        "v", {"blosc": True, "complevel": 0, "blosc_clevel": 6, "blosc_shuffle": 1}
    )
    assert spec_bl["compression"] == "blosc" and spec_bl["complevel"] == 6

    with pytest.raises(ValueError, match="conflicting"):
        ncr.to_bytes(ds_in, encoding={"v_zstd": {"zlib": True, "zstd": True}})
    with pytest.raises(ValueError, match="conflicting"):
        ncr.to_bytes(ds_in, encoding={"v_zstd": {"zstd": True, "compression": "bzip2"}})
    with pytest.raises(ValueError, match="conflicting"):
        ncr.to_bytes(ds_in, encoding={"v_zstd": {"zstd": True, "compression": "none"}})


def test_remote_adapter_close_and_leak_prevention(monkeypatch: pytest.MonkeyPatch) -> None:
    closed_calls: list[str] = []

    class FakeUrllibSource:
        def __init__(self, url: str, cfg: Any) -> None:
            self.url = url
            self.total_len = 64

        def read_range(self, off: int, ln: int) -> bytes:
            return b"\x00" * ln

        def read_ranges(self, spans: Any) -> list[bytes]:
            return [b"\x00" * ln for _, ln in spans]

        def close(self) -> None:
            closed_calls.append("closed")

    monkeypatch.setattr(remote, "_UrllibRangeSource", FakeUrllibSource)

    async def _run_async_checks() -> None:
        adapter = await remote.AsyncRangeAdapter.from_source("https://example.invalid/a.nc")
        adapter._cache[0] = b"abc"
        adapter.close()
        assert len(adapter._cache) == 0
        assert closed_calls == ["closed"]
        adapter.close()  # idempotent
        assert closed_calls == ["closed"]

        # open_async error closes newly created adapter
        closed_calls.clear()

        def boom_open(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("boom")

        monkeypatch.setattr(remote, "_open_from_callable_reader", boom_open)
        with pytest.raises(RuntimeError, match="boom"):
            await remote.open_async("https://example.invalid/b.nc")
        assert closed_calls == ["closed"]

    asyncio.run(_run_async_checks())

    # open_remote closes _UrllibRangeSource on open error AND on handle GC
    closed_calls.clear()
    monkeypatch.setattr(
        remote,
        "_open_from_callable_reader",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("open failed")),
    )
    with pytest.raises(RuntimeError, match="open failed"):
        remote.open_remote("https://example.invalid/c.nc")
    assert closed_calls == ["closed"]

    class SlottedHandle:
        __slots__ = ("reader",)

        def __init__(self, reader: Any) -> None:
            self.reader = reader

    closed_calls.clear()
    monkeypatch.setattr(
        remote, "_open_from_callable_reader", lambda total, reader, **kw: SlottedHandle(reader)
    )
    h = remote.open_remote("https://example.invalid/d.nc")
    assert closed_calls == []
    del h
    gc.collect()
    assert closed_calls == ["closed"]

    class WeakHandle:
        def __init__(self, reader: Any) -> None:
            self.reader = reader

    closed_calls.clear()
    monkeypatch.setattr(remote, "_open_from_callable_reader", lambda total, reader, **kw: WeakHandle(reader))
    hw = remote.open_remote("https://example.invalid/e.nc")
    assert closed_calls == []
    del hw
    gc.collect()
    assert closed_calls == ["closed"]

    # NetcdfDataset.close() closes and clears _remote_adapter
    closed_calls.clear()
    adapter = remote.AsyncRangeAdapter(
        16, fetch_range=lambda off, ln: b"", on_close=lambda: closed_calls.append("ds_closed")
    )
    ds = dataset.NetcdfDataset.__new__(dataset.NetcdfDataset)
    ds.groups = {}
    ds._handle = None
    ds._variables = {}
    ds._remote_adapter = adapter
    ds.close()
    assert ds._remote_adapter is None
    assert closed_calls == ["ds_closed"]


def test_catalog_init_leak_and_empty_roots_rejection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    closed_conns: list[bool] = []
    real_connect = sqlite3.connect

    class ConnProxy:
        def __init__(self, inner: sqlite3.Connection) -> None:
            self._inner = inner

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

        def execute(self, sql: str, *args: Any, **kwargs: Any) -> Any:
            if "PRAGMA foreign_keys" in sql:
                raise sqlite3.OperationalError("forced pragma failure")
            return self._inner.execute(sql, *args, **kwargs)

        def close(self) -> None:
            closed_conns.append(True)
            self._inner.close()

    monkeypatch.setattr(sqlite3, "connect", lambda *a, **kw: ConnProxy(real_connect(*a, **kw)))
    with pytest.raises(sqlite3.OperationalError, match="forced pragma failure"):
        NetcdfCatalog(tmp_path / "fail_pragma.sqlite")
    assert closed_conns == [True]
    monkeypatch.undo()

    # _init_schema failure closes connection
    closed_conns.clear()

    def boom_schema(self: NetcdfCatalog) -> None:
        raise RuntimeError("schema boom")

    real_close = sqlite3.Connection.close

    class TrackedConn(sqlite3.Connection):
        def close(self) -> None:
            closed_conns.append(True)
            super().close()

    monkeypatch.setattr(sqlite3, "connect", lambda *a, **kw: TrackedConn(*a, **kw))
    monkeypatch.setattr(NetcdfCatalog, "_init_schema", boom_schema)
    with pytest.raises(RuntimeError, match="schema boom"):
        NetcdfCatalog(tmp_path / "fail_schema.sqlite")
    assert closed_conns == [True]
    monkeypatch.undo()
    _ = real_close

    # Empty explicit roots do not wipe existing rows
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    nc_file = data_dir / "sample.nc"
    with netCDF4.Dataset(nc_file, "w", format="NETCDF4") as nc:
        nc.createDimension("x", 2)
        nc.createVariable("v", "f4", ("x",))[:] = [1.0, 2.0]

    db_path = tmp_path / "cat.sqlite"
    with NetcdfCatalog(db_path) as cat:
        cat.build(data_dir)
        assert len(cat.query()) == 1
        with pytest.raises(ValueError, match="non-empty"):
            cat.build([])
        with pytest.raises(ValueError, match="non-empty"):
            cat.update([])
        with pytest.raises(ValueError, match="empty"):
            cat.build("")
        assert len(cat.query()) == 1


def test_stubs_and_signature_mirror_and_benchmark_cleanup() -> None:
    # Stub checks
    pkg_dir = Path(ncr.__file__).resolve().parent
    tree = ast.parse((pkg_dir / "_netcdfrust_rs.pyi").read_text(encoding="utf-8"))
    from_bytes_args: list[str] = []
    transpose_args: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "NcFileHandle":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "from_bytes":
                    from_bytes_args = [a.arg for a in item.args.args] + [a.arg for a in item.args.kwonlyargs]
        elif isinstance(node, ast.FunctionDef) and node.name == "transpose_netcdf":
            transpose_args = [a.arg for a in node.args.args] + [a.arg for a in node.args.kwonlyargs]
    assert "io_concurrency" not in from_bytes_args
    assert "io_prefetch_bytes" not in from_bytes_args
    assert "policy" not in from_bytes_args
    assert "security" in transpose_args

    # dataset.open signature mirror
    sig_open = inspect.signature(ncr.open)
    sig_cls = inspect.signature(dataset.NetcdfDataset)
    assert sig_open.parameters == sig_cls.parameters

    # benchmarks/bench_hdd_scaling.py cleanup
    bench_path = Path(__file__).resolve().parent.parent / "benchmarks" / "bench_hdd_scaling.py"
    bench_src = bench_path.read_text(encoding="utf-8")
    assert "E731" not in bench_src
    assert "_WRITE_MODE_SPECS" in bench_src
    bench_ast = ast.parse(bench_src)
    # Load module only for render_markdown
    import importlib.util

    spec = importlib.util.spec_from_file_location("bench_hdd_scaling", bench_path)
    assert spec is not None and spec.loader is not None
    bench_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench_mod)
    _ = bench_ast
    md = bench_mod.render_markdown(
        {
            "environment_summary": "test-env",
            "probe": {
                "path": "x",
                "var": "t",
                "storage_medium": "rotational",
                "filesystem_kind": "local",
                "per_file_shape": [2, 2],
                "dtype": "float32",
                "count": 1,
            },
            "thread_scaling": [
                {
                    "count": 1,
                    "io_concurrency": 1,
                    "threads": 2,
                    "result": {
                        "wall_s": 2.0,
                        "throughput_mib_s": 10.0,
                        "peak_rss_mib": 10.0,
                        "decoupled_pipeline_runs": 1,
                        "parity": {"bit_exact": True},
                    },
                }
            ],
        }
    )
    assert "Speedup vs 2T" in md
    assert "Speedup vs 1T" not in md


def test_dataframe_deterministic_stream_close_and_duckdb_rollback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p1 = tmp_path / "df1.nc"
    p2 = tmp_path / "df2.nc"
    for idx, p in enumerate((p1, p2)):
        with netCDF4.Dataset(p, "w", format="NETCDF4") as nc:
            nc.createDimension("x", 3)
            v = nc.createVariable("v", "f4", ("x",))
            v[:] = np.arange(3, dtype=np.float32) + idx

    events: list[str] = []
    real_to_stream = dataframe.to_arrow_stream

    class SpyStream:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

        def __arrow_c_schema__(self) -> Any:
            return self._inner.__arrow_c_schema__()

        def __arrow_c_stream__(self, requested_schema: Any = None) -> Any:
            return self._inner.__arrow_c_stream__(requested_schema)

        def close(self) -> None:
            events.append("closed")
            self._inner.close()

    monkeypatch.setattr(
        dataframe, "to_arrow_stream", lambda path, **kw: SpyStream(real_to_stream(path, **kw))
    )

    # to_arrow_table closes stream on success and error (using fake pyarrow if absent)
    import sys
    import types

    class FakeBatchReader:
        schema = type("FakeSchema", (), {"metadata": {}, "with_metadata": lambda self, m: self})()

        def __iter__(self) -> Any:
            return iter(())

        def read_all(self) -> int:
            return 3

    fake_pa = types.ModuleType("pyarrow")
    fake_pa.RecordBatchReader = type(  # type: ignore[attr-defined]
        "RecordBatchReader",
        (),
        {"from_stream": staticmethod(lambda s: (s.__arrow_c_stream__(), FakeBatchReader())[1])},
    )
    monkeypatch.setattr(dataframe, "_require_pyarrow", lambda: fake_pa)
    assert dataframe.to_arrow_table(p1) == 3
    assert events == ["closed"]

    events.clear()
    monkeypatch.setattr(
        fake_pa.RecordBatchReader,
        "from_stream",
        staticmethod(lambda s: (_ for _ in ()).throw(RuntimeError("pa boom"))),
    )
    with pytest.raises(RuntimeError, match="pa boom"):
        dataframe.to_arrow_table(p1)
    assert events == ["closed"]

    # to_parquet closes stream on error
    events.clear()
    monkeypatch.setattr(
        fake_pa.RecordBatchReader,
        "from_stream",
        staticmethod(lambda s: (s.__arrow_c_stream__(), FakeBatchReader())[1]),
    )
    fake_pq = types.ModuleType("pyarrow.parquet")
    fake_pq.ParquetWriter = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("pq boom"))  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pyarrow", fake_pa)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", fake_pq)
    with pytest.raises(RuntimeError, match="pq boom"):
        dataframe.to_parquet(p1, tmp_path / "out.parquet")
    assert events == ["closed"]

    # to_polars closes stream on fake polars
    events.clear()

    class FakePolars:
        @staticmethod
        def from_arrow(stream: Any) -> str:
            _ = stream.__arrow_c_stream__()
            return "ok"

    monkeypatch.setattr(dataframe, "_require_polars", lambda: FakePolars)
    assert dataframe.to_polars(p1) == "ok"
    assert events == ["closed"]

    # register_duckdb unregisters partial views and closes streams on multi-file failure
    events.clear()
    registered: list[str] = []
    unregistered: list[str] = []

    class FakeDuckConn:
        def register(self, name: str, stream: Any) -> None:
            registered.append(name)
            if name.endswith("_1"):
                raise RuntimeError("duck fail")

        def unregister(self, name: str) -> None:
            unregistered.append(name)

        def execute(self, sql: str) -> None:
            raise AssertionError("should not execute union view")

    monkeypatch.setattr(dataframe, "_require_duckdb", lambda: object())
    with pytest.raises(RuntimeError, match="duck fail"):
        dataframe.register_duckdb(FakeDuckConn(), "my_tbl", [p1, p2])
    assert registered == ["__nc_part_my_tbl_0", "__nc_part_my_tbl_1"]
    assert unregistered == ["__nc_part_my_tbl_0"]
    assert events == ["closed", "closed"]


def test_open_async_routes_nczarr_and_dap_preserving_https_range(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str]] = []
    sentinel_handle = object()

    def fake_open_nczarr(src: str, **kwargs: Any) -> Any:
        calls.append(("nczarr", src))
        return sentinel_handle

    def fake_open_dap(src: str, **kwargs: Any) -> Any:
        calls.append(("dap", src))
        return sentinel_handle

    def fake_from_handle(handle: Any, **kwargs: Any) -> str:
        assert handle is sentinel_handle
        return "opened_ds"

    async def boom_from_source(src: Any, **kwargs: Any) -> Any:
        calls.append(("range", str(src)))
        raise RuntimeError("range_adapter_called")

    monkeypatch.setattr(remote, "open_nczarr", fake_open_nczarr)
    monkeypatch.setattr(remote, "open_dap", fake_open_dap)
    monkeypatch.setattr(ncr.dataset.NetcdfDataset, "_from_handle", staticmethod(fake_from_handle))
    monkeypatch.setattr(
        remote.AsyncRangeAdapter,
        "from_source",
        classmethod(lambda cls, src, **kw: boom_from_source(src, **kw)),
    )

    async def _run() -> None:
        assert await remote.open_async("https://example.invalid/store.zarr#mode=nczarr") == "opened_ds"
        assert await remote.open_async("https://example.invalid/opendap/file.nc.dap") == "opened_ds"
        assert await remote.open_async("dap4://example.invalid/file.nc") == "opened_ds"
        with pytest.raises(RuntimeError, match="range_adapter_called"):
            await remote.open_async("https://example.invalid/plain.nc")

    asyncio.run(_run())
    assert calls == [
        ("nczarr", "https://example.invalid/store.zarr#mode=nczarr"),
        ("dap", "https://example.invalid/opendap/file.nc.dap"),
        ("dap", "dap4://example.invalid/file.nc"),
        ("range", "https://example.invalid/plain.nc"),
    ]


def test_dataframe_pyarrow_version_fallback_and_optional_deps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import re
    import sys
    import types

    pyproject_path = Path(__file__).resolve().parent.parent / "pyproject.toml"
    pyproject_text = pyproject_path.read_text(encoding="utf-8")
    try:
        import tomllib
    except ModuleNotFoundError:
        try:
            import tomli as tomllib  # type: ignore[no-redef]
        except ModuleNotFoundError:
            tomllib = None  # type: ignore[assignment]

    if tomllib is not None:
        opt_deps = tomllib.loads(pyproject_text)["project"]["optional-dependencies"]
        assert "pyarrow>=15.0" in opt_deps["arrow"]
        assert "pyarrow>=15.0" in opt_deps["parquet"]
    else:
        opt_section = pyproject_text.split("[project.optional-dependencies]", 1)[1].split("\n[", 1)[0]
        assert re.search(r'(?m)^arrow\s*=\s*\["pyarrow>=15\.0"\]', opt_section)
        assert re.search(r'(?m)^parquet\s*=\s*\["pyarrow>=15\.0"\]', opt_section)

    nc_path = tmp_path / "pa_bridge.nc"
    with netCDF4.Dataset(nc_path, "w", format="NETCDF4") as nc:
        nc.createDimension("x", 3)
        nc.createVariable("v", "f4", ("x",))[:] = np.arange(3, dtype=np.float32)

    events: list[str] = []
    capsules_seen: list[Any] = []
    received_inputs: list[Any] = []
    real_to_stream = dataframe.to_arrow_stream

    class SpyStream:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

        def __arrow_c_schema__(self) -> Any:
            return self._inner.__arrow_c_schema__()

        def __arrow_c_stream__(self, requested_schema: Any = None) -> Any:
            cap = self._inner.__arrow_c_stream__(requested_schema)
            capsules_seen.append(cap)
            return cap

        def close(self) -> None:
            events.append("closed")
            self._inner.close()

    monkeypatch.setattr(
        dataframe, "to_arrow_stream", lambda path, **kw: SpyStream(real_to_stream(path, **kw))
    )

    class FakeBatch:
        num_rows = 3

    class FakeSchema:
        metadata: dict[bytes, bytes] = {}

        def with_metadata(self, m: dict[bytes, bytes]) -> FakeSchema:
            return self

    class FakeBatchReader:
        schema = FakeSchema()

        def __iter__(self) -> Any:
            return iter((FakeBatch(),))

        def read_all(self) -> str:
            return "table_ok"

    class FakeParquetWriter:
        def __init__(self, target: str, schema: Any, compression: Any = None) -> None:
            self.rows = 0

        def write_batch(self, batch: Any, row_group_size: Any = None) -> None:
            self.rows += batch.num_rows

        def close(self) -> None:
            pass

    def _install_fake_pa(reader_cls: type[Any], version: str = "15.0.0") -> types.ModuleType:
        fake_pa = types.ModuleType("pyarrow")
        fake_pa.__version__ = version  # type: ignore[attr-defined]
        fake_pa.RecordBatchReader = reader_cls  # type: ignore[attr-defined]
        fake_pq = types.ModuleType("pyarrow.parquet")
        fake_pq.ParquetWriter = FakeParquetWriter  # type: ignore[attr-defined]
        fake_pa.parquet = fake_pq  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "pyarrow", fake_pa)
        monkeypatch.setitem(sys.modules, "pyarrow.parquet", fake_pq)
        monkeypatch.setattr(dataframe, "_require_pyarrow", lambda: fake_pa)
        return fake_pa

    # 1) pyarrow >= 15.0: RecordBatchReader.from_stream available
    class ReaderV15:
        @staticmethod
        def from_stream(stream: Any) -> FakeBatchReader:
            received_inputs.append(stream)
            return FakeBatchReader()

    _install_fake_pa(ReaderV15, "15.0.0")
    assert dataframe.to_arrow_table(nc_path) == "table_ok"
    assert len(received_inputs) == 1 and isinstance(received_inputs[0], SpyStream)
    assert events == ["closed"]

    events.clear()
    received_inputs.clear()
    pq_out_v15 = tmp_path / "v15.parquet"
    summary_v15 = dataframe.to_parquet(nc_path, pq_out_v15)
    assert summary_v15["rows_written"] == 3
    assert len(received_inputs) == 1 and isinstance(received_inputs[0], SpyStream)
    assert events == ["closed"]

    # 2) pyarrow 14.x fallback: from_stream absent, _import_from_c_capsule available
    class ReaderV14:
        @staticmethod
        def _import_from_c_capsule(cap: Any) -> FakeBatchReader:
            received_inputs.append(cap)
            return FakeBatchReader()

    _install_fake_pa(ReaderV14, "14.0.2")
    for fn, args in (
        (dataframe.to_arrow_table, (nc_path,)),
        (dataframe.to_parquet, (nc_path, tmp_path / "v14.parquet")),
    ):
        events.clear()
        capsules_seen.clear()
        received_inputs.clear()
        res = fn(*args)
        assert res == "table_ok" or res["rows_written"] == 3
        assert len(capsules_seen) == 1
        assert len(received_inputs) == 1
        assert received_inputs[0] is capsules_seen[0]
        assert events == ["closed"]

    # 2b) 14.x fallback closes stream on failure in both to_arrow_table and to_parquet
    class FailingReaderV14:
        @staticmethod
        def _import_from_c_capsule(cap: Any) -> FakeBatchReader:
            received_inputs.append(cap)
            raise RuntimeError("capsule boom")

    _install_fake_pa(FailingReaderV14, "14.0.2")
    for fn, args in (
        (dataframe.to_arrow_table, (nc_path,)),
        (dataframe.to_parquet, (nc_path, tmp_path / "v14_fail.parquet")),
    ):
        events.clear()
        capsules_seen.clear()
        received_inputs.clear()
        with pytest.raises(RuntimeError, match="capsule boom"):
            fn(*args)
        assert len(capsules_seen) == 1
        assert received_inputs[0] is capsules_seen[0]
        assert events == ["closed"]

    # 3) Neither from_stream nor _import_from_c_capsule available -> ImportError & stream closed
    class ReaderTooOld:
        pass

    _install_fake_pa(ReaderTooOld, "13.0.0")
    for fn, args in (
        (dataframe.to_arrow_table, (nc_path,)),
        (dataframe.to_parquet, (nc_path, tmp_path / "v13_fail.parquet")),
    ):
        events.clear()
        with pytest.raises(ImportError, match=r"pyarrow>=15\.0.*13\.0\.0"):
            fn(*args)
        assert events == ["closed"]
