"""Regression tests covering Issue #248 across Python APIs, PyO3 bridges, and MfNcStore."""

from __future__ import annotations

import asyncio
import http.server
import io
import json
import os
import sqlite3
import struct
import sys
import threading
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import netcdfrust
from netcdfrust import (
    NetcdfCatalog,
    catalog as _catalog_mod,
    dataset as nc_dataset,
    dlpack,
    remote,
    session as nc_session,
    time_decode,
    write as nc_write,
)
from netcdfrust._netcdfrust_rs import MfNcStore, NcFileHandle
from netcdfrust.budget import resource_budget
from netcdfrust.remote import AsyncRangeAdapter, RemoteRangeConfig, open_async, open_remote

netCDF4 = pytest.importorskip("netCDF4")


def _write_group_fixture(path: Path) -> None:
    wrf_rows = [b"2024-07-01_00:00:00", b"2024-07-01_06:00:00"]
    with netCDF4.Dataset(path, "w", format="NETCDF4") as nc:
        nc.createDimension("x", 4)
        rv = nc.createVariable("root_v", "f4", ("x",))
        rv[:] = np.arange(4, dtype=np.float32)

        outer = nc.createGroup("outer")
        outer.createDimension("x", 4)
        outer.createDimension("Time", 2)
        outer.createDimension("DateStrLen", 19)
        ov = outer.createVariable("v", "f4", ("x",))
        ov[:] = np.arange(10, 14, dtype=np.float32)
        ot = outer.createVariable("Times", "S1", ("Time", "DateStrLen"))
        for i, row in enumerate(wrf_rows):
            ot[i, :] = np.frombuffer(row, dtype="S1")

        inner = outer.createGroup("inner")
        inner.createDimension("x", 4)
        inner.createDimension("Time", 2)
        inner.createDimension("DateStrLen", 19)
        iv = inner.createVariable("v_inner", "f4", ("x",))
        iv[:] = np.arange(20, 24, dtype=np.float32)
        it = inner.createVariable("Times_inner", "S1", ("Time", "DateStrLen"))
        for i, row in enumerate(wrf_rows):
            it[i, :] = np.frombuffer(row, dtype="S1")


def _write_cdf1_with_attrs(path: Path, attrs: dict[str, str], time_val: float = 0.0) -> None:
    buf = bytearray()

    def pad() -> None:
        while len(buf) % 4 != 0:
            buf.append(0)

    def push_str(text: str) -> None:
        raw = text.encode("utf-8")
        buf.extend(struct.pack(">I", len(raw)))
        buf.extend(raw)
        pad()

    def push_attr(name: str, text: str) -> None:
        push_str(name)
        raw = text.encode("utf-8")
        buf.extend(struct.pack(">II", 2, len(raw)))
        buf.extend(raw)
        pad()

    buf.extend(b"CDF\x01")
    buf.extend(struct.pack(">I", 0))
    buf.extend(struct.pack(">II", 10, 1))
    push_str("time")
    buf.extend(struct.pack(">I", 1))
    buf.extend(struct.pack(">II", 12, len(attrs)))
    for k, v in attrs.items():
        push_attr(k, v)
    buf.extend(struct.pack(">II", 11, 1))
    push_str("time")
    buf.extend(struct.pack(">IIII", 1, 0, 12, 1))
    push_attr("units", "days since 2020-01-01")
    buf.extend(struct.pack(">II", 6, 8))
    off_slot = len(buf)
    buf.extend(struct.pack(">I", 0))
    data_off = len(buf)
    buf.extend(struct.pack(">d", time_val))
    struct.pack_into(">I", buf, off_slot, data_off)
    path.write_bytes(bytes(buf))


class _CustomHttpServer:
    def __init__(self, handler_cls: type[http.server.BaseHTTPRequestHandler]) -> None:
        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def url(self, path: str = "/data.nc") -> str:
        return f"http://127.0.0.1:{self.port}{path}"

    def __enter__(self) -> _CustomHttpServer:
        self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)


def test_group1_dlpack_and_time_decode_preserve_subgroup_and_closed_error(tmp_path: Path) -> None:
    p = tmp_path / "groups.nc"
    _write_group_fixture(p)

    with netcdfrust.open(p) as ds:
        outer = ds["outer"]
        t_out = dlpack.read_tensor(outer, "v")
        np.testing.assert_array_equal(np.from_dlpack(t_out), np.arange(10, 14, dtype=np.float32))
        cap_out = dlpack.read_dlpack(outer, "v")
        assert type(cap_out).__name__ == "PyCapsule"

        t_in = dlpack.read_tensor(outer, "v_inner", group="inner")
        np.testing.assert_array_equal(np.from_dlpack(t_in), np.arange(20, 24, dtype=np.float32))
        cap_in = dlpack.read_dlpack(outer, "v_inner", group="inner")
        assert type(cap_in).__name__ == "PyCapsule"

        # Absolute group path escapes subgroup cleanly.
        t_root = dlpack.read_tensor(outer, "root_v", group="/")
        np.testing.assert_array_equal(np.from_dlpack(t_root), np.arange(4, dtype=np.float32))

        wt_out = time_decode.decode_wrf_times(outer, "Times", time_unit="s")
        wt_in = time_decode.decode_wrf_times(outer, "Times_inner", group="inner", time_unit="s")
        expected = np.array(["2024-07-01T00:00:00", "2024-07-01T06:00:00"], dtype="datetime64[s]")
        np.testing.assert_array_equal(wt_out, expected)
        np.testing.assert_array_equal(wt_in, expected)

    with pytest.raises(RuntimeError, match="closed"):
        dlpack.read_tensor(ds, "root_v")
    with pytest.raises(RuntimeError, match="closed"):
        dlpack.read_dlpack(ds, "root_v")
    with pytest.raises(RuntimeError, match="closed"):
        time_decode.decode_wrf_times(ds, "Times")


def test_group2_subgroup_root_indexing_keys_nonseekable_and_0d_object(tmp_path: Path) -> None:
    p = tmp_path / "g2.nc"
    with netCDF4.Dataset(p, "w", format="NETCDF4") as nc:
        nc.createDimension("x", 4)
        ch = nc.createVariable("ch", "S1", ("x",))
        ch[:] = np.array([b"a", b"b", b"c", b"d"], dtype="S1")
        scalar_s = nc.createVariable("label", str, ())
        scalar_s[()] = "hello"
        outer = nc.createGroup("outer")
        outer.createDimension("x", 2)
        ov = outer.createVariable("v", "f4", ("x",))
        ov[:] = np.array([1.0, 2.0], dtype=np.float32)

    with netcdfrust.open(p) as ds:
        outer = ds["outer"]
        assert outer["/"].path == "/"
        assert outer["/"] is ds
        assert outer["///"] is ds

        # 0-D object variable validates indices.
        lbl = ds["label"]
        assert lbl[()].item() == "hello"
        assert lbl[...].item() == "hello"
        with pytest.raises(IndexError):
            _ = lbl[0]
        with pytest.raises(IndexError):
            _ = lbl[slice(None)]

        # NC_CHAR read_many returns S1 on both NetcdfDataset and NetcdfRustDataStore.
        res_ds = ds.read_many([("ch", None), ("ch", slice(1, 3)), ("ch", [slice(0, 2), slice(2, 4)])])
        assert res_ds[0].dtype == np.dtype("S1")
        assert res_ds[1].dtype == np.dtype("S1")
        assert [arr.dtype for arr in res_ds[2]] == [np.dtype("S1"), np.dtype("S1")]

    from netcdfrust.xarray_plugin import NetcdfRustDataStore

    store = NetcdfRustDataStore(p)
    try:
        res_st = store.read_many([("ch", None), ("ch", slice(0, 2))])
        assert res_st[0].dtype == np.dtype("S1")
        assert res_st[1].dtype == np.dtype("S1")
    finally:
        store.close()

    # normalize_basic_key accepts 0-D integer ndarray scalars and rejects bool/float.
    sels, flips, _ = nc_dataset.normalize_basic_key(np.array(2, dtype=np.int64), (4,))
    assert sels == [(False, 2, 0, 0)] and flips == ()
    sels_neg, _, _ = nc_dataset.normalize_basic_key(np.array(-1, dtype=np.int32), (4,))
    assert sels_neg == [(False, 3, 0, 0)]
    with pytest.raises(IndexError):
        nc_dataset.normalize_basic_key(np.array(True), (4,))
    with pytest.raises(IndexError):
        nc_dataset.normalize_basic_key(np.array(1.5), (4,))

    # read_var_vectorized validates 0-D rank too.
    with pytest.raises(IndexError):
        nc_dataset.read_var_vectorized(None, "label", (), "f8", (0,))  # type: ignore[arg-type]

    # Non-seekable stream works without crashing on .tell()/.seek().
    raw_bytes = p.read_bytes()

    class NonSeekableStream(io.RawIOBase):
        def __init__(self, data: bytes) -> None:
            self._buf = data
            self._off = 0

        def readable(self) -> bool:
            return True

        def seekable(self) -> bool:
            return False

        def tell(self) -> int:
            raise io.UnsupportedOperation("not seekable")

        def seek(self, offset: int, whence: int = 0) -> int:
            raise io.UnsupportedOperation("not seekable")

        def read(self, size: int = -1) -> bytes:
            if size is None or size < 0:
                out = self._buf[self._off :]
                self._off = len(self._buf)
                return out
            out = self._buf[self._off : self._off + size]
            self._off += len(out)
            return out

    with netcdfrust.open(NonSeekableStream(raw_bytes)) as sds:
        np.testing.assert_array_equal(sds["outer"]["v"][:], np.array([1.0, 2.0], dtype=np.float32))


def test_group2_open_handle_forwards_all_9_options_to_remote(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[dict[str, Any]] = []

    def fake_open_remote(source: Any, **kwargs: Any) -> Any:
        captured.append({"source": source, **kwargs})
        return object()

    monkeypatch.setattr(remote, "open_remote", fake_open_remote)

    sentinel_registry = object()
    expected_opts = {
        "max_chunk_bytes": 1234,
        "max_object_header_bytes": 5678,
        "max_metadata_cache_bytes": 9012,
        "evict_on_close": True,
        "allow_external_files": True,
        "allow_external_links": True,
        "external_base_dir": "/nonexistent_base",
        "phony_dims": "sort",
        "filter_registry": sentinel_registry,
    }

    nc_dataset.open_handle("https://example.invalid/test.nc", **expected_opts)

    class DummyRangeReader:
        total_len = 16

        def read_range(self, offset: int, length: int) -> bytes:
            return b"\x00" * length

    nc_dataset.open_handle(DummyRangeReader(), **expected_opts)
    assert len(captured) == 2
    for call in captured:
        for k, v in expected_opts.items():
            assert call[k] == v, f"option {k} mismatch: {call.get(k)!r} != {v!r}"


def test_group2_and_group6_planned_session_env_and_open_limits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = tmp_path / "sess.nc"
    with netCDF4.Dataset(p, "w", format="NETCDF4") as nc:
        nc.createDimension("x", 4)
        v = nc.createVariable("v", "f4", ("x",))
        v[:] = np.arange(4, dtype=np.float32)

    monkeypatch.setenv("NETCDFRUST_AUTO_STREAM", "always")
    s_env = nc_session.PlannedSession()
    assert s_env.auto_stream == "always"
    monkeypatch.setenv("NETCDFRUST_AUTO_STREAM", "never")
    assert nc_session.PlannedSession().auto_stream == "never"
    assert nc_session.PlannedSession(auto_stream="always").auto_stream == "always"
    with resource_budget(auto_stream="always"):
        assert nc_session.PlannedSession().auto_stream == "always"
    monkeypatch.delenv("NETCDFRUST_AUTO_STREAM", raising=False)

    # available_bytes_override drives resolve_open_options & open_calls (no double count).
    sess = nc_session.PlannedSession(
        available_bytes_override=16 * 1024 * 1024,
        total_bytes_override=64 * 1024 * 1024,
        clamp_low_ram=True,
    )
    with sess:
        cache, _slots, _lossy, max_read, _thr = nc_dataset.resolve_open_options(
            chunk_cache_bytes=64 * 1024 * 1024
        )
        assert max_read is not None and max_read <= 8 * 1024 * 1024
        assert cache <= 4 * 1024 * 1024
    assert sess.telemetry()["open_calls"] == 1

    # PlannedSession.open and PlannedSession.open_dataset increment open_calls once each and apply caps.
    sess2 = nc_session.PlannedSession(
        available_bytes_override=8 * 1024 * 1024,
        total_bytes_override=32 * 1024 * 1024,
    )
    with sess2.open(p) as ds:
        assert ds._require_open_handle().max_read_bytes == 4 * 1024 * 1024
    assert sess2.telemetry()["open_calls"] == 1

    with sess2.open_dataset(p) as xr_ds:
        assert xr_ds["v"].values.shape == (4,)
    assert sess2.telemetry()["open_calls"] == 2

    # Non-pooled open_dataset (bytes) must not double-increment open_calls.
    with sess2.open_dataset(p.read_bytes()) as xr_mem:
        assert xr_mem["v"].values.shape == (4,)
    assert sess2.telemetry()["open_calls"] == 3


def test_group3_write_zlib_false_builtin_compression_and_atomic_false(tmp_path: Path) -> None:
    payload = {"dims": {"x": 8}, "vars": {"a": (("x",), np.arange(8, dtype=np.float32))}}

    # zlib=False + complevel=5 and bare complevel=5 must NOT enable deflate.
    for enc in (
        {"a": {"zlib": False, "complevel": 5, "chunksizes": (4,)}},
        {"a": {"complevel": 5, "chunksizes": (4,)}},
    ):
        raw = nc_write.to_bytes(payload, encoding=enc)
        with netcdfrust.open(raw) as ds:
            assert ds["a"].filters() == []

    # Built-in compression="zlib" / "DEFLATE" / "NONE" work with to_bytes, BytesIO, _FillValue, cloud_optimized.
    for comp, expect_filter in (("zlib", True), ("DEFLATE", True), ("NONE", False)):
        enc_var: dict[str, Any] = {"compression": comp, "chunksizes": (4,)}
        if expect_filter:
            enc_var["_FillValue"] = -999.0
        raw = nc_write.to_bytes(payload, encoding={"a": enc_var}, cloud_optimized=True)
        buf = io.BytesIO()
        nc_write.to_netcdf(payload, buf, encoding={"a": enc_var}, cloud_optimized=True)
        assert buf.tell() == len(raw)
        with netcdfrust.open(raw) as ds:
            flts = ds["a"].filters()
            if expect_filter:
                assert any(f["id"] == 1 and f["client_data"][0] == 4 for f in flts), flts
            else:
                assert flts == []

    # Case-insensitive comp on custom-filter path still defaults deflate_level to 4.
    p_ci = tmp_path / "case_zlib.nc"
    nc_write.to_netcdf(
        payload,
        p_ci,
        encoding={"a": {"compression": "ZLIB", "blosc_shuffle": 1, "chunksizes": (4,)}},
    )
    with netcdfrust.open(p_ci) as ds:
        flts = ds["a"].filters()
        assert any(f["id"] == 1 and f["client_data"][0] == 4 for f in flts), flts

    # atomic=False on POSIX custom-filter path writes in place (preserving inode).
    p_in = tmp_path / "direct_zstd.nc"
    p_in.write_bytes(b"placeholder")
    orig_ino = os.stat(p_in).st_ino
    nc_write.to_netcdf(
        payload,
        p_in,
        encoding={"a": {"compression": "zstd", "chunksizes": (4,)}},
        atomic=False,
    )
    assert os.stat(p_in).st_ino == orig_ino
    with netcdfrust.open(p_in) as ds:
        np.testing.assert_array_equal(ds["a"][:], np.arange(8, dtype=np.float32))


def test_group4_attr_strings_and_classic_i32_narrowing(tmp_path: Path) -> None:
    p_nc4 = tmp_path / "attrs_nc4.nc"
    payload_nc4 = {
        "dims": {"x": 2},
        "attrs": {"tags": ["alpha", "beta"], "pair": ("one", "two"), "big": 2**40},
        "vars": {"a": (("x",), np.array([1, 2], dtype=np.int32), {"labels": ["x0", "x1"]})},
    }
    nc_write.to_netcdf(payload_nc4, p_nc4, format="NETCDF4")
    with netcdfrust.open(p_nc4) as ds:
        assert list(ds.attrs["tags"]) == ["alpha", "beta"]
        assert list(ds.attrs["pair"]) == ["one", "two"]
        assert int(ds.attrs["big"]) == 2**40
        assert list(ds["a"].attrs["labels"]) == ["x0", "x1"]

    p_nc3 = tmp_path / "attrs_nc3.nc"
    payload_nc3 = {
        "dims": {"x": 2},
        "attrs": {"answer": 42, "codes": [1, 2, 3]},
        "vars": {"a": (("x",), np.array([1, 2], dtype=np.int32), {"valid_range": [0, 10]})},
    }
    nc_write.to_netcdf(payload_nc3, p_nc3, format="NETCDF3_CLASSIC")
    with netcdfrust.open(p_nc3) as ds:
        assert int(ds.attrs["answer"]) == 42
        np.testing.assert_array_equal(ds.attrs["codes"], np.array([1, 2, 3], dtype=np.int32))
        np.testing.assert_array_equal(ds["a"].attrs["valid_range"], np.array([0, 10], dtype=np.int32))

    from netcdfrust import compat as nc_compat

    p_compat = tmp_path / "compat_nc3.nc"
    with nc_compat.Dataset(p_compat, "w", format="NETCDF3_CLASSIC") as nc:
        nc.createDimension("x", 2)
        nc.setncattr("codes", [4, 5, 6])
        v = nc.createVariable("a", "i4", ("x",))
        v[:] = [1, 2]
    with netcdfrust.open(p_compat) as ds:
        np.testing.assert_array_equal(ds.attrs["codes"], np.array([4, 5, 6], dtype=np.int32))


def test_group5_cf_time_decode_0d_and_nd_shapes(tmp_path: Path) -> None:
    units = "days since 2020-01-01 00:00:00"
    scalar = np.array(1.0, dtype=np.float64)
    grid = np.array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]], dtype=np.float64)

    got_0d = netcdfrust.decode_cf_times(scalar, units, "proleptic_gregorian", time_unit="s")
    assert got_0d.shape == ()
    assert got_0d == np.datetime64("2020-01-02T00:00:00", "s")
    assert netcdfrust.decode_cf_times(scalar, units, "proleptic_gregorian") == (2020, 1, 2, 0, 0, 0, 0)

    got_2d = netcdfrust.decode_cf_times(grid, units, "proleptic_gregorian", time_unit="s")
    assert got_2d.shape == (3, 2)
    assert got_2d[2, 1] == np.datetime64("2020-01-06T00:00:00", "s")

    got_2d_tup = netcdfrust.decode_cf_times(grid, units, "proleptic_gregorian")
    assert len(got_2d_tup) == 3 and len(got_2d_tup[0]) == 2
    assert got_2d_tup[2][1] == (2020, 1, 6, 0, 0, 0, 0)

    got_2d_chk, diag = netcdfrust.decode_cf_datetime64(grid, units, "proleptic_gregorian", time_unit="s")
    assert diag["ok"] is True and got_2d_chk is not None and got_2d_chk.shape == (3, 2)

    td_2d = netcdfrust.decode_cf_timedeltas(np.array([[1.0, 2.0], [3.0, 4.0]]), "hours", time_unit="s")
    assert td_2d.shape == (2, 2)
    td_0d, td_diag = netcdfrust.decode_cf_timedelta64(np.array(2.0), "hours", time_unit="s")
    assert td_diag["ok"] is True and td_0d is not None and td_0d.shape == ()

    p = tmp_path / "nd_time.nc"
    with netCDF4.Dataset(p, "w", format="NETCDF4") as nc:
        nc.createDimension("time", 3)
        nc.createDimension("nv", 2)
        t0 = nc.createVariable("t_scalar", "f8", ())
        t0.units = units
        t0.calendar = "proleptic_gregorian"
        t0[()] = 2.0
        tb = nc.createVariable("time_bnds", "f8", ("time", "nv"))
        tb.units = units
        tb.calendar = "proleptic_gregorian"
        tb[:] = grid

    handle = NcFileHandle.open(str(p))
    _, arr0 = handle.decode_cf_time_variable("t_scalar", time_unit="s")
    assert arr0.shape == ()
    _, arr_tb, diag_tb = handle.decode_cf_time_variable_checked("time_bnds", time_unit="s")
    assert diag_tb["ok"] is True and arr_tb.shape == (3, 2)


def test_group7_remote_content_range_obstore_fallback_duck_stores_and_http_opts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p = tmp_path / "rem.nc"
    with netCDF4.Dataset(p, "w", format="NETCDF4") as nc:
        nc.createDimension("x", 4)
        v = nc.createVariable("v", "f4", ("x",))
        v[:] = np.arange(4, dtype=np.float32)
    data = p.read_bytes()

    # 1. Missing Content-Range and bytes */N on HTTP 206 must be rejected.
    for bad_cr in (None, f"bytes */{len(data)}"):
        cr_val = bad_cr

        class BadCrHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_HEAD(self) -> None:
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Connection", "close")
                self.end_headers()

            def do_GET(self) -> None:
                chunk = data[:16]
                self.send_response(206)
                if cr_val is not None:
                    self.send_header("Content-Range", cr_val)
                self.send_header("Content-Length", str(len(chunk)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(chunk)

        with _CustomHttpServer(BadCrHandler) as srv:
            src = remote._UrllibRangeSource(srv.url(), RemoteRangeConfig(max_retries=0))
            with pytest.raises(OSError, match="Content-Range"):
                src.read_range(0, 16)

    # 2. _resolve_obstore_store_and_path falls back to fsspec on from_url failure.
    fake_obstore = types.ModuleType("obstore")

    def boom_from_url(url: str, **kwargs: Any) -> Any:
        raise RuntimeError("unsupported option")

    fake_obstore.store = types.SimpleNamespace(from_url=boom_from_url)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "obstore", fake_obstore)

    class FakeFs:
        def info(self, path: str) -> dict[str, int]:
            return {"size": len(data)}

        def cat_file(self, path: str, start: int = 0, end: int | None = None) -> bytes:
            return data[start:end]

    fake_fsspec = types.ModuleType("fsspec")
    fake_fsspec.core = types.SimpleNamespace(url_to_fs=lambda url, **kw: (FakeFs(), url))  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fsspec", fake_fsspec)
    h_fb = open_remote("s3://bucket/rem.nc", storage_options={"anon": True})
    np.testing.assert_array_equal(h_fb.read_variable("v"), np.arange(4, dtype=np.float32))

    # 3. Duck-typed sync store and async store without get_ranges_async work cleanly.
    class DuckSyncStore:
        def head(self, path: str) -> dict[str, int]:
            return {"size": len(data)}

        def get_range(self, path: str, start: int, length: int) -> bytes:
            return data[start : start + length]

    h_sync = open_remote(DuckSyncStore(), path="rem.nc")
    np.testing.assert_array_equal(h_sync.read_variable("v"), np.arange(4, dtype=np.float32))

    class DuckAsyncStore:
        async def head_async(self, path: str) -> dict[str, int]:
            return {"size": len(data)}

        async def get_range_async(self, path: str, start: int, length: int) -> bytes:
            return data[start : start + length]

    async def _run_duck_async() -> None:
        cfg = RemoteRangeConfig(block_size=256, max_blocks=32)
        adapter = await AsyncRangeAdapter.from_source(DuckAsyncStore(), path="rem.nc", config=cfg)
        got = await adapter.read_ranges([(0, 128), (512, 128)])
        assert got == [data[0:128], data[512:640]]

    asyncio.run(_run_duck_async())

    # 4. max_redirects and storage_options={"headers": ...} forwarded on HTTP paths.
    seen_headers: list[str | None] = []

    class RedirectHeaderHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _handle(self, is_head: bool) -> None:
            seen_headers.append(self.headers.get("X-Test-Auth"))
            if self.path == "/hop1":
                self.send_response(302)
                self.send_header("Location", "/hop2")
                self.send_header("Content-Length", "0")
                self.send_header("Connection", "close")
                self.end_headers()
                return
            if self.path == "/hop2":
                self.send_response(302)
                self.send_header("Location", "/data.nc")
                self.send_header("Content-Length", "0")
                self.send_header("Connection", "close")
                self.end_headers()
                return
            rng = self.headers.get("Range")
            if not is_head and rng and rng.startswith("bytes="):
                s_s, e_s = rng[6:].split("-", 1)
                s, e = int(s_s), min(int(e_s), len(data) - 1)
                chunk = data[s : e + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {s}-{e}/{len(data)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(chunk)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Connection", "close")
            self.end_headers()
            if not is_head:
                self.wfile.write(data)

        def do_HEAD(self) -> None:
            self._handle(True)

        def do_GET(self) -> None:
            self._handle(False)

    with _CustomHttpServer(RedirectHeaderHandler) as srv:
        with pytest.raises((OSError, RuntimeError, ValueError)):
            open_remote(srv.url("/hop1"), config=RemoteRangeConfig(max_redirects=1, max_retries=0))
        h_ok = open_remote(srv.url("/hop1"), config=RemoteRangeConfig(max_redirects=3, max_retries=0))
        np.testing.assert_array_equal(h_ok.read_variable("v"), np.arange(4, dtype=np.float32))

        seen_headers.clear()
        h_hdr = open_remote(
            srv.url("/data.nc"),
            storage_options={"headers": {"X-Test-Auth": "secret-tok"}},
        )
        np.testing.assert_array_equal(h_hdr.read_variable("v"), np.arange(4, dtype=np.float32))
        assert "secret-tok" in seen_headers

        seen_headers.clear()

        async def _run_async_hdr() -> None:
            ds_a = await open_async(
                srv.url("/data.nc"),
                storage_options={"headers": {"X-Test-Auth": "async-tok"}},
            )
            arr = await ds_a.read_variable_async("v")
            np.testing.assert_array_equal(arr, np.arange(4, dtype=np.float32))

        asyncio.run(_run_async_hdr())
        assert "async-tok" in seen_headers


def test_group8_mf_max_open_files_ceiling(tmp_path: Path) -> None:
    paths: list[str] = []
    for idx in range(8):
        p = tmp_path / f"mf_{idx}.nc"
        with netCDF4.Dataset(p, "w", format="NETCDF4") as nc:
            nc.createDimension("t", 2)
            nc.createDimension("x", 4)
            v = nc.createVariable("v", "f4", ("t", "x"), chunksizes=(1, 2))
            v[:] = np.full((2, 4), float(idx), dtype=np.float32)
        paths.append(str(p))

    store = MfNcStore.open(paths, max_open_files=2, scan_io_cap=8, num_threads=4)
    assert store.scan_workers <= 2
    assert store.max_open_files == 2

    errors: list[BaseException] = []

    def reader(start_i: int) -> None:
        try:
            for offset in range(12):
                f_idx = (start_i + offset) % len(paths)
                _ = store.read_file_slice(f_idx, "v", [("a", [0, 1]), ("s", None, None, 1)])
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=reader, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
        assert not t.is_alive(), "worker thread timed out under max_open_files=2"
    assert not errors, errors
    assert store.open_file_count <= 2
    assert store.peak_open_file_count() <= 2

    # max_open_files=1 must not deadlock when reading grouped concatenated slices.
    g_paths: list[str] = []
    for idx in range(2):
        gp = tmp_path / f"mf_grp_{idx}.nc"
        with netCDF4.Dataset(gp, "w", format="NETCDF4") as nc:
            g = nc.createGroup("sub")
            g.createDimension("t", 2)
            g.createDimension("x", 3)
            gv = g.createVariable("v", "f4", ("t", "x"))
            gv[:] = np.full((2, 3), float(idx + 1), dtype=np.float32)
        g_paths.append(str(gp))
    g_store = MfNcStore.open(g_paths, max_open_files=1, num_threads=2)
    g_out = g_store.read_group_concat_slice(
        "sub",
        "v",
        [0, 1],
        0,
        [2, 2],
        [("s", None, None, 1), ("s", None, None, 1)],
    )
    assert g_out.shape == (4, 3)
    assert g_store.peak_open_file_count() <= 1

    # Concurrent multi-file read_concat_slice calls on the same store must not hold-and-wait deadlock.
    concat_errors: list[BaseException] = []

    def concat_reader() -> None:
        try:
            for _ in range(4):
                arr = store.read_concat_slice(
                    "v",
                    0,
                    [2] * len(paths),
                    [("s", None, None, 1), ("s", None, None, 1)],
                )
                assert arr.shape == (2 * len(paths), 4)
        except BaseException as exc:
            concat_errors.append(exc)

    c_threads = [threading.Thread(target=concat_reader) for _ in range(4)]
    for t in c_threads:
        t.start()
    for t in c_threads:
        t.join(timeout=30)
        assert not t.is_alive(), "concurrent read_concat_slice deadlocked under max_open_files=2"
    assert not concat_errors, concat_errors
    assert store.open_file_count <= 2
    assert store.peak_open_file_count() <= 2


def test_group9_catalog_update_attrs_and_build_replace_false(tmp_path: Path) -> None:
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    fa = dir_a / "a.nc"
    fb = dir_b / "b.nc"
    _write_cdf1_with_attrs(fa, {"source_id": "M1", "experiment_id": "hist"}, time_val=0.0)
    _write_cdf1_with_attrs(fb, {"source_id": "M2", "experiment_id": "ssp"}, time_val=1.0)

    db = tmp_path / "cat.sqlite"
    with NetcdfCatalog(db) as cat:
        cat.build(dir_a, attrs=["source_id"])
        assert cat.query(attrs={"experiment_id": "hist"}) == []

        # update(attrs=...) must rescan unchanged files when attrs differs.
        upd = cat.update(attrs=["source_id", "experiment_id"])
        assert upd["scanned"] == 1
        assert upd["skipped"] == 0
        assert cat.query(attrs={"experiment_id": "hist"}) == [str(fa)]

        # build(..., replace=False) with attrs=None preserves stored attr_keys.
        cat.build(dir_b, replace=False)
        conn = sqlite3.connect(db)
        raw_meta = conn.execute("SELECT value FROM catalog_meta WHERE key = 'attr_keys'").fetchone()[0]
        conn.close()
        assert json.loads(raw_meta) == ["source_id", "experiment_id"]

    # Scoped update on dir_a with new attrs must not mark dir_b as having the new attrs.
    db2 = tmp_path / "cat2.sqlite"
    with NetcdfCatalog(db2) as cat2:
        cat2.build([dir_a, dir_b], attrs=["source_id"])
        u_scoped = cat2.update(dir_a, attrs=["source_id", "experiment_id"])
        assert u_scoped["scanned"] == 1
        assert cat2.query(attrs={"experiment_id": "hist"}) == [str(fa)]
        u_full = cat2.update(attrs=["source_id", "experiment_id"])
        assert u_full["scanned"] == 2
        assert cat2.query(attrs={"experiment_id": "ssp"}) == [str(fb)]

    _ = _catalog_mod
