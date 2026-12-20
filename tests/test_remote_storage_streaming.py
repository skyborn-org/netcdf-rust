"""Tests for HTTP byte-range streaming, async obstore/fsspec bridges, and lazy imports."""

from __future__ import annotations

import asyncio
import http.server
import pathlib
import subprocess
import sys
import threading
import time
from typing import Any

import numpy as np
import pytest
import xarray as xr

import netcdfrust
from netcdfrust._netcdfrust_rs import NcFileHandle, plan_range_coalesce
from netcdfrust.remote import AsyncRangeAdapter, RemoteRangeConfig, open_async, open_remote

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _fixture(rel: str) -> pathlib.Path:
    path = REPO_ROOT / rel
    if not path.exists():
        pytest.skip(f"fixture {rel} not found")
    return path


class _RangeServer:
    def __init__(
        self,
        payload: bytes,
        *,
        fail_statuses: list[int] | None = None,
        short_read_once: bool = False,
        rtt_delay_s: float = 0.0,
    ) -> None:
        self.payload = payload
        self.fail_statuses = list(fail_statuses or [])
        self.short_read_once = short_read_once
        self.rtt_delay_s = rtt_delay_s
        self.head_count = 0
        self.get_count = 0
        self.bytes_sent = 0
        self.ranges_seen: list[tuple[int, int]] = []
        self._lock = threading.Lock()

        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_HEAD(self) -> None:
                if parent.rtt_delay_s > 0:
                    time.sleep(parent.rtt_delay_s)
                with parent._lock:
                    parent.head_count += 1
                self.send_response(200)
                self.send_header("Content-Length", str(len(parent.payload)))
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Connection", "close")
                self.end_headers()

            def do_GET(self) -> None:
                if parent.rtt_delay_s > 0:
                    time.sleep(parent.rtt_delay_s)
                with parent._lock:
                    parent.get_count += 1
                    injected = parent.fail_statuses.pop(0) if parent.fail_statuses else None
                    do_short = parent.short_read_once
                    if do_short:
                        parent.short_read_once = False
                if injected is not None:
                    self.send_response(injected)
                    self.send_header("Retry-After", "0")
                    self.send_header("Content-Length", "0")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    return
                rng = self.headers.get("Range")
                if rng and rng.startswith("bytes="):
                    start_s, end_s = rng[6:].split("-", 1)
                    start = int(start_s)
                    end = min(int(end_s), len(parent.payload) - 1)
                    chunk = parent.payload[start : end + 1]
                    if do_short and len(chunk) > 2:
                        chunk = chunk[:-2]
                    with parent._lock:
                        parent.ranges_seen.append((start, end))
                        parent.bytes_sent += len(chunk)
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{end}/{len(parent.payload)}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(chunk)
                    return
                with parent._lock:
                    parent.bytes_sent += len(parent.payload)
                self.send_response(200)
                self.send_header("Content-Length", str(len(parent.payload)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(parent.payload)

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def url(self, name: str = "dataset.nc") -> str:
        return f"http://127.0.0.1:{self.port}/{name}"

    def __enter__(self) -> _RangeServer:
        self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)


def test_import_keeps_optional_remote_modules_unloaded() -> None:
    code = (
        "import sys, netcdfrust; "
        "blocked = ('fsspec', 'obstore', 'urllib3', 'aiohttp', 'asyncio', 'urllib.request'); "
        "loaded = [m for m in blocked if m in sys.modules]; "
        "assert not loaded, f'eagerly imported: {loaded}'"
    )
    res = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


@pytest.mark.parametrize(
    "fixture_rel",
    [
        "testdata/pnetcdf/pnetcdf_cdf1_fixed.nc",
        "testdata/pnetcdf/pnetcdf_cdf2_interleaved_records.nc",
        "testdata/pnetcdf/pnetcdf_cdf5_unsigned_int64.nc",
        "testdata/netcdf4/nc4_basic.nc",
        "testdata/netcdf4/nc4_compressed.nc",
    ],
)
def test_http_xarray_and_async_open_match_local_bit_exact(fixture_rel: str) -> None:
    path = _fixture(fixture_rel)
    payload = path.read_bytes()
    with _RangeServer(payload) as srv:
        with xr.open_dataset(path, engine="netcdf-rust", mask_and_scale=False, decode_times=False) as local_ds:
            with xr.open_dataset(
                srv.url(path.name),
                engine="netcdf-rust",
                mask_and_scale=False,
                decode_times=False,
            ) as remote_ds:
                assert list(local_ds.data_vars) == list(remote_ds.data_vars)
                for name in local_ds.data_vars:
                    a = local_ds[name].values
                    b = remote_ds[name].values
                    if a.dtype.kind == "f":
                        assert np.array_equal(a, b, equal_nan=True)
                    else:
                        assert np.array_equal(a, b)
        assert srv.head_count == 1
        assert srv.get_count >= 1

        async def _check_async() -> None:
            ds = await open_async(
                srv.url(path.name),
                config=RemoteRangeConfig(block_size=512, max_blocks=64),
            )
            try:
                for name in ds.variables:
                    arr = await ds.read_variable_async(name)
                    with netcdfrust.open(path) as local_nc:
                        expected = local_nc[name][:]
                    if expected.dtype.kind == "f":
                        assert np.array_equal(expected, arr, equal_nan=True)
                    else:
                        assert np.array_equal(expected, arr)
            finally:
                ds.close()

        asyncio.run(_check_async())


def test_http_retry_and_short_read_rejection() -> None:
    path = _fixture("testdata/netcdf4/nc4_basic.nc")
    payload = path.read_bytes()
    cfg = RemoteRangeConfig(block_size=512, max_blocks=32, max_retries=3, retry_base_backoff=0.005)
    with _RangeServer(payload, fail_statuses=[429, 503]) as srv:
        handle = open_remote(srv.url(path.name), config=cfg)
        assert handle.format == "NETCDF4"
        assert handle.cache_stats() is not None
        io_stats = handle.remote_io_stats()
        assert io_stats is not None
        assert io_stats["range_requests"] >= 1
        assert srv.get_count >= 3

    with _RangeServer(payload, short_read_once=True) as srv_short:
        with pytest.raises((OSError, RuntimeError)):
            open_remote(srv_short.url(path.name), config=RemoteRangeConfig(block_size=512, max_blocks=8))


def test_custom_range_reader_and_short_read_check() -> None:
    path = _fixture("testdata/netcdf4/nc4_compressed.nc")
    payload = path.read_bytes()

    class SliceReader:
        def __init__(self, data: bytes) -> None:
            self._data = data
            self.total_len = len(data)
            self.calls = 0

        def read_range(self, offset: int, length: int) -> bytes:
            self.calls += 1
            return self._data[offset : offset + length]

    reader = SliceReader(payload)
    handle = open_remote(reader, config=RemoteRangeConfig(block_size=1024, max_blocks=32))
    assert handle.cache_stats() is not None
    assert reader.calls >= 1
    with xr.open_dataset(reader, engine="netcdf-rust", mask_and_scale=False, decode_times=False) as ds:
        assert len(ds.data_vars) >= 1

    with pytest.raises(OSError):
        NcFileHandle.from_range_reader(
            len(payload),
            lambda _off, _ln: b"short",
            block_size=512,
            max_blocks=8,
        )


def test_async_obstore_and_fsspec_bridges_coalesce_and_deduplicate() -> None:
    path = _fixture("testdata/netcdf4/nc4_compressed.nc")
    payload = path.read_bytes()
    groups = plan_range_coalesce([(10, 4), (20, 4), (1000, 8)], len(payload), max_gap_bytes=16)
    assert len(groups) == 2

    class MockObstore:
        def __init__(self, data: bytes) -> None:
            self._data = data
            self.batch_calls = 0
            self.single_calls = 0

        async def head_async(self, _path: str) -> dict[str, int]:
            return {"size": len(self._data)}

        async def get_range_async(self, _path: str, *, start: int, length: int) -> bytes:
            self.single_calls += 1
            await asyncio.sleep(0.015)
            return self._data[start : start + length]

        async def get_ranges_async(
            self, _path: str, *, starts: list[int], lengths: list[int]
        ) -> list[bytes]:
            self.batch_calls += 1
            await asyncio.sleep(0.01)
            return [self._data[s : s + ln] for s, ln in zip(starts, lengths, strict=True)]

    class MockFsspecFs:
        def __init__(self, data: bytes) -> None:
            self._data = data
            self.batch_calls = 0

        async def _info(self, _path: str) -> dict[str, int]:
            return {"size": len(self._data)}

        async def _cat_file(self, _path: str, *, start: int, end: int) -> bytes:
            await asyncio.sleep(0.01)
            return self._data[start:end]

        async def _cat_ranges(
            self, _paths: list[str], starts: list[int], ends: list[int]
        ) -> list[bytes]:
            self.batch_calls += 1
            await asyncio.sleep(0.01)
            return [self._data[s:e] for s, e in zip(starts, ends, strict=True)]

    async def _run() -> None:
        cfg = RemoteRangeConfig(block_size=256, max_blocks=64, max_coalesce_gap=256)
        ob = MockObstore(payload)
        adapter = await AsyncRangeAdapter.from_source(ob, path="remote.nc", config=cfg)
        # Eight overlapping reads hit single-flight deduplication => exactly 1 backend call.
        chunks = await asyncio.gather(*(adapter.read_range(10, 64) for _ in range(8)))
        assert all(c == payload[10:74] for c in chunks)
        assert ob.single_calls == 1

        # Distinct block reads coalesce into a single get_ranges_async batch call.
        multi = await adapter.read_ranges([(512, 32), (768, 32)])
        assert multi == [payload[512:544], payload[768:800]]
        assert ob.batch_calls == 1

        fs = MockFsspecFs(payload)
        ds = await open_async(fs, path="bucket/file.nc", config=cfg)
        try:
            name = next(iter(ds.variables))
            got = await ds.read_variable_async(name)
            with netcdfrust.open(path) as local_nc:
                expected = local_nc[name][:]
            assert np.array_equal(got, expected, equal_nan=True)
        finally:
            ds.close()

    asyncio.run(_run())


def test_unsupported_remote_scheme_raises_actionable_error() -> None:
    if (
        sys.modules.get("obstore") is not None
        or sys.modules.get("fsspec") is not None
    ):
        pytest.skip("optional cloud backend already imported")
    code = (
        "import builtins, netcdfrust\n"
        "real_import = builtins.__import__\n"
        "def guard(name, *a, **kw):\n"
        "    if name in ('obstore', 'fsspec'): raise ImportError(name)\n"
        "    return real_import(name, *a, **kw)\n"
        "builtins.__import__ = guard\n"
        "try:\n"
        "    netcdfrust.open_remote('s3://bucket/missing.nc')\n"
        "except ImportError as exc:\n"
        "    assert 'obstore' in str(exc) and 'fsspec' in str(exc)\n"
        "else:\n"
        "    raise AssertionError('expected ImportError')\n"
    )
    res = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
