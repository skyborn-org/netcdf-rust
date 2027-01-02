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
        with xr.open_dataset(
            path, engine="netcdf-rust", mask_and_scale=False, decode_times=False
        ) as local_ds:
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

        async def get_ranges_async(self, _path: str, *, starts: list[int], lengths: list[int]) -> list[bytes]:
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

        async def _cat_ranges(self, _paths: list[str], starts: list[int], ends: list[int]) -> list[bytes]:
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
    if sys.modules.get("obstore") is not None or sys.modules.get("fsspec") is not None:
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


def test_urllib_range_source_redirects_bounds_and_encoding() -> None:
    from netcdfrust.remote import _UrllibRangeSource

    payload = b"0123456789abcdef" * 8
    seen_target_headers: list[dict[str, str]] = []

    class TargetHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_HEAD(self) -> None:
            seen_target_headers.append({k.lower(): v for k, v in self.headers.items()})
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()

        def do_GET(self) -> None:
            seen_target_headers.append({k.lower(): v for k, v in self.headers.items()})
            rng = self.headers.get("Range")
            if rng == "bytes=0-7":
                chunk = payload[:8]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes 0-7/{len(payload)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(chunk)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(payload)

    target_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), TargetHandler)
    target_port = int(target_srv.server_address[1])
    target_thread = threading.Thread(target=target_srv.serve_forever, daemon=True)
    target_thread.start()

    class OriginHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _redirect(self, loc: str, code: int = 302) -> None:
            self.send_response(code)
            self.send_header("Location", loc)
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()

        def do_HEAD(self) -> None:
            if self.path == "/redir":
                self._redirect(f"http://127.0.0.1:{target_port}/data.nc")
            elif self.path == "/redir-ftp":
                self._redirect("ftp://example.invalid/file.nc")
            elif self.path == "/redir-308":
                self._redirect(f"http://127.0.0.1:{target_port}/data.nc", code=308)
            elif self.path == "/gzip-head":
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Content-Encoding", "gzip")
                self.send_header("Connection", "close")
                self.end_headers()
            elif self.path == "/huge-probe":
                self.send_response(405)
                self.send_header("Content-Length", "0")
                self.send_header("Connection", "close")
                self.end_headers()
            else:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.send_header("Connection", "close")
                self.end_headers()

        def do_GET(self) -> None:
            if self.path == "/redir":
                self._redirect(f"http://127.0.0.1:{target_port}/data.nc")
                return
            if self.path == "/huge-probe":
                big = b"x" * (2 * 1024 * 1024)
                self.send_response(200)
                self.send_header("Content-Length", str(len(big)))
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    self.wfile.write(big)
                except OSError:
                    pass
                return
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()

    origin_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), OriginHandler)
    origin_port = int(origin_srv.server_address[1])
    origin_thread = threading.Thread(target=origin_srv.serve_forever, daemon=True)
    origin_thread.start()

    try:
        base = f"http://127.0.0.1:{origin_port}"
        # follow_redirects=False refuses 302 instead of following to target.
        with pytest.raises(OSError):
            _UrllibRangeSource(f"{base}/redir", RemoteRangeConfig(follow_redirects=False, max_retries=0))
        assert not seen_target_headers

        # Cross-origin 302 strips custom credentials while preserving safe headers and Range.
        cfg = RemoteRangeConfig(
            follow_redirects=True,
            max_retries=0,
            headers={"X-API-Key": "secret-token", "Accept": "application/octet-stream"},
        )
        src = _UrllibRangeSource(f"{base}/redir", cfg)
        assert src.total_len == len(payload)
        assert src.read_range(0, 8) == payload[:8]
        assert len(seen_target_headers) == 2
        for hdrs in seen_target_headers:
            assert "x-api-key" not in hdrs
            assert hdrs.get("accept") == "application/octet-stream"
        assert seen_target_headers[1].get("range") == "bytes=0-7"

        # 308 follows redirect cleanly with same cross-origin stripping.
        src308 = _UrllibRangeSource(f"{base}/redir-308", cfg)
        assert src308.total_len == len(payload)

        # Non-HTTP(S) redirect schemes are rejected.
        with pytest.raises(OSError):
            _UrllibRangeSource(f"{base}/redir-ftp", RemoteRangeConfig(max_retries=0))

        # Non-identity Content-Encoding is rejected.
        with pytest.raises(OSError, match="Content-Encoding"):
            _UrllibRangeSource(f"{base}/gzip-head", RemoteRangeConfig(max_retries=0))

        # Oversized HTTP 200 ignoring Range: bytes=0-0 aborts cleanly with bounded read (2 bytes).
        with pytest.raises(OSError, match="2 bytes"):
            _UrllibRangeSource(f"{base}/huge-probe", RemoteRangeConfig(max_retries=0))
    finally:
        origin_srv.shutdown()
        origin_srv.server_close()
        origin_thread.join(timeout=5)
        target_srv.shutdown()
        target_srv.server_close()
        target_thread.join(timeout=5)


def test_async_range_adapter_leader_cancel_and_solo_error_safety() -> None:
    data = bytes(range(64))

    async def _run() -> None:
        loop_errors: list[dict[str, Any]] = []
        loop = asyncio.get_running_loop()
        loop.set_exception_handler(lambda _lp, ctx: loop_errors.append(ctx))

        attempts = 0
        first_started = asyncio.Event()
        release_first = asyncio.Event()

        async def _flaky_cancel(off: int, ln: int) -> bytes:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                first_started.set()
                await release_first.wait()
            else:
                await asyncio.sleep(0.01)
            return data[off : off + ln]

        adapter = AsyncRangeAdapter(
            len(data),
            fetch_range=_flaky_cancel,
            config=RemoteRangeConfig(block_size=16, max_blocks=8),
        )
        leader = asyncio.create_task(adapter.read_range(0, 8))
        await first_started.wait()
        waiter = asyncio.create_task(adapter.read_range(2, 6))
        await asyncio.sleep(0.01)
        leader.cancel()
        with pytest.raises(asyncio.CancelledError):
            await leader
        assert await waiter == data[2:8]
        assert attempts == 2

        # Solo leader failure must propagate cleanly with zero unretrieved-future warnings.
        async def _boom(_off: int, _ln: int) -> bytes:
            await asyncio.sleep(0.005)
            raise OSError("backend down")

        err_adapter = AsyncRangeAdapter(
            len(data),
            fetch_range=_boom,
            config=RemoteRangeConfig(block_size=16, max_blocks=8),
        )
        with pytest.raises(OSError, match="backend down"):
            await err_adapter.read_range(0, 8)
        await asyncio.sleep(0.01)
        assert not loop_errors, f"unexpected loop exceptions: {loop_errors}"

    asyncio.run(_run())


def test_remote_range_config_validation_and_backoff_forwarding() -> None:
    with pytest.raises(ValueError, match="retry_base_backoff"):
        RemoteRangeConfig(retry_base_backoff=-0.01)
    with pytest.raises(ValueError, match="retry_max_backoff"):
        RemoteRangeConfig(retry_base_backoff=0.5, retry_max_backoff=0.1)
    with pytest.raises(ValueError, match="read_timeout"):
        RemoteRangeConfig(read_timeout=float("nan"))
    with pytest.raises(ValueError, match="connect_timeout"):
        RemoteRangeConfig(connect_timeout=float("inf"))
    with pytest.raises(ValueError, match="max_coalesce_gap"):
        RemoteRangeConfig(max_coalesce_gap=-1)
    with pytest.raises(ValueError, match="max_redirects"):
        RemoteRangeConfig(max_redirects=-1)

    path = _fixture("testdata/netcdf4/nc4_basic.nc")
    payload = path.read_bytes()
    with _RangeServer(payload, fail_statuses=[429, 503]) as srv:
        with pytest.raises(ValueError, match="retry_max_backoff_s"):
            NcFileHandle.open_http(
                srv.url(path.name),
                retry_base_backoff_s=0.5,
                retry_max_backoff_s=0.1,
            )
        t0 = time.monotonic()
        handle = open_remote(
            srv.url(path.name),
            config=RemoteRangeConfig(
                block_size=512,
                max_blocks=16,
                max_retries=2,
                retry_base_backoff=0.0,
                retry_max_backoff=0.0,
            ),
        )
        elapsed = time.monotonic() - t0
        assert handle.format == "NETCDF4"
        assert elapsed < 2.0


def _make_chunked_nc4_bytes(
    tmp_path: pathlib.Path, n_chunks: int = 16, chunk_elems: int = 1024
) -> tuple[bytes, np.ndarray]:
    data = np.arange(n_chunks * chunk_elems, dtype=np.float32).reshape(n_chunks, chunk_elems)
    nc_path = tmp_path / "chunked_remote.nc"
    ds = xr.Dataset({"val": (("t", "x"), data)})
    netcdfrust.to_netcdf(
        ds,
        nc_path,
        format="NETCDF4",
        encoding={"val": {"chunksizes": (1, chunk_elems)}},
    )
    return nc_path.read_bytes(), data


def test_from_range_reader_multi_range_callback_and_validation(tmp_path: pathlib.Path) -> None:
    payload, expected = _make_chunked_nc4_bytes(tmp_path, n_chunks=16, chunk_elems=1024)
    block_size = 4096

    # Baseline single-range reader
    h_single = NcFileHandle.from_range_reader(
        len(payload),
        lambda off, ln: payload[off : off + ln],
        block_size=block_size,
        max_blocks=64,
    )
    raw_single = h_single.read_raw_chunks("val")

    # Spy reader with multi-range callback
    single_calls: list[tuple[int, int]] = []
    multi_calls: list[list[tuple[int, int]]] = []

    def _spy_single(off: int, ln: int) -> bytes:
        single_calls.append((off, ln))
        return payload[off : off + ln]

    def _spy_multi(spans: list[tuple[int, int]]) -> list[bytes]:
        multi_calls.append(list(spans))
        return [payload[off : off + ln] for off, ln in spans]

    h_multi = NcFileHandle.from_range_reader(
        len(payload),
        _spy_single,
        block_size=block_size,
        max_blocks=64,
        batch_reader=_spy_multi,
    )
    # Warm metadata/chunk index so the cold payload read hits only data blocks.
    assert h_multi.chunk_manifest("val") is not None
    single_calls.clear()
    multi_calls.clear()
    raw_multi = h_multi.read_raw_chunks("val")
    assert len(raw_multi["data"]) == len(raw_single["data"]) == 16
    assert raw_multi["data"] == raw_single["data"]
    assert len(multi_calls) == 1, f"expected 1 multi-range call, got {len(multi_calls)}"
    assert len(multi_calls[0]) >= 14, f"expected >= 14 block spans, got {len(multi_calls[0])}"
    assert len(single_calls) <= 1, f"expected <= 1 metadata single-range call, got {len(single_calls)}"

    # Verify read_many decoded equivalence on a fresh handle
    h_many = NcFileHandle.from_range_reader(
        len(payload),
        lambda off, ln: payload[off : off + ln],
        block_size=block_size,
        max_blocks=64,
        batch_reader=lambda spans: [payload[off : off + ln] for off, ln in spans],
    )
    arr_many = h_many.read_many([("val", None, [], None)])[0]
    assert np.array_equal(arr_many, expected)

    # Non-callable batch_reader rejected with TypeError
    with pytest.raises(TypeError, match="batch_reader"):
        NcFileHandle.from_range_reader(
            len(payload),
            lambda off, ln: payload[off : off + ln],
            batch_reader="not-callable",  # type: ignore[arg-type]
        )

    # Wrong count returned from batch_reader -> OSError
    h_bad_count = NcFileHandle.from_range_reader(
        len(payload),
        lambda off, ln: payload[off : off + ln],
        block_size=block_size,
        max_blocks=64,
        batch_reader=lambda spans: [payload[spans[0][0] : spans[0][0] + spans[0][1]]],
    )
    with pytest.raises(OSError):
        h_bad_count.read_raw_chunks("val")

    # Wrong buffer length returned from batch_reader -> OSError
    h_bad_len = NcFileHandle.from_range_reader(
        len(payload),
        lambda off, ln: payload[off : off + ln],
        block_size=block_size,
        max_blocks=64,
        batch_reader=lambda spans: [b"x" for _ in spans],
    )
    with pytest.raises(OSError):
        h_bad_len.read_raw_chunks("val")

    # KeyboardInterrupt propagates cleanly through multi-range callback
    def _interrupt_multi(_spans: list[tuple[int, int]]) -> list[bytes]:
        raise KeyboardInterrupt("user cancelled")

    h_intr = NcFileHandle.from_range_reader(
        len(payload),
        lambda off, ln: payload[off : off + ln],
        block_size=block_size,
        max_blocks=64,
        batch_reader=_interrupt_multi,
    )
    with pytest.raises(KeyboardInterrupt, match="user cancelled"):
        h_intr.read_raw_chunks("val")


def test_open_remote_and_async_multi_range_backends_match_single_range(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from netcdfrust import remote as remote_mod
    from netcdfrust._netcdfrust_rs import MfNcStore

    payload, expected = _make_chunked_nc4_bytes(tmp_path, n_chunks=16, chunk_elems=1024)
    cfg = RemoteRangeConfig(
        block_size=4096,
        max_blocks=64,
        max_concurrency=4,
        max_coalesce_gap=65536,
        max_coalesce_bytes=262144,
    )

    # 1. Mock obstore with get_ranges
    class _SyncObstore:
        def __init__(self, data: bytes) -> None:
            self._data = data
            self.multi_calls = 0

        def head(self, _path: str) -> dict[str, int]:
            return {"size": len(self._data)}

        def get_range(self, _path: str, *, start: int, length: int) -> bytes:
            return self._data[start : start + length]

        def get_ranges(self, _path: str, *, starts: list[int], lengths: list[int]) -> list[bytes]:
            self.multi_calls += 1
            return [self._data[s : s + ln] for s, ln in zip(starts, lengths, strict=True)]

    ob = _SyncObstore(payload)
    h_ob = open_remote(ob, path="chunked.nc", config=cfg)
    assert np.array_equal(
        h_ob.read_many([("val", None, [], None)], max_gap_bytes=0, max_coalesced_bytes=4096)[0],
        expected,
    )
    assert ob.multi_calls >= 1

    # 2. Mock fsspec with cat_ranges
    class _SyncFsspecCatRanges:
        def __init__(self, data: bytes) -> None:
            self._data = data
            self.multi_calls = 0

        def info(self, _path: str) -> dict[str, int]:
            return {"size": len(self._data)}

        def cat_file(self, _path: str, *, start: int, end: int) -> bytes:
            return self._data[start:end]

        def cat_ranges(self, _paths: list[str], starts: list[int], ends: list[int]) -> list[bytes]:
            self.multi_calls += 1
            return [self._data[s:e] for s, e in zip(starts, ends, strict=True)]

    fs_cat = _SyncFsspecCatRanges(payload)
    h_fs = open_remote(fs_cat, path="chunked.nc", config=cfg)
    assert np.array_equal(
        h_fs.read_many([("val", None, [], None)], max_gap_bytes=0, max_coalesced_bytes=4096)[0],
        expected,
    )
    assert fs_cat.multi_calls >= 1

    # 3. Mock fsspec without cat_ranges (bounded thread-pool fallback)
    class _SyncFsspecFallback:
        def __init__(self, data: bytes) -> None:
            self._data = data
            self.single_calls = 0

        def info(self, _path: str) -> dict[str, int]:
            return {"size": len(self._data)}

        def cat_file(self, _path: str, *, start: int, end: int) -> bytes:
            self.single_calls += 1
            return self._data[start:end]

    fs_fb = _SyncFsspecFallback(payload)
    h_fb = open_remote(fs_fb, path="chunked.nc", config=cfg)
    assert np.array_equal(
        h_fb.read_many([("val", None, [], None)], max_gap_bytes=0, max_coalesced_bytes=4096)[0],
        expected,
    )
    assert fs_fb.single_calls >= 1

    # 4. Custom range reader with optional read_ranges
    class _CustomMultiReader:
        def __init__(self, data: bytes) -> None:
            self._data = data
            self.total_len = len(data)
            self.multi_calls = 0

        def read_range(self, offset: int, length: int) -> bytes:
            return self._data[offset : offset + length]

        def read_ranges(self, ranges: list[tuple[int, int]]) -> list[bytes]:
            self.multi_calls += 1
            return [self._data[off : off + ln] for off, ln in ranges]

    custom = _CustomMultiReader(payload)
    h_custom = open_remote(custom, config=cfg)
    assert np.array_equal(
        h_custom.read_many([("val", None, [], None)], max_gap_bytes=0, max_coalesced_bytes=4096)[0],
        expected,
    )
    assert custom.multi_calls >= 1

    # 5. _UrllibRangeSource coalesced wiring via _open_url_range_reader + MfNcStore
    with _RangeServer(payload) as srv:
        real_url = srv.url("chunked.nc")
        https_url = real_url.replace("http://", "https://", 1)
        urllib_src = remote_mod._UrllibRangeSource(real_url, cfg)
        monkeypatch.setattr(
            remote_mod,
            "_resolve_remote_url_backend",
            lambda _u, _c, _so=None: ("urllib", urllib_src, ""),
        )
        h_https = open_remote(https_url, config=cfg)
        srv.get_count = 0
        raw_https = h_https.read_raw_chunks("val")
        assert len(raw_https["data"]) == 16
        assert srv.get_count <= 4, f"expected coalesced GETs, got {srv.get_count}"

        # MfNcStore with 3-tuple _open_mf_range_source (multi-range callback)
        mf_multi_calls = 0

        def _mf_three(_url: str, _rc: Any = None, _so: Any = None) -> tuple[int, Any, Any]:
            def _multi(spans: list[tuple[int, int]]) -> list[bytes]:
                nonlocal mf_multi_calls
                mf_multi_calls += 1
                return [payload[off : off + ln] for off, ln in spans]

            return len(payload), lambda off, ln: payload[off : off + ln], _multi

        monkeypatch.setattr(remote_mod, "_open_mf_range_source", _mf_three)
        store3 = MfNcStore.open([https_url], remote_config={"block_size": 4096, "max_blocks": 64})
        res3 = store3.read_batch_chunks(
            0, [("val", None, [], None)], max_gap_bytes=0, max_coalesced_bytes=4096
        )
        assert np.array_equal(res3[0], expected)
        assert mf_multi_calls >= 1

        # MfNcStore backward compatibility with 2-tuple _open_mf_range_source
        monkeypatch.setattr(
            remote_mod,
            "_open_mf_range_source",
            lambda _url, _rc=None, _so=None: (len(payload), lambda off, ln: payload[off : off + ln]),
        )
        store2 = MfNcStore.open([https_url], remote_config={"block_size": 4096, "max_blocks": 64})
        res2 = store2.read_batch_chunks(
            0, [("val", None, [], None)], max_gap_bytes=0, max_coalesced_bytes=4096
        )
        assert np.array_equal(res2[0], expected)

    # 6. open_async multi-range bridge and event-loop guard
    async def _check_async_multi() -> None:
        class _AsyncMultiReader:
            def __init__(self, data: bytes) -> None:
                self._data = data
                self.total_len = len(data)
                self.multi_calls = 0

            async def read_range(self, offset: int, length: int) -> bytes:
                return self._data[offset : offset + length]

            async def read_ranges(self, spans: list[tuple[int, int]]) -> list[bytes]:
                self.multi_calls += 1
                return [self._data[off : off + ln] for off, ln in spans]

        reader = _AsyncMultiReader(payload)
        ds = await open_async(reader, config=cfg)
        try:
            # Calling synchronous read on the running loop must still raise RuntimeError
            with pytest.raises((RuntimeError, OSError), match="Cannot block the active event loop"):
                ds._handle.read_raw_chunks("val")

            raw_a = await asyncio.to_thread(ds._handle.read_raw_chunks, "val")
            assert len(raw_a["data"]) == 16
            assert reader.multi_calls >= 1
            arr_a = await ds.read_variable_async("val")
            assert np.array_equal(arr_a, expected)
        finally:
            ds.close()

    asyncio.run(_check_async_multi())


def test_fsspec_dict_cat_ranges_inline_fallback_and_obstore_ends_signature(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from netcdfrust import remote as remote_mod

    payload, expected = _make_chunked_nc4_bytes(tmp_path, n_chunks=16, chunk_elems=1024)
    base_cfg = RemoteRangeConfig(
        block_size=4096,
        max_blocks=64,
        max_concurrency=4,
        max_coalesce_gap=65536,
        max_coalesce_bytes=262144,
    )

    # (a) fsspec mock whose cat_ranges returns a dict mapping paths/ranges to bytes.
    class _FsspecDictCatRanges:
        def __init__(self, data: bytes) -> None:
            self._data = data
            self.multi_calls = 0

        def info(self, _path: str) -> dict[str, int]:
            return {"size": len(self._data)}

        def cat_file(self, _path: str, *, start: int, end: int) -> bytes:
            return self._data[start:end]

        def cat_ranges(
            self, paths: list[str], starts: list[int], ends: list[int]
        ) -> dict[tuple[str, int, int], bytes]:
            self.multi_calls += 1
            return {(p, s, e): self._data[s:e] for p, s, e in zip(paths, starts, ends, strict=True)}

    fs_dict = _FsspecDictCatRanges(payload)
    h_dict = open_remote(fs_dict, path="chunked.nc", config=base_cfg)
    assert np.array_equal(
        h_dict.read_many([("val", None, [], None)], max_gap_bytes=0, max_coalesced_bytes=4096)[0],
        expected,
    )
    assert fs_dict.multi_calls >= 1

    # (b) fsspec fallback with max_concurrency=1 and thread_safe=False creates zero ThreadPoolExecutors.
    class _FsspecNoPoolFallback:
        def __init__(self, data: bytes, *, thread_safe: bool | None) -> None:
            self._data = data
            if thread_safe is not None:
                self.thread_safe = thread_safe
            self.single_calls = 0

        def info(self, _path: str) -> dict[str, int]:
            return {"size": len(self._data)}

        def cat_file(self, _path: str, *, start: int, end: int) -> bytes:
            self.single_calls += 1
            return self._data[start:end]

    executor_calls = 0

    def _forbid_pool(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal executor_calls
        executor_calls += 1
        raise AssertionError("ThreadPoolExecutor must not be constructed for inline fsspec fallback")

    monkeypatch.setattr(remote_mod, "ThreadPoolExecutor", _forbid_pool)

    fs_one = _FsspecNoPoolFallback(payload, thread_safe=None)
    cfg_one = RemoteRangeConfig(
        block_size=4096,
        max_blocks=64,
        max_concurrency=1,
        max_coalesce_gap=65536,
        max_coalesce_bytes=262144,
    )
    h_one = open_remote(fs_one, path="chunked.nc", config=cfg_one)
    assert np.array_equal(
        h_one.read_many([("val", None, [], None)], max_gap_bytes=0, max_coalesced_bytes=4096)[0],
        expected,
    )
    assert fs_one.single_calls >= 2
    assert executor_calls == 0

    fs_unsafe = _FsspecNoPoolFallback(payload, thread_safe=False)
    h_unsafe = open_remote(fs_unsafe, path="chunked.nc", config=base_cfg)
    assert np.array_equal(
        h_unsafe.read_many([("val", None, [], None)], max_gap_bytes=0, max_coalesced_bytes=4096)[0],
        expected,
    )
    assert fs_unsafe.single_calls >= 2
    assert executor_calls == 0

    # (c) obstore mock implementing get_ranges(path, *, starts, ends).
    class _SyncObstoreEnds:
        def __init__(self, data: bytes) -> None:
            self._data = data
            self.multi_calls = 0

        def head(self, _path: str) -> dict[str, int]:
            return {"size": len(self._data)}

        def get_range(self, _path: str, *, start: int, length: int) -> bytes:
            return self._data[start : start + length]

        def get_ranges(self, _path: str, *, starts: list[int], ends: list[int]) -> list[bytes]:
            self.multi_calls += 1
            return [self._data[s:e] for s, e in zip(starts, ends, strict=True)]

    ob_ends = _SyncObstoreEnds(payload)
    h_ob_ends = open_remote(ob_ends, path="chunked.nc", config=base_cfg)
    assert np.array_equal(
        h_ob_ends.read_many([("val", None, [], None)], max_gap_bytes=0, max_coalesced_bytes=4096)[0],
        expected,
    )
    assert ob_ends.multi_calls >= 1


def test_open_async_forwards_storage_options_for_nczarr(monkeypatch: pytest.MonkeyPatch) -> None:
    import netcdfrust.dataset as dataset_mod
    import netcdfrust.remote as remote_mod

    captured: dict[str, Any] = {}
    sentinel_handle = object()
    sentinel_dataset = object()

    def fake_open_nczarr(uri: str, **kwargs: Any) -> object:
        captured["uri"] = uri
        captured.update(kwargs)
        return sentinel_handle

    def fake_from_handle(handle: Any, **kwargs: Any) -> object:
        captured["wrapped_handle"] = handle
        captured["wrapped_kwargs"] = kwargs
        return sentinel_dataset

    monkeypatch.setattr(remote_mod, "open_nczarr", fake_open_nczarr)
    monkeypatch.setattr(dataset_mod.NetcdfDataset, "_from_handle", staticmethod(fake_from_handle))

    opts = {"anon": True, "endpoint_url": "https://object.example.invalid"}
    out = asyncio.run(
        open_async(
            "s3://bucket/store.zarr#mode=nczarr",
            group="sub",
            storage_options=opts,
        )
    )
    assert out is sentinel_dataset
    assert captured["uri"] == "s3://bucket/store.zarr#mode=nczarr"
    assert captured["storage_options"] == opts
    assert captured["wrapped_handle"] is sentinel_handle
    assert captured["wrapped_kwargs"] == {"source_path": None, "group": "sub"}
