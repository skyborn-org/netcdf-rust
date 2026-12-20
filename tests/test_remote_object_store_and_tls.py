"""Tests for pooled keep-alive HTTP/HTTPS range fetching, redirects, and strict 206 checks."""

from __future__ import annotations

import http.server
import socketserver
import subprocess
import sys
import threading
import time
from typing import Any

import pytest

from netcdfrust.remote import RemoteRangeConfig, _UrllibRangeSource


class _KeepAliveRangeServer:
    """HTTP/1.1 keep-alive mock server tracking connection count and overlap."""

    def __init__(
        self,
        payload: bytes,
        *,
        delay_s: float = 0.0,
        close_after_n: int | None = None,
        bad_probe_span: bool = False,
        wrong_range_span: bool = False,
        changed_total: bool = False,
        missing_cr: bool = False,
    ) -> None:
        self.payload = payload
        self.delay_s = delay_s
        self.close_after_n = close_after_n
        self.bad_probe_span = bad_probe_span
        self.wrong_range_span = wrong_range_span
        self.changed_total = changed_total
        self.missing_cr = missing_cr
        self.conn_count = 0
        self.in_flight = 0
        self.max_in_flight = 0
        self.request_count = 0
        self._lock = threading.Lock()

        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def setup(self) -> None:
                super().setup()
                with parent._lock:
                    parent.conn_count += 1
                self._served = 0

            def _should_close(self) -> bool:
                if parent.close_after_n is not None and self._served >= parent.close_after_n:
                    return True
                return self.headers.get("Connection", "").lower() == "close"

            def do_HEAD(self) -> None:
                with parent._lock:
                    parent.request_count += 1
                self._served += 1
                if parent.bad_probe_span:
                    self.send_response(405)
                    self.send_header("Content-Length", "0")
                    self.send_header("Connection", "keep-alive")
                    self.end_headers()
                    return
                close = self._should_close()
                self.send_response(200)
                self.send_header("Content-Length", str(len(parent.payload)))
                self.send_header("Connection", "close" if close else "keep-alive")
                self.end_headers()
                self.close_connection = close

            def do_GET(self) -> None:
                with parent._lock:
                    parent.request_count += 1
                    parent.in_flight += 1
                    parent.max_in_flight = max(parent.max_in_flight, parent.in_flight)
                self._served += 1
                try:
                    if parent.delay_s > 0:
                        time.sleep(parent.delay_s)
                    rng = self.headers.get("Range")
                    if rng and rng.startswith("bytes="):
                        start_s, end_s = rng[6:].split("-", 1)
                        start = int(start_s)
                        end = min(int(end_s), len(parent.payload) - 1)
                        body = parent.payload[start : end + 1]
                        close = self._should_close()
                        self.send_response(206)
                        if not parent.missing_cr:
                            if parent.bad_probe_span and start == 0 and end == 0:
                                self.send_header("Content-Range", f"bytes 2-2/{len(parent.payload)}")
                            elif parent.wrong_range_span:
                                self.send_header(
                                    "Content-Range",
                                    f"bytes {start + 1}-{end + 1}/{len(parent.payload)}",
                                )
                            elif parent.changed_total:
                                self.send_header(
                                    "Content-Range",
                                    f"bytes {start}-{end}/{len(parent.payload) + 16}",
                                )
                            else:
                                self.send_header(
                                    "Content-Range",
                                    f"bytes {start}-{end}/{len(parent.payload)}",
                                )
                        self.send_header("Content-Length", str(len(body)))
                        self.send_header("Connection", "close" if close else "keep-alive")
                        self.end_headers()
                        self.wfile.write(body)
                        self.close_connection = close
                        return
                    close = self._should_close()
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(parent.payload)))
                    self.send_header("Connection", "close" if close else "keep-alive")
                    self.end_headers()
                    self.wfile.write(parent.payload)
                    self.close_connection = close
                finally:
                    with parent._lock:
                        parent.in_flight -= 1

        class _Server(http.server.ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True

        self._httpd = _Server(("127.0.0.1", 0), Handler)
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/obj.nc"

    def __enter__(self) -> _KeepAliveRangeServer:
        self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)


def test_import_does_not_load_http_client_or_ssl() -> None:
    code = (
        "import sys, netcdfrust; "
        "blocked = ('http.client', 'ssl', 'urllib.request', 'fsspec', 'obstore'); "
        "loaded = [m for m in blocked if m in sys.modules]; "
        "assert not loaded, f'eagerly imported: {loaded}'"
    )
    res = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


def test_pooled_keep_alive_concurrent_ranges_and_coalescing() -> None:
    payload = bytes(i % 251 for i in range(4096))
    with _KeepAliveRangeServer(payload, delay_s=0.02) as srv:
        cfg = RemoteRangeConfig(
            max_concurrency=4,
            max_coalesce_gap=0,
            max_coalesce_bytes=128,
            pool_max_idle_per_origin=4,
            pool_max_idle_total=8,
            pool_idle_timeout=30.0,
        )
        with _UrllibRangeSource(srv.url, cfg) as src:
            spans = [(i * 512, 64) for i in range(8)]
            first = src.read_ranges(spans)
            second = src.read_ranges_coalesced(spans)
            for i, (buf1, buf2) in enumerate(zip(first, second, strict=True)):
                expected = payload[i * 512 : i * 512 + 64]
                assert buf1 == expected
                assert buf2 == expected
            assert srv.max_in_flight >= 2
            assert src.pool_reuses >= 8
            assert srv.conn_count <= 4


def test_pooled_source_recovers_from_stale_server_disconnect() -> None:
    payload = bytes(range(128))

    class DropAfterOne(socketserver.StreamRequestHandler):
        def handle(self) -> None:
            raw = self.rfile.read1(2048) if hasattr(self.rfile, "read1") else self.request.recv(2048)
            is_head = raw.startswith(b"HEAD ")
            if is_head:
                self.wfile.write(
                    b"HTTP/1.1 200 OK\r\nContent-Length: 128\r\nConnection: keep-alive\r\n\r\n"
                )
                self.wfile.flush()
                # Close socket abruptly without sending Connection: close so client retries stale.
                return
            self.wfile.write(
                b"HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-3/128\r\n"
                b"Content-Length: 4\r\nConnection: close\r\n\r\n" + payload[:4]
            )
            self.wfile.flush()

    class _Srv(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True

    with _Srv(("127.0.0.1", 0), DropAfterOne) as httpd:
        port = int(httpd.server_address[1])
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            cfg = RemoteRangeConfig(max_retries=0, pool_max_idle_per_origin=2)
            with _UrllibRangeSource(f"http://127.0.0.1:{port}/data.nc", cfg) as src:
                assert src.total_len == 128
                assert src.read_range(0, 4) == payload[:4]
                assert src.connections_opened == 2
        finally:
            httpd.shutdown()
            t.join(timeout=5)


@pytest.mark.parametrize(
    ("kwargs", "pattern"),
    [
        ({"wrong_range_span": True}, "Content-Range"),
        ({"changed_total": True}, "remote length changed"),
        ({"missing_cr": True}, "Content-Range"),
    ],
)
def test_strict_http_206_content_range_rejection(kwargs: dict[str, Any], pattern: str) -> None:
    payload = bytes(range(64))
    with _KeepAliveRangeServer(payload, **kwargs) as srv:
        with _UrllibRangeSource(srv.url, RemoteRangeConfig(max_retries=0)) as src:
            with pytest.raises(OSError, match=pattern):
                src.read_range(0, 8)


def test_probe_rejects_mismatched_content_range_span() -> None:
    payload = bytes(range(64))
    with _KeepAliveRangeServer(payload, bad_probe_span=True) as srv:
        with pytest.raises(OSError, match="Content-Range"):
            _UrllibRangeSource(srv.url, RemoteRangeConfig(max_retries=0))


def test_cross_origin_redirect_strips_cloud_and_cookie_headers() -> None:
    payload = b"0123456789abcdef"
    seen_target: list[dict[str, str]] = []

    class TargetHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_HEAD(self) -> None:
            seen_target.append({k.lower(): v for k, v in self.headers.items()})
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()

        def do_GET(self) -> None:
            seen_target.append({k.lower(): v for k, v in self.headers.items()})
            self.send_response(206)
            self.send_header("Content-Range", f"bytes 0-3/{len(payload)}")
            self.send_header("Content-Length", "4")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(payload[:4])

    target_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), TargetHandler)
    target_port = int(target_srv.server_address[1])
    t_thread = threading.Thread(target=target_srv.serve_forever, daemon=True)
    t_thread.start()

    class OriginHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _redir(self) -> None:
            self.send_response(307)
            self.send_header("Location", f"http://127.0.0.1:{target_port}/obj.nc")
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()

        def do_HEAD(self) -> None:
            self._redir()

        def do_GET(self) -> None:
            self._redir()

    origin_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), OriginHandler)
    origin_port = int(origin_srv.server_address[1])
    o_thread = threading.Thread(target=origin_srv.serve_forever, daemon=True)
    o_thread.start()

    try:
        cfg = RemoteRangeConfig(
            max_retries=0,
            headers={
                "Authorization": "AWS4-HMAC-SHA256 secret",
                "Cookie": "sid=secret",
                "x-amz-security-token": "sts-secret",
                "x-ms-date": "Fri, 24 May 2013 00:00:00 GMT",
                "If-Range": '"etag-1"',
            },
        )
        with _UrllibRangeSource(f"http://127.0.0.1:{origin_port}/obj.nc", cfg) as src:
            assert src.read_range(0, 4) == payload[:4]
        assert len(seen_target) == 2
        for hdrs in seen_target:
            for forbidden in ("authorization", "cookie", "x-amz-security-token", "x-ms-date"):
                assert forbidden not in hdrs
            assert hdrs.get("if-range") == '"etag-1"'
    finally:
        origin_srv.shutdown()
        origin_srv.server_close()
        o_thread.join(timeout=5)
        target_srv.shutdown()
        target_srv.server_close()
        t_thread.join(timeout=5)


def test_remote_range_config_validates_pool_knobs() -> None:
    with pytest.raises(ValueError, match="pool_max_idle"):
        RemoteRangeConfig(pool_max_idle_per_origin=-1)
    with pytest.raises(ValueError, match="pool_max_idle"):
        RemoteRangeConfig(pool_max_idle_total=-1)
    with pytest.raises(ValueError, match="pool_idle_timeout"):
        RemoteRangeConfig(pool_idle_timeout=-0.5)
    with pytest.raises(ValueError, match="pool_idle_timeout"):
        RemoteRangeConfig(pool_idle_timeout=float("nan"))


def test_pool_evicts_stale_settimeout_and_rejects_dual_framing_3xx_4xx() -> None:
    from netcdfrust.remote import _HttpConnectionPool

    # 1) Stale sock.settimeout failure on checkout evicts and opens a fresh connection.
    class _BadSock:
        def settimeout(self, timeout: float) -> None:
            raise OSError("stale descriptor")

    class _BadConn:
        def __init__(self) -> None:
            self.sock = _BadSock()
            self.closed = False

        def close(self) -> None:
            self.closed = True

    fresh_marker = object()
    pool = _HttpConnectionPool(RemoteRangeConfig(pool_max_idle_per_origin=2, pool_idle_timeout=30.0))
    bad = _BadConn()
    pool.checkin(("http", "127.0.0.1", 80), bad)
    pool._open_conn = lambda origin: fresh_marker  # type: ignore[method-assign]
    conn, reused = pool.checkout(("http", "127.0.0.1", 80))
    assert conn is fresh_marker
    assert not reused
    assert bad.closed
    assert pool.idle_count == 0

    # 2) Dual Transfer-Encoding: chunked + Content-Length on 302/404 never poisons pool,
    #    and lowercase connection/accept-encoding/Host headers do not emit duplicates.
    seen_raw_reqs: list[str] = []

    class DualFramingHandler(socketserver.StreamRequestHandler):
        def handle(self) -> None:
            while True:
                raw = self.rfile.read1(4096) if hasattr(self.rfile, "read1") else self.request.recv(4096)
                if not raw:
                    return
                seen_raw_reqs.append(raw.decode("ascii", errors="replace").lower())
                if raw.startswith(b"HEAD "):
                    self.wfile.write(
                        b"HTTP/1.1 200 OK\r\nContent-Length: 16\r\nConnection: keep-alive\r\n\r\n"
                    )
                    self.wfile.flush()
                    continue
                if b" /redir " in raw:
                    self.wfile.write(
                        b"HTTP/1.1 302 Found\r\nLocation: /notfound\r\nContent-Length: 0\r\n"
                        b"Transfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n0\r\n\r\n"
                    )
                else:
                    self.wfile.write(
                        b"HTTP/1.1 404 Not Found\r\nContent-Length: 2\r\n"
                        b"Transfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n2\r\nno\r\n0\r\n\r\n"
                    )
                self.wfile.flush()
                return

    class _Srv(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True

    with _Srv(("127.0.0.1", 0), DualFramingHandler) as httpd:
        port = int(httpd.server_address[1])
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            # (a) Keep-alive mode: clean HEAD pools 1 conn, dual-framing 302/404 MUST NOT re-pool it.
            cfg_ka = RemoteRangeConfig(max_retries=0, pool_max_idle_per_origin=2)
            with _UrllibRangeSource(f"http://127.0.0.1:{port}/redir", cfg_ka) as src_ka:
                assert src_ka._pool.idle_count == 1
                with pytest.raises(OSError, match="HTTP 404"):
                    src_ka.read_range(0, 4)
                assert src_ka.pool_reuses == 1
                assert src_ka._pool.idle_count == 0
            # (b) Lowercase host/connection/accept-encoding do not emit duplicate wire headers.
            seen_raw_reqs.clear()
            cfg = RemoteRangeConfig(
                max_retries=0,
                headers={
                    "host": "spoof.invalid",
                    "connection": "close",
                    "accept-encoding": "identity",
                },
            )
            with _UrllibRangeSource(f"http://127.0.0.1:{port}/redir", cfg) as src:
                assert src._pool.idle_count == 0
                with pytest.raises(OSError, match="HTTP 404"):
                    src.read_range(0, 4)
                assert src._pool.idle_count == 0
            assert seen_raw_reqs
            for raw_req in seen_raw_reqs:
                lines = [ln for ln in raw_req.split("\r\n") if ":" in ln]
                names = [ln.split(":", 1)[0].strip() for ln in lines]
                assert names.count("host") == 1
                assert names.count("connection") == 1
                assert names.count("accept-encoding") == 1
                assert "spoof.invalid" not in raw_req
                assert "connection: close" in raw_req
        finally:
            httpd.shutdown()
            t.join(timeout=5)

