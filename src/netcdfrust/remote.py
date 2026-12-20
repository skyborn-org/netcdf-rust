"""Remote byte-range and async object-store / fsspec adapters for netcdf-rust.

This module is imported lazily so ``import netcdfrust`` never loads ``urllib``,
``asyncio``, ``fsspec``, ``obstore``, NumPy, or xarray.
"""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
import math
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from .write import _is_dask_array

REMOTE_SCHEMES = frozenset({"http", "https", "dap2", "dap4", "s3", "gs", "gcs", "az", "abfs", "abfss"})
_DAP_SCHEMES = frozenset({"dap2", "dap4"})
_DAP_SUFFIXES = (".dds", ".das", ".dods", ".dmr", ".dap", ".nc.html", ".nc4.html", ".cdf.html")
_DAP_PATH_MARKERS = ("/thredds/dodsc/", "/opendap/", "/dods/", "/erddap/griddap/", "/erddap/tabledap/")
_NCZARR_SUFFIXES = (".zarr", ".nczarr", ".zarr.zip", ".nczarr.zip")
_NETCDF_FAST_EXTS = frozenset({".nc", ".nc4", ".cdf", ".h5", ".hdf5", ".he5"})
_RETRYABLE_HTTP_STATUS = frozenset({429, 502, 503, 504})
_SAFE_CROSS_ORIGIN_HEADERS = frozenset(
    {"accept", "accept-encoding", "accept-language", "cache-control", "pragma", "range"}
)
_MAX_ERROR_BODY_BYTES = 4096
_DEFAULT_MAX_REDIRECTS = 5
_DEFAULT_BLOCK_SIZE = 1024 * 1024
_DEFAULT_MAX_BLOCKS = 128
_DEFAULT_MAX_CONCURRENCY = 8
_DEFAULT_COALESCE_GAP = 64 * 1024
_DEFAULT_COALESCE_BYTES = 4 * 1024 * 1024
_DEFAULT_CHUNK_CACHE_BYTES = 64 * 1024 * 1024


@dataclasses.dataclass(frozen=True)
class RemoteRangeConfig:
    """Configuration for HTTP, HTTPS, object-store, and fsspec range streaming."""

    block_size: int = _DEFAULT_BLOCK_SIZE
    max_blocks: int = _DEFAULT_MAX_BLOCKS
    max_concurrency: int = _DEFAULT_MAX_CONCURRENCY
    max_coalesce_gap: int = _DEFAULT_COALESCE_GAP
    max_coalesce_bytes: int = _DEFAULT_COALESCE_BYTES
    connect_timeout: float = 10.0
    read_timeout: float = 30.0
    max_retries: int = 3
    retry_base_backoff: float = 0.1
    retry_max_backoff: float = 5.0
    follow_redirects: bool = True
    max_redirects: int = _DEFAULT_MAX_REDIRECTS
    headers: Mapping[str, str] | None = None

    def __post_init__(self) -> None:
        if self.block_size < 1 or self.max_blocks < 1 or self.max_concurrency < 1:
            raise ValueError("block_size, max_blocks, and max_concurrency must be >= 1")
        if self.max_coalesce_gap < 0 or self.max_coalesce_bytes < 1:
            raise ValueError("max_coalesce_gap must be >= 0 and max_coalesce_bytes must be >= 1")
        if not math.isfinite(self.connect_timeout) or self.connect_timeout <= 0:
            raise ValueError("connect_timeout must be a finite value > 0")
        if not math.isfinite(self.read_timeout) or self.read_timeout <= 0:
            raise ValueError("read_timeout must be a finite value > 0")
        if self.max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        if not math.isfinite(self.retry_base_backoff) or self.retry_base_backoff < 0:
            raise ValueError("retry_base_backoff must be a finite value >= 0")
        if not math.isfinite(self.retry_max_backoff) or self.retry_max_backoff < self.retry_base_backoff:
            raise ValueError("retry_max_backoff must be finite and >= retry_base_backoff")
        if self.max_redirects < 0:
            raise ValueError("max_redirects must be >= 0")


def _url_scheme(value: str) -> str | None:
    if "://" not in value:
        return None
    scheme, _rest = value.split("://", 1)
    low = scheme.lower()
    if len(low) == 1 and low.isalpha():
        return None
    return low


def is_remote_url(value: Any) -> bool:
    """Return ``True`` if ``value`` is a remote URL string (excluding ``file://``)."""
    if not isinstance(value, str):
        return False
    scheme = _url_scheme(value)
    return scheme is not None and scheme in REMOTE_SCHEMES


def _fragment_mode_tokens(value: str) -> list[str]:
    if "#" not in value:
        return []
    frag = value.split("#", 1)[1]
    tokens: list[str] = []
    for part in frag.split("&"):
        part_l = part.strip().lower()
        if not part_l:
            continue
        if part_l.startswith("mode="):
            for tok in part_l[5:].split(","):
                t = tok.strip()
                if t:
                    tokens.append(t)
        else:
            tokens.append(part_l)
    return tokens


def dap_version_hint(value: str) -> str | None:
    """Return ``'dap2'``, ``'dap4'``, or ``None`` inferred from URL scheme/fragment."""
    scheme = _url_scheme(value)
    if scheme in _DAP_SCHEMES:
        return scheme
    tokens = _fragment_mode_tokens(value)
    if "dap4" in tokens:
        return "dap4"
    if "dap2" in tokens:
        return "dap2"
    return None


def is_nczarr_mode_uri(value: Any) -> bool:
    """Return ``True`` if ``value`` declares ``#mode=nczarr`` or ``#mode=zarr``."""
    if not isinstance(value, str):
        return False
    tokens = _fragment_mode_tokens(value)
    return "nczarr" in tokens or "zarr" in tokens


def is_dap_url(value: Any) -> bool:
    """Return ``True`` if ``value`` targets a DAP2/DAP4 (OPeNDAP/THREDDS/ERDDAP) endpoint."""
    if not isinstance(value, str):
        return False
    scheme = _url_scheme(value)
    if scheme is None:
        return False
    if scheme in _DAP_SCHEMES:
        return True
    if scheme not in ("http", "https"):
        return False
    if is_nczarr_mode_uri(value):
        return False
    if dap_version_hint(value) is not None:
        return True
    no_frag = value.split("#", 1)[0]
    if "?" in no_frag:
        base, query = no_frag.split("?", 1)
        if "dap4.ce=" in query.lower():
            return True
    else:
        base = no_frag
    base_l = base.lower()
    return base_l.endswith(_DAP_SUFFIXES) or any(marker in base_l for marker in _DAP_PATH_MARKERS)


def is_nczarr_uri_or_path(value: Any) -> bool:
    """Return ``True`` if ``value`` is an NCZarr/Zarr v2/v3 URI, directory store, or ``.zip`` store."""
    if not isinstance(value, (str, os.PathLike)):
        return False
    path_str = os.fspath(value)
    if not isinstance(path_str, str) or not path_str:
        return False
    if is_nczarr_mode_uri(path_str):
        return True
    scheme = _url_scheme(path_str)
    if scheme is not None and scheme != "file":
        return False
    if scheme == "file":
        base = path_str.split("#", 1)[0]
        target = base[len("file://") :]
        lower = target.lower()
        if lower.endswith(_NCZARR_SUFFIXES):
            return True
        path_check = target
    else:
        lower = path_str.lower()
        if lower.endswith(_NCZARR_SUFFIXES):
            return True
        _, ext = os.path.splitext(lower)
        if ext in _NETCDF_FAST_EXTS:
            return False
        path_check = path_str
    if not os.path.exists(path_check):
        return False
    if os.path.isdir(path_check) or path_check.lower().endswith(".zip"):
        from ._netcdfrust_rs import is_nczarr_store

        return bool(is_nczarr_store(path_check))
    return False


def is_nczarr_write_target(value: Any) -> bool:
    """Return ``True`` if an output path/URI should be written as an NCZarr/Zarr store."""
    if not isinstance(value, (str, os.PathLike)):
        return False
    path_str = os.fspath(value)
    if not isinstance(path_str, str):
        return False
    if is_nczarr_mode_uri(path_str):
        return True
    base = path_str.split("#", 1)[0].lower()
    return base.endswith(_NCZARR_SUFFIXES)


def open_dap(
    url: str,
    *,
    config: RemoteRangeConfig | None = None,
    storage_options: Mapping[str, Any] | None = None,
    version: str | None = None,
    fetch_dap2_das: bool = True,
    dap4_checksum: str = "verify",
    send_dap4_checksum_param: bool = False,
    max_read_bytes: int | None = None,
) -> Any:
    """Open a DAP2 or DAP4 endpoint via pure-Rust ``DapDatasetHandle``."""
    from ._netcdfrust_rs import DapDatasetHandle

    cfg = config or RemoteRangeConfig()
    eff_cfg, _extra = _prepare_http_storage_options(cfg, storage_options)
    headers_list = list(eff_cfg.headers.items()) if eff_cfg.headers else None
    eff_ver = version if version is not None else dap_version_hint(url)
    return DapDatasetHandle.open(
        url,
        version=eff_ver,
        timeout_s=eff_cfg.read_timeout,
        connect_timeout_s=eff_cfg.connect_timeout,
        read_timeout_s=eff_cfg.read_timeout,
        max_retries=eff_cfg.max_retries,
        retry_base_backoff_s=eff_cfg.retry_base_backoff,
        retry_max_backoff_s=eff_cfg.retry_max_backoff,
        headers=headers_list,
        follow_redirects=eff_cfg.follow_redirects,
        max_redirects=eff_cfg.max_redirects,
        fetch_dap2_das=fetch_dap2_das,
        dap4_checksum=dap4_checksum,
        send_dap4_checksum_param=send_dap4_checksum_param,
        max_read_bytes=max_read_bytes,
    )


def open_nczarr(
    uri_or_path: str | os.PathLike[str],
    *,
    try_consolidated: bool = True,
    max_chunk_bytes: int | None = None,
    max_metadata_cache_bytes: int | None = None,
    max_archive_bytes: int | None = None,
    num_threads: int | None = None,
    config: RemoteRangeConfig | None = None,
) -> Any:
    """Open a local or HTTP NCZarr v2 / Zarr v2 / Zarr v3 directory or ``.zip`` store."""
    from ._netcdfrust_rs import NczarrDatasetHandle

    raw = os.fspath(uri_or_path)
    cfg = config or RemoteRangeConfig()
    return NczarrDatasetHandle.open_uri(
        raw,
        try_consolidated=try_consolidated,
        max_chunk_bytes=max_chunk_bytes,
        max_metadata_bytes=max_metadata_cache_bytes,
        max_zip_entry_bytes=max_archive_bytes,
        num_threads=num_threads,
        timeout_s=cfg.read_timeout,
    )


def is_range_reader_obj(value: Any) -> bool:
    """Return ``True`` if ``value`` provides a callable ``read_range(offset, length)`` method."""
    return callable(getattr(value, "read_range", None))


def _is_real_obstore(obj: Any) -> bool:
    return type(obj).__module__.startswith("obstore")


def _is_obstore_sync(obj: Any) -> bool:
    return _is_real_obstore(obj) or (
        callable(getattr(obj, "head", None)) and callable(getattr(obj, "get_range", None))
    )


def _is_obstore_async(obj: Any) -> bool:
    return _is_real_obstore(obj) or (
        callable(getattr(obj, "head_async", None))
        and callable(getattr(obj, "get_range_async", None))
    )


def _is_fsspec_fs(obj: Any) -> bool:
    return callable(getattr(obj, "_cat_ranges", None)) or (
        callable(getattr(obj, "cat_ranges", None)) and callable(getattr(obj, "cat_file", None))
    )


def _parse_content_range(value: str) -> tuple[tuple[int, int] | None, int | None] | None:
    trimmed = value.strip()
    if not trimmed.startswith("bytes "):
        return None
    rest = trimmed[6:]
    if "/" not in rest:
        return None
    span_part, total_part = rest.split("/", 1)
    total_str = total_part.strip()
    total: int | None
    if total_str == "*":
        total = None
    elif total_str.isdigit():
        total = int(total_str)
    else:
        return None
    span_str = span_part.strip()
    span: tuple[int, int] | None
    if span_str == "*":
        span = None
    else:
        if "-" not in span_str:
            return None
        s_str, e_str = span_str.split("-", 1)
        if not s_str.isdigit() or not e_str.isdigit():
            return None
        start, end = int(s_str), int(e_str)
        if end < start:
            return None
        span = (start, end)
    return span, total


def _backoff_delay(config: RemoteRangeConfig, attempt: int, retry_after: str | None) -> float:
    if retry_after is not None:
        raw = retry_after.strip()
        if raw.isdigit():
            return min(float(int(raw)), config.retry_max_backoff)
    factor = float(1 << min(attempt, 16))
    return min(config.retry_base_backoff * factor, config.retry_max_backoff)


def _validate_exact_length(data: Any, offset: int, expected: int) -> bytes:
    raw = data if isinstance(data, bytes) else bytes(data)
    if len(raw) != expected:
        raise OSError(
            f"short remote range read at offset {offset}: expected {expected} bytes, got {len(raw)}"
        )
    return raw


def _url_origin(url: str) -> tuple[str, str, int]:
    import urllib.parse

    parts = urllib.parse.urlsplit(url)
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").lower()
    port = parts.port if parts.port is not None else (443 if scheme == "https" else 80)
    return scheme, host, port


def _check_identity_encoding(headers: Any, url: str) -> None:
    if headers is None:
        return
    enc = headers.get("Content-Encoding")
    if enc is not None:
        trimmed = enc.strip()
        if trimmed and trimmed.lower() != "identity":
            raise OSError(
                f"unsupported Content-Encoding {trimmed!r} for byte-range resource {url!r}; "
                "expected 'identity'"
            )


class _UrllibRangeSource:
    """Lazy stdlib ``urllib.request`` byte-range backend (zero external TLS dependencies).

    Note: stdlib ``urllib.request`` accepts a single socket timeout, so
    ``config.read_timeout`` applies to both connect and read phases here
    (``config.connect_timeout`` is enforced separately on the pure-Rust ``http://`` path).
    """

    def __init__(self, url: str, config: RemoteRangeConfig) -> None:
        self.url = url
        self.config = config
        self._lock = threading.Lock()
        self.requests = 0
        self.bytes_fetched = 0
        self.total_len = self._probe_len()

    def _build_opener(self) -> Any:
        import urllib.error
        import urllib.parse
        import urllib.request

        initial_origin = _url_origin(self.url)
        follow = self.config.follow_redirects
        max_redirects = self.config.max_redirects

        class _RangeRedirectHandler(urllib.request.HTTPRedirectHandler):
            def __init__(self) -> None:
                super().__init__()
                self._hops = 0

            def http_error_308(
                self,
                req: urllib.request.Request,
                fp: Any,
                code: int,
                msg: str,
                headers: Any,
            ) -> Any:
                return self.http_error_307(req, fp, code, msg, headers)

            def redirect_request(
                self,
                req: urllib.request.Request,
                fp: Any,
                code: int,
                msg: str,
                headers: Any,
                newurl: str,
            ) -> urllib.request.Request | None:
                if not follow:
                    return None
                self._hops += 1
                if self._hops > max_redirects:
                    raise urllib.error.HTTPError(
                        newurl,
                        code,
                        f"exceeded max redirects ({max_redirects})",
                        headers,
                        fp,
                    )
                target_url = urllib.parse.urljoin(req.full_url, newurl)
                target_scheme = _url_scheme(target_url)
                if target_scheme not in ("http", "https"):
                    raise urllib.error.URLError(
                        f"disallowed redirect scheme {target_scheme!r}"
                    )
                new_req = super().redirect_request(req, fp, code, msg, headers, target_url)
                if new_req is None:
                    return None
                if _url_origin(target_url) != initial_origin:
                    new_req.headers = {
                        k: v
                        for k, v in new_req.headers.items()
                        if k.lower() in _SAFE_CROSS_ORIGIN_HEADERS
                    }
                    new_req.unredirected_hdrs = {
                        k: v
                        for k, v in new_req.unredirected_hdrs.items()
                        if k.lower() in _SAFE_CROSS_ORIGIN_HEADERS
                    }
                return new_req

        return urllib.request.build_opener(_RangeRedirectHandler())

    def _request_once(
        self,
        method: str,
        extra_headers: Mapping[str, str] | None = None,
        *,
        max_body_bytes: int,
    ) -> tuple[int, Any, bytes]:
        import urllib.error
        import urllib.request

        hdrs: dict[str, str] = {"Accept-Encoding": "identity"}
        if self.config.headers:
            hdrs.update(self.config.headers)
        if extra_headers:
            hdrs.update(extra_headers)
        req = urllib.request.Request(self.url, headers=hdrs, method=method)
        opener = self._build_opener()
        try:
            with opener.open(req, timeout=self.config.read_timeout) as resp:
                status = int(getattr(resp, "status", resp.getcode()))
                body = b"" if method == "HEAD" else resp.read(max_body_bytes)
                return status, resp.headers, body
        except urllib.error.HTTPError as err:
            try:
                body = b"" if method == "HEAD" else err.read(_MAX_ERROR_BODY_BYTES)
                return int(err.code), err.headers, body
            finally:
                err.close()

    def _execute(
        self,
        method: str,
        extra_headers: Mapping[str, str] | None = None,
        *,
        max_body_bytes: int,
    ) -> tuple[int, Any, bytes]:
        import urllib.error

        attempt = 0
        while True:
            with self._lock:
                self.requests += 1
            try:
                status, headers, body = self._request_once(
                    method, extra_headers, max_body_bytes=max_body_bytes
                )
            except (urllib.error.URLError, TimeoutError, ConnectionResetError):
                if attempt >= self.config.max_retries:
                    raise
                delay = _backoff_delay(self.config, attempt, None)
                if delay > 0:
                    time.sleep(delay)
                attempt += 1
                continue
            if status in _RETRYABLE_HTTP_STATUS and attempt < self.config.max_retries:
                retry_after = headers.get("Retry-After") if headers is not None else None
                delay = _backoff_delay(self.config, attempt, retry_after)
                if delay > 0:
                    time.sleep(delay)
                attempt += 1
                continue
            return status, headers, body

    def _probe_len(self) -> int:
        status, headers, _body = self._execute("HEAD", max_body_bytes=0)
        if 200 <= status < 300 and headers is not None:
            _check_identity_encoding(headers, self.url)
            cl = headers.get("Content-Length")
            if cl is not None and cl.strip().isdigit():
                return int(cl.strip())
        elif status not in (400, 403, 405, 501):
            raise OSError(f"HEAD {self.url!r} failed with HTTP {status}")

        status, headers, body = self._execute("GET", {"Range": "bytes=0-0"}, max_body_bytes=2)
        with self._lock:
            self.bytes_fetched += len(body)
        if status == 206 and headers is not None:
            _check_identity_encoding(headers, self.url)
            parsed = _parse_content_range(headers.get("Content-Range", ""))
            if parsed is None or parsed[1] is None:
                raise OSError(f"HTTP 206 probe for {self.url!r} missing valid total Content-Range")
            return parsed[1]
        if status == 416 and headers is not None:
            parsed = _parse_content_range(headers.get("Content-Range", ""))
            if parsed is not None and parsed[1] == 0:
                return 0
        if status == 200:
            _check_identity_encoding(headers, self.url)
            if len(body) <= 1:
                return len(body)
        raise OSError(f"remote range probe for {self.url!r} failed (HTTP {status}, {len(body)} bytes)")

    def read_range(self, offset: int, length: int) -> bytes:
        if offset < 0 or length < 0 or offset + length > self.total_len:
            raise OSError(f"range {offset}..{offset + length} out of bounds for length {self.total_len}")
        if length == 0:
            return b""
        end_incl = offset + length - 1
        status, headers, body = self._execute(
            "GET",
            {"Range": f"bytes={offset}-{end_incl}"},
            max_body_bytes=length + 1,
        )
        with self._lock:
            self.bytes_fetched += len(body)
        if status == 206:
            _check_identity_encoding(headers, self.url)
            content_range = headers.get("Content-Range") if headers is not None else None
            if not content_range:
                raise OSError(f"missing Content-Range header on HTTP 206 response for {self.url!r}")
            parsed = _parse_content_range(content_range)
            if parsed is None:
                raise OSError(f"invalid Content-Range header for {self.url!r}")
            span, total = parsed
            if span is None:
                raise OSError(
                    f"unsatisfied or missing byte range in Content-Range {content_range!r} for {self.url!r}"
                )
            if span != (offset, end_incl):
                raise OSError(
                    f"Content-Range mismatch for {self.url!r}: expected {offset}-{end_incl}, got {span}"
                )
            if total is not None and total != self.total_len:
                raise OSError(
                    f"remote length changed for {self.url!r}: expected {self.total_len}, got {total}"
                )
            return _validate_exact_length(body, offset, length)
        if status == 200:
            _check_identity_encoding(headers, self.url)
            if offset == 0 and len(body) == length:
                return body
        raise OSError(
            f"HTTP range GET {offset}-{end_incl} for {self.url!r} failed (HTTP {status}, {len(body)} bytes)"
        )

    def read_ranges(self, ranges: Sequence[tuple[int, int]]) -> list[bytes]:
        if len(ranges) <= 1:
            return [self.read_range(off, ln) for off, ln in ranges]
        workers = min(len(ranges), self.config.max_concurrency)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(lambda pair: self.read_range(pair[0], pair[1]), ranges))


def _prepare_http_storage_options(
    cfg: RemoteRangeConfig,
    storage_options: Mapping[str, Any] | None,
) -> tuple[RemoteRangeConfig, Mapping[str, Any] | None]:
    """Merge ``storage_options['headers']`` into ``cfg`` and return remaining keys."""
    if not storage_options:
        return cfg, None
    extra = dict(storage_options)
    opt_headers = extra.pop("headers", None)
    if opt_headers is not None:
        if not isinstance(opt_headers, Mapping):
            raise TypeError(
                "storage_options['headers'] must be a mapping of header names to values"
            )
        merged = dict(cfg.headers or {})
        merged.update({str(k): str(v) for k, v in opt_headers.items()})
        cfg = dataclasses.replace(cfg, headers=merged)
    return cfg, (extra or None)


def _resolve_object_store_or_fsspec(
    url: str,
    storage_options: Mapping[str, Any] | None,
    scheme: str | None,
) -> tuple[str, Any, str]:
    ob_err: Exception | None = None
    try:
        import obstore
    except ImportError:
        obstore = None
    if obstore is not None:
        opts = dict(storage_options or {})
        try:
            return "obstore", obstore.store.from_url(url, **opts), ""
        except Exception as exc:
            ob_err = exc
    try:
        import fsspec
    except ImportError:
        if ob_err is not None:
            raise ob_err
        raise ImportError(
            f"Remote scheme {scheme!r} requires either 'obstore' or 'fsspec' to be installed, "
            "or pass an explicit store/filesystem object."
        ) from None
    opts = dict(storage_options or {})
    try:
        fs, obj_path = fsspec.core.url_to_fs(url, **opts)
    except Exception as fs_err:
        if ob_err is not None:
            raise fs_err from ob_err
        raise
    return "fsspec", fs, str(obj_path)


def _resolve_fsspec_fs_and_path(
    url: str,
    storage_options: Mapping[str, Any] | None,
) -> tuple[Any, str] | None:
    try:
        import fsspec
    except ImportError:
        return None
    opts = dict(storage_options or {})
    fs, path = fsspec.core.url_to_fs(url, **opts)
    return fs, str(path)


def _obstore_sync_size(store: Any, path: str) -> int:
    if callable(getattr(store, "head", None)):
        meta = store.head(path)
    else:
        import obstore

        meta = obstore.head(store, path)
    size = meta["size"] if isinstance(meta, Mapping) else getattr(meta, "size")
    return int(size)


def _obstore_sync_read_range(store: Any, path: str, offset: int, length: int) -> bytes:
    if callable(getattr(store, "get_range", None)):
        buf = store.get_range(path, start=offset, length=length)
    else:
        import obstore

        buf = obstore.get_range(store, path, start=offset, length=length)
    return _validate_exact_length(buf, offset, length)


def _fsspec_sync_size(fs: Any, path: str) -> int:
    info = fs.info(path)
    return int(info["size"])


def _fsspec_sync_read_range(fs: Any, path: str, offset: int, length: int) -> bytes:
    if length == 0:
        return b""
    buf = fs.cat_file(path, start=offset, end=offset + length)
    return _validate_exact_length(buf, offset, length)


def _custom_range_size(obj: Any) -> int:
    for attr in ("total_len", "size", "length"):
        if hasattr(obj, attr):
            val = getattr(obj, attr)
            return int(val() if callable(val) else val)
    if hasattr(obj, "__len__"):
        return int(len(obj))
    raise TypeError(
        "Custom range reader must expose 'total_len', 'size', 'length', or '__len__'"
    )


def _plan_coalesced_groups(
    ranges: Sequence[tuple[int, int]],
    total_len: int,
    config: RemoteRangeConfig,
) -> list[tuple[int, int, list[tuple[int, int, int]]]]:
    from ._netcdfrust_rs import plan_range_coalesce

    return plan_range_coalesce(
        list(ranges),
        total_len,
        max_gap_bytes=config.max_coalesce_gap,
        max_coalesced_bytes=config.max_coalesce_bytes,
        max_concurrency=config.max_concurrency,
    )


@dataclasses.dataclass
class _InFlightSlot:
    event: asyncio.Event = dataclasses.field(default_factory=asyncio.Event)
    status: str = "pending"
    data: bytes = b""
    error: BaseException | None = None


class AsyncRangeAdapter:
    """Async single-flight coalesced byte-range adapter for ``obstore``, ``fsspec``,
    HTTP(S) URLs, or custom async/sync range readers.
    """

    def __init__(
        self,
        total_len: int,
        *,
        fetch_range: Callable[[int, int], Any],
        fetch_ranges: Callable[[Sequence[tuple[int, int]]], Any] | None = None,
        config: RemoteRangeConfig | None = None,
    ) -> None:
        self.total_len = int(total_len)
        self._fetch_range = fetch_range
        self._fetch_ranges = fetch_ranges
        self.config = config or RemoteRangeConfig()
        self._cache: OrderedDict[int, bytes] = OrderedDict()
        self._in_flight: dict[int, _InFlightSlot] = {}
        self._hits = 0
        self._misses = 0
        self._remote_requests = 0
        self._coalesced_groups = 0
        self._bytes_fetched = 0

    @property
    def stats(self) -> dict[str, int]:
        """Return cumulative cache, coalescing, and remote request counters."""
        return {
            "hits": self._hits,
            "misses": self._misses,
            "remote_requests": self._remote_requests,
            "coalesced_groups": self._coalesced_groups,
            "bytes_fetched": self._bytes_fetched,
            "entries": len(self._cache),
        }

    def _block_span(self, block_idx: int) -> tuple[int, int]:
        start = block_idx * self.config.block_size
        length = min(self.config.block_size, max(0, self.total_len - start))
        return start, length

    def _insert_cache(self, block_idx: int, data: bytes) -> None:
        self._cache[block_idx] = data
        self._cache.move_to_end(block_idx)
        while len(self._cache) > self.config.max_blocks:
            self._cache.popitem(last=False)

    async def _fetch_block_batch(self, spans: Sequence[tuple[int, int]]) -> list[bytes]:
        if not spans:
            return []
        if len(spans) == 1:
            start, length = spans[0]
            self._remote_requests += 1
            raw = await self._fetch_range(start, length)
            data = _validate_exact_length(raw, start, length)
            self._bytes_fetched += len(data)
            return [data]

        groups = _plan_coalesced_groups(spans, self.total_len, self.config)
        self._coalesced_groups += len(groups)
        group_spans = [(g_off, g_len) for g_off, g_len, _slices in groups]

        if self._fetch_ranges is not None:
            self._remote_requests += 1
            raw_list = await self._fetch_ranges(group_spans)
            if len(raw_list) != len(group_spans):
                raise OSError(
                    f"batch range reader returned {len(raw_list)} buffers for {len(group_spans)} requests"
                )
            group_bufs = [
                _validate_exact_length(buf, g_off, g_len)
                for (g_off, g_len), buf in zip(group_spans, raw_list, strict=True)
            ]
        else:
            sem = asyncio.Semaphore(self.config.max_concurrency)

            async def _limited(off: int, ln: int) -> bytes:
                async with sem:
                    self._remote_requests += 1
                    raw = await self._fetch_range(off, ln)
                    return _validate_exact_length(raw, off, ln)

            group_bufs = await asyncio.gather(*(_limited(off, ln) for off, ln in group_spans))

        self._bytes_fetched += sum(len(b) for b in group_bufs)
        results: list[bytes | None] = [None] * len(spans)
        for (_g_off, _g_len, slices), buf in zip(groups, group_bufs, strict=True):
            for req_idx, rel_off, ln in slices:
                results[req_idx] = buf[rel_off : rel_off + ln]
        return [b if b is not None else b"" for b in results]

    async def _ensure_blocks(self, block_indices: Sequence[int]) -> dict[int, bytes]:
        resolved: dict[int, bytes] = {}
        remaining = list(dict.fromkeys(block_indices))
        while remaining:
            waiters: dict[int, _InFlightSlot] = {}
            leaders: list[tuple[int, _InFlightSlot]] = []

            for idx in remaining:
                cached = self._cache.get(idx)
                if cached is not None:
                    self._cache.move_to_end(idx)
                    self._hits += 1
                    resolved[idx] = cached
                    continue
                inflight = self._in_flight.get(idx)
                if inflight is not None:
                    waiters[idx] = inflight
                    continue
                self._misses += 1
                slot = _InFlightSlot()
                self._in_flight[idx] = slot
                leaders.append((idx, slot))

            if leaders:
                spans = [self._block_span(idx) for idx, _slot in leaders]
                try:
                    buffers = await self._fetch_block_batch(spans)
                except BaseException as exc:
                    is_cancel = isinstance(exc, asyncio.CancelledError)
                    for idx, slot in leaders:
                        if self._in_flight.get(idx) is slot:
                            self._in_flight.pop(idx, None)
                        slot.status = "cancelled" if is_cancel else "err"
                        slot.error = None if is_cancel else exc
                        slot.event.set()
                    raise
                for (idx, slot), data in zip(leaders, buffers, strict=True):
                    self._insert_cache(idx, data)
                    if self._in_flight.get(idx) is slot:
                        self._in_flight.pop(idx, None)
                    slot.data = data
                    slot.status = "ok"
                    slot.event.set()
                    resolved[idx] = data

            if waiters:
                await asyncio.gather(*(slot.event.wait() for slot in waiters.values()))
                still_needed: list[int] = []
                for idx, slot in waiters.items():
                    if slot.status == "ok":
                        resolved[idx] = slot.data
                    elif slot.status == "err":
                        if slot.error is None:
                            raise RuntimeError(f"in-flight block {idx} failed without an error")
                        raise slot.error
                    else:
                        # Leader was cancelled; re-claim on the next iteration.
                        still_needed.append(idx)
                remaining = still_needed
            else:
                remaining = []

        return resolved

    def _assemble(self, offset: int, length: int, blocks: Mapping[int, bytes]) -> bytes:
        if length == 0:
            return b""
        bs = self.config.block_size
        first = offset // bs
        last = (offset + length - 1) // bs
        if first == last:
            start = offset - first * bs
            return blocks[first][start : start + length]
        out = bytearray(length)
        written = 0
        for idx in range(first, last + 1):
            blk = blocks[idx]
            blk_start = idx * bs
            copy_start = max(offset, blk_start)
            copy_end = min(offset + length, blk_start + len(blk))
            rel = copy_start - blk_start
            n = copy_end - copy_start
            out[written : written + n] = blk[rel : rel + n]
            written += n
        return bytes(out)

    async def read_range(self, offset: int, length: int) -> bytes:
        """Read exact bytes for ``offset..offset + length`` with single-flight caching."""
        if offset < 0 or length < 0 or offset + length > self.total_len:
            raise OSError(f"range {offset}..{offset + length} out of bounds for length {self.total_len}")
        if length == 0:
            return b""
        bs = self.config.block_size
        first = offset // bs
        last = (offset + length - 1) // bs
        blocks = await self._ensure_blocks(range(first, last + 1))
        return self._assemble(offset, length, blocks)

    async def read_ranges(self, ranges: Sequence[tuple[int, int]]) -> list[bytes]:
        """Fetch multiple ranges concurrently with coalescing and single-flight dedup."""
        needed: list[int] = []
        bs = self.config.block_size
        for offset, length in ranges:
            if offset < 0 or length < 0 or offset + length > self.total_len:
                raise OSError(f"range {offset}..{offset + length} out of bounds for length {self.total_len}")
            if length > 0:
                first = offset // bs
                last = (offset + length - 1) // bs
                needed.extend(range(first, last + 1))
        blocks = await self._ensure_blocks(needed)
        return [self._assemble(off, ln, blocks) for off, ln in ranges]

    @classmethod
    async def from_source(
        cls,
        source: Any,
        *,
        path: str | None = None,
        config: RemoteRangeConfig | None = None,
        storage_options: Mapping[str, Any] | None = None,
    ) -> AsyncRangeAdapter:
        """Create an :class:`AsyncRangeAdapter` from an ``obstore`` store, ``fsspec``
        filesystem, HTTP(S)/object-store URL, or custom range-reader object.
        """
        cfg = config or RemoteRangeConfig()
        if _is_obstore_async(source):
            obj_path = "" if path is None else path
            return await cls._from_obstore(source, obj_path, cfg)
        if _is_fsspec_fs(source):
            if path is None:
                raise ValueError("path is required when passing an fsspec filesystem object")
            return await cls._from_fsspec(source, path, cfg)
        if isinstance(source, str) and is_remote_url(source):
            scheme = _url_scheme(source)
            if scheme in ("http", "https"):
                eff_cfg, extra_opts = _prepare_http_storage_options(cfg, storage_options)
                if extra_opts is not None:
                    fs_opts = dict(extra_opts)
                    if eff_cfg.headers:
                        fs_opts.setdefault("headers", dict(eff_cfg.headers))
                    fs_pair = _resolve_fsspec_fs_and_path(source, fs_opts)
                    if fs_pair is None:
                        raise ImportError(
                            f"HTTP(S) storage_options keys {sorted(extra_opts)!r} require 'fsspec' to be installed."
                        )
                    return await cls._from_fsspec(fs_pair[0], fs_pair[1], eff_cfg)
                urllib_src = await asyncio.to_thread(_UrllibRangeSource, source, eff_cfg)

                async def _fetch_one(off: int, ln: int) -> bytes:
                    return await asyncio.to_thread(urllib_src.read_range, off, ln)

                async def _fetch_many(spans: Sequence[tuple[int, int]]) -> list[bytes]:
                    return await asyncio.to_thread(urllib_src.read_ranges, spans)

                return cls(
                    urllib_src.total_len,
                    fetch_range=_fetch_one,
                    fetch_ranges=_fetch_many,
                    config=eff_cfg,
                )
            backend, store_obj, obj_path = _resolve_object_store_or_fsspec(
                source, storage_options, scheme
            )
            if backend == "obstore":
                return await cls._from_obstore(store_obj, obj_path, cfg)
            return await cls._from_fsspec(store_obj, obj_path, cfg)
        if is_range_reader_obj(source):
            total_len = _custom_range_size(source)

            async def _fetch_custom(off: int, ln: int) -> bytes:
                res = source.read_range(off, ln)
                if inspect.isawaitable(res):
                    return await res
                return res

            return cls(total_len, fetch_range=_fetch_custom, config=cfg)
        raise TypeError(f"Unsupported async remote source: {type(source)!r}")

    @classmethod
    async def _from_obstore(
        cls,
        store: Any,
        obj_path: str,
        cfg: RemoteRangeConfig,
    ) -> AsyncRangeAdapter:
        if callable(getattr(store, "head_async", None)):
            meta = await store.head_async(obj_path)
        else:
            import obstore

            meta = await obstore.head_async(store, obj_path)
        size = int(meta["size"] if isinstance(meta, Mapping) else getattr(meta, "size"))

        async def _get_one(off: int, ln: int) -> bytes:
            if callable(getattr(store, "get_range_async", None)):
                raw = await store.get_range_async(obj_path, start=off, length=ln)
            else:
                import obstore

                raw = await obstore.get_range_async(store, obj_path, start=off, length=ln)
            return _validate_exact_length(raw, off, ln)

        has_batch = callable(getattr(store, "get_ranges_async", None)) or _is_real_obstore(store)
        if has_batch:
            async def _get_many(spans: Sequence[tuple[int, int]]) -> list[bytes]:
                starts = [off for off, _ln in spans]
                lengths = [ln for _off, ln in spans]
                if callable(getattr(store, "get_ranges_async", None)):
                    raw_list = await store.get_ranges_async(obj_path, starts=starts, lengths=lengths)
                else:
                    import obstore

                    raw_list = await obstore.get_ranges_async(
                        store, obj_path, starts=starts, lengths=lengths
                    )
                return [
                    _validate_exact_length(buf, off, ln)
                    for (off, ln), buf in zip(spans, raw_list, strict=True)
                ]

            return cls(size, fetch_range=_get_one, fetch_ranges=_get_many, config=cfg)

        return cls(size, fetch_range=_get_one, fetch_ranges=None, config=cfg)

    @classmethod
    async def _from_fsspec(
        cls,
        fs: Any,
        obj_path: str,
        cfg: RemoteRangeConfig,
    ) -> AsyncRangeAdapter:
        if callable(getattr(fs, "_info", None)):
            info = await fs._info(obj_path)
        else:
            info = await asyncio.to_thread(fs.info, obj_path)
        size = int(info["size"])

        async def _get_one(off: int, ln: int) -> bytes:
            if callable(getattr(fs, "_cat_file", None)):
                raw = await fs._cat_file(obj_path, start=off, end=off + ln)
            else:
                raw = await asyncio.to_thread(fs.cat_file, obj_path, start=off, end=off + ln)
            return _validate_exact_length(raw, off, ln)

        async def _get_many(spans: Sequence[tuple[int, int]]) -> list[bytes]:
            paths = [obj_path] * len(spans)
            starts = [off for off, _ln in spans]
            ends = [off + ln for off, ln in spans]
            if callable(getattr(fs, "_cat_ranges", None)):
                raw_list = await fs._cat_ranges(paths, starts, ends)
            else:
                raw_list = await asyncio.to_thread(fs.cat_ranges, paths, starts, ends)
            return [
                _validate_exact_length(buf, off, ln)
                for (off, ln), buf in zip(spans, raw_list, strict=True)
            ]

        return cls(size, fetch_range=_get_one, fetch_ranges=_get_many, config=cfg)


def _open_from_callable_reader(
    total_len: int,
    reader: Callable[[int, int], bytes],
    *,
    cfg: RemoteRangeConfig,
    chunk_cache_bytes: int,
    chunk_cache_slots: int,
    lossy_metadata: bool,
    max_read_bytes: int | None,
    num_threads: int | None,
    chunk_cache_preemption: float | None,
    member: str | None,
    max_archive_bytes: int | None,
    max_chunk_bytes: int | None = None,
    max_object_header_bytes: int | None = None,
    max_metadata_cache_bytes: int | None = None,
    evict_on_close: bool = False,
    allow_external_files: bool = False,
    allow_external_links: bool = False,
    external_base_dir: str | None = None,
    phony_dims: str | None = None,
    filter_registry: Any = None,
) -> Any:
    from ._netcdfrust_rs import NcFileHandle

    return NcFileHandle.from_range_reader(
        total_len,
        reader,
        chunk_cache_bytes=chunk_cache_bytes,
        chunk_cache_slots=chunk_cache_slots,
        lossy_metadata=lossy_metadata,
        max_read_bytes=max_read_bytes,
        num_threads=num_threads,
        chunk_cache_preemption=chunk_cache_preemption,
        block_size=cfg.block_size,
        max_blocks=cfg.max_blocks,
        member=member,
        max_archive_bytes=max_archive_bytes,
        max_chunk_bytes=max_chunk_bytes,
        max_object_header_bytes=max_object_header_bytes,
        max_metadata_cache_bytes=max_metadata_cache_bytes,
        evict_on_close=evict_on_close,
        allow_external_files=allow_external_files,
        allow_external_links=allow_external_links,
        external_base_dir=external_base_dir,
        phony_dims=phony_dims,
        filter_registry=filter_registry,
    )


def open_remote(
    source: Any,
    *,
    path: str | None = None,
    config: RemoteRangeConfig | None = None,
    storage_options: Mapping[str, Any] | None = None,
    chunk_cache_bytes: int = _DEFAULT_CHUNK_CACHE_BYTES,
    chunk_cache_slots: int = 521,
    lossy_metadata: bool = False,
    max_read_bytes: int | None = None,
    num_threads: int | None = None,
    chunk_cache_preemption: float | None = None,
    member: str | None = None,
    max_archive_bytes: int | None = None,
    max_chunk_bytes: int | None = None,
    max_object_header_bytes: int | None = None,
    max_metadata_cache_bytes: int | None = None,
    evict_on_close: bool = False,
    allow_external_files: bool = False,
    allow_external_links: bool = False,
    external_base_dir: str | None = None,
    phony_dims: str | None = None,
    filter_registry: Any = None,
) -> Any:
    """Open a remote URL, ``obstore`` store, ``fsspec`` filesystem, or custom
    ``read_range`` object as a range-backed ``NcFileHandle``.

    Plain ``http://`` URLs without extra non-header ``storage_options`` route
    directly to the pure-Rust ``NcFileHandle.open_http`` client (zero GIL
    overhead during concurrent chunk fetches and decompression).
    """
    from ._netcdfrust_rs import NcFileHandle

    cfg = config or RemoteRangeConfig()
    safety_kwargs: dict[str, Any] = {
        "max_chunk_bytes": max_chunk_bytes,
        "max_object_header_bytes": max_object_header_bytes,
        "max_metadata_cache_bytes": max_metadata_cache_bytes,
        "evict_on_close": evict_on_close,
        "allow_external_files": allow_external_files,
        "allow_external_links": allow_external_links,
        "external_base_dir": external_base_dir,
        "phony_dims": phony_dims,
        "filter_registry": filter_registry,
    }

    def _open_cb(total_len: int, reader: Callable[[int, int], bytes]) -> Any:
        return _open_from_callable_reader(
            total_len,
            reader,
            cfg=cfg,
            chunk_cache_bytes=chunk_cache_bytes,
            chunk_cache_slots=chunk_cache_slots,
            lossy_metadata=lossy_metadata,
            max_read_bytes=max_read_bytes,
            num_threads=num_threads,
            chunk_cache_preemption=chunk_cache_preemption,
            member=member,
            max_archive_bytes=max_archive_bytes,
            **safety_kwargs,
        )

    if isinstance(source, str) and is_remote_url(source):
        if is_nczarr_mode_uri(source):
            return open_nczarr(
                source,
                config=cfg,
                max_chunk_bytes=max_chunk_bytes,
                max_metadata_cache_bytes=max_metadata_cache_bytes,
                max_archive_bytes=max_archive_bytes,
                num_threads=num_threads,
            )
        if is_dap_url(source):
            return open_dap(
                source,
                config=cfg,
                storage_options=storage_options,
                max_read_bytes=max_read_bytes,
            )
        scheme = _url_scheme(source)
        if scheme in ("http", "https"):
            cfg, extra_opts = _prepare_http_storage_options(cfg, storage_options)
            headers_list = list(cfg.headers.items()) if cfg.headers else None
            if extra_opts is not None:
                fs_opts = dict(extra_opts)
                if cfg.headers:
                    fs_opts.setdefault("headers", dict(cfg.headers))
                fs_pair = _resolve_fsspec_fs_and_path(source, fs_opts)
                if fs_pair is None:
                    raise ImportError(
                        f"HTTP(S) storage_options keys {sorted(extra_opts)!r} require 'fsspec' to be installed."
                    )
                fs, obj_path = fs_pair
                return _open_cb(
                    _fsspec_sync_size(fs, obj_path),
                    lambda off, ln: _fsspec_sync_read_range(fs, obj_path, off, ln),
                )
            if scheme == "http":
                return NcFileHandle.open_http(
                    source,
                    chunk_cache_bytes=chunk_cache_bytes,
                    chunk_cache_slots=chunk_cache_slots,
                    lossy_metadata=lossy_metadata,
                    max_read_bytes=max_read_bytes,
                    num_threads=num_threads,
                    chunk_cache_preemption=chunk_cache_preemption,
                    block_size=cfg.block_size,
                    max_blocks=cfg.max_blocks,
                    max_concurrency=cfg.max_concurrency,
                    max_coalesce_gap=cfg.max_coalesce_gap,
                    max_coalesce_bytes=cfg.max_coalesce_bytes,
                    connect_timeout_s=cfg.connect_timeout,
                    read_timeout_s=cfg.read_timeout,
                    max_retries=cfg.max_retries,
                    retry_base_backoff_s=cfg.retry_base_backoff,
                    retry_max_backoff_s=cfg.retry_max_backoff,
                    headers=headers_list,
                    follow_redirects=cfg.follow_redirects,
                    max_redirects=cfg.max_redirects,
                    member=member,
                    max_archive_bytes=max_archive_bytes,
                    **safety_kwargs,
                )
            urllib_src = _UrllibRangeSource(source, cfg)
            return _open_cb(urllib_src.total_len, urllib_src.read_range)
        backend, store_obj, obj_path = _resolve_object_store_or_fsspec(
            source, storage_options, scheme
        )
        if backend == "obstore":
            return _open_cb(
                _obstore_sync_size(store_obj, obj_path),
                lambda off, ln: _obstore_sync_read_range(store_obj, obj_path, off, ln),
            )
        return _open_cb(
            _fsspec_sync_size(store_obj, obj_path),
            lambda off, ln: _fsspec_sync_read_range(store_obj, obj_path, off, ln),
        )

    if _is_obstore_sync(source):
        obj_path = "" if path is None else path
        return _open_cb(
            _obstore_sync_size(source, obj_path),
            lambda off, ln: _obstore_sync_read_range(source, obj_path, off, ln),
        )

    if _is_fsspec_fs(source):
        if path is None:
            raise ValueError("path is required when passing an fsspec filesystem object")
        return _open_cb(
            _fsspec_sync_size(source, path),
            lambda off, ln: _fsspec_sync_read_range(source, path, off, ln),
        )

    if is_range_reader_obj(source):
        return _open_cb(
            _custom_range_size(source),
            lambda off, ln: _validate_exact_length(source.read_range(off, ln), off, ln),
        )

    raise TypeError(f"Unsupported remote NetCDF source type: {type(source)!r}")


async def open_async(
    source: Any,
    *,
    path: str | None = None,
    group: str | None = None,
    config: RemoteRangeConfig | None = None,
    storage_options: Mapping[str, Any] | None = None,
    chunk_cache_bytes: int = _DEFAULT_CHUNK_CACHE_BYTES,
    chunk_cache_slots: int = 521,
    lossy_metadata: bool = False,
    max_read_bytes: int | None = None,
    num_threads: int | None = None,
    chunk_cache_preemption: float | None = None,
    member: str | None = None,
    max_archive_bytes: int | None = None,
    max_chunk_bytes: int | None = None,
    max_object_header_bytes: int | None = None,
    max_metadata_cache_bytes: int | None = None,
    evict_on_close: bool = False,
    allow_external_files: bool = False,
    allow_external_links: bool = False,
    external_base_dir: str | None = None,
    phony_dims: str | None = None,
    filter_registry: Any = None,
) -> Any:
    """Asynchronously open a remote NetCDF dataset without blocking the event loop.

    Plain ``http://`` URLs route through pure-Rust ``NcFileHandle.open_http`` inside
    a worker thread; ``https://``, ``obstore``, ``fsspec``, and custom async range
    sources route through :class:`AsyncRangeAdapter` with single-flight block
    caching and coalesced batch range reads. When reading variables from an
    event-loop thread over an ``AsyncRangeAdapter``-backed dataset, use
    ``await ds.read_variable_async(name)`` (or ``asyncio.to_thread``) so the
    running loop stays free to service awaited remote fetches.
    """
    from .dataset import NetcdfDataset

    cfg = config or RemoteRangeConfig()
    safety_kwargs: dict[str, Any] = {
        "max_chunk_bytes": max_chunk_bytes,
        "max_object_header_bytes": max_object_header_bytes,
        "max_metadata_cache_bytes": max_metadata_cache_bytes,
        "evict_on_close": evict_on_close,
        "allow_external_files": allow_external_files,
        "allow_external_links": allow_external_links,
        "external_base_dir": external_base_dir,
        "phony_dims": phony_dims,
        "filter_registry": filter_registry,
    }
    if isinstance(source, str) and _url_scheme(source) == "http":
        eff_cfg, extra_opts = _prepare_http_storage_options(cfg, storage_options)
        if extra_opts is None:
            handle = await asyncio.to_thread(
                open_remote,
                source,
                path=path,
                config=eff_cfg,
                storage_options=None,
                chunk_cache_bytes=chunk_cache_bytes,
                chunk_cache_slots=chunk_cache_slots,
                lossy_metadata=lossy_metadata,
                max_read_bytes=max_read_bytes,
                num_threads=num_threads,
                chunk_cache_preemption=chunk_cache_preemption,
                member=member,
                max_archive_bytes=max_archive_bytes,
                **safety_kwargs,
            )
            return await asyncio.to_thread(
                NetcdfDataset._from_handle, handle, source_path=None, group=group
            )

    loop = asyncio.get_running_loop()
    adapter = (
        source
        if isinstance(source, AsyncRangeAdapter)
        else await AsyncRangeAdapter.from_source(
            source, path=path, config=cfg, storage_options=storage_options
        )
    )

    def _sync_bridge(off: int, ln: int) -> bytes:
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            raise RuntimeError(
                "Cannot block the active event loop during a synchronous remote read; "
                "use 'await ds.read_variable_async(name)' or run inside asyncio.to_thread(...)."
            )
        fut = asyncio.run_coroutine_threadsafe(adapter.read_range(off, ln), loop)
        return fut.result(timeout=cfg.read_timeout * max(2, cfg.max_retries + 1))

    handle = await asyncio.to_thread(
        _open_from_callable_reader,
        adapter.total_len,
        _sync_bridge,
        cfg=cfg,
        chunk_cache_bytes=chunk_cache_bytes,
        chunk_cache_slots=chunk_cache_slots,
        lossy_metadata=lossy_metadata,
        max_read_bytes=max_read_bytes,
        num_threads=num_threads,
        chunk_cache_preemption=chunk_cache_preemption,
        member=member,
        max_archive_bytes=max_archive_bytes,
        **safety_kwargs,
    )
    ds = await asyncio.to_thread(
        NetcdfDataset._from_handle, handle, source_path=None, group=group
    )
    ds._remote_adapter = adapter
    return ds


def to_virtual_references(
    path: str | os.PathLike[str],
    *,
    url: str | None = None,
    format: str = "kerchunk",
) -> dict[str, Any]:
    """Export zero-payload-read Kerchunk v1 / VirtualiZarr byte-range references."""
    from .manifest import to_kerchunk_refs

    fmt = format.strip().lower()
    if fmt not in {"kerchunk", "kerchunk-v1", "virtualizarr"}:
        raise ValueError(
            f"unsupported virtual reference format {format!r}; expected 'kerchunk' or 'virtualizarr'"
        )
    return to_kerchunk_refs(path, url=url, include_attrs=True)


def to_virtual_references_json(
    path: str | os.PathLike[str],
    *,
    url: str | None = None,
    format: str = "kerchunk",
    indent: int | None = None,
) -> str:
    """Export zero-payload-read Kerchunk v1 / VirtualiZarr references as JSON text."""
    import json

    refs = to_virtual_references(path, url=url, format=format)
    return json.dumps(refs, indent=indent)


__all__ = [
    "AsyncRangeAdapter",
    "REMOTE_SCHEMES",
    "RemoteRangeConfig",
    "_is_dask_array",
    "dap_version_hint",
    "is_dap_url",
    "is_nczarr_mode_uri",
    "is_nczarr_uri_or_path",
    "is_nczarr_write_target",
    "is_range_reader_obj",
    "is_remote_url",
    "open_async",
    "open_dap",
    "open_nczarr",
    "open_remote",
    "to_virtual_references",
    "to_virtual_references_json",
]
