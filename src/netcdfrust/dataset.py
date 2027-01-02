"""Shared slice normalization and lightweight Python Dataset wrapper."""

from __future__ import annotations

import importlib
import io
import os
import sys
from collections.abc import Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .write import to_netcdf

import numpy as np

from ._formats import SUPPORTED_EXTENSIONS as _NETCDF_FAST_EXTS
from ._netcdfrust_rs import (
    NcFileHandle,
    clamp_open_limits,
    filter_name,
    probe_system_memory,
    supported_filters,
)
from .budget import (
    PlannerPolicy,
    active_max_mem,
    active_num_threads,
    coerce_planner_policy,
    get_resource_budget,
    parse_memory_size_bytes,
    resolve_budget_value,
)

DEFAULT_CHUNK_CACHE_BYTES = 64 * 1024 * 1024
_DEFAULT_CHUNK_CAP_BYTES = 256 * 1024 * 1024
_DEFAULT_READ_CAP_U64 = (1 << 64) - 1

_DATA_MODEL_MAP: dict[str, str] = {
    "CLASSIC": "NETCDF3_CLASSIC",
    "OFFSET64": "NETCDF3_64BIT_OFFSET",
    "CDF5": "NETCDF3_64BIT_DATA",
    "NETCDF4": "NETCDF4",
    "NETCDF4_CLASSIC": "NETCDF4_CLASSIC",
    "HDF4": "NETCDF4",
}

_DISK_FORMAT_MAP: dict[str, str] = {
    "CLASSIC": "NETCDF3",
    "OFFSET64": "NETCDF3",
    "CDF5": "NETCDF3",
    "NETCDF4": "HDF5",
    "NETCDF4_CLASSIC": "HDF5",
    "HDF4": "HDF4",
}

_VALID_PHONY_DIMS = frozenset({"sort", "access"})


def data_model_from_format(fmt: str) -> str:
    """Map internal Rust format tag to the canonical ``netCDF4`` ``data_model`` name."""
    return _DATA_MODEL_MAP.get(fmt, fmt)


def disk_format_from_format(fmt: str) -> str:
    """Map internal Rust format tag to ``netCDF4`` ``disk_format`` (``HDF4``, ``HDF5``, ``NETCDF3``)."""
    return _DISK_FORMAT_MAP.get(fmt, fmt)


def normalize_phony_dims(phony_dims: str | None) -> str | None:
    """Validate and normalize ``phony_dims`` (``None``, ``"sort"``, or ``"access"``)."""
    if phony_dims is None:
        return None
    if not isinstance(phony_dims, str):
        raise ValueError(f"phony_dims must be None, 'sort', or 'access'; got {type(phony_dims).__name__}")
    norm = phony_dims.strip().lower()
    if norm not in _VALID_PHONY_DIMS:
        raise ValueError(f"phony_dims must be None, 'sort', or 'access'; got {phony_dims!r}")
    return norm


_SUPPORTED_NUMPY_DTYPES = frozenset(
    {"b1", "i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", "f4", "f8", "S1", "object"}
)
_DTYPE_CACHE: dict[str, np.dtype[Any]] = {t: np.dtype(t) for t in _SUPPORTED_NUMPY_DTYPES}
_NCZARR_FAST_SUFFIXES = (".zarr", ".nczarr", ".zarr.zip", ".nczarr.zip", ".zip")


def _may_be_remote_or_nczarr(path_str: str) -> bool:
    """Fast local-path screen avoiding importing ``netcdfrust.remote`` (and ``asyncio``)."""
    if "://" in path_str or "#" in path_str:
        return True
    lower = path_str.lower()
    if lower.endswith(_NCZARR_FAST_SUFFIXES):
        return True
    _, ext = os.path.splitext(lower)
    if ext in _NETCDF_FAST_EXTS:
        return False
    return os.path.isdir(path_str)


def dtype_from_tag(tag: str) -> np.dtype[Any]:
    """Convert internal netcdf-rust type tag to a NumPy dtype."""
    cached = _DTYPE_CACHE.get(tag)
    if cached is not None:
        return cached
    if len(tag) >= 2 and (
        (tag.startswith(("|S", "<U", ">U")) and tag[2:].isdigit())
        or (tag[0] in ("S", "U") and tag[1:].isdigit())
    ):
        dt = np.dtype(tag)
        _DTYPE_CACHE[tag] = dt
        return dt
    raise TypeError(f"Unsupported NetCDF variable dtype for array conversion: {tag!r}")


def resolve_dtype_from_tag(
    tag: str,
    *,
    complex_kind: str | None = None,
    decode_complex: bool = True,
) -> np.dtype[Any]:
    """Resolve NumPy dtype from internal tag, honoring ``complex_kind`` when decoded."""
    if decode_complex and complex_kind == "c64":
        return np.dtype(np.complex64)
    if decode_complex and complex_kind == "c128":
        return np.dtype(np.complex128)
    return dtype_from_tag(tag)


def _resolve_open_options_with_limits(
    *,
    chunk_cache_bytes: int = DEFAULT_CHUNK_CACHE_BYTES,
    chunk_cache_slots: int = 521,
    lossy_metadata: bool = False,
    max_read_bytes: int | None = None,
    num_threads: int | None = None,
    session: Any = None,
) -> tuple[int, int, bool, int | None, int | None, int | None, int | None]:
    """Resolve open options with active ``PlannedSession`` / ``resource_budget`` clamping."""
    if chunk_cache_bytes < 0:
        raise ValueError(f"chunk_cache_bytes must be non-negative, got {chunk_cache_bytes}")
    if chunk_cache_slots < 0:
        raise ValueError(f"chunk_cache_slots must be non-negative, got {chunk_cache_slots}")
    if max_read_bytes is not None and max_read_bytes < 0:
        raise ValueError(f"max_read_bytes must be non-negative, got {max_read_bytes}")

    active_sess = session
    if active_sess is None:
        sess_mod = sys.modules.get("netcdfrust.session")
        if sess_mod is not None:
            active_sess = sess_mod.get_active_session()

    eff_threads = active_num_threads(num_threads)
    if eff_threads is None and active_sess is not None:
        eff_threads = active_sess.num_threads
    eff_max_mem = active_max_mem()
    eff_cache = chunk_cache_bytes
    eff_max_read = max_read_bytes
    lim_chunk: int | None = None
    lim_hdr: int | None = None
    default_chunk_cap = max(_DEFAULT_CHUNK_CAP_BYTES, chunk_cache_bytes)

    if active_sess is not None:
        sess_limits = active_sess.open_limits(
            default_read_cap=_DEFAULT_READ_CAP_U64,
            default_chunk_cap=default_chunk_cap,
        )
        clamped_read = int(sess_limits["max_read_bytes"])
        clamped_chunk = int(sess_limits["max_chunk_bytes"])
        if "max_object_header_bytes" in sess_limits:
            lim_hdr = int(sess_limits["max_object_header_bytes"])

        tel = active_sess.telemetry() if callable(getattr(active_sess, "telemetry", None)) else {}
        sess_avail = int(tel.get("available_bytes", 0) or 0)
        ledger_reserved = int(tel.get("ledger_reserved_bytes", 0) or 0)
        sess_budget_bytes = int(tel.get("budget_bytes", 0) or 0)
        sess_budget = getattr(active_sess, "budget", None)
        sess_policy = getattr(sess_budget, "policy", None) if sess_budget is not None else None
        policy_dict = sess_policy.to_dict() if sess_policy is not None else None
        ultra_ceiling = (
            int(policy_dict["ultra_low_ram_ceiling_bytes"])
            if (policy_dict is not None and "ultra_low_ram_ceiling_bytes" in policy_dict)
            else PlannerPolicy().ultra_low_ram_ceiling_bytes
        )
        clamp_low_ram = bool(getattr(sess_budget, "clamp_low_ram", False))
        sess_max_mem = active_sess.max_mem_bytes
        nested_tighter = eff_max_mem is not None and (sess_max_mem is None or eff_max_mem < sess_max_mem)
        low_ram_tight = clamp_low_ram and 0 < sess_avail <= ultra_ceiling and sess_budget_bytes > 0
        if ledger_reserved > 0 or low_ram_tight or nested_tighter:
            eff_avail = max(1, sess_avail - ledger_reserved) if sess_avail > 0 else 1
            if low_ram_tight:
                eff_avail = min(eff_avail, sess_budget_bytes)
            extra = clamp_open_limits(
                eff_avail,
                explicit_max_mem=eff_max_mem,
                default_read_cap=_DEFAULT_READ_CAP_U64,
                default_chunk_cap=default_chunk_cap,
                policy=policy_dict,
            )
            clamped_read = min(clamped_read, int(extra["max_read_bytes"]))
            clamped_chunk = min(clamped_chunk, int(extra["max_chunk_bytes"]))
            if "max_object_header_bytes" in extra:
                extra_hdr = int(extra["max_object_header_bytes"])
                lim_hdr = extra_hdr if lim_hdr is None else min(lim_hdr, extra_hdr)

        eff_max_read = clamped_read if eff_max_read is None else min(eff_max_read, clamped_read)
        eff_cache = min(eff_cache, clamped_chunk)
        lim_chunk = clamped_chunk
    elif eff_max_mem is not None:
        budget = get_resource_budget()
        policy = budget.policy.to_dict() if (budget is not None and budget.policy is not None) else None
        avail = int(probe_system_memory()["available_bytes"])
        limits = clamp_open_limits(
            avail,
            explicit_max_mem=eff_max_mem,
            default_read_cap=_DEFAULT_READ_CAP_U64,
            default_chunk_cap=max(1, chunk_cache_bytes),
            policy=policy,
        )
        clamped_read = int(limits["max_read_bytes"])
        clamped_chunk = int(limits["max_chunk_bytes"])
        eff_max_read = clamped_read if eff_max_read is None else min(eff_max_read, clamped_read)
        eff_cache = min(eff_cache, clamped_chunk)

    return eff_cache, chunk_cache_slots, lossy_metadata, eff_max_read, eff_threads, lim_chunk, lim_hdr


def resolve_open_options(
    *,
    chunk_cache_bytes: int = DEFAULT_CHUNK_CACHE_BYTES,
    chunk_cache_slots: int = 521,
    lossy_metadata: bool = False,
    max_read_bytes: int | None = None,
    num_threads: int | None = None,
    session: Any = None,
) -> tuple[int, int, bool, int | None, int | None]:
    """Resolve open options with active ``resource_budget`` / ``PlannedSession`` clamping."""
    eff_cache, eff_slots, eff_lossy, eff_max_read, eff_threads, _lim_c, _lim_h = (
        _resolve_open_options_with_limits(
            chunk_cache_bytes=chunk_cache_bytes,
            chunk_cache_slots=chunk_cache_slots,
            lossy_metadata=lossy_metadata,
            max_read_bytes=max_read_bytes,
            num_threads=num_threads,
            session=session,
        )
    )
    return eff_cache, eff_slots, eff_lossy, eff_max_read, eff_threads


_VALID_STORAGE_MODES = frozenset({"auto", "file", "mmap", "block_cache"})


def _validate_optional_non_negative_int(value: int | None, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return int(value)


def _freeze_mapping_key(value: Any) -> Any:
    """Convert nested mappings/sequences into canonical hashable keys for caches."""
    if isinstance(value, Mapping):
        return tuple(sorted((str(k), _freeze_mapping_key(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_mapping_key(v) for v in value)
    if isinstance(value, set):
        return tuple(sorted((_freeze_mapping_key(v) for v in value), key=repr))
    return value


def _resolve_io_and_policy(
    io_concurrency: int | None = None,
    io_prefetch_bytes: int | float | str | None = None,
    policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
    *,
    active_budget: Any = None,
) -> tuple[int | None, int | None, dict[str, Any] | None]:
    """Resolve ``io_concurrency``, ``io_prefetch_bytes``, and ``policy`` against active budget."""
    if active_budget is None:
        active_budget = get_resource_budget()
    eff_io_conc = resolve_budget_value(io_concurrency, active_budget, "io_concurrency")
    raw_io_prefetch = resolve_budget_value(io_prefetch_bytes, active_budget, "io_prefetch_bytes")
    eff_io_prefetch = (
        parse_memory_size_bytes(raw_io_prefetch, name="io_prefetch_bytes")
        if raw_io_prefetch is not None
        else None
    )
    eff_policy_obj = (
        coerce_planner_policy(policy)
        if policy is not None
        else (active_budget.policy if active_budget is not None else None)
    )
    eff_policy = eff_policy_obj.to_dict() if eff_policy_obj is not None else None
    return eff_io_conc, eff_io_prefetch, eff_policy


def _resolve_mf_open_kwargs(
    *,
    chunk_cache_bytes: int = DEFAULT_CHUNK_CACHE_BYTES,
    chunk_cache_slots: int = 521,
    lossy_metadata: bool = False,
    max_open_files: int | None = None,
    max_read_bytes: int | None = None,
    num_threads: int | None = None,
    storage_mode: str = "auto",
    chunk_cache_preemption: float | None = None,
    session: Any = None,
    outer_workers: int | None = None,
    scan_io_cap: int | None = None,
    io_concurrency: int | None = None,
    io_prefetch_bytes: int | float | str | None = None,
    rlimit_nofile: int | None = None,
    policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
    max_chunk_bytes: int | None = None,
    max_object_header_bytes: int | None = None,
    max_metadata_cache_bytes: int | None = None,
    collect_manifests: bool = True,
    security: Any = None,
    config: Any = None,
    storage_options: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], Any, Any, int | None]:
    """Resolve picklable ``MfNcStore.open`` kwargs honoring session, budget, policy, and safety caps."""
    from .session import _detect_explicit_outer_dask_workers, get_active_session, probe_rlimit_nofile

    active_sess = session if session is not None else get_active_session()
    eff_cache, eff_slots, eff_lossy, eff_max_read, eff_threads, lim_chunk, lim_hdr = (
        _resolve_open_options_with_limits(
            chunk_cache_bytes=chunk_cache_bytes,
            chunk_cache_slots=chunk_cache_slots,
            lossy_metadata=lossy_metadata,
            max_read_bytes=max_read_bytes,
            num_threads=num_threads,
            session=active_sess,
        )
    )
    eff_mode, eff_w0 = _normalize_storage_and_preemption(storage_mode, chunk_cache_preemption)
    eff_max_chunk = _validate_optional_non_negative_int(max_chunk_bytes, "max_chunk_bytes")
    eff_max_hdr = _validate_optional_non_negative_int(max_object_header_bytes, "max_object_header_bytes")
    if lim_chunk is not None:
        eff_max_chunk = lim_chunk if eff_max_chunk is None else min(eff_max_chunk, lim_chunk)
    if lim_hdr is not None:
        eff_max_hdr = lim_hdr if eff_max_hdr is None else min(eff_max_hdr, lim_hdr)
    eff_max_meta = _validate_optional_non_negative_int(max_metadata_cache_bytes, "max_metadata_cache_bytes")
    active_budget = get_resource_budget()
    eff_max_mem = active_max_mem()
    eff_outer = outer_workers if outer_workers is not None else _detect_explicit_outer_dask_workers()
    eff_rlimit = rlimit_nofile if rlimit_nofile is not None else probe_rlimit_nofile()
    eff_io_conc, eff_io_prefetch, eff_policy = _resolve_io_and_policy(
        io_concurrency,
        io_prefetch_bytes,
        policy,
        active_budget=active_budget,
    )
    open_kwargs: dict[str, Any] = {
        "chunk_cache_bytes": eff_cache,
        "chunk_cache_slots": eff_slots,
        "lossy_metadata": eff_lossy,
        "max_open_files": max_open_files,
        "max_read_bytes": eff_max_read,
        "num_threads": eff_threads,
        "storage_mode": eff_mode,
        "chunk_cache_preemption": eff_w0,
        "outer_workers": eff_outer,
        "scan_io_cap": scan_io_cap,
        "io_concurrency": eff_io_conc,
        "io_prefetch_bytes": eff_io_prefetch,
        "rlimit_nofile": eff_rlimit,
        "max_mem_bytes": eff_max_mem,
        "policy": eff_policy,
        "collect_manifests": collect_manifests,
        "max_chunk_bytes": eff_max_chunk,
        "max_object_header_bytes": eff_max_hdr,
        "max_metadata_cache_bytes": eff_max_meta,
        "security": security,
    }
    if config is not None:
        from .remote import _serialize_remote_config

        open_kwargs["remote_config"] = _serialize_remote_config(config)
    if storage_options is not None:
        open_kwargs["storage_options"] = dict(storage_options)
    return open_kwargs, active_sess, active_budget, eff_max_mem


def _normalize_storage_and_preemption(
    storage_mode: str = "auto",
    chunk_cache_preemption: float | None = None,
) -> tuple[str, float | None]:
    norm_mode = storage_mode.strip().lower().replace("-", "_")
    if norm_mode == "blockcache":
        norm_mode = "block_cache"
    if norm_mode not in _VALID_STORAGE_MODES:
        raise ValueError(
            f"storage_mode must be one of 'auto', 'file', 'mmap', or 'block_cache'; got {storage_mode!r}"
        )
    if chunk_cache_preemption is not None:
        if isinstance(chunk_cache_preemption, bool):
            raise ValueError("chunk_cache_preemption must be a float within [0.0, 1.0]")
        w0 = float(chunk_cache_preemption)
        if not np.isfinite(w0) or not (0.0 <= w0 <= 1.0):
            raise ValueError(
                f"chunk_cache_preemption must be finite and within [0.0, 1.0], got {chunk_cache_preemption!r}"
            )
        chunk_cache_preemption = w0
    return norm_mode, chunk_cache_preemption


def _open_handle_resolved(
    filename_or_obj: Any,
    *,
    eff_cache: int,
    eff_slots: int,
    eff_lossy: bool,
    eff_max_read: int | None,
    eff_threads: int | None,
    eff_mode: str,
    eff_w0: float | None,
    member: str | None = None,
    max_archive_bytes: int | None = None,
    strict_snapshot: bool = False,
    file_locking: str | None = None,
    consistency_policy: str | None = None,
    io_max_retries: int = 0,
    retry_estale: bool = False,
    eff_max_chunk: int | None = None,
    eff_max_hdr: int | None = None,
    eff_max_meta: int | None = None,
    evict_on_close: bool = False,
    allow_external_files: bool = False,
    allow_external_links: bool = False,
    eff_ext_dir: str | None = None,
    eff_phony: str | None = None,
    filter_registry: Any = None,
    security: Any = None,
    io_concurrency: int | None = None,
    io_prefetch_bytes: int | None = None,
    policy: dict[str, Any] | None = None,
    storage_options: Mapping[str, Any] | None = None,
    config: Any = None,
) -> tuple[NcFileHandle, str | None]:
    common_kwargs: dict[str, Any] = {
        "chunk_cache_bytes": eff_cache,
        "chunk_cache_slots": eff_slots,
        "lossy_metadata": eff_lossy,
        "max_read_bytes": eff_max_read,
        "num_threads": eff_threads,
        "chunk_cache_preemption": eff_w0,
        "member": member,
        "max_archive_bytes": max_archive_bytes,
        "max_chunk_bytes": eff_max_chunk,
        "max_object_header_bytes": eff_max_hdr,
        "max_metadata_cache_bytes": eff_max_meta,
        "evict_on_close": bool(evict_on_close),
        "allow_external_files": bool(allow_external_files),
        "allow_external_links": bool(allow_external_links),
        "external_base_dir": eff_ext_dir,
        "phony_dims": eff_phony,
        "filter_registry": filter_registry,
        "security": security,
    }
    if isinstance(filename_or_obj, (str, os.PathLike)):
        path_str = os.fspath(filename_or_obj)
        if isinstance(path_str, str) and _may_be_remote_or_nczarr(path_str):
            from .remote import is_nczarr_uri_or_path, is_remote_url, open_nczarr, open_remote

            if is_remote_url(path_str):
                return (
                    open_remote(
                        path_str,
                        config=config,
                        storage_options=storage_options,
                        **common_kwargs,
                    ),
                    None,
                )
            if is_nczarr_uri_or_path(path_str):
                return (
                    open_nczarr(
                        path_str,
                        config=config,
                        storage_options=storage_options,
                        max_chunk_bytes=eff_max_chunk,
                        max_metadata_cache_bytes=eff_max_meta,
                        max_archive_bytes=max_archive_bytes,
                        num_threads=eff_threads,
                        security=security,
                    ),
                    None,
                )
        handle = NcFileHandle.open(
            path_str,
            storage_mode=eff_mode,
            strict_snapshot=strict_snapshot,
            file_locking=file_locking,
            consistency_policy=consistency_policy,
            io_max_retries=io_max_retries,
            retry_estale=retry_estale,
            io_concurrency=io_concurrency,
            io_prefetch_bytes=io_prefetch_bytes,
            policy=policy,
            **common_kwargs,
        )
        return handle, path_str
    if isinstance(filename_or_obj, (bytes, bytearray, memoryview)):
        return NcFileHandle.from_bytes(filename_or_obj, **common_kwargs), None
    from .remote import (
        _try_wrap_seekable_stream,
        is_fsspec_open_file,
        is_range_reader_obj,
        open_remote,
    )

    if is_range_reader_obj(filename_or_obj) or is_fsspec_open_file(filename_or_obj):
        return (
            open_remote(
                filename_or_obj,
                config=config,
                storage_options=storage_options,
                **common_kwargs,
            ),
            None,
        )
    if not isinstance(filename_or_obj, io.BytesIO) and callable(getattr(filename_or_obj, "read", None)):
        adapter = _try_wrap_seekable_stream(filename_or_obj)
        if adapter is not None:
            return open_remote(adapter, config=config, **common_kwargs), None
    if isinstance(filename_or_obj, io.BytesIO) or callable(getattr(filename_or_obj, "read", None)):
        pos: int | None = None
        seekable_fn = getattr(filename_or_obj, "seekable", None)
        is_seekable = bool(seekable_fn()) if callable(seekable_fn) else None
        if is_seekable is not False and callable(getattr(filename_or_obj, "tell", None)):
            try:
                pos = filename_or_obj.tell()
            except (io.UnsupportedOperation, OSError):
                pos = None
        try:
            raw = filename_or_obj.read()
        finally:
            if (
                pos is not None
                and is_seekable is not False
                and callable(getattr(filename_or_obj, "seek", None))
            ):
                try:
                    filename_or_obj.seek(pos)
                except (io.UnsupportedOperation, OSError):
                    pass
        if not isinstance(raw, (bytes, bytearray, memoryview)):
            raise TypeError(
                "NetCDF stream must be opened in binary mode and return bytes, "
                f"got {type(raw).__name__!r} from read()"
            )
        return NcFileHandle.from_bytes(raw, **common_kwargs), None
    raise TypeError(f"Unsupported NetCDF source type: {type(filename_or_obj)!r}")


def open_handle(
    filename_or_obj: Any,
    *,
    chunk_cache_bytes: int = DEFAULT_CHUNK_CACHE_BYTES,
    chunk_cache_slots: int = 521,
    lossy_metadata: bool = False,
    max_read_bytes: int | None = None,
    num_threads: int | None = None,
    storage_mode: str = "auto",
    chunk_cache_preemption: float | None = None,
    member: str | None = None,
    max_archive_bytes: int | None = None,
    strict_snapshot: bool = False,
    file_locking: str | None = None,
    consistency_policy: str | None = None,
    io_max_retries: int = 0,
    retry_estale: bool = False,
    max_chunk_bytes: int | None = None,
    max_object_header_bytes: int | None = None,
    max_metadata_cache_bytes: int | None = None,
    evict_on_close: bool = False,
    allow_external_files: bool = False,
    allow_external_links: bool = False,
    external_base_dir: str | os.PathLike[str] | None = None,
    phony_dims: str | None = None,
    filter_registry: Any = None,
    security: Any = None,
    io_concurrency: int | None = None,
    io_prefetch_bytes: int | float | str | None = None,
    policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
    storage_options: Mapping[str, Any] | None = None,
    config: Any = None,
) -> tuple[NcFileHandle, str | None]:
    """Open a file path, bytes-like object, or BytesIO into a lock-free ``NcFileHandle``.

    For path-backed opens, ``storage_mode="auto"`` classifies the underlying
    filesystem and defaults to stateless positional I/O (``"file"``) to avoid
    uncatchable ``SIGBUS`` crashes on network/FUSE or externally truncated files.
    Explicit ``storage_mode="mmap"`` requires callers to guarantee immutable files.
    ``file_locking`` defaults to ``None`` (honors ``HDF5_USE_FILE_LOCKING``,
    otherwise lockless ``"none"``).
    """
    eff_cache, eff_slots, eff_lossy, eff_max_read, eff_threads, lim_chunk, lim_hdr = (
        _resolve_open_options_with_limits(
            chunk_cache_bytes=chunk_cache_bytes,
            chunk_cache_slots=chunk_cache_slots,
            lossy_metadata=lossy_metadata,
            max_read_bytes=max_read_bytes,
            num_threads=num_threads,
        )
    )
    eff_mode, eff_w0 = _normalize_storage_and_preemption(storage_mode, chunk_cache_preemption)
    eff_max_chunk = _validate_optional_non_negative_int(max_chunk_bytes, "max_chunk_bytes")
    eff_max_hdr = _validate_optional_non_negative_int(max_object_header_bytes, "max_object_header_bytes")
    if lim_chunk is not None:
        eff_max_chunk = lim_chunk if eff_max_chunk is None else min(eff_max_chunk, lim_chunk)
    if lim_hdr is not None:
        eff_max_hdr = lim_hdr if eff_max_hdr is None else min(eff_max_hdr, lim_hdr)
    eff_max_meta = _validate_optional_non_negative_int(max_metadata_cache_bytes, "max_metadata_cache_bytes")
    eff_ext_dir = os.fspath(external_base_dir) if external_base_dir is not None else None
    eff_phony = normalize_phony_dims(phony_dims)
    active_budget = get_resource_budget()
    eff_io_conc, eff_io_prefetch, eff_policy = _resolve_io_and_policy(
        io_concurrency,
        io_prefetch_bytes,
        policy,
        active_budget=active_budget,
    )
    return _open_handle_resolved(
        filename_or_obj,
        eff_cache=eff_cache,
        eff_slots=eff_slots,
        eff_lossy=eff_lossy,
        eff_max_read=eff_max_read,
        eff_threads=eff_threads,
        eff_mode=eff_mode,
        eff_w0=eff_w0,
        member=member,
        max_archive_bytes=max_archive_bytes,
        strict_snapshot=strict_snapshot,
        file_locking=file_locking,
        consistency_policy=consistency_policy,
        io_max_retries=io_max_retries,
        retry_estale=retry_estale,
        eff_max_chunk=eff_max_chunk,
        eff_max_hdr=eff_max_hdr,
        eff_max_meta=eff_max_meta,
        evict_on_close=evict_on_close,
        allow_external_files=allow_external_files,
        allow_external_links=allow_external_links,
        eff_ext_dir=eff_ext_dir,
        eff_phony=eff_phony,
        filter_registry=filter_registry,
        security=security,
        io_concurrency=eff_io_conc,
        io_prefetch_bytes=eff_io_prefetch,
        policy=eff_policy,
        storage_options=storage_options,
        config=config,
    )


def normalize_basic_key(
    key: Any,
    shape: tuple[int, ...],
) -> tuple[list[tuple[bool, int, int, int]], tuple[int, ...], tuple[Any, ...]]:
    """Normalize a Python/xarray basic index tuple into positive-step Rust slice specs.

    Returns ``(rust_selections, flip_axes, python_tuple)`` where ``flip_axes`` records
    output axis indices that had a negative step and require ``[::-1]`` reversal.
    """
    if not isinstance(key, tuple):
        key_tuple: tuple[Any, ...] = (key,)
    else:
        key_tuple = key

    expanded: list[Any] = []
    ellipsis_seen = False
    for item in key_tuple:
        if item is Ellipsis:
            if ellipsis_seen:
                raise IndexError("an index can only have a single ellipsis ('...')")
            ellipsis_seen = True
            non_ell = sum(1 for x in key_tuple if x is not Ellipsis)
            fill = len(shape) - non_ell
            if fill < 0:
                raise IndexError("too many indices for array")
            expanded.extend([slice(None)] * fill)
        else:
            expanded.append(item)

    if len(expanded) < len(shape):
        expanded.extend([slice(None)] * (len(shape) - len(expanded)))
    elif len(expanded) > len(shape):
        raise IndexError(
            f"too many indices for array: array is {len(shape)}-dimensional, but {len(expanded)} were indexed"
        )

    rust_selections: list[tuple[bool, int, int, int]] = []
    flip_axes: list[int] = []
    out_axis = 0

    for dim_idx, elem in enumerate(expanded):
        dim_len = shape[dim_idx]
        if isinstance(elem, np.ndarray) and elem.ndim == 0:
            if elem.dtype == np.bool_:
                raise IndexError("boolean index elements are not supported")
            if np.issubdtype(elem.dtype, np.integer):
                elem = int(elem.item())
            else:
                raise IndexError(f"unsupported 0-D array index dtype: {elem.dtype!r}")
        if isinstance(elem, (bool, np.bool_)):
            raise IndexError("boolean index elements are not supported")
        if isinstance(elem, (int, np.integer)):
            idx = int(elem)
            if idx < 0:
                idx += dim_len
            if idx < 0 or idx >= dim_len:
                raise IndexError(f"index {elem} is out of bounds for axis {dim_idx} with size {dim_len}")
            rust_selections.append((False, idx, 0, 0))
        elif isinstance(elem, slice):
            start, stop, step = elem.indices(dim_len)
            if step > 0:
                if stop <= start:
                    rust_selections.append((True, 0, 0, 1))
                else:
                    rust_selections.append((True, start, stop, step))
            else:
                # Negative step: compute equivalent ascending slice, then flip the output axis.
                indices = range(start, stop, step)
                if len(indices) == 0:
                    rust_selections.append((True, 0, 0, 1))
                else:
                    min_idx = indices[-1]
                    max_idx = indices[0] + 1
                    rust_selections.append((True, min_idx, max_idx, -step))
                    flip_axes.append(out_axis)
            out_axis += 1
        else:
            raise IndexError(f"unsupported index element type: {type(elem)!r}")

    return rust_selections, tuple(flip_axes), tuple(expanded)


def _normalize_slice_tuple(elem: slice) -> tuple[str, int | None, int | None, int]:
    step = 1 if elem.step is None else int(elem.step)
    if step == 0:
        raise ValueError("slice step cannot be zero")
    start = None if elem.start is None else int(elem.start)
    stop = None if elem.stop is None else int(elem.stop)
    return ("s", start, stop, step)


def _expand_key_tuple(key: Any, ndim: int) -> tuple[Any, ...]:
    key_tuple: tuple[Any, ...] = key if isinstance(key, tuple) else (key,)
    expanded: list[Any] = []
    ellipsis_seen = False
    for item in key_tuple:
        if item is Ellipsis:
            if ellipsis_seen:
                raise IndexError("an index can only have a single ellipsis ('...')")
            ellipsis_seen = True
            non_ell = sum(1 for x in key_tuple if x is not Ellipsis)
            fill = ndim - non_ell
            if fill < 0:
                raise IndexError("too many indices for array")
            expanded.extend([slice(None)] * fill)
        else:
            expanded.append(item)
    if len(expanded) < ndim:
        expanded.extend([slice(None)] * (ndim - len(expanded)))
    elif len(expanded) > ndim:
        raise IndexError(
            f"too many indices for array: array is {ndim}-dimensional, but {len(expanded)} were indexed"
        )
    return tuple(expanded)


def _coerce_index_array(elem: Any, context: str) -> np.ndarray:
    arr = (
        np.empty(0, dtype=np.int64)
        if isinstance(elem, (list, tuple)) and len(elem) == 0
        else np.asarray(elem)
    )
    if arr.dtype == np.bool_ or arr.dtype.kind not in {"i", "u"}:
        raise IndexError(f"unsupported {context} index array dtype: {arr.dtype!r}")
    return arr


def encode_outer_axes(key: Any, shape: tuple[int, ...]) -> list[tuple[Any, ...]]:
    """Encode basic or outer indexers into Rust axis spec tuples without Python axis flips."""
    expanded = _expand_key_tuple(key, len(shape))
    axes: list[tuple[Any, ...]] = []
    for elem in expanded:
        if isinstance(elem, (bool, np.bool_)):
            raise IndexError("boolean index elements are not supported")
        if isinstance(elem, (int, np.integer)):
            axes.append(("i", int(elem)))
        elif isinstance(elem, slice):
            axes.append(_normalize_slice_tuple(elem))
        elif isinstance(elem, (np.ndarray, list, tuple)):
            arr = _coerce_index_array(elem, "outer")
            if arr.ndim == 0:
                axes.append(("i", int(arr.item())))
            elif arr.ndim == 1:
                axes.append(("a", np.ascontiguousarray(arr, dtype=np.int64)))
            else:
                raise IndexError(f"outer index array must be 1-D, got {arr.ndim}-D")
        else:
            raise IndexError(f"unsupported index element type: {type(elem)!r}")
    return axes


def encode_vectorized_axes(
    key: tuple[Any, ...],
    shape: tuple[int, ...],
) -> tuple[list[tuple[Any, ...]], list[int]]:
    """Encode an xarray ``VectorizedIndexer`` tuple for Rust chunk-bucketed scatter."""
    expanded = _expand_key_tuple(key, len(shape))
    array_positions: list[int] = []
    raw_arrays: list[np.ndarray] = []
    for pos, elem in enumerate(expanded):
        if isinstance(elem, (bool, np.bool_)):
            raise IndexError("boolean index elements are not supported")
        if isinstance(elem, slice):
            continue
        arr = _coerce_index_array(elem, "vectorized")
        array_positions.append(pos)
        raw_arrays.append(arr)

    if not raw_arrays:
        return encode_outer_axes(expanded, shape), []

    broadcasted = np.broadcast_arrays(*raw_arrays)
    vec_shape = [int(d) for d in broadcasted[0].shape]
    b_iter = iter(broadcasted)
    axes: list[tuple[Any, ...]] = []
    for elem in expanded:
        if isinstance(elem, slice):
            axes.append(_normalize_slice_tuple(elem))
        else:
            flat = np.ascontiguousarray(next(b_iter), dtype=np.int64).ravel()
            axes.append(("v", flat))
    return axes, vec_shape


def encode_vlen_strings_as_bytes(value: Any) -> Any:
    """Encode UTF-8 ``str`` scalar or object ndarray elements to ``bytes`` for ``decode_vlen_strings=False``."""
    if isinstance(value, str):
        return value.encode("utf-8")
    if isinstance(value, np.ndarray) and value.dtype == object:
        if value.ndim == 0:
            item = value.item()
            if isinstance(item, str):
                out = np.empty((), dtype=object)
                out[()] = item.encode("utf-8")
                return out
            return value
        out_nd = np.empty(value.shape, dtype=object)
        out_nd.flat = [v.encode("utf-8") if isinstance(v, str) else v for v in value.flat]
        return out_nd
    return value


def read_var_slice(
    handle: NcFileHandle,
    name: str,
    shape: tuple[int, ...],
    dtype_tag: str,
    key: Any,
    group_path: str | None = None,
    *,
    decode_complex: bool = True,
    enum_mode: str = "object",
) -> np.ndarray:
    """Read a basic or outer slice from ``NcFileHandle`` with Rust-native reversal/scatter."""
    extra_kwargs: dict[str, Any] = {}
    if enum_mode != "object":
        extra_kwargs["enum_mode"] = enum_mode
    if len(shape) == 0:
        _ = _expand_key_tuple(key, 0)
        out = np.asarray(
            handle.read_variable(
                name,
                group_path=group_path,
                decode_complex=decode_complex,
                **extra_kwargs,
            )
        )
    else:
        axes = encode_outer_axes(key, shape)
        out = np.asarray(
            handle.read_outer(
                name,
                axes,
                group_path=group_path,
                decode_complex=decode_complex,
                **extra_kwargs,
            )
        )

    if dtype_tag == "S1":
        out = out.view("S1")
    return out


def read_var_vectorized(
    handle: NcFileHandle,
    name: str,
    shape: tuple[int, ...],
    dtype_tag: str,
    key: tuple[Any, ...],
    group_path: str | None = None,
    *,
    decode_complex: bool = True,
) -> np.ndarray:
    """Read a vectorized selection from ``NcFileHandle`` with Rust-native chunk bucketing."""
    if len(shape) == 0:
        _ = _expand_key_tuple(key, 0)
        out = np.asarray(
            handle.read_variable(
                name,
                group_path=group_path,
                decode_complex=decode_complex,
            )
        )
    else:
        axes, vec_shape = encode_vectorized_axes(key, shape)
        out = np.asarray(
            handle.read_vectorized(
                name,
                axes,
                vec_shape,
                group_path=group_path,
                decode_complex=decode_complex,
            )
        )

    if dtype_tag == "S1":
        out = out.view("S1")
    return out


class NetcdfDimension:
    """``netCDF4``-compatible dimension object exposing current extent and unlimited flag."""

    def __init__(
        self,
        name: str,
        size: int,
        *,
        is_unlimited: bool = False,
        owner: Any = None,
    ) -> None:
        self.name = name
        self.size = int(size)
        self._is_unlimited = bool(is_unlimited)
        self._owner = owner

    def isunlimited(self) -> bool:
        return self._is_unlimited

    def group(self) -> Any:
        return self._owner

    def __len__(self) -> int:
        return self.size

    def __repr__(self) -> str:
        unlim = " (current)" if self._is_unlimited else ""
        return f"<NetcdfDimension name={self.name!r}, size={self.size}{unlim}>"


class NetcdfVariable:
    """Lightweight variable view on a ``NetcdfDataset``."""

    def __init__(
        self,
        handle: NcFileHandle,
        name: str,
        dimensions: tuple[str, ...],
        shape: tuple[int, ...],
        dtype_tag: str,
        attributes: dict[str, Any],
        group_path: str | None = None,
        chunk_shape: tuple[int, ...] | None = None,
        *,
        decode_complex: bool = True,
        compound_mode: str = "dict",
    ) -> None:
        self._handle = handle
        self.name = name
        self.dimensions = dimensions
        self.shape = shape
        self._dtype_tag = dtype_tag
        self.dtype = dtype_from_tag(dtype_tag)
        self.attrs = attributes
        self._group_path = group_path
        self.chunk_shape = chunk_shape
        self._decode_complex = decode_complex
        self._compound_mode = compound_mode

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        total = 1
        for dim in self.shape:
            total *= dim
        return total

    def filters(self) -> list[dict[str, Any]]:
        """Return HDF5 filter descriptors configured on this variable."""
        return self._handle.variable_filters(self.name, group_path=self._group_path)

    def chunking(self) -> str | list[int]:
        """Return chunk sizes as ``list[int]`` or ``"contiguous"`` for non-chunked variables."""
        if self.chunk_shape is None:
            return "contiguous"
        return [int(c) for c in self.chunk_shape]

    def ncattrs(self) -> list[str]:
        """Return attribute names defined on this variable."""
        return list(self.attrs.keys())

    def getncattr(self, name: str) -> Any:
        """Return the value of variable attribute ``name``."""
        if name not in self.attrs:
            raise AttributeError(f"NetCDF: Attribute not found: {name!r}")
        return self.attrs[name]

    def read(
        self,
        *,
        decode_complex: bool | None = None,
        compound_mode: str | None = None,
    ) -> np.ndarray:
        """Read the full variable with optional complex and compound decoding modes."""
        dc = self._decode_complex if decode_complex is None else decode_complex
        cm = self._compound_mode if compound_mode is None else compound_mode
        out = np.asarray(
            self._handle.read_variable(
                self.name,
                group_path=self._group_path,
                decode_complex=dc,
                compound_mode=cm,
            )
        )
        if self._dtype_tag == "S1":
            out = out.view("S1")
        return out

    def __getitem__(self, key: Any) -> np.ndarray:
        if self._dtype_tag == "object":
            if len(self.shape) == 0:
                _ = _expand_key_tuple(key, 0)
                return self.read()
            is_full = (
                key is Ellipsis
                or (isinstance(key, slice) and key == slice(None))
                or (isinstance(key, tuple) and key == (slice(None),) * len(self.shape))
            )
            if is_full:
                return self.read()
            axes = encode_outer_axes(key, self.shape)
            return np.asarray(
                self._handle.read_outer(
                    self.name,
                    axes,
                    group_path=self._group_path,
                    decode_complex=self._decode_complex,
                    compound_mode=self._compound_mode,
                )
            )
        return read_var_slice(
            self._handle,
            self.name,
            self.shape,
            self._dtype_tag,
            key,
            group_path=self._group_path,
        )

    def set_var_chunk_cache(
        self,
        size: int | None = None,
        nelems: int | None = None,
        preemption: float | None = None,
    ) -> None:
        """Configure a persistent per-variable chunk cache (``netCDF4`` parity)."""
        self._handle.set_var_chunk_cache(
            self.name,
            size=size,
            nelems=nelems,
            preemption=preemption,
            group_path=self._group_path,
        )

    def get_var_chunk_cache(self) -> tuple[int, int, float] | None:
        """Return ``(size, nelems, preemption)`` for this variable's chunk cache."""
        return self._handle.get_var_chunk_cache(self.name, group_path=self._group_path)

    def chunk_cache_stats(self) -> dict[str, int] | None:
        """Return hit/miss/eviction counters for this variable's chunk cache."""
        return self._handle.var_chunk_cache_stats(self.name, group_path=self._group_path)

    def auto_size_chunk_cache(
        self,
        fastest_axis: int,
        budget_bytes: int,
        *,
        slot_multiplier: int = 100,
        min_slots: int = 521,
        preemption: float = 0.75,
    ) -> dict[str, Any] | None:
        """Auto-size and install a per-variable chunk cache for ``fastest_axis``."""
        return self._handle.auto_size_var_chunk_cache(
            self.name,
            fastest_axis,
            budget_bytes,
            slot_multiplier=slot_multiplier,
            min_slots=min_slots,
            preemption=preemption,
            group_path=self._group_path,
        )

    def chunk_manifest(self) -> dict[str, Any]:
        """Return the zero-data-read chunk manifest for this variable."""
        from .manifest import _to_structured_chunks

        raw = self._handle.variable_manifest(self.name, group_path=self._group_path)
        return _to_structured_chunks(raw)

    def attribute_metadata(self, attr_name: str) -> dict[str, Any] | None:
        """Return preserved on-disk encoding provenance for ``attr_name``."""
        return self._handle.attribute_metadata(
            attr_name,
            var_name=self.name,
            group_path=self._group_path,
        )

    def _repr_extra(self) -> list[tuple[str, Any]]:
        extra: list[tuple[str, Any]] = []
        if self.chunk_shape is not None:
            extra.append(("chunks", self.chunk_shape))
        if self._group_path:
            extra.append(("group", f"/{self._group_path}"))
        return extra

    def __repr__(self) -> str:
        from ._repr import render_variable_text

        return render_variable_text(
            "netcdfrust.NetcdfVariable",
            self.name,
            dims=self.dimensions,
            shape=self.shape,
            dtype=str(self.dtype),
            extra=self._repr_extra(),
            attrs=self.attrs,
        )

    def _repr_html_(self) -> str:
        from ._repr import render_variable_html

        return render_variable_html(
            "netcdfrust.NetcdfVariable",
            self.name,
            dims=self.dimensions,
            shape=self.shape,
            dtype=str(self.dtype),
            extra=self._repr_extra(),
            attrs=self.attrs,
        )


class _VariableMapping(Mapping[str, NetcdfVariable]):
    def __init__(self, vars_dict: dict[str, NetcdfVariable]) -> None:
        self._vars = vars_dict

    def __getitem__(self, key: str) -> NetcdfVariable:
        return self._vars[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._vars)

    def __len__(self) -> int:
        return len(self._vars)


class NetcdfDataset:
    """Lock-free pure-Rust NetCDF file reader with ``netCDF4``-like inspection API."""

    def __init__(
        self,
        filename_or_obj: Any,
        *,
        group: str | None = None,
        chunk_cache_bytes: int = DEFAULT_CHUNK_CACHE_BYTES,
        chunk_cache_slots: int = 521,
        lossy_metadata: bool = False,
        max_read_bytes: int | None = None,
        num_threads: int | None = None,
        storage_mode: str = "auto",
        chunk_cache_preemption: float | None = None,
        member: str | None = None,
        max_archive_bytes: int | None = None,
        strict_snapshot: bool = False,
        file_locking: str | None = None,
        consistency_policy: str | None = None,
        io_max_retries: int = 0,
        retry_estale: bool = False,
        decode_complex: bool = True,
        compound_mode: str = "dict",
        max_chunk_bytes: int | None = None,
        max_object_header_bytes: int | None = None,
        max_metadata_cache_bytes: int | None = None,
        evict_on_close: bool = False,
        allow_external_files: bool = False,
        allow_external_links: bool = False,
        external_base_dir: str | os.PathLike[str] | None = None,
        phony_dims: str | None = None,
        filter_registry: Any = None,
        security: Any = None,
        io_concurrency: int | None = None,
        io_prefetch_bytes: int | float | str | None = None,
        policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
        storage_options: Mapping[str, Any] | None = None,
        config: Any = None,
    ) -> None:
        if compound_mode not in {"dict", "structured"}:
            raise ValueError(f"compound_mode must be 'dict' or 'structured', got {compound_mode!r}")
        handle, source_path = open_handle(
            filename_or_obj,
            chunk_cache_bytes=chunk_cache_bytes,
            chunk_cache_slots=chunk_cache_slots,
            lossy_metadata=lossy_metadata,
            max_read_bytes=max_read_bytes,
            num_threads=num_threads,
            storage_mode=storage_mode,
            chunk_cache_preemption=chunk_cache_preemption,
            member=member,
            max_archive_bytes=max_archive_bytes,
            strict_snapshot=strict_snapshot,
            file_locking=file_locking,
            consistency_policy=consistency_policy,
            io_max_retries=io_max_retries,
            retry_estale=retry_estale,
            max_chunk_bytes=max_chunk_bytes,
            max_object_header_bytes=max_object_header_bytes,
            max_metadata_cache_bytes=max_metadata_cache_bytes,
            evict_on_close=evict_on_close,
            allow_external_files=allow_external_files,
            allow_external_links=allow_external_links,
            external_base_dir=external_base_dir,
            phony_dims=phony_dims,
            filter_registry=filter_registry,
            security=security,
            io_concurrency=io_concurrency,
            io_prefetch_bytes=io_prefetch_bytes,
            policy=policy,
            storage_options=storage_options,
            config=config,
        )
        self._init_from_handle(
            handle,
            source_path=source_path,
            group=group,
            decode_complex=decode_complex,
            compound_mode=compound_mode,
        )

    @classmethod
    def _from_handle(
        cls,
        handle: NcFileHandle,
        *,
        source_path: str | None,
        group: str | None = None,
        decode_complex: bool = True,
        compound_mode: str = "dict",
        parent: NetcdfDataset | None = None,
    ) -> NetcdfDataset:
        ds = cls.__new__(cls)
        ds._init_from_handle(
            handle,
            source_path=source_path,
            group=group,
            decode_complex=decode_complex,
            compound_mode=compound_mode,
            parent=parent,
        )
        return ds

    def _init_from_handle(
        self,
        handle: NcFileHandle,
        *,
        source_path: str | None,
        group: str | None,
        decode_complex: bool = True,
        compound_mode: str = "dict",
        parent: NetcdfDataset | None = None,
    ) -> None:
        self._handle: NcFileHandle | None = handle
        self._source_path = source_path
        norm_group = (group or "").strip("/")
        self._group_path: str | None = norm_group or None
        self.path = f"/{norm_group}" if norm_group else "/"
        self.parent: NetcdfDataset | None = parent
        self._remote_adapter: Any = None
        dims_list, vars_list, attrs, child_groups = handle.group_metadata(group_path=self._group_path)
        self.dimensions: dict[str, NetcdfDimension] = {
            name: NetcdfDimension(name, size, is_unlimited=bool(is_unlim), owner=self)
            for name, size, is_unlim in dims_list
        }
        self._unlimited_dims: set[str] = {name for name, _, is_unlim in dims_list if is_unlim}
        self.attrs: dict[str, Any] = attrs
        self.groups: dict[str, NetcdfDataset] = {}
        for child_name in child_groups:
            child_path = f"{norm_group}/{child_name}" if norm_group else child_name
            self.groups[child_name] = NetcdfDataset._from_handle(
                handle,
                source_path=source_path,
                group=child_path,
                decode_complex=decode_complex,
                compound_mode=compound_mode,
                parent=self,
            )
        self._variables: dict[str, NetcdfVariable] = {}
        for vname, vdims, vshape, vdtype, vattrs, *vextra in vars_list:
            raw_chunks = vextra[0] if vextra else None
            chunk_tuple = tuple(int(c) for c in raw_chunks) if raw_chunks is not None else None
            self._variables[vname] = NetcdfVariable(
                handle,
                vname,
                tuple(vdims),
                tuple(vshape),
                vdtype,
                vattrs,
                group_path=self._group_path,
                chunk_shape=chunk_tuple,
                decode_complex=decode_complex,
                compound_mode=compound_mode,
            )
        self.variables = _VariableMapping(self._variables)

    async def read_variable_async(self, name: str, key: Any = slice(None)) -> np.ndarray:
        """Read a variable slice off the active event loop thread."""
        import asyncio

        return await asyncio.to_thread(lambda: self._variables[name][key])

    def filters(self) -> dict[str, list[dict[str, Any]]]:
        """Return HDF5 filter descriptors keyed by variable name."""
        return {name: var.filters() for name, var in self._variables.items()}

    def ncattrs(self) -> list[str]:
        """Return attribute names defined on this dataset or group."""
        return list(self.attrs.keys())

    def getncattr(self, name: str) -> Any:
        """Return the value of dataset or group attribute ``name``."""
        if name not in self.attrs:
            raise AttributeError(f"NetCDF: Attribute not found: {name!r}")
        return self.attrs[name]

    def filepath(self) -> str:
        """Return the filesystem path backing this dataset, or ``""`` for memory sources."""
        return self._source_path or ""

    def isopen(self) -> bool:
        """Return ``True`` while the underlying handle remains open."""
        return self._handle is not None

    def sync(self) -> None:
        """No-op for read-only ``NetcdfDataset`` handles."""
        if self._handle is None:
            raise RuntimeError("NetcdfDataset is closed")

    @property
    def data_model(self) -> str:
        if self._handle is None:
            raise RuntimeError("NetcdfDataset is closed")
        return data_model_from_format(self._handle.format)

    @property
    def file_format(self) -> str:
        if self._handle is None:
            raise RuntimeError("NetcdfDataset is closed")
        return self._handle.format

    @property
    def disk_format(self) -> str:
        if self._handle is None:
            raise RuntimeError("NetcdfDataset is closed")
        return disk_format_from_format(self._handle.format)

    @property
    def storage_mode(self) -> str:
        """Requested storage mode label (``"auto"``, ``"file"``, ``"mmap"``, ``"block_cache"``)."""
        if self._handle is None:
            raise RuntimeError("NetcdfDataset is closed")
        return self._handle.storage_mode

    @property
    def resolved_storage_mode(self) -> str:
        """Resolved storage backend label (``"file"``, ``"mmap"``, ``"block_cache"``, ``"bytes"``)."""
        if self._handle is None:
            raise RuntimeError("NetcdfDataset is closed")
        return self._handle.resolved_storage_mode

    @property
    def filesystem_kind(self) -> str:
        """Classified filesystem kind (``"local"``, ``"network"``, ``"fuse"``, ``"unknown"``)."""
        if self._handle is None:
            raise RuntimeError("NetcdfDataset is closed")
        return self._handle.filesystem_kind

    @property
    def storage_medium(self) -> str:
        """Classified storage medium (``"solid_state"``, ``"rotational"``, ``"tape_or_offline"``, ``"unknown"``)."""
        if self._handle is None:
            raise RuntimeError("NetcdfDataset is closed")
        return self._handle.storage_medium

    @property
    def single_file_decoupled_runs(self) -> int:
        """Number of single-file multi-span reads executed via the decoupled prefetch pipeline."""
        if self._handle is None:
            raise RuntimeError("NetcdfDataset is closed")
        return int(getattr(self._handle, "single_file_decoupled_runs", 0))

    @property
    def file_locking(self) -> str:
        """Active advisory file-locking mode (``"none"``, ``"shared"``, ``"exclusive"``, ``"best_effort"``)."""
        if self._handle is None:
            raise RuntimeError("NetcdfDataset is closed")
        return self._handle.file_locking

    def _require_open_handle(self) -> NcFileHandle:
        if self._handle is None:
            raise RuntimeError("NetcdfDataset is closed")
        return self._handle

    def set_chunk_cache(
        self,
        size: int | None = None,
        nelems: int | None = None,
        preemption: float | None = None,
    ) -> None:
        """Reconfigure the file-level chunk cache (``netCDF4`` parity)."""
        self._require_open_handle().set_chunk_cache(size=size, nelems=nelems, preemption=preemption)

    def get_chunk_cache(self) -> tuple[int, int, float] | None:
        """Return ``(size, nelems, preemption)`` for the file-level chunk cache."""
        return self._require_open_handle().get_chunk_cache()

    def chunk_cache_stats(self) -> dict[str, int] | None:
        """Return hit/miss/eviction counters for the file-level chunk cache."""
        return self._require_open_handle().chunk_cache_stats()

    def header_cache_stats(self) -> dict[str, Any] | None:
        """Return residency and eviction counters for the object-header LRU cache."""
        return self._require_open_handle().header_cache_stats()

    def chunk_manifest(self, name: str) -> dict[str, Any]:
        """Return the zero-data-read chunk manifest for variable ``name``."""
        from .manifest import _to_structured_chunks

        raw = self._require_open_handle().variable_manifest(name, group_path=self._group_path)
        return _to_structured_chunks(raw)

    def read_raw_chunks(
        self,
        name: str,
        *,
        chunk_coords: Sequence[Sequence[int]] | None = None,
        selections: list[tuple[bool, int, int, int]] | None = None,
        include_bytes: bool = True,
    ) -> Any:
        """Read batched raw on-disk chunk metadata and optional compressed payloads."""
        from .dlpack import read_raw_chunks as _read_raw_chunks

        return _read_raw_chunks(
            self,
            name,
            group=self._group_path,
            chunk_coords=chunk_coords,
            selections=selections,
            include_bytes=include_bytes,
        )

    def chunk_manifests(self) -> dict[str, dict[str, Any]]:
        """Return zero-data-read chunk manifests for every variable in this file."""
        from .manifest import _to_structured_chunks

        raw = self._require_open_handle().all_variable_manifests()
        return {k: _to_structured_chunks(v) for k, v in raw.items()}

    def attribute_metadata(
        self,
        attr_name: str,
        var_name: str | None = None,
    ) -> dict[str, Any] | None:
        """Return preserved on-disk encoding provenance for a global or variable attribute."""
        return self._require_open_handle().attribute_metadata(
            attr_name,
            var_name=var_name,
            group_path=self._group_path,
        )

    def read_many(
        self,
        requests: list[tuple[str, Any]] | list[str],
        *,
        on_error: str = "raise",
        max_gap_bytes: int = 65536,
        max_coalesced_bytes: int | None = None,
        max_memory_bytes: int | None = None,
        use_parallel_decode: bool = True,
    ) -> list[Any]:
        """Read multiple variables/selections in one offset-sorted coalesced batch.

        Each request may be a variable name ``"u"`` (full read), a pair
        ``("u", key)`` (single basic hyperslab), or ``("u", [key1, key2, ...])``
        (``get_varn`` multi-hyperslab read).
        """
        handle = self._require_open_handle()
        normalized: list[
            tuple[
                str,
                list[tuple[bool, int, int, int]] | None,
                list[int],
                list[tuple[list[tuple[bool, int, int, int]], list[int]]] | None,
            ]
        ] = []
        for req in requests:
            if isinstance(req, str):
                normalized.append((req, None, [], None))
                continue
            name, key = req
            if name not in self._variables:
                normalized.append((name, None, [], None))
                continue
            shape = self._variables[name].shape
            if isinstance(key, list):
                subs: list[tuple[list[tuple[bool, int, int, int]], list[int]]] = []
                for sub_key in key:
                    sels, flips, _ = normalize_basic_key(sub_key, shape)
                    subs.append((sels, list(flips)))
                normalized.append((name, None, [], subs))
            elif key is None:
                normalized.append((name, None, [], None))
            else:
                sels, flips, _ = normalize_basic_key(key, shape)
                normalized.append((name, sels, list(flips), None))
        return handle.read_many(
            normalized,
            group_path=self._group_path,
            on_error=on_error,
            max_gap_bytes=max_gap_bytes,
            max_coalesced_bytes=max_coalesced_bytes,
            max_memory_bytes=max_memory_bytes,
            use_parallel_decode=use_parallel_decode,
        )

    def __getitem__(self, key: str) -> Any:
        if key in self._variables:
            return self._variables[key]
        if key in self.groups:
            return self.groups[key]
        parts = [p for p in key.strip("/").split("/") if p]
        if len(parts) > 1 or key.startswith("/"):
            cur: Any = self
            if key.startswith("/"):
                while cur.parent is not None:
                    cur = cur.parent
            for idx, part in enumerate(parts):
                is_last = idx == len(parts) - 1
                if is_last and part in cur._variables:
                    return cur._variables[part]
                if part in cur.groups:
                    cur = cur.groups[part]
                    continue
                raise KeyError(key)
            return cur
        raise KeyError(key)

    def __contains__(self, key: object) -> bool:
        return key in self._variables or key in self.groups

    def close(self) -> None:
        for child in self.groups.values():
            child.close()
        self.groups.clear()
        self._handle = None
        self._variables.clear()
        adapter = self._remote_adapter
        self._remote_adapter = None
        if adapter is not None:
            close_fn = getattr(adapter, "close", None)
            if callable(close_fn):
                close_fn()

    def __enter__(self) -> NetcdfDataset:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _repr_payload(
        self,
    ) -> tuple[
        str | None,
        list[str],
        list[tuple[str, int, bool]],
        list[tuple[str, tuple[str, ...], tuple[int, ...], str]],
        list[str],
    ]:
        from ._repr import display_source_name

        subtitle = display_source_name(self._source_path)
        if self.path != "/":
            subtitle = f"{subtitle}:{self.path}" if subtitle else self.path
        badges = [str(self._handle.format)] if self._handle is not None else []
        dims = [(name, int(dim.size), bool(dim.isunlimited())) for name, dim in self.dimensions.items()]
        variables = [
            (name, var.dimensions, var.shape, str(var.dtype)) for name, var in self._variables.items()
        ]
        return subtitle, badges, dims, variables, list(self.groups.keys())

    def __repr__(self) -> str:
        from ._repr import display_source_name, render_closed_text, render_schema_text

        if self._handle is None:
            return render_closed_text("netcdfrust.NetcdfDataset", display_source_name(self._source_path))
        subtitle, badges, dims, variables, groups = self._repr_payload()
        return render_schema_text(
            "netcdfrust.NetcdfDataset",
            subtitle=subtitle,
            badges=badges,
            dims=dims,
            variables=variables,
            groups=groups,
            attrs=self.attrs,
        )

    def _repr_html_(self) -> str:
        from ._repr import display_source_name, render_closed_html, render_schema_html

        if self._handle is None:
            return render_closed_html("netcdfrust.NetcdfDataset", display_source_name(self._source_path))
        subtitle, badges, dims, variables, groups = self._repr_payload()
        return render_schema_html(
            "netcdfrust.NetcdfDataset",
            subtitle=subtitle,
            badges=badges,
            dims=dims,
            variables=variables,
            groups=groups,
            attrs=self.attrs,
        )


if TYPE_CHECKING:
    open = NetcdfDataset
else:

    def open(*args: Any, **kwargs: Any) -> NetcdfDataset:
        """Open a NetCDF-3 (CDF-1/2/5) or NetCDF-4/HDF5 file using pure Rust.

        See :func:`open_handle` for concurrency, ``storage_mode``, snapshot-drift,
        ``file_locking``, ``consistency_policy``, and transient I/O retry semantics.
        """
        return NetcdfDataset(*args, **kwargs)

    open.__wrapped__ = NetcdfDataset


def __getattr__(name: str) -> Any:
    if name == "to_netcdf":
        from .write import to_netcdf as _to_netcdf

        globals()["to_netcdf"] = _to_netcdf
        return _to_netcdf
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DEFAULT_CHUNK_CACHE_BYTES",
    "NetcdfDataset",
    "NetcdfDimension",
    "NetcdfVariable",
    "data_model_from_format",
    "disk_format_from_format",
    "dtype_from_tag",
    "filter_name",
    "normalize_phony_dims",
    "open",
    "open_dataset",
    "open_datatree",
    "open_groups_as_dict",
    "open_handle",
    "supported_filters",
    "to_netcdf",
]


def open_dataset(filename_or_obj: Any, **kwargs: Any) -> Any:
    """Convenience wrapper calling ``xarray.open_dataset(..., engine='netcdf-rust')``."""
    import xarray as xr

    if "engine" not in kwargs:
        from .xarray_plugin import NetcdfRustBackendEntrypoint

        kwargs["engine"] = NetcdfRustBackendEntrypoint
    return xr.open_dataset(filename_or_obj, **kwargs)


def _require_xarray_datatree(
    api_name: str,
    *,
    require_datatree: bool = False,
    require_node_path: bool = False,
    require_from_dict_cleanup: bool = False,
    require_open_groups: bool = False,
    require_open_datatree: bool = False,
) -> None:
    """Ensure ``xarray>=2024.10.0`` DataTree/group symbols exist before calling ``api_name``."""
    import xarray as xr

    check_all = not (
        require_datatree
        or require_node_path
        or require_from_dict_cleanup
        or require_open_groups
        or require_open_datatree
    )
    missing = False
    if check_all or require_datatree:
        dt_cls = getattr(xr, "DataTree", None)
        if dt_cls is None or getattr(dt_cls, "from_dict", None) is None:
            missing = True
    if not missing and (check_all or require_open_groups) and getattr(xr, "open_groups", None) is None:
        missing = True
    if not missing and (check_all or require_open_datatree) and getattr(xr, "open_datatree", None) is None:
        missing = True
    if not missing and (check_all or require_node_path):
        try:
            treenode = importlib.import_module("xarray.core.treenode")
            if getattr(treenode, "NodePath", None) is None:
                missing = True
        except ImportError:
            missing = True
    if not missing and (check_all or require_from_dict_cleanup):
        try:
            backends_common = importlib.import_module("xarray.backends.common")
            if getattr(backends_common, "datatree_from_dict_with_io_cleanup", None) is None:
                missing = True
        except ImportError:
            missing = True
    if missing:
        ver = getattr(xr, "__version__", "unknown")
        raise ImportError(f"{api_name} requires xarray>=2024.10.0 (installed: {ver})")


def open_groups_as_dict(filename_or_obj: Any, **kwargs: Any) -> dict[str, Any]:
    """Open all NetCDF-4 groups in a file into a ``dict[str, xarray.Dataset]``."""
    import xarray as xr

    _require_xarray_datatree(
        "netcdfrust.open_groups_as_dict",
        require_node_path=True,
        require_open_groups=True,
    )
    from .xarray_plugin import NetcdfRustBackendEntrypoint

    kwargs = dict(kwargs)
    engine = kwargs.setdefault("engine", NetcdfRustBackendEntrypoint)
    if engine in ("netcdf-rust", NetcdfRustBackendEntrypoint) and "decode_cf" in kwargs:
        bk = dict(kwargs.get("backend_kwargs") or {})
        bk.setdefault("decode_cf", kwargs["decode_cf"])
        kwargs["backend_kwargs"] = bk
    return xr.open_groups(filename_or_obj, **kwargs)


def open_datatree(filename_or_obj: Any, **kwargs: Any) -> Any:
    """Open a hierarchical NetCDF-4 file as an ``xarray.DataTree``."""
    import xarray as xr

    _require_xarray_datatree(
        "netcdfrust.open_datatree",
        require_datatree=True,
        require_node_path=True,
        require_from_dict_cleanup=True,
        require_open_datatree=True,
    )
    if "engine" not in kwargs:
        from .xarray_plugin import NetcdfRustBackendEntrypoint

        kwargs["engine"] = NetcdfRustBackendEntrypoint
    return xr.open_datatree(filename_or_obj, **kwargs)
