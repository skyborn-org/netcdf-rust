"""Thin lazy Python wrappers for file operations, rechunking, recovery, validation, and I/O tracing."""

from __future__ import annotations

import contextlib
import json
import os
import threading
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .extract import (  # noqa: F401  (public re-exports)
    ExtractBatch,
    ExtractConfig,
    ExtractResult,
    extract_mask,
    extract_points,
    extract_trajectory,
    iter_extract_mask,
    iter_extract_points,
    iter_extract_trajectory,
)
from .optimize import (  # noqa: F401  (public re-exports)
    OptimizeConfig,
    optimize_defaults,
    optimize_netcdf,
)


def _parse_json_report(raw: Mapping[str, Any]) -> dict[str, Any]:
    payload = raw.get("json")
    if isinstance(payload, str):
        parsed = json.loads(payload)
        if isinstance(parsed, dict):
            return parsed
    return dict(raw)


def repack_netcdf(
    input_path: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
    *,
    format: str | None = None,
    default_chunks: Sequence[int] | None = None,
    variable_chunks: Mapping[str, Sequence[int]] | None = None,
    transpose: Mapping[str, Sequence[int]] | None = None,
    deflate_level: int | None = None,
    shuffle: bool | None = None,
    fletcher32: bool | None = None,
    fix_all_unlimited: bool = False,
    max_mem_bytes: int | None = None,
    temp_dir: str | os.PathLike[str] | None = None,
    jobs: int | None = None,
    dry_run: bool = False,
    append_history: bool = False,
    history_entry: str | None = None,
    security: Any = None,
) -> dict[str, Any]:
    """Transcode, rechunk, and retune compression/checksums using the pure-Rust engine.

    Dispatches to ``rechunk_netcdf`` when streaming memory bounds, explicit staging
    ``temp_dir``, per-variable chunks, or axis transpositions are requested, and to
    ``convert_netcdf_kind`` otherwise. Returns a JSON-serializable report including
    ``input_bytes``, ``output_bytes``, and ``compression_ratio``.
    """
    from ._netcdfrust_rs import NcFileHandle, convert_netcdf_kind, rechunk_netcdf

    in_str = os.fspath(input_path)
    out_str = os.fspath(output_path)
    input_bytes = os.path.getsize(in_str)

    use_rechunk = (
        max_mem_bytes is not None
        or temp_dir is not None
        or variable_chunks is not None
        or transpose is not None
    )
    if use_rechunk:
        if fix_all_unlimited:
            raise ValueError(
                "fix_all_unlimited is not supported with streaming rechunking options "
                "(variable_chunks, transpose, max_mem_bytes, or temp_dir)"
            )
        var_chunks_dict = (
            {k: list(v) for k, v in variable_chunks.items()} if variable_chunks is not None else None
        )
        transpose_dict = {k: list(v) for k, v in transpose.items()} if transpose is not None else None
        raw = rechunk_netcdf(
            in_str,
            out_str,
            variable_chunks=var_chunks_dict,
            default_chunks=list(default_chunks) if default_chunks is not None else None,
            transpose=transpose_dict,
            deflate_level=deflate_level,
            shuffle=bool(shuffle) if shuffle is not None else False,
            fletcher32=bool(fletcher32) if fletcher32 is not None else False,
            max_mem_bytes=max_mem_bytes,
            temp_dir=os.fspath(temp_dir) if temp_dir is not None else None,
            format=format,
            append_history=append_history,
            history_entry=history_entry,
            jobs=jobs,
            dry_run=dry_run,
            security=security,
        )
        engine = "rechunk_netcdf"
    else:
        target_format = format
        if target_format is None:
            from .dataset import data_model_from_format

            handle = NcFileHandle.open(in_str, security=security)
            target_format = data_model_from_format(str(handle.format)).lower()
            del handle
        raw = convert_netcdf_kind(
            in_str,
            out_str,
            target_format,
            fix_all_unlimited=fix_all_unlimited,
            default_chunks=list(default_chunks) if default_chunks is not None else None,
            deflate_level=deflate_level,
            shuffle=shuffle,
            fletcher32=fletcher32,
            append_history=append_history,
            history_entry=history_entry,
            jobs=jobs,
            dry_run=dry_run,
            security=security,
        )
        engine = "convert_netcdf_kind"

    report = _parse_json_report(raw)
    output_bytes: int | None = None
    if not dry_run and os.path.exists(out_str):
        output_bytes = os.path.getsize(out_str)
    ratio = round(input_bytes / output_bytes, 4) if output_bytes is not None and output_bytes > 0 else None
    return {
        "engine": engine,
        "input_path": in_str,
        "output_path": out_str,
        "dry_run": dry_run,
        "input_bytes": input_bytes,
        "output_bytes": output_bytes,
        "compression_ratio": ratio,
        "plan": report,
    }


def validate_netcdf(
    path: str | os.PathLike[str],
    *,
    verify_decompress: bool = True,
    max_chunk_bytes: int | None = None,
    cf_version: str | None = None,
    strict: bool = False,
    check_coord_monotonic: bool = False,
    check_recommended_metadata: bool = True,
    check_standard_names: bool = True,
    standard_name_table_xml: str | os.PathLike[str] | None = None,
    security: Any = None,
) -> dict[str, Any]:
    """Run structural integrity/checksum scanning plus CF-1.x validation.

    Returns a JSON-serializable dict with ``integrity``, ``cf``, ``valid``,
    and CI-friendly ``exit_code`` (``0`` pass, ``1`` integrity or CF failure).
    """
    from ._netcdfrust_rs import lint_cf, scan_file

    target = os.fspath(path)
    scan_raw = scan_file(
        target,
        verify_decompress=verify_decompress,
        max_chunk_bytes=max_chunk_bytes,
        security=security,
    )
    integrity_exit = int(scan_raw["exit_code"])
    integrity = _parse_json_report(scan_raw)
    integrity["exit_code"] = integrity_exit
    if integrity_exit != 0:
        return {
            "path": target,
            "valid": False,
            "exit_code": 1,
            "integrity": integrity,
            "cf": None,
        }

    cf_report = lint_cf(
        target,
        cf_version=cf_version,
        strict=strict,
        check_coord_monotonic=check_coord_monotonic,
        check_recommended_metadata=check_recommended_metadata,
        check_standard_names=check_standard_names,
        standard_name_table_xml=(
            os.fspath(standard_name_table_xml) if standard_name_table_xml is not None else None
        ),
        security=security,
    )
    cf_exit = int(cf_report.exit_code(strict))
    cf_payload = json.loads(cf_report.to_json())
    cf_payload["exit_code"] = cf_exit

    exit_code = 0 if (integrity_exit == 0 and cf_exit == 0) else 1
    return {
        "path": target,
        "valid": exit_code == 0,
        "exit_code": exit_code,
        "integrity": integrity,
        "cf": cf_payload,
    }


_TRACE_LOCK = threading.Lock()
_TRACE_DEPTH = 0
_TRACE_SAVED_LEVEL: int | None = None
_TRACE_LOCAL = threading.local()


def _active_trace_report() -> TraceIoReport | None:
    stack: list[TraceIoReport] | None = getattr(_TRACE_LOCAL, "stack", None)
    return stack[-1] if stack else None


@dataclass
class TraceIoReport:
    """JSON- and Chrome-Trace-serializable report returned by :func:`trace_io`."""

    level: str = "summary"
    profiles: list[dict[str, Any]] = field(default_factory=list)

    def add_profile(self, profile: dict[str, Any]) -> None:
        self.profiles.append(profile)

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "profiles": [
                json.loads(p["json"]) if isinstance(p.get("json"), str) else p for p in self.profiles
            ],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    def to_chrome_trace_jsonl(self) -> str:
        return "".join(str(p.get("chrome_trace_jsonl", "")) for p in self.profiles)


@contextlib.contextmanager
def trace_io(level: str = "summary") -> Iterator[TraceIoReport]:
    """Context manager activating ``NETCDFRUST_LOG_LEVEL`` diagnostics with thread-safe refcounting."""
    from ._netcdfrust_rs import get_log_level, set_log_level

    global _TRACE_DEPTH, _TRACE_SAVED_LEVEL
    with _TRACE_LOCK:
        saved = get_log_level() if _TRACE_DEPTH == 0 else None
        env_raw = os.environ.get("NETCDFRUST_LOG_LEVEL")
        if env_raw is not None:
            set_log_level(env_raw)
        elif level in ("detailed", "trace"):
            set_log_level(5)
        elif level == "summary":
            set_log_level(3)
        if _TRACE_DEPTH == 0:
            _TRACE_SAVED_LEVEL = saved
        _TRACE_DEPTH += 1
    report = TraceIoReport(level=level)
    stack: list[TraceIoReport] | None = getattr(_TRACE_LOCAL, "stack", None)
    if stack is None:
        stack = []
        _TRACE_LOCAL.stack = stack
    stack.append(report)
    try:
        yield report
    finally:
        stack.pop()
        with _TRACE_LOCK:
            _TRACE_DEPTH -= 1
            if _TRACE_DEPTH == 0 and _TRACE_SAVED_LEVEL is not None:
                set_log_level(_TRACE_SAVED_LEVEL)
                _TRACE_SAVED_LEVEL = None


def _resolve_ensemble_budget_kwargs(
    *,
    max_mem_bytes: int | None,
    auto_stream: str | None,
    offline_storage_policy: str | None,
    jobs: int | None,
) -> tuple[int | None, str, str, int | None]:
    from .budget import get_resource_budget

    active = get_resource_budget()
    eff_mem = max_mem_bytes if max_mem_bytes is not None else (active.max_mem if active is not None else None)
    eff_stream: str = (
        auto_stream
        if auto_stream is not None
        else (active.auto_stream if active is not None and active.auto_stream is not None else "auto")
    )
    eff_offline: str = (
        offline_storage_policy
        if offline_storage_policy is not None
        else (
            active.policy.offline_storage_policy
            if active is not None and active.policy is not None
            else "sequential"
        )
    )
    eff_jobs = jobs if jobs is not None else (active.num_threads if active is not None else None)
    return eff_mem, eff_stream, eff_offline, eff_jobs


def ensemble_mean(
    inputs: Sequence[str | os.PathLike[str]],
    output: str | os.PathLike[str],
    *,
    variables: Sequence[str] | None = None,
    include_coords: bool = True,
    max_mem_bytes: int | None = None,
    auto_stream: str | None = None,
    offline_storage_policy: str | None = None,
    storage_medium: str | None = None,
    format: str | None = None,
    deflate_level: int | None = None,
    shuffle: bool | None = None,
    fletcher32: bool | None = None,
    append_history: bool = False,
    history_entry: str | None = None,
    jobs: int | None = None,
    dry_run: bool = False,
    max_open_files: int | None = None,
    chunk_cache_bytes: int | None = None,
    chunk_cache_slots: int | None = None,
    security: Any = None,
) -> dict[str, Any]:
    """Compute a single-pass O(1)-memory streaming ensemble mean across ``inputs`` (``ncra`` parity)."""
    from ._netcdfrust_rs import ensemble_mean as rs_ensemble_mean

    eff_mem, eff_stream, eff_offline, eff_jobs = _resolve_ensemble_budget_kwargs(
        max_mem_bytes=max_mem_bytes,
        auto_stream=auto_stream,
        offline_storage_policy=offline_storage_policy,
        jobs=jobs,
    )
    raw = rs_ensemble_mean(
        [os.fspath(p) for p in inputs],
        os.fspath(output),
        variables=list(variables) if variables is not None else None,
        include_coords=include_coords,
        max_mem_bytes=eff_mem,
        auto_stream=eff_stream,
        offline_storage_policy=eff_offline,
        storage_medium=storage_medium,
        format=format,
        deflate_level=deflate_level,
        shuffle=shuffle,
        fletcher32=fletcher32,
        append_history=append_history,
        history_entry=history_entry,
        jobs=eff_jobs,
        dry_run=dry_run,
        max_open_files=max_open_files,
        chunk_cache_bytes=chunk_cache_bytes,
        chunk_cache_slots=chunk_cache_slots,
        security=security,
    )
    return _parse_json_report(raw)


def ensemble_diff(
    left: str | os.PathLike[str],
    right: str | os.PathLike[str],
    output: str | os.PathLike[str],
    *,
    op: str = "sub",
    variables: Sequence[str] | None = None,
    include_coords: bool = True,
    max_mem_bytes: int | None = None,
    auto_stream: str | None = None,
    offline_storage_policy: str | None = None,
    storage_medium: str | None = None,
    format: str | None = None,
    deflate_level: int | None = None,
    shuffle: bool | None = None,
    fletcher32: bool | None = None,
    append_history: bool = False,
    history_entry: str | None = None,
    jobs: int | None = None,
    dry_run: bool = False,
    max_open_files: int | None = None,
    chunk_cache_bytes: int | None = None,
    chunk_cache_slots: int | None = None,
    security: Any = None,
) -> dict[str, Any]:
    """Compute a streaming element-wise difference/anomaly between ``left`` and ``right`` (``ncbo`` parity)."""
    from ._netcdfrust_rs import ensemble_diff as rs_ensemble_diff

    eff_mem, eff_stream, eff_offline, eff_jobs = _resolve_ensemble_budget_kwargs(
        max_mem_bytes=max_mem_bytes,
        auto_stream=auto_stream,
        offline_storage_policy=offline_storage_policy,
        jobs=jobs,
    )
    raw = rs_ensemble_diff(
        os.fspath(left),
        os.fspath(right),
        os.fspath(output),
        op=op,
        variables=list(variables) if variables is not None else None,
        include_coords=include_coords,
        max_mem_bytes=eff_mem,
        auto_stream=eff_stream,
        offline_storage_policy=eff_offline,
        storage_medium=storage_medium,
        format=format,
        deflate_level=deflate_level,
        shuffle=shuffle,
        fletcher32=fletcher32,
        append_history=append_history,
        history_entry=history_entry,
        jobs=eff_jobs,
        dry_run=dry_run,
        max_open_files=max_open_files,
        chunk_cache_bytes=chunk_cache_bytes,
        chunk_cache_slots=chunk_cache_slots,
        security=security,
    )
    return _parse_json_report(raw)
