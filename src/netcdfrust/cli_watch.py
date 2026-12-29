"""Live read-only SWMR and chunk-throughput inspector (``netcdf-rust watch``)."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
import sys
import time
from typing import IO, Any

from ._console import Column, Console, Panel, Table, Text
from .cli import _format_byte_size, _shape_numel

_HDF5_SIGNATURE = b"\x89HDF\r\n\x1a\n"
_HDF5_SUPERBLOCK_V3 = 3
_SWMR_WRITE_FLAG = 0x04
_WRITE_ACCESS_FLAG = 0x01
_SPARK_UNICODE = "▁▂▃▄▅▆▇█"
_SPARK_ASCII = "._-=+*#%"


@dataclass(frozen=True)
class WatchConfig:
    """Typed configuration for ``netcdf-rust watch`` polling, telemetry, and display."""

    path: str
    interval: float = 1.0
    once: bool = False
    max_iterations: int | None = None
    json_output: bool = False
    variables: tuple[str, ...] | None = None
    group: str | None = None
    width: int | None = None
    color_mode: str = "auto"
    plain: bool = False
    clear_screen: bool = True
    profile_io: bool = True
    trace_level: str = "summary"
    chunk_cache_bytes: int | None = None
    chunk_cache_slots: int | None = None
    history_window: int = 8
    file_locking: str = "none"
    consistency_policy: str = "ignore"
    storage_mode: str = "file"
    io_max_retries: int = 2
    retry_estale: bool = True
    superblock_scan_offsets: tuple[int, ...] = (0, 512, 1024, 2048, 4096)
    security: Any = None

    def validate(self) -> None:
        if not self.path:
            raise ValueError("path must be a non-empty file path")
        if not math.isfinite(self.interval) or self.interval <= 0.0:
            raise ValueError(f"interval must be finite and > 0, got {self.interval!r}")
        if self.max_iterations is not None and self.max_iterations < 1:
            raise ValueError(f"max_iterations must be >= 1, got {self.max_iterations!r}")
        if self.history_window < 1:
            raise ValueError(f"history_window must be >= 1, got {self.history_window!r}")
        if self.trace_level not in ("summary", "detailed"):
            raise ValueError(f"trace_level must be 'summary' or 'detailed', got {self.trace_level!r}")
        if self.color_mode not in ("auto", "always", "never"):
            raise ValueError(f"color_mode must be 'auto', 'always', or 'never', got {self.color_mode!r}")

    def effective_max_iterations(self) -> int | None:
        if self.once:
            return 1
        return self.max_iterations


def _format_rate(bytes_per_s: float | None) -> str:
    if bytes_per_s is None or not math.isfinite(bytes_per_s):
        return "-"
    return f"{_format_byte_size(max(0.0, bytes_per_s))}/s"


def _render_sparkline(samples: list[float], *, use_unicode: bool) -> str:
    if not samples:
        return "-"
    glyphs = _SPARK_UNICODE if use_unicode else _SPARK_ASCII
    peak = max(samples)
    if peak <= 0.0:
        return glyphs[0] * len(samples)
    last_idx = len(glyphs) - 1
    out: list[str] = []
    for val in samples:
        ratio = max(0.0, min(1.0, val / peak))
        idx = min(last_idx, round(ratio * last_idx))
        out.append(glyphs[idx])
    return "".join(out)


def _probe_swmr_flags(path: str, scan_offsets: tuple[int, ...]) -> dict[str, Any]:
    """Read HDF5 superblock v3 consistency flags locklessly with O(1) bounded reads."""
    try:
        with open(path, "rb") as fh:
            for offset in scan_offsets:
                fh.seek(offset)
                hdr = fh.read(12)
                if len(hdr) < 12:
                    continue
                if hdr[:8] == _HDF5_SIGNATURE:
                    version = hdr[8]
                    flags = hdr[11] if version >= _HDF5_SUPERBLOCK_V3 else 0
                    return {
                        "container": "hdf5",
                        "superblock_version": version,
                        "consistency_flags": flags,
                        "write_access": bool(flags & _WRITE_ACCESS_FLAG),
                        "swmr_active": bool(flags & _SWMR_WRITE_FLAG),
                    }
    except OSError:
        pass
    return {
        "container": "other",
        "superblock_version": None,
        "consistency_flags": None,
        "write_access": False,
        "swmr_active": False,
    }


def _var_filter_summary(filters: list[dict[str, Any]]) -> str:
    if not filters:
        return "none"
    names: list[str] = []
    for flt in filters:
        name = str(flt.get("name") or f"id={flt.get('id')}")
        cd = flt.get("client_data")
        if isinstance(cd, list) and cd and name in ("deflate", "zstd"):
            names.append(f"{name}({cd[0]})")
        else:
            names.append(name)
    return "+".join(names)


def poll_watch_snapshot(
    config: WatchConfig,
    *,
    iteration: int,
    prev_state: dict[str, Any] | None = None,
    throughput_history: deque[float] | None = None,
    now_monotonic: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Collect a single read-only SWMR metadata, chunk-ratio, and ``trace_io`` snapshot."""
    from ._netcdfrust_rs import NcFileHandle, profile_netcdf_read
    from .ops import trace_io

    now_mono = time.monotonic() if now_monotonic is None else now_monotonic
    ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    file_size_bytes = os.path.getsize(config.path) if os.path.isfile(config.path) else 0
    swmr_info = _probe_swmr_flags(config.path, config.superblock_scan_offsets)

    handle = NcFileHandle.open(
        config.path,
        storage_mode=config.storage_mode,
        file_locking=config.file_locking,
        consistency_policy=config.consistency_policy,
        io_max_retries=config.io_max_retries,
        retry_estale=config.retry_estale,
        security=config.security,
    )
    try:
        file_format = str(handle.format)
        storage_medium = str(handle.storage_medium)
        filesystem_kind = str(handle.filesystem_kind)
        resolved_storage_mode = str(handle.resolved_storage_mode)
        dims_raw, vars_raw, _g_attrs, _children = handle.group_metadata(
            group_path=config.group, schema_version=1
        )
        group_norm = config.group.strip("/") if config.group else ""
        if config.variables:
            manifests: dict[str, dict[str, Any]] = {}
            for name in config.variables:
                clean_name = name.strip("/")
                if group_norm and "/" not in clean_name:
                    key = f"{group_norm}/{clean_name}"
                    vname = clean_name
                    gpath: str | None = config.group
                elif "/" in clean_name:
                    key = clean_name
                    parts = clean_name.rsplit("/", 1)
                    gpath = f"/{parts[0]}"
                    vname = parts[1]
                else:
                    key = clean_name
                    vname = clean_name
                    gpath = config.group
                manifests[key] = handle.variable_manifest(vname, group_path=gpath)
        elif group_norm:
            manifests = {}
            for entry in vars_raw:
                vname = str(entry[0])
                key = f"{group_norm}/{vname}"
                manifests[key] = handle.variable_manifest(vname, group_path=config.group)
        else:
            manifests = handle.all_variable_manifests()
    finally:
        del handle

    prev_unlim: dict[str, int] = (prev_state or {}).get("unlimited_sizes", {})
    prev_mono: float | None = (prev_state or {}).get("monotonic")
    dt = (now_mono - prev_mono) if (prev_mono is not None and now_mono > prev_mono) else None

    dimensions: list[dict[str, Any]] = []
    current_unlim: dict[str, int] = {}
    for dname, dsize, is_unlim in dims_raw:
        size_i = int(dsize)
        delta = (size_i - prev_unlim[dname]) if (is_unlim and dname in prev_unlim) else 0
        rate = (delta / dt) if (is_unlim and dt is not None and dname in prev_unlim) else None
        if is_unlim:
            current_unlim[dname] = size_i
        dimensions.append(
            {
                "name": str(dname),
                "size": size_i,
                "unlimited": bool(is_unlim),
                "delta": delta,
                "rate_per_s": rate,
            }
        )

    var_rows: list[dict[str, Any]] = []
    total_chunks = 0
    total_compressed_bytes = 0
    total_logical_bytes = 0
    for vname, m in sorted(manifests.items()):
        shape = [int(x) for x in m.get("dataset_shape", ())]
        cshape = [int(x) for x in m.get("chunk_shape", ())]
        elem_size = int(m.get("element_size", 1) or 1)
        logical_b = _shape_numel(shape) * elem_size
        lengths = m.get("lengths", ())
        compressed_b = sum(int(x) for x in lengths) if len(lengths) > 0 else logical_b
        chunk_count = int(m.get("chunk_count", 0))
        ratio = (logical_b / compressed_b) if compressed_b > 0 else None
        total_chunks += chunk_count
        total_compressed_bytes += compressed_b
        total_logical_bytes += logical_b
        var_rows.append(
            {
                "name": vname,
                "layout": str(m.get("layout", "contiguous")),
                "dtype": str(m.get("dtype", "")),
                "shape": shape,
                "chunk_shape": cshape,
                "chunk_count": chunk_count,
                "compressed_bytes": compressed_b,
                "logical_bytes": logical_b,
                "compression_ratio": round(ratio, 4) if ratio is not None else None,
                "filters": _var_filter_summary(list(m.get("filters") or [])),
            }
        )

    prev_file_size: int | None = (prev_state or {}).get("file_size_bytes")
    prev_comp: int | None = (prev_state or {}).get("total_compressed_bytes")
    prev_log: int | None = (prev_state or {}).get("total_logical_bytes")
    file_delta = (file_size_bytes - prev_file_size) if prev_file_size is not None else 0
    comp_delta = (total_compressed_bytes - prev_comp) if prev_comp is not None else 0
    log_delta = (total_logical_bytes - prev_log) if prev_log is not None else 0
    file_tp = (max(0, file_delta) / dt) if dt is not None else None
    chunk_tp = (max(0, comp_delta) / dt) if dt is not None else None
    logical_tp = (max(0, log_delta) / dt) if dt is not None else None

    if throughput_history is not None and chunk_tp is not None:
        throughput_history.append(chunk_tp)
    curve_samples = list(throughput_history) if throughput_history is not None else []

    changed = (
        prev_state is None
        or file_size_bytes != prev_file_size
        or current_unlim != prev_unlim
        or total_chunks != prev_state.get("total_chunks")
    )
    io_telemetry: dict[str, Any] | None = (prev_state or {}).get("io_telemetry")
    io_skipped_reason: str | None = None
    if not config.profile_io:
        io_telemetry = None
        io_skipped_reason = "disabled"
    elif storage_medium == "tape_or_offline":
        io_telemetry = None
        io_skipped_reason = "tape_or_offline"
    elif changed or io_telemetry is None:
        if (config.variables or group_norm) and not manifests:
            io_telemetry = None
            io_skipped_reason = "no_matching_variables"
        else:
            with trace_io(level=config.trace_level) as trace_report:
                trace_vars = list(manifests.keys()) if (config.variables or group_norm) else None
                prof = profile_netcdf_read(
                    config.path,
                    variables=trace_vars,
                    level=config.trace_level,
                    chunk_cache_bytes=config.chunk_cache_bytes,
                    chunk_cache_slots=config.chunk_cache_slots,
                    security=config.security,
                )
                trace_report.add_profile(prof)
                io_telemetry = {
                    "read_ops": int(prof["read_ops"]),
                    "metadata_bytes": int(prof["metadata_bytes"]),
                    "index_bytes": int(prof["index_bytes"]),
                    "payload_bytes": int(prof["payload_bytes"]),
                    "fetched_bytes": int(prof["fetched_bytes"]),
                    "logical_bytes": int(prof["logical_bytes"]),
                    "decoded_bytes": int(prof["decoded_bytes"]),
                    "chunks_decoded": int(prof["chunks_decoded"]),
                    "cache_hits": int(prof["cache_hits"]),
                    "cache_misses": int(prof["cache_misses"]),
                    "read_amplification": float(prof["read_amplification"]),
                    "decode_amplification": float(prof["decode_amplification"]),
                }

    snapshot = {
        "iteration": iteration,
        "timestamp_utc": ts_utc,
        "path": config.path,
        "format": file_format,
        "storage_medium": storage_medium,
        "filesystem_kind": filesystem_kind,
        "resolved_storage_mode": resolved_storage_mode,
        "swmr": swmr_info,
        "file_size_bytes": file_size_bytes,
        "file_delta_bytes": file_delta,
        "file_throughput_bytes_per_s": file_tp,
        "total_chunks": total_chunks,
        "total_compressed_bytes": total_compressed_bytes,
        "total_logical_bytes": total_logical_bytes,
        "chunk_throughput_bytes_per_s": chunk_tp,
        "logical_throughput_bytes_per_s": logical_tp,
        "throughput_curve_bytes_per_s": curve_samples,
        "dimensions": dimensions,
        "variables": var_rows,
        "trace_io": io_telemetry,
        "trace_io_skipped": io_skipped_reason,
    }
    next_state = {
        "monotonic": now_mono,
        "file_size_bytes": file_size_bytes,
        "unlimited_sizes": current_unlim,
        "total_chunks": total_chunks,
        "total_compressed_bytes": total_compressed_bytes,
        "total_logical_bytes": total_logical_bytes,
        "io_telemetry": io_telemetry,
    }
    return snapshot, next_state


def render_watch_snapshot(snapshot: dict[str, Any], config: WatchConfig, *, file: IO[str]) -> str:
    """Render a snapshot panel using ``_console`` with Unicode/CJK width alignment."""
    is_tty = bool(getattr(file, "isatty", lambda: False)())
    is_plain = bool(config.plain)
    color_mode = "never" if is_plain else config.color_mode
    console = Console(file=file, width=config.width, color_mode=color_mode, plain=is_plain)

    swmr_active = bool((snapshot.get("swmr") or {}).get("swmr_active"))
    badge = f"{snapshot['format']} SWMR" if swmr_active else str(snapshot["format"])
    badge_style = "unlimited" if swmr_active else "healthy"

    curve = _render_sparkline(
        list(snapshot.get("throughput_curve_bytes_per_s") or []),
        use_unicode=console.use_unicode,
    )
    meta_line = (
        Text("Path: ", "dim")
        .append(str(snapshot["path"]), "body")
        .append("  Iter: ", "dim")
        .append(str(snapshot["iteration"]), "shape")
        .append("  Time: ", "dim")
        .append(str(snapshot["timestamp_utc"]), "dim")
    )
    medium_line = (
        Text("Medium: ", "dim")
        .append(str(snapshot["storage_medium"]), "storage")
        .append(" (", "dim")
        .append(str(snapshot["filesystem_kind"]), "body")
        .append(", mode=", "dim")
        .append(str(snapshot["resolved_storage_mode"]), "body")
        .append(")  Size: ", "dim")
        .append(_format_byte_size(snapshot["file_size_bytes"]), "shape")
        .append(f" ({int(snapshot['file_delta_bytes']):+d} B)", "dim")
    )
    tp_line = (
        Text("Throughput: ", "dim")
        .append(_format_rate(snapshot["chunk_throughput_bytes_per_s"]), "data_var")
        .append(" chunk / ", "dim")
        .append(_format_rate(snapshot["logical_throughput_bytes_per_s"]), "coord")
        .append(" logical  Curve: ", "dim")
        .append(curve, "unlimited")
    )

    dim_rows: list[list[Text]] = []
    for dim in snapshot.get("dimensions", []):
        delta_str = f"+{dim['delta']}" if dim["delta"] >= 0 else str(dim["delta"])
        rate_str = f"{dim['rate_per_s']:.2f}/s" if dim["rate_per_s"] is not None else "-"
        kind_text = Text("UNLIMITED", "unlimited") if dim["unlimited"] else Text("fixed", "dim")
        dim_rows.append(
            [
                Text(str(dim["name"]), "dim_axis"),
                Text(str(dim["size"]), "shape"),
                Text(delta_str if dim["unlimited"] else "-", "body"),
                Text(rate_str if dim["unlimited"] else "-", "body"),
                kind_text,
            ]
        )
    dim_table = Table(
        [
            Column("Dimension", no_wrap=True),
            Column("Size", no_wrap=True),
            Column("Delta", no_wrap=True),
            Column("Rate", no_wrap=True),
            Column("Kind", no_wrap=True),
        ],
        dim_rows,
    )

    var_rows: list[list[Text]] = []
    for var in snapshot.get("variables", []):
        ratio = var["compression_ratio"]
        ratio_str = f"{ratio:.2f}x" if ratio is not None else "-"
        var_rows.append(
            [
                Text(str(var["name"]), "data_var"),
                Text(str(tuple(var["shape"])), "shape"),
                Text(str(tuple(var["chunk_shape"])) if var["chunk_shape"] else "-", "coord"),
                Text(str(var["chunk_count"]), "body"),
                Text(_format_byte_size(var["compressed_bytes"]), "body"),
                Text(ratio_str, "attr"),
                Text(str(var["filters"]), "dim"),
            ]
        )
    var_table = Table(
        [
            Column("Variable", no_wrap=True),
            Column("Shape", no_wrap=True),
            Column("Chunks", no_wrap=True),
            Column("Count", no_wrap=True),
            Column("OnDisk", no_wrap=True),
            Column("Ratio", no_wrap=True),
            Column("Filters", min_width=8),
        ],
        var_rows,
    )

    panels: list[Panel] = [
        Panel(
            [meta_line, medium_line, tp_line],
            title=os.path.basename(str(snapshot["path"])) or str(snapshot["path"]),
            badge=badge,
            badge_style=badge_style,
        ),
        Panel([dim_table], title="Dimensions"),
        Panel([var_table], title="Chunks & Compression"),
    ]

    io_tel = snapshot.get("trace_io")
    if io_tel is not None:
        io_line = (
            Text("trace_io: ", "heading")
            .append(f"ops={io_tel['read_ops']} ", "body")
            .append(f"fetched={_format_byte_size(io_tel['fetched_bytes'])} ", "coord")
            .append(f"decoded={_format_byte_size(io_tel['decoded_bytes'])} ", "data_var")
            .append(f"chunks={io_tel['chunks_decoded']} ", "body")
            .append(f"read_amp={io_tel['read_amplification']:.2f}x ", "attr")
            .append(f"hits={io_tel['cache_hits']} misses={io_tel['cache_misses']}", "dim")
        )
        panels.append(Panel([io_line], title="I/O Telemetry"))
    elif snapshot.get("trace_io_skipped"):
        panels.append(
            Panel(
                [Text(f"trace_io skipped ({snapshot['trace_io_skipped']})", "dim")],
                title="I/O Telemetry",
            )
        )

    rendered = console.render(*panels)
    if config.clear_screen and is_tty and not is_plain and not config.once:
        return "\x1b[2J\x1b[H" + rendered
    return rendered


def run_watch(
    config: WatchConfig,
    *,
    stdout: IO[str] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> int:
    """Poll SWMR metadata and I/O telemetry until stopped, max_iterations, or broken pipe."""
    config.validate()
    out = sys.stdout if stdout is None else stdout
    max_iters = config.effective_max_iterations()
    history: deque[float] = deque(maxlen=config.history_window)
    prev_state: dict[str, Any] | None = None
    iteration = 0

    try:
        while max_iters is None or iteration < max_iters:
            iteration += 1
            snapshot, prev_state = poll_watch_snapshot(
                config,
                iteration=iteration,
                prev_state=prev_state,
                throughput_history=history,
            )
            if config.json_output:
                payload = json.dumps(snapshot, indent=2) if max_iters == 1 else json.dumps(snapshot)
                out.write(payload + "\n")
            else:
                out.write(render_watch_snapshot(snapshot, config, file=out))
            out.flush()
            if max_iters is not None and iteration >= max_iters:
                break
            sleep_fn(config.interval)
    except KeyboardInterrupt:
        return 0
    except BrokenPipeError:
        try:
            devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull, sys.stdout.fileno())
            os.close(devnull)
        except OSError:
            pass
        return 0
    return 0
