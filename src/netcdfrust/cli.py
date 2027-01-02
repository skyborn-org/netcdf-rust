"""CLI entrypoint for inspecting, comparing, checking, dumping, and compiling NetCDF files without C libraries."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
import signal
import sys
import tempfile
from pathlib import Path
from typing import Any


def _atomic_write_text(path: str | os.PathLike[str], text: str) -> None:
    target = os.fspath(path)
    parent = os.path.dirname(os.path.abspath(target)) or "."
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".nc_cli_", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _wants_json_output(args: argparse.Namespace) -> bool:
    return bool(getattr(args, "json", False) or getattr(args, "format", None) == "json")


def _emit_json_error(exc: Exception) -> None:
    payload = {"error": {"type": type(exc).__name__, "message": str(exc)}}
    print(json.dumps(payload), file=sys.stderr)


def _handle_cli_error(
    args: argparse.Namespace,
    exc: Exception,
    *,
    exit_code: int = 2,
    preserve_exit_code: bool = False,
) -> int:
    if _wants_json_output(args):
        if preserve_exit_code:
            _emit_json_error(exc)
            return exit_code
        raise exc
    print(f"error: {exc}", file=sys.stderr)
    return exit_code


def _emit_output(text: str, output_path: str | None = None, *, end: str = "\n") -> None:
    payload = text if text.endswith(end) or not end else text + end
    if output_path is not None:
        _atomic_write_text(output_path, payload)
        return
    sys.stdout.write(payload)
    sys.stdout.flush()


def _normalize_report_payload(report: Any) -> Any:
    if isinstance(report, dict) and isinstance(report.get("json"), str):
        return json.loads(report["json"])
    return report


def _format_op_summary(
    command: str,
    payload: Any,
    *,
    output_path: str | None = None,
    input_path: str | None = None,
) -> str:
    if not isinstance(payload, dict):
        return str(payload)
    prefix = "Dry run: " if payload.get("dry_run") else ""
    out = output_path or payload.get("output_path") or payload.get("output") or ""

    if command == "trace":
        target = input_path or payload.get("path") or ""
        read_ops = int(payload.get("read_ops", 0))
        fetched = _format_byte_size(payload.get("fetched_bytes", 0))
        logical = _format_byte_size(payload.get("logical_bytes", 0))
        chunks = int(payload.get("chunks_decoded", 0))
        read_amp = float(payload.get("read_amplification", 0.0))
        return (
            f"Trace {target}: read_ops={read_ops}, fetched={fetched}, "
            f"logical={logical}, chunks_decoded={chunks}, read_amp={read_amp:.2f}x"
        )

    if command == "recover":
        health = payload.get("health")
        fmt = health.get("format", "unknown") if isinstance(health, dict) else "unknown"
        intact_raw = int(payload.get("intact_chunks_copied_raw", 0))
        intact_rec = int(payload.get("intact_chunks_recoded", 0))
        filled = int(payload.get("filled_chunks", 0))
        return (
            f"Recovered {out} (format={fmt}, intact_raw={intact_raw}, "
            f"intact_recoded={intact_rec}, filled_chunks={filled})"
        )

    if command == "repack":
        engine = payload.get("engine", "repack")
        in_sz = _format_byte_size(payload.get("input_bytes", 0))
        if payload.get("dry_run"):
            return f"Dry run: repack ({engine}, input={in_sz}) -> {out}"
        out_bytes = payload.get("output_bytes")
        out_sz = _format_byte_size(out_bytes) if out_bytes is not None else "n/a"
        ratio = payload.get("compression_ratio")
        ratio_part = f"ratio={ratio}x, " if ratio is not None else ""
        return f"Repacked {in_sz} -> {out_sz} ({ratio_part}engine={engine}) -> {out}"

    if command in ("ensemble-mean", "ensemble-diff", "anomaly"):
        op = payload.get("operation", command)
        n_in = int(payload.get("input_count", 0))
        vars_list = payload.get("variables")
        n_vars = len(vars_list) if isinstance(vars_list, list) else 0
        fmt = payload.get("target_format", "NETCDF4")
        peak = _format_byte_size(payload.get("peak_working_set_bytes", 0))
        return f"{prefix}{op}: {n_in} inputs, {n_vars} variables (format={fmt}, peak_mem={peak}) -> {out}"

    if "plans" in payload:
        plans = payload.get("plans")
        n_vars = len(plans) if isinstance(plans, dict) else 0
        stages = int(payload.get("max_stage_count", 1))
        spills = int(payload.get("spill_files_created", 0))
        verb = "Rechunked" if command == "rechunk" else "Copied"
        return f"{prefix}{verb} {n_vars} variables (stages={stages}, spill_files={spills}) -> {out}"

    if "variables" in payload and isinstance(payload["variables"], list):
        n_vars = len(payload["variables"])
        fmt = payload.get("format", "NETCDF4")
        verb = "Subset" if command == "subset" else "Copied"
        return f"{prefix}{verb} {n_vars} variables (format={fmt}) -> {out}"

    verbs = {
        "cat": "Concatenated",
        "subset": "Subset",
        "convert": "Converted",
        "copy": "Copied",
    }
    verb = verbs.get(command, command.capitalize())
    n_vars = int(payload.get("variable_count", len(payload.get("entries", []))))
    fmt = payload.get("target_format", "NETCDF4")
    raw_chunks = int(payload.get("raw_chunks_copied", 0))
    recoded = int(payload.get("chunks_recoded", 0))
    logical = _format_byte_size(payload.get("logical_bytes_total", 0))
    return (
        f"{prefix}{verb} {n_vars} variables (format={fmt}, raw_chunks={raw_chunks}, "
        f"recoded_chunks={recoded}, logical={logical}) -> {out}"
    )


def _emit_command_report(
    args: argparse.Namespace,
    report: Any,
    *,
    output_path: str | None = None,
    input_path: str | None = None,
) -> None:
    payload = _normalize_report_payload(report)
    if _wants_json_output(args):
        _emit_output(json.dumps(payload, indent=2), None)
    else:
        _emit_output(
            _format_op_summary(
                str(args.command),
                payload,
                output_path=output_path,
                input_path=input_path,
            ),
            None,
        )


def _parse_bbox(raw: str | None) -> tuple[float, float, float, float] | None:
    if raw is None:
        return None
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 4:
        raise ValueError("--bbox expects min_lon,min_lat,max_lon,max_lat")
    return (float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]))


def _parse_coord_filters(items: list[str] | None) -> list[tuple[str, float, float]] | None:
    if not items:
        return None
    out: list[tuple[str, float, float]] = []
    for raw in items:
        if "=" not in raw or ":" not in raw:
            raise ValueError(f"--filter expects dim=min:max, got {raw!r}")
        dim, bounds = raw.split("=", 1)
        lo_s, hi_s = bounds.split(":", 1)
        out.append((dim.strip(), float(lo_s.strip()), float(hi_s.strip())))
    return out


def _compute_var_stats(ds: Any, var_name: str, *, slab_elems: int = 1_048_576) -> dict[str, Any]:
    import numpy as np  # noqa: TID251

    var = ds.variables[var_name]
    shape = tuple(int(d) for d in var.shape)
    dtype_str = str(var.dtype)
    total = 1
    for d in shape:
        total *= d
    attrs = dict(getattr(var, "attrs", {}) or {})
    fill_raw = attrs.get("_FillValue")
    if total == 0 or not dtype_str.startswith(("int", "uint", "float", "i", "u", "f")):
        return {
            "count": total,
            "finite_count": 0,
            "nan_count": 0,
            "fill_count": 0,
            "min": None,
            "max": None,
            "mean": None,
            "std": None,
        }
    outer = shape[0] if shape else 1
    inner = max(1, total // outer) if shape else 1
    step = max(1, slab_elems // inner) if shape else 1
    finite_count = 0
    nan_count = 0
    fill_count = 0
    vmin: float | None = None
    vmax: float | None = None
    total_sum = 0.0
    total_sq = 0.0
    for start in range(0, outer, step):
        stop = min(outer, start + step)
        slab = np.asarray(var[start:stop] if shape else var[()]).astype(np.float64, copy=False).ravel()
        if fill_raw is not None:
            try:
                fv = float(fill_raw)
                if np.isnan(fv):
                    is_fill = np.isnan(slab)
                else:
                    is_fill = slab == fv
                fill_count += int(np.count_nonzero(is_fill))
                slab = slab[~is_fill]
            except (TypeError, ValueError):
                pass
        is_nan = np.isnan(slab)
        nan_count += int(np.count_nonzero(is_nan))
        finite = slab[np.isfinite(slab)]
        if finite.size == 0:
            continue
        f_min = float(np.min(finite))
        f_max = float(np.max(finite))
        vmin = f_min if vmin is None else min(vmin, f_min)
        vmax = f_max if vmax is None else max(vmax, f_max)
        finite_count += int(finite.size)
        total_sum += float(np.sum(finite))
        total_sq += float(np.sum(finite * finite))
    mean = (total_sum / finite_count) if finite_count > 0 else None
    std: float | None = None
    if finite_count > 0 and mean is not None:
        var_val = max(0.0, (total_sq / finite_count) - (mean * mean))
        std = float(np.sqrt(var_val))
    return {
        "count": total,
        "finite_count": finite_count,
        "nan_count": nan_count,
        "fill_count": fill_count,
        "min": vmin,
        "max": vmax,
        "mean": mean,
        "std": std,
    }


def _add_security_args(parser: argparse.ArgumentParser) -> None:
    sec = parser.add_argument_group("security limits")
    sec.add_argument(
        "--untrusted",
        action="store_true",
        help="Apply strict SecurityLimits.untrusted() preset.",
    )
    sec.add_argument("--max-chunk-bytes", type=int, default=None, help="Per-chunk byte ceiling.")
    sec.add_argument(
        "--max-object-header-bytes",
        type=int,
        default=None,
        help="Object header byte ceiling.",
    )
    sec.add_argument(
        "--max-metadata-cache-bytes",
        type=int,
        default=None,
        help="Metadata cache byte ceiling.",
    )
    sec.add_argument(
        "--max-total-alloc-bytes",
        type=int,
        default=None,
        help="Cumulative allocation byte ceiling.",
    )
    sec.add_argument(
        "--max-external-file-opens",
        type=int,
        default=None,
        help="Maximum external file opens.",
    )
    sec.add_argument(
        "--max-filter-expansion-ratio",
        type=int,
        default=None,
        help="Maximum filter expansion ratio.",
    )


def _parse_max_mem_arg(raw: str) -> int:
    from .budget import parse_memory_size_bytes

    try:
        return parse_memory_size_bytes(raw, name="--max-mem")
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _add_max_mem_arg(
    parser: argparse.ArgumentParser,
    *,
    help: str = "Memory budget (bytes or IEC size string like 64MiB).",
) -> None:
    parser.add_argument("--max-mem", type=_parse_max_mem_arg, default=None, help=help)


def _add_jobs_arg(
    parser: argparse.ArgumentParser,
    *,
    help: str = "Worker thread count.",
    legacy_threads: bool = False,
) -> None:
    parser.add_argument("--jobs", type=int, default=None, help=help)
    if legacy_threads:
        parser.add_argument(
            "--threads",
            type=int,
            default=None,
            help="Deprecated alias for --jobs.",
        )


def _resolve_jobs_arg(args: argparse.Namespace) -> int | None:
    jobs: int | None = getattr(args, "jobs", None)
    threads: int | None = getattr(args, "threads", None)
    if threads is not None:
        print(
            "warning: --threads is deprecated and will be removed in a future release; use --jobs instead.",
            file=sys.stderr,
        )
        if jobs is not None and jobs != threads:
            raise ValueError(f"conflicting values for --jobs ({jobs}) and deprecated --threads ({threads})")
        return threads
    return jobs


def _add_vars_arg(
    parser: argparse.ArgumentParser,
    *,
    help: str = "Comma-separated variable names.",
    legacy_repeatable_var: bool = False,
) -> None:
    parser.add_argument("-v", "--vars", dest="variables", default=None, help=help)
    if legacy_repeatable_var:
        parser.add_argument(
            "--var",
            action="append",
            default=None,
            metavar="NAME",
            help="Backward-compatible alias for -v/--vars (repeatable).",
        )


def _resolve_vars_arg(args: argparse.Namespace) -> list[str] | None:
    merged: list[str] = []
    seen: set[str] = set()
    for item in _parse_csv(getattr(args, "variables", None)) or ():
        if item not in seen:
            seen.add(item)
            merged.append(item)
    for raw in getattr(args, "var", None) or ():
        for item in _parse_csv(raw) or ():
            if item not in seen:
                seen.add(item)
                merged.append(item)
    return merged or None


def _add_ensemble_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("-o", "--output", required=True, help="Output NetCDF file path.")
    _add_vars_arg(parser)
    parser.add_argument("--no-coords", action="store_true", help="Do not copy coordinate variables.")
    parser.add_argument("-k", "--kind", dest="output_format", default=None, help="Target output format kind.")
    parser.add_argument("-d", "--deflate", type=int, default=None, help="Deflate compression level (0-9).")
    parser.add_argument("-s", "--shuffle", action="store_true", default=None, help="Enable shuffle filter.")
    parser.add_argument(
        "--fletcher32", action="store_true", default=None, help="Enable Fletcher-32 checksum filter."
    )
    _add_max_mem_arg(parser)
    parser.add_argument(
        "--auto-stream", choices=("auto", "always", "never"), default=None, help="Wavefront streaming mode."
    )
    parser.add_argument(
        "--offline-policy",
        choices=("sequential", "warn_sequential", "fail_fast"),
        default=None,
        help="Offline/tape storage policy.",
    )
    _add_jobs_arg(parser)
    parser.add_argument("--no-history", action="store_true", help="Do not append a CF-1.12 history entry.")
    parser.add_argument("--dry-run", action="store_true", help="Print plan without writing output.")
    parser.add_argument("--json", action="store_true", help="Emit JSON report.")
    _add_security_args(parser)


def _security_from_args(args: argparse.Namespace) -> Any:
    overrides = {
        key: val
        for key, val in (
            ("max_chunk_bytes", getattr(args, "max_chunk_bytes", None)),
            ("max_object_header_bytes", getattr(args, "max_object_header_bytes", None)),
            ("max_metadata_cache_bytes", getattr(args, "max_metadata_cache_bytes", None)),
            ("max_total_alloc_bytes", getattr(args, "max_total_alloc_bytes", None)),
            ("max_external_file_opens", getattr(args, "max_external_file_opens", None)),
            ("max_filter_expansion_ratio", getattr(args, "max_filter_expansion_ratio", None)),
        )
        if val is not None
    }
    untrusted = bool(getattr(args, "untrusted", False))
    if not untrusted and not overrides:
        return None
    from ._netcdfrust_rs import SecurityLimits

    base = SecurityLimits.untrusted() if untrusted else SecurityLimits.default()
    return base.replace(**overrides) if overrides else base


def _parse_csv(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    items = [part.strip() for part in raw.split(",") if part.strip()]
    return items or None


def _add_diff_parser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    diff_parser = sub.add_parser(
        "diff",
        aliases=["compare"],
        help="Compare schema and numerical payloads of two NetCDF files.",
    )
    diff_parser.add_argument("left", help="Path to the left NetCDF file.")
    diff_parser.add_argument("right", help="Path to the right NetCDF file.")
    diff_parser.add_argument(
        "-m",
        "--header-only",
        "--metadata",
        dest="metadata",
        action="store_true",
        help="Compare metadata/schema only (combine with -d for both).",
    )
    diff_parser.add_argument(
        "-d",
        "--data-only",
        "--data",
        dest="data",
        action="store_true",
        help="Compare variable data payloads only (combine with -m for both).",
    )
    diff_parser.add_argument("--ignore-format", action="store_true", help="Ignore container format kind.")
    diff_parser.add_argument(
        "-g",
        "--global-attrs",
        dest="global_attrs",
        action="store_true",
        help="Explicitly include global/group attributes (default).",
    )
    diff_parser.add_argument(
        "--ignore-global-attrs",
        action="store_true",
        help="Skip global/group attribute comparisons.",
    )
    diff_parser.add_argument(
        "-A",
        "--ignore-all-attrs",
        action="store_true",
        help="Skip all global, group, and variable attribute comparisons.",
    )
    diff_parser.add_argument(
        "-G",
        "--groups",
        dest="groups",
        action="store_true",
        help="Recursively compare NetCDF-4 subgroups (default).",
    )
    diff_parser.add_argument("--no-groups", action="store_true", help="Compare root group only.")
    diff_parser.add_argument("--check-chunking", action="store_true", help="Compare variable chunk shapes.")
    diff_parser.add_argument(
        "--ignore-attr",
        action="append",
        default=[],
        metavar="PATTERN",
        help="Ignore attribute name matching glob pattern (repeatable).",
    )
    diff_parser.add_argument(
        "-v",
        "--include-var",
        action="append",
        default=[],
        metavar="PATTERN",
        help="Include only variables matching glob pattern (repeatable).",
    )
    diff_parser.add_argument(
        "-V",
        "--exclude-var",
        action="append",
        default=[],
        metavar="PATTERN",
        help="Exclude variables matching glob pattern (repeatable).",
    )
    diff_parser.add_argument(
        "-f",
        "--force-dtype",
        action="store_true",
        help="Compare mismatched numeric dtypes by promoting to float64/i128.",
    )
    diff_parser.add_argument("-t", "--atol", type=float, default=0.0, help="Absolute tolerance.")
    diff_parser.add_argument("-T", "--rtol", type=float, default=0.0, help="Relative tolerance.")
    diff_parser.add_argument("--max-ulp", type=int, default=None, help="Maximum IEEE-754 ULP distance.")
    diff_parser.add_argument(
        "-N",
        "--equal-nan",
        dest="equal_nan",
        action="store_true",
        default=True,
        help="Treat NaN == NaN at matching indices (default).",
    )
    diff_parser.add_argument(
        "--no-equal-nan",
        dest="equal_nan",
        action="store_false",
        help="Treat NaN vs NaN as a mismatch.",
    )
    diff_parser.add_argument("--check-nan-payload", action="store_true", help="Compare NaN bit payloads.")
    diff_parser.add_argument("--check-signed-zero", action="store_true", help="Distinguish -0.0 and +0.0.")
    diff_parser.add_argument("--no-fill-mask", action="store_true", help="Disable _FillValue mask parity.")
    diff_parser.add_argument("--max-diff", type=int, default=None, help="Stop per variable after N diffs.")
    diff_parser.add_argument("-q", "--quiet", action="store_true", help="Stop at the first mismatch.")
    diff_parser.add_argument("-S", "--stats", action="store_true", help="Include summary statistics.")
    _add_jobs_arg(diff_parser, legacy_threads=True)
    diff_parser.add_argument(
        "--slab-budget",
        type=int,
        default=16 * 1024 * 1024,
        help="Per-worker left+right slab memory budget in bytes.",
    )
    diff_parser.add_argument(
        "--format",
        choices=["text", "json"],
        default="text",
        help="Report output format.",
    )
    diff_parser.add_argument("--json", action="store_true", help="Alias for --format json.")
    diff_parser.add_argument("-o", "--output", dest="output", default=None, help="Atomic output file path.")
    _add_security_args(diff_parser)


def _add_cf_check_parser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    cf_parser = sub.add_parser("cf-check", help="Validate a NetCDF file against CF Conventions (1.0-1.12).")
    cf_parser.add_argument("path", help="Path to the NetCDF file.")
    cf_parser.add_argument("--cf-version", default=None, help="Target CF version profile (e.g. 1.12).")
    cf_parser.add_argument(
        "--format",
        choices=["text", "json", "sarif"],
        default="text",
        help="Report output format.",
    )
    cf_parser.add_argument("--json", action="store_true", help="Alias for --format json.")
    cf_parser.add_argument("--strict", action="store_true", help="Return exit code 1 on warnings.")
    cf_parser.add_argument(
        "--check-coord-monotonic",
        action="store_true",
        help="Read coordinate variables to verify strict monotonicity and uniqueness.",
    )
    cf_parser.add_argument(
        "--no-recommended-metadata",
        action="store_true",
        help="Suppress info notices for missing recommended global attributes.",
    )
    cf_parser.add_argument(
        "--no-standard-names",
        action="store_true",
        help="Skip standard_name table lookup and canonical-unit compatibility checks.",
    )
    cf_parser.add_argument(
        "--standard-name-table",
        default=None,
        help="Path to an offline CF Standard Name Table XML file.",
    )
    cf_parser.add_argument("-o", "--output", dest="output", default=None, help="Atomic output file path.")
    _add_security_args(cf_parser)


def _run_diff(args: argparse.Namespace) -> int:
    from ._netcdfrust_rs import compare_netcdf

    if args.metadata and not args.data:
        cmp_meta, cmp_data = True, False
    elif args.data and not args.metadata:
        cmp_meta, cmp_data = False, True
    else:
        cmp_meta, cmp_data = True, True

    try:
        num_threads = _resolve_jobs_arg(args)
        report = compare_netcdf(
            args.left,
            args.right,
            compare_metadata=cmp_meta,
            compare_data=cmp_data,
            compare_format=not args.ignore_format,
            compare_global_attrs=not args.ignore_global_attrs,
            compare_attrs=not args.ignore_all_attrs,
            compare_groups=not args.no_groups,
            compare_chunking=args.check_chunking,
            ignore_attrs=args.ignore_attr or None,
            include_vars=args.include_var or None,
            exclude_vars=args.exclude_var or None,
            force_dtype_compare=args.force_dtype,
            atol=args.atol,
            rtol=args.rtol,
            max_ulp=args.max_ulp,
            equal_nan=args.equal_nan,
            check_nan_payload=args.check_nan_payload,
            check_signed_zero=args.check_signed_zero,
            check_fill_mask=not args.no_fill_mask,
            max_diffs_per_var=args.max_diff,
            quiet=args.quiet,
            slab_budget_bytes=args.slab_budget,
            num_threads=num_threads,
            security=_security_from_args(args),
        )
    except BrokenPipeError:
        raise
    except Exception as exc:
        return _handle_cli_error(args, exc)
    summary_stats: dict[str, Any] | None = None
    if args.stats:
        vdiffs = report.variable_diffs
        max_abs_vals = [float(v["max_abs_diff"]) for v in vdiffs if v.get("max_abs_diff") is not None]
        rmse_vals = [float(v["rmse"]) for v in vdiffs if v.get("rmse") is not None]
        summary_stats = {
            "variables_compared": len(vdiffs),
            "variables_identical": sum(1 for v in vdiffs if int(v["n_differing"]) == 0),
            "variables_differing": sum(1 for v in vdiffs if int(v["n_differing"]) > 0),
            "total_elements": sum(int(v["n_elements"]) for v in vdiffs),
            "total_compared": sum(int(v["n_compared"]) for v in vdiffs),
            "total_differing": sum(int(v["n_differing"]) for v in vdiffs),
            "max_abs_diff": max(max_abs_vals) if max_abs_vals else None,
            "max_rmse": max(rmse_vals) if rmse_vals else None,
        }

    if args.json or args.format == "json":
        if summary_stats is not None:
            payload = json.loads(report.to_json())
            payload["summary_stats"] = summary_stats
            _emit_output(json.dumps(payload), args.output)
        else:
            _emit_output(report.to_json(), args.output)
    else:
        text = report.to_text()
        if summary_stats is not None:
            text += (
                "\nSummary statistics:\n"
                f"  variables: {summary_stats['variables_compared']} "
                f"(identical={summary_stats['variables_identical']}, "
                f"differing={summary_stats['variables_differing']})\n"
                f"  elements: {summary_stats['total_differing']}/{summary_stats['total_compared']} differing "
                f"(total={summary_stats['total_elements']})\n"
                f"  max_abs_diff={summary_stats['max_abs_diff']} max_rmse={summary_stats['max_rmse']}\n"
            )
        _emit_output(text, args.output, end="")
    return report.exit_code


def _run_cf_check(args: argparse.Namespace) -> int:
    from ._netcdfrust_rs import lint_cf

    try:
        report = lint_cf(
            args.path,
            cf_version=args.cf_version,
            strict=args.strict,
            check_coord_monotonic=args.check_coord_monotonic,
            check_recommended_metadata=not args.no_recommended_metadata,
            check_standard_names=not args.no_standard_names,
            standard_name_table_xml=args.standard_name_table,
            security=_security_from_args(args),
        )
    except BrokenPipeError:
        raise
    except Exception as exc:
        return _handle_cli_error(args, exc)

    if args.format == "json" or getattr(args, "json", False):
        _emit_output(report.to_json(), args.output)
    elif args.format == "sarif":
        _emit_output(report.to_sarif(), args.output)
    else:
        _emit_output(report.to_text(), args.output, end="")
    return report.exit_code(args.strict)


def _parse_precision(raw: str | None) -> tuple[int, int] | None:
    if raw is None:
        return None
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) == 1:
        val = int(parts[0])
        if val < 1:
            raise ValueError("precision must be >= 1")
        return (val, val)
    if len(parts) == 2:
        f_prec = int(parts[0])
        d_prec = int(parts[1])
        if f_prec < 1 or d_prec < 1:
            raise ValueError("precision values must be >= 1")
        return (f_prec, d_prec)
    raise ValueError("precision must be '<f>' or '<f>,<d>'")


def _add_catalog_scan_args(parser: argparse.ArgumentParser, attr_help: str) -> None:
    parser.add_argument("--no-recursive", action="store_true", help="Do not recurse into subdirectories.")
    parser.add_argument("--attr", action="append", default=None, metavar="KEY", help=attr_help)
    _add_jobs_arg(parser, help="Scanner worker thread count.", legacy_threads=True)
    parser.add_argument("--no-archives", action="store_true", help="Skip compressed/archive containers.")
    parser.add_argument(
        "--ignore-errors", action="store_true", help="Collect unreadable files instead of aborting."
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")


def _add_catalog_parser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    cat_parser = sub.add_parser("catalog", help="Manage persistent SQLite NetCDF metadata catalogs.")
    cat_sub = cat_parser.add_subparsers(dest="catalog_command", required=True)

    b = cat_sub.add_parser("build", help="Scan paths in parallel and build a SQLite catalog.")
    b.add_argument("db", help="Explicit SQLite catalog database path.")
    b.add_argument("paths", nargs="+", help="Files, directories, or glob patterns to index.")
    b.add_argument(
        "--append", action="store_true", help="Keep existing rows instead of replacing the catalog."
    )
    _add_catalog_scan_args(b, "Global attr to capture (repeatable; '*' for all).")

    u = cat_sub.add_parser("update", help="Incrementally update an existing SQLite catalog.")
    u.add_argument("db", help="Explicit SQLite catalog database path.")
    u.add_argument("paths", nargs="*", help="Optional paths/globs (defaults to stored catalog roots).")
    u.add_argument("--no-prune", action="store_true", help="Retain entries whose files are no longer seen.")
    _add_catalog_scan_args(u, "Override captured global attributes.")

    q = cat_sub.add_parser("query", help="Query a SQLite catalog with SQL pushdown filters.")
    q.add_argument("db", help="Explicit SQLite catalog database path.")
    _add_vars_arg(q, help="Comma-separated variable names to require.", legacy_repeatable_var=True)
    q.add_argument("--standard-name", default=None, help="Require CF standard_name.")
    q.add_argument(
        "--format",
        dest="nc_format",
        default=None,
        help="Filter by NetCDF format (e.g. NETCDF4, CLASSIC).",
    )
    q.add_argument(
        "--attr",
        action="append",
        default=[],
        metavar="KEY=VAL",
        help="Filter global attr equality (repeatable).",
    )
    q.add_argument("--time-start", default=None, help="Minimum ISO-8601 time bound overlap.")
    q.add_argument("--time-end", default=None, help="Maximum ISO-8601 time bound overlap.")
    q.add_argument(
        "--lat", nargs=2, type=float, default=None, metavar=("MIN", "MAX"), help="Latitude range overlap."
    )
    q.add_argument(
        "--lon", nargs=2, type=float, default=None, metavar=("MIN", "MAX"), help="Longitude range overlap."
    )
    q.add_argument("--where", default=None, help="Advanced SQL WHERE predicate over files alias 'f'.")
    q.add_argument(
        "--order-by", default="path", help="Sort column (path, time_start, time_end, size, mtime_ns, format)."
    )
    q.add_argument("--limit", type=int, default=None, help="Maximum number of results.")
    q.add_argument("--records", action="store_true", help="Return full metadata records instead of paths.")
    q.add_argument("--json", action="store_true", help="Emit JSON output.")

    i = cat_sub.add_parser("info", help="Print summary statistics for a SQLite catalog.")
    i.add_argument("db", help="Explicit SQLite catalog database path.")
    i.add_argument("--json", action="store_true", help="Emit JSON output.")


def _run_catalog(args: argparse.Namespace) -> int:
    import json

    from .catalog import NetcdfCatalog

    try:
        cmd = args.catalog_command
        if cmd == "build":
            num_threads = _resolve_jobs_arg(args)
            with NetcdfCatalog(args.db) as cat:
                summary = cat.build(
                    args.paths,
                    recursive=not args.no_recursive,
                    attrs=args.attr,
                    num_threads=num_threads,
                    include_archives=not args.no_archives,
                    ignore_errors=args.ignore_errors,
                    replace=not args.append,
                )
            if args.json:
                print(json.dumps(summary, indent=2))
            else:
                print(
                    f"Built {summary['db_path']}: scanned={summary['scanned']} "
                    f"total={summary['total_files']} errors={len(summary['errors'])} "
                    f"elapsed={summary['elapsed_s']}s"
                )
            return 0
        if cmd == "update":
            num_threads = _resolve_jobs_arg(args)
            with NetcdfCatalog(args.db) as cat:
                summary = cat.update(
                    args.paths or None,
                    recursive=not args.no_recursive,
                    attrs=args.attr,
                    num_threads=num_threads,
                    include_archives=not args.no_archives,
                    ignore_errors=args.ignore_errors,
                    prune=not args.no_prune,
                )
            if args.json:
                print(json.dumps(summary, indent=2))
            else:
                print(
                    f"Updated {summary['db_path']}: scanned={summary['scanned']} "
                    f"skipped={summary['skipped']} removed={summary['removed']} "
                    f"total={summary['total_files']} errors={len(summary['errors'])} "
                    f"elapsed={summary['elapsed_s']}s"
                )
            return 0
        if cmd == "query":
            attr_map: dict[str, str] = {}
            for item in args.attr:
                if "=" not in item:
                    raise ValueError(f"--attr expects KEY=VAL, got {item!r}")
                k, v = item.split("=", 1)
                attr_map[k] = v
            with NetcdfCatalog(args.db, readonly=True) as cat:
                res = cat.query(
                    variables=_resolve_vars_arg(args),
                    standard_name=args.standard_name,
                    format=args.nc_format,
                    attrs=attr_map or None,
                    time_start=args.time_start,
                    time_end=args.time_end,
                    lat_range=tuple(args.lat) if args.lat is not None else None,
                    lon_range=tuple(args.lon) if args.lon is not None else None,
                    where=args.where,
                    order_by=args.order_by,
                    limit=args.limit,
                    return_records=args.records,
                )
            if args.json or args.records:
                print(json.dumps(res, indent=2))
            else:
                for p in res:
                    print(p)
            return 0
        with NetcdfCatalog(args.db, readonly=True) as cat:
            info = cat.info()
        if args.json:
            print(json.dumps(info, indent=2))
        else:
            print(f"Catalog: {info['db_path']} (schema v{info['schema_version']})")
            print(f"Files: {info['file_count']} ({info['total_bytes']} bytes)")
            print(f"Formats: {info['formats']}")
            print(f"Variables: {', '.join(info['variables'])}")
            if info["time_start"] or info["time_end"]:
                print(f"Time: {info['time_start']} .. {info['time_end']}")
        return 0
    except BrokenPipeError:
        raise
    except Exception as exc:
        return _handle_cli_error(args, exc)


def _build_parser() -> argparse.ArgumentParser:
    from ._netcdfrust_rs import __version__

    parser = argparse.ArgumentParser(
        prog="netcdf-rust",
        description=(
            "Inspect, compare, check, dump, and compile NetCDF-3/CDF-5 and NetCDF-4 (HDF5) "
            "files with pure Rust."
        ),
        epilog=(
            "Canonical names: Python package 'netcdfrust', xarray engine 'netcdf-rust', "
            "and CLI command 'netcdf-rust' ('ncx' and 'netcdfx' are retained as compatibility aliases)."
        ),
    )
    parser.add_argument("--version", action="version", version=f"netcdf-rust {__version__}")
    sub = parser.add_subparsers(dest="command")

    info_parser = sub.add_parser("info", help="Print file format, dimensions, and variables.")
    info_parser.add_argument("path", help="Path to the NetCDF file.")
    info_parser.add_argument("--group", default=None, help="Optional NetCDF-4 group path.")
    info_parser.add_argument("--values", action="store_true", help="Compute summary statistics per variable.")
    info_parser.add_argument(
        "--plain",
        action="store_true",
        help="Render plain ASCII output without ANSI color or Unicode box borders.",
    )
    info_parser.add_argument(
        "--color", choices=("auto", "always", "never"), default="auto", help="Control ANSI color output."
    )
    info_parser.add_argument("--width", type=int, default=None, help="Override terminal width in columns.")
    info_parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    info_parser.add_argument("-o", "--output", dest="output", default=None, help="Atomic output file path.")
    _add_security_args(info_parser)

    stats_parser = sub.add_parser("stats", help="Compute per-variable summary statistics.")
    stats_parser.add_argument("path", help="Path to the NetCDF file.")
    _add_vars_arg(stats_parser)
    stats_parser.add_argument("--group", default=None, help="Optional NetCDF-4 group path.")
    stats_parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    stats_parser.add_argument("-o", "--output", dest="output", default=None, help="Atomic output file path.")
    _add_security_args(stats_parser)

    val_parser = sub.add_parser("validate", help="Validate file integrity and CF compliance.")
    val_parser.add_argument("path", help="Path to the NetCDF file.")
    val_parser.add_argument("--cf-version", default=None, help="Target CF version profile.")
    val_parser.add_argument("--strict", action="store_true", help="Fail with exit code 1 on warnings.")
    val_parser.add_argument(
        "--archival",
        action="store_true",
        help="Run full CF-1.8-1.13, ACDD-1.3, and HDF5/Classic archival validation.",
    )
    val_parser.add_argument(
        "--format",
        choices=["text", "json", "sarif"],
        default="text",
        help="Report output format.",
    )
    val_parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    val_parser.add_argument(
        "--check-coord-monotonic", action="store_true", help="Verify coordinate monotonicity."
    )
    val_parser.add_argument(
        "--check-bounds-values",
        action="store_true",
        help="Verify coordinate values fall within bounds intervals (archival mode).",
    )
    val_parser.add_argument(
        "--no-acdd",
        action="store_true",
        help="Disable ACDD-1.3 global metadata checks (archival mode).",
    )
    val_parser.add_argument(
        "--acdd-required",
        default=None,
        help="Comma-separated required ACDD global attributes (archival mode).",
    )
    val_parser.add_argument(
        "--no-hdf5-structure",
        action="store_true",
        help="Skip HDF5/NetCDF-4 structural hygiene checks (archival mode).",
    )
    val_parser.add_argument(
        "--no-sanitized-metadata",
        action="store_true",
        help="Skip local host path sanitization checks (archival mode).",
    )
    val_parser.add_argument(
        "--standard-name-table",
        default=None,
        help="Path to an offline CF Standard Name Table XML file.",
    )
    val_parser.add_argument(
        "--no-verify-decompress", action="store_true", help="Skip decompression verification."
    )
    val_parser.add_argument("-o", "--output", dest="output", default=None, help="Atomic output file path.")
    _add_security_args(val_parser)

    copy_parser = sub.add_parser("copy", help="Copy or repack a NetCDF file (nccopy parity).")
    copy_parser.add_argument("input", help="Input NetCDF file.")
    copy_parser.add_argument("-o", "--output", required=True, help="Output NetCDF file path.")
    copy_parser.add_argument("-k", "--kind", default=None, help="Optional target format kind.")
    copy_parser.add_argument("-c", "--chunks", default=None, help="Comma-separated default chunk sizes.")
    copy_parser.add_argument(
        "-d", "--deflate", type=int, default=None, help="Deflate compression level (0-9)."
    )
    copy_parser.add_argument(
        "-s", "--shuffle", action="store_true", default=None, help="Enable shuffle filter."
    )
    copy_parser.add_argument(
        "--fletcher32", action="store_true", default=None, help="Enable Fletcher-32 filter."
    )
    _add_jobs_arg(copy_parser)
    copy_parser.add_argument(
        "--no-history", action="store_true", help="Do not append a CF-1.12 history entry."
    )
    copy_parser.add_argument("--dry-run", action="store_true", help="Print plan without writing.")
    copy_parser.add_argument("--json", action="store_true", help="Emit JSON summary.")
    _add_security_args(copy_parser)

    pq_parser = sub.add_parser("export-parquet", help="Stream a NetCDF file to Parquet or GeoParquet.")
    pq_parser.add_argument("input", help="Input NetCDF file.")
    pq_parser.add_argument("-o", "--output", required=True, help="Output Parquet file path.")
    pq_parser.add_argument("--group", default=None, help="Optional NetCDF-4 group path.")
    _add_vars_arg(pq_parser)
    pq_parser.add_argument(
        "--mode", choices=("auto", "grid", "dsg", "geometry"), default="auto", help="Export mode."
    )
    pq_parser.add_argument(
        "--row-group-rows", type=int, default=65536, help="Target rows per Parquet row group."
    )
    _add_max_mem_arg(pq_parser)
    pq_parser.add_argument(
        "--compression", default="zstd", help="Parquet compression codec (zstd, snappy, gzip, none)."
    )
    pq_parser.add_argument(
        "--bbox", default=None, help="Bounding box filter: min_lon,min_lat,max_lon,max_lat."
    )
    pq_parser.add_argument("--time-start", default=None, help="Minimum time bound (ISO-8601 or numeric).")
    pq_parser.add_argument("--time-end", default=None, help="Maximum time bound (ISO-8601 or numeric).")
    pq_parser.add_argument(
        "--filter", action="append", default=[], metavar="DIM=MIN:MAX", help="Coordinate range filter."
    )
    pq_parser.add_argument(
        "--nan-as-null", action="store_true", help="Encode IEEE NaN values as Arrow nulls."
    )
    pq_parser.add_argument(
        "--no-coords", action="store_true", help="Omit broadcast coordinate columns in grid mode."
    )
    pq_parser.add_argument("--json", action="store_true", help="Emit JSON summary.")

    cap_parser = sub.add_parser("capabilities", help="Show backend metadata and feature capabilities.")
    cap_parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    cap_parser.add_argument("-o", "--output", dest="output", default=None, help="Atomic output file path.")

    _add_diff_parser(sub)
    _add_cf_check_parser(sub)
    _add_catalog_parser(sub)

    dump_parser = sub.add_parser(
        "dump",
        add_help=False,
        help="Dump a NetCDF file as CDL, NcML 2.2 XML, JSON, or format kind (ncdump parity).",
    )
    dump_parser.add_argument("--help", action="help", help="Show this help message and exit.")
    dump_parser.add_argument("path", help="Path to the NetCDF file.")
    dump_parser.add_argument("-h", "--header", dest="header_only", action="store_true", help="Header only.")
    dump_parser.add_argument(
        "-c", "--coords", dest="coord_data_only", action="store_true", help="Header + coordinate data."
    )
    dump_parser.add_argument(
        "-s",
        "--special",
        dest="special_attrs",
        action="store_true",
        help="Include special virtual attributes (_Format, _Storage, _ChunkSizes, ...).",
    )
    dump_parser.add_argument(
        "-t", "--iso-times", dest="iso_times", action="store_true", help="Format CF times as ISO-8601."
    )
    dump_parser.add_argument(
        "-tc",
        "-ct",
        dest="iso_times_coords",
        action="store_true",
        help="Format coordinate CF times as ISO-8601 (equivalent to -t -c).",
    )
    dump_parser.add_argument(
        "-k",
        "--print-kind",
        "--kind",
        dest="kind",
        action="store_true",
        help="Print format kind only (ncdump -k parity; --kind kept as compatibility alias).",
    )
    dump_parser.add_argument("-x", "--ncml", dest="ncml", action="store_true", help="Emit NcML 2.2 XML.")
    dump_parser.add_argument("--json", dest="json", action="store_true", help="Emit structured JSON.")
    _add_vars_arg(dump_parser, help="Comma-separated variable names/paths.")
    dump_parser.add_argument(
        "-g", "--groups", dest="groups", default=None, help="Comma-separated group names/paths."
    )
    dump_parser.add_argument(
        "-p", "--precision", dest="precision", default=None, help="Significant digits: f or f,d."
    )
    dump_parser.add_argument(
        "-l", "--line-length", dest="line_length", type=int, default=80, help="Target data line wrap length."
    )
    dump_parser.add_argument(
        "-b",
        "--brief",
        dest="brief_annotation",
        choices=("c", "fortran"),
        default=None,
        help="Brief index annotations on wrapped lines.",
    )
    dump_parser.add_argument(
        "-f",
        "--full",
        dest="full_annotation",
        choices=("c", "fortran"),
        default=None,
        help="Full index annotations per element.",
    )
    dump_parser.add_argument(
        "--full-data",
        dest="full_data",
        action="store_true",
        help="Emit full variable data even when stdout is an interactive TTY.",
    )
    dump_parser.add_argument(
        "--max-tty-elements",
        dest="max_tty_elements",
        type=int,
        default=None,
        help="Maximum elements dumped without --full-data on an interactive TTY (default: 10000).",
    )
    dump_parser.add_argument(
        "--preview-lines",
        dest="preview_lines",
        type=int,
        default=None,
        help="Maximum header preview lines emitted when the interactive TTY guard triggers (default: 80).",
    )
    dump_parser.add_argument("-o", "--output", dest="output", default=None, help="Optional output file path.")
    _add_security_args(dump_parser)

    gen_parser = sub.add_parser(
        "gen",
        help="Compile CDL text into a NetCDF file (ncgen parity).",
    )
    gen_parser.add_argument("input", help="Path to input CDL file, or '-' for stdin.")
    gen_parser.add_argument(
        "-k",
        "--kind",
        dest="output_format",
        default=None,
        help="Output format kind (classic, cdf5, netCDF-4, ...).",
    )
    gen_parser.add_argument("-o", "--output", dest="output", default=None, help="Output NetCDF file path.")
    gen_parser.add_argument("--json", action="store_true", help="Emit JSON report.")
    _add_ops_parsers(sub)

    doc_parser = sub.add_parser(
        "doctor",
        help="Report runtime version, zero-C linkage, CPU/NUMA/memory probes, budget, and xarray status.",
    )
    doc_parser.add_argument("--json", action="store_true", help="Emit JSON diagnostics report.")

    repack_parser = sub.add_parser(
        "repack",
        help="Transcode, rechunk, and retune compression/checksums with compression-ratio reporting.",
    )
    repack_parser.add_argument("input", help="Input NetCDF file.")
    repack_parser.add_argument("-o", "--output", required=True, help="Output NetCDF file path.")
    repack_parser.add_argument("-k", "--kind", dest="output_format", default=None, help="Target format kind.")
    repack_parser.add_argument("-c", "--chunks", default=None, help="Comma-separated default chunk sizes.")
    repack_parser.add_argument(
        "-d", "--deflate", type=int, default=None, help="Deflate compression level (0-9)."
    )
    repack_parser.add_argument(
        "-s", "--shuffle", action="store_true", default=None, help="Enable shuffle filter."
    )
    repack_parser.add_argument(
        "--fletcher32", action="store_true", default=None, help="Enable Fletcher-32 filter."
    )
    repack_parser.add_argument(
        "-u", "--fix-all-unlimited", action="store_true", help="Convert unlimited dims to fixed."
    )
    _add_max_mem_arg(repack_parser)
    repack_parser.add_argument(
        "--temp-dir", default=None, help="Explicit staging directory for streaming rechunk."
    )
    _add_jobs_arg(repack_parser)
    repack_parser.add_argument(
        "--no-history", action="store_true", help="Do not append a CF-1.12 history entry."
    )
    repack_parser.add_argument("--dry-run", action="store_true", help="Print plan without writing output.")
    repack_parser.add_argument("--json", action="store_true", help="Emit JSON report.")
    _add_security_args(repack_parser)
    return parser


def _parse_chunk_spec(raw: str | None) -> list[int] | None:
    if raw is None:
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    return [int(p) for p in parts] if parts else None


def _parse_hyperslab_args(
    items: list[str] | None,
) -> dict[str, tuple[int | None, int | None, int | None]] | None:
    if not items:
        return None
    slabs: dict[str, tuple[int | None, int | None, int | None]] = {}
    for item in items:
        parts = [p.strip() for p in item.split(",")]
        name = parts[0]
        start = int(parts[1]) if len(parts) > 1 and parts[1] else None
        stop = int(parts[2]) if len(parts) > 2 and parts[2] else None
        stride = int(parts[3]) if len(parts) > 3 and parts[3] else None
        slabs[name] = (start, stop, stride)
    return slabs


def _add_ops_parsers(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    cat_p = sub.add_parser(
        "cat", help="Concatenate NetCDF files along a record or new dimension (ncrcat/ncecat parity)."
    )
    cat_p.add_argument("inputs", nargs="+", help="Input NetCDF files.")
    cat_p.add_argument("-o", "--output", required=True, help="Output NetCDF file path.")
    cat_p.add_argument("--dim", default="time", help="Aggregation dimension name.")
    cat_p.add_argument("--mode", choices=("record", "new_dim"), default="record", help="Concatenation mode.")
    cat_p.add_argument(
        "--append-history",
        action="store_true",
        help="Append provenance to history attribute (enabled by default).",
    )
    cat_p.add_argument("--no-history", action="store_true", help="Do not append a CF-1.12 history entry.")
    _add_jobs_arg(cat_p)
    _add_max_mem_arg(cat_p)
    cat_p.add_argument(
        "--dry-run", action="store_true", help="Print planned copy-vs-recode report without writing."
    )
    cat_p.add_argument("--json", action="store_true", help="Emit JSON report.")
    _add_security_args(cat_p)

    sub_p = sub.add_parser("subset", help="Subset variables, groups, or hyperslabs (ncks parity).")
    sub_p.add_argument("input", help="Input NetCDF file.")
    sub_p.add_argument("-o", "--output", required=True, help="Output NetCDF file path.")
    _add_vars_arg(sub_p)
    sub_p.add_argument("-g", "--groups", dest="groups", default=None, help="Comma-separated group names.")
    sub_p.add_argument(
        "-d", "--dim", dest="hyperslab", action="append", help="dim,start,stop,stride slice spec."
    )
    sub_p.add_argument(
        "--fix-rec-dmn",
        dest="fix_unlimited",
        action="append",
        default=[],
        help="Convert unlimited dim to fixed.",
    )
    sub_p.add_argument(
        "--mk-rec-dmn",
        dest="make_unlimited",
        action="append",
        default=[],
        help="Convert fixed dim to unlimited.",
    )
    sub_p.add_argument(
        "-u", "--fix-all-unlimited", action="store_true", help="Convert all unlimited dims to fixed."
    )
    _add_jobs_arg(sub_p)
    sub_p.add_argument("--no-history", action="store_true", help="Do not append a CF-1.12 history entry.")
    sub_p.add_argument("--dry-run", action="store_true", help="Print plan without writing.")
    sub_p.add_argument("--json", action="store_true", help="Emit JSON report.")
    _add_security_args(sub_p)

    conv_p = sub.add_parser(
        "convert", help="Convert NetCDF format kind and chunking/filters (nccopy parity)."
    )
    conv_p.add_argument("input", help="Input NetCDF file.")
    conv_p.add_argument("-o", "--output", required=True, help="Output NetCDF file path.")
    conv_p.add_argument(
        "-k", "--kind", required=True, help="Target format kind (classic, offset64, cdf5, nc4, nc4_classic)."
    )
    conv_p.add_argument(
        "-u", "--fix-all-unlimited", action="store_true", help="Convert unlimited dims to fixed."
    )
    conv_p.add_argument("-c", "--chunks", default=None, help="Comma-separated default chunk sizes.")
    conv_p.add_argument("-d", "--deflate", type=int, default=None, help="Deflate compression level (0-9).")
    conv_p.add_argument("-s", "--shuffle", action="store_true", default=None, help="Enable shuffle filter.")
    conv_p.add_argument(
        "--fletcher32", action="store_true", default=None, help="Enable Fletcher-32 checksum filter."
    )
    _add_jobs_arg(conv_p)
    conv_p.add_argument("--no-history", action="store_true", help="Do not append a CF-1.12 history entry.")
    conv_p.add_argument(
        "--dry-run", action="store_true", help="Print plan and compression ratio without writing."
    )
    conv_p.add_argument("--json", action="store_true", help="Emit JSON report.")
    _add_security_args(conv_p)

    rch_p = sub.add_parser("rechunk", help="Memory-bounded two-stage streaming rechunking and transposition.")
    rch_p.add_argument("input", help="Input NetCDF file.")
    rch_p.add_argument("-o", "--output", required=True, help="Output NetCDF file path.")
    rch_p.add_argument("-c", "--chunks", default=None, help="Comma-separated default target chunk sizes.")
    _add_max_mem_arg(rch_p)
    rch_p.add_argument("--temp-dir", default=None, help="Explicit staging directory for two-stage spill.")
    rch_p.add_argument("-d", "--deflate", type=int, default=None, help="Deflate compression level (0-9).")
    rch_p.add_argument("-s", "--shuffle", action="store_true", help="Enable shuffle filter.")
    rch_p.add_argument("--fletcher32", action="store_true", help="Enable Fletcher-32 filter.")
    rch_p.add_argument("-k", "--kind", dest="output_format", default=None, help="Target format kind.")
    rch_p.add_argument("--no-history", action="store_true", help="Do not append a CF-1.12 history entry.")
    rch_p.add_argument("--dry-run", action="store_true", help="Print stage plan without writing.")
    rch_p.add_argument("--json", action="store_true", help="Emit JSON report.")
    _add_security_args(rch_p)

    scan_p = sub.add_parser(
        "scan", help="Audit a NetCDF file for corruption, truncation, and checksum errors."
    )
    scan_p.add_argument("path", help="Input NetCDF file.")
    scan_p.add_argument("--json", action="store_true", help="Emit JSON health report.")
    scan_p.add_argument("--no-verify-decompress", action="store_true", help="Skip decompression validation.")
    _add_security_args(scan_p)

    rec_p = sub.add_parser("recover", help="Salvage intact chunks/records from a damaged NetCDF file.")
    rec_p.add_argument("input", help="Damaged input NetCDF file.")
    rec_p.add_argument("-o", "--output", required=True, help="Clean recovered output NetCDF file.")
    rec_p.add_argument("--report", default=None, help="Optional JSON damage manifest output path.")
    rec_p.add_argument(
        "--truncate-records", action="store_true", help="Truncate Classic numrecs to intact records."
    )
    rec_p.add_argument("--json", action="store_true", help="Emit JSON report.")
    _add_security_args(rec_p)

    tr_p = sub.add_parser(
        "trace", help="Profile I/O, chunk amplification, and filter timing for a file read."
    )
    tr_p.add_argument("path", help="Input NetCDF file.")
    _add_vars_arg(tr_p)
    tr_p.add_argument("--level", choices=("summary", "detailed"), default="summary", help="Trace verbosity.")
    tr_p.add_argument("--json", action="store_true", help="Print JSON report.")
    tr_p.add_argument("--chrome-trace", default=None, help="Write Chrome Trace Event JSONL to path.")
    _add_security_args(tr_p)

    w_p = sub.add_parser(
        "watch",
        help="Live read-only SWMR metadata, chunk compression, and trace_io throughput inspector.",
    )
    w_p.add_argument("path", help="Input NetCDF file.")
    w_p.add_argument("-n", "--interval", type=float, default=1.0, help="Polling interval in seconds.")
    w_p.add_argument("--once", action="store_true", help="Poll once and exit.")
    w_p.add_argument(
        "--max-iterations",
        "--count",
        dest="max_iterations",
        type=int,
        default=None,
        help="Maximum polling iterations.",
    )
    _add_vars_arg(w_p)
    w_p.add_argument("--group", default=None, help="Optional NetCDF-4 group path.")
    w_p.add_argument(
        "--plain", action="store_true", help="Render plain ASCII output without ANSI or Unicode boxes."
    )
    w_p.add_argument(
        "--color", choices=("auto", "always", "never"), default="auto", help="Control ANSI color output."
    )
    w_p.add_argument("--width", type=int, default=None, help="Override terminal width in columns.")
    w_p.add_argument("--no-clear", action="store_true", help="Do not clear screen between live updates.")
    w_p.add_argument(
        "--no-trace", action="store_true", help="Skip trace_io payload profiling (metadata-only polling)."
    )
    w_p.add_argument(
        "--trace-level",
        choices=("summary", "detailed"),
        default="summary",
        help="trace_io profiling verbosity.",
    )
    w_p.add_argument(
        "--history-window", type=int, default=8, help="Number of throughput samples kept for trend curve."
    )
    w_p.add_argument("--json", action="store_true", help="Emit JSON snapshots.")
    _add_security_args(w_p)

    em_p = sub.add_parser(
        "ensemble-mean",
        help="Compute O(1)-memory streaming ensemble mean across files (ncra parity).",
    )
    em_p.add_argument("inputs", nargs="+", help="Input NetCDF files.")
    _add_ensemble_common_args(em_p)

    ed_p = sub.add_parser(
        "ensemble-diff",
        aliases=["anomaly"],
        help="Compute streaming element-wise difference/anomaly between two files (ncbo parity).",
    )
    ed_p.add_argument("left", help="Left/target NetCDF file.")
    ed_p.add_argument("right", help="Right/baseline NetCDF file.")
    ed_p.add_argument(
        "--op",
        choices=("sub", "add", "mul", "div"),
        default="sub",
        help="Binary arithmetic operator (default: sub).",
    )
    _add_ensemble_common_args(ed_p)

    from .cli_extract import add_extract_parser
    from .cli_optimize import add_optimize_parser

    add_extract_parser(sub)
    add_optimize_parser(sub)


_KNOWN_COMMANDS = frozenset(
    {
        "info",
        "stats",
        "validate",
        "copy",
        "export-parquet",
        "capabilities",
        "diff",
        "compare",
        "cf-check",
        "catalog",
        "dump",
        "gen",
        "doctor",
        "repack",
        "cat",
        "subset",
        "convert",
        "rechunk",
        "scan",
        "recover",
        "trace",
        "watch",
        "ensemble-mean",
        "ensemble-diff",
        "anomaly",
        "extract",
        "optimize",
    }
)
_TRANSFORM_COMMANDS = frozenset(
    {
        "cat",
        "subset",
        "convert",
        "rechunk",
        "copy",
        "repack",
        "ensemble-mean",
        "ensemble-diff",
        "anomaly",
        "optimize",
    }
)
_NCDUMP_SHORTCUT_BOOL_FLAGS = frozenset(
    {
        "-c",
        "--coords",
        "-k",
        "--print-kind",
        "--kind",
        "-s",
        "--special",
        "-x",
        "--ncml",
        "-t",
        "--iso-times",
        "-tc",
        "-ct",
        "--full-data",
    }
)
_NCDUMP_SHORTCUT_VAL_FLAGS = frozenset(
    {
        "-v",
        "--vars",
        "-g",
        "--groups",
        "-p",
        "--precision",
        "-l",
        "--line-length",
        "-b",
        "--brief",
        "-f",
        "--full",
        "--max-tty-elements",
        "--preview-lines",
    }
)
_SHARED_VAL_FLAGS = frozenset(
    {
        "-o",
        "--output",
        "--group",
        "--width",
        "--color",
        "--max-chunk-bytes",
        "--max-object-header-bytes",
        "--max-metadata-cache-bytes",
        "--max-total-alloc-bytes",
        "--max-external-file-opens",
        "--max-filter-expansion-ratio",
        "--op",
        "--auto-stream",
        "--offline-policy",
        "--access",
        "--target-chunk-mb",
        "--quantize",
        "--codec",
        "--sample-budget-mb",
        "--time-dim",
        "--probe-repeats",
        "--min-variable-bytes",
    }
)
_PATH_VALUE_FLAGS = frozenset({"-o", "--output", "--temp-dir", "--report"})
_NONPATH_VALUE_FLAGS = frozenset(
    {
        "--dim",
        "--mode",
        "-v",
        "--vars",
        "-g",
        "--groups",
        "-d",
        "--fix-rec-dmn",
        "--mk-rec-dmn",
        "-k",
        "--kind",
        "-c",
        "--chunks",
        "--deflate",
        "--jobs",
        "--max-mem",
        "--max-chunk-bytes",
        "--max-object-header-bytes",
        "--max-metadata-cache-bytes",
        "--max-total-alloc-bytes",
        "--max-external-file-opens",
        "--max-filter-expansion-ratio",
        "--op",
        "--auto-stream",
        "--offline-policy",
        "--access",
        "--target-chunk-mb",
        "--quantize",
        "--codec",
        "--sample-budget-mb",
        "--time-dim",
        "--probe-repeats",
        "--min-variable-bytes",
    }
)


def _rewrite_shortcut_argv(argv: list[str]) -> list[str]:
    if not argv:
        return argv
    first = argv[0]
    if first in _KNOWN_COMMANDS or "--help" in argv or first == "--version" or argv == ["-h"]:
        return argv
    has_ncdump_flag = False
    has_dash_h = False
    has_positional = False
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok == "--":
            if i + 1 < len(argv):
                has_positional = True
            break
        if tok == "-h":
            has_dash_h = True
            i += 1
            continue
        flag_name = tok.split("=", 1)[0]
        if flag_name in _NCDUMP_SHORTCUT_BOOL_FLAGS:
            has_ncdump_flag = True
            i += 1
            continue
        if flag_name in _NCDUMP_SHORTCUT_VAL_FLAGS:
            has_ncdump_flag = True
            i += 1 if "=" in tok else 2
            continue
        if flag_name in _SHARED_VAL_FLAGS:
            i += 1 if "=" in tok else 2
            continue
        if tok.startswith("-"):
            i += 1
            continue
        has_positional = True
        i += 1
    if has_ncdump_flag or (has_dash_h and has_positional):
        return ["dump", *argv]
    if has_positional:
        return ["info", *argv]
    return argv


def _sanitize_history_path(raw: str) -> str:
    if "://" in raw:
        from ._repr import display_source_name

        return display_source_name(raw) or raw
    cleaned = raw.split("#", 1)[0].split("?", 1)[0].rstrip("/\\")
    if not cleaned:
        return raw
    return cleaned.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]


def _build_cli_history_entry(subcommand: str, sub_argv: list[str]) -> str:
    from .write import _utc_iso_timestamp

    sanitized: list[str] = []
    i = 0
    while i < len(sub_argv):
        tok = sub_argv[i]
        if tok in ("--no-history", "--append-history"):
            i += 1
            continue
        flag_name, has_eq, eq_val = tok.partition("=")
        if flag_name in _PATH_VALUE_FLAGS:
            if has_eq:
                sanitized.append(f"{flag_name}={_sanitize_history_path(eq_val)}")
                i += 1
            else:
                sanitized.append(tok)
                if i + 1 < len(sub_argv):
                    sanitized.append(_sanitize_history_path(sub_argv[i + 1]))
                    i += 2
                else:
                    i += 1
            continue
        if flag_name in _NONPATH_VALUE_FLAGS:
            sanitized.append(tok)
            if not has_eq and i + 1 < len(sub_argv):
                sanitized.append(sub_argv[i + 1])
                i += 2
            else:
                i += 1
            continue
        if tok.startswith("-"):
            sanitized.append(tok)
            i += 1
            continue
        sanitized.append(_sanitize_history_path(tok))
        i += 1
    cmd_tail = " ".join([subcommand, *sanitized]) if sanitized else subcommand
    return f"{_utc_iso_timestamp()}: ncx {cmd_tail}"


def _cmd_ops(args: argparse.Namespace) -> int:
    from ._netcdfrust_rs import (
        concat_netcdf,
        convert_netcdf_kind,
        profile_netcdf_read,
        rechunk_netcdf,
        recover_file,
        scan_file,
        subset_netcdf,
    )

    sec = _security_from_args(args)
    append_hist = not bool(getattr(args, "no_history", False))
    hist_entry = getattr(args, "_cli_history_entry", None) if append_hist else None
    if args.command == "cat":
        rep = concat_netcdf(
            args.inputs,
            args.output,
            dim=args.dim,
            mode=args.mode,
            append_history=append_hist,
            history_entry=hist_entry,
            jobs=args.jobs,
            max_mem_bytes=args.max_mem,
            dry_run=args.dry_run,
            security=sec,
        )
        _emit_command_report(args, rep, output_path=args.output)
        return 0
    if args.command == "subset":
        slabs = _parse_hyperslab_args(args.hyperslab)
        if _is_virtual_target(args.input) or _is_nczarr_write_path(args.output):
            rep = _transfer_virtual_dataset(
                args.input,
                args.output,
                variables=_parse_csv(args.variables),
                groups=_parse_csv(args.groups),
                hyperslab=slabs,
                history_entry=hist_entry,
                dry_run=args.dry_run,
                security=sec,
            )
            _emit_command_report(args, rep, output_path=args.output)
            return 0
        rep = subset_netcdf(
            args.input,
            args.output,
            variables=_parse_csv(args.variables),
            groups=_parse_csv(args.groups),
            hyperslab=slabs,
            fix_unlimited=args.fix_unlimited or None,
            make_unlimited=args.make_unlimited or None,
            fix_all_unlimited=args.fix_all_unlimited,
            append_history=append_hist,
            history_entry=hist_entry,
            jobs=args.jobs,
            dry_run=args.dry_run,
            security=sec,
        )
        _emit_command_report(args, rep, output_path=args.output)
        return 0
    if args.command == "convert":
        rep = convert_netcdf_kind(
            args.input,
            args.output,
            args.kind,
            fix_all_unlimited=args.fix_all_unlimited,
            default_chunks=_parse_chunk_spec(args.chunks),
            deflate_level=args.deflate,
            shuffle=args.shuffle,
            fletcher32=args.fletcher32,
            append_history=append_hist,
            history_entry=hist_entry,
            jobs=args.jobs,
            dry_run=args.dry_run,
            security=sec,
        )
        _emit_command_report(args, rep, output_path=args.output)
        return 0
    if args.command == "rechunk":
        rep = rechunk_netcdf(
            args.input,
            args.output,
            default_chunks=_parse_chunk_spec(args.chunks),
            max_mem_bytes=args.max_mem,
            temp_dir=args.temp_dir,
            deflate_level=args.deflate,
            shuffle=args.shuffle,
            fletcher32=args.fletcher32,
            format=args.output_format,
            append_history=append_hist,
            history_entry=hist_entry,
            dry_run=args.dry_run,
            security=sec,
        )
        _emit_command_report(args, rep, output_path=args.output)
        return 0
    if args.command == "scan":
        rep = scan_file(args.path, verify_decompress=not args.no_verify_decompress, security=sec)
        if args.json:
            print(rep["json"])
        else:
            print(rep["text"], end="")
        return int(rep["exit_code"])
    if args.command == "recover":
        rep = recover_file(
            args.input,
            args.output,
            report_path=args.report,
            truncate_to_complete_records=args.truncate_records,
            security=sec,
        )
        _emit_command_report(args, rep, output_path=args.output)
        return 0
    rep = profile_netcdf_read(
        args.path,
        variables=_parse_csv(args.variables),
        level=args.level,
        security=sec,
    )
    if args.chrome_trace is not None:
        Path(args.chrome_trace).write_text(rep["chrome_trace_jsonl"], encoding="utf-8")
    _emit_command_report(args, rep, input_path=args.path)
    return 0


def _format_byte_size(num_bytes: int | float) -> str:
    val = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(val) < 1024.0 or unit == "TiB":
            return f"{int(val)} {unit}" if unit == "B" else f"{val:.1f} {unit}"
        val /= 1024.0
    return f"{num_bytes} B"


def _describe_var_storage(var: Any) -> str:
    parts: list[str] = []
    chunk_fn = getattr(var, "chunking", None)
    if callable(chunk_fn):
        try:
            chunks = chunk_fn()
            if isinstance(chunks, list):
                parts.append(f"chunked [{', '.join(str(c) for c in chunks)}]")
            elif chunks:
                parts.append(str(chunks))
        except Exception:
            pass
    filt_fn = getattr(var, "filters", None)
    if callable(filt_fn):
        try:
            filters = filt_fn()
            if filters:
                f_names: list[str] = []
                for flt in filters:
                    fname = str(flt.get("name") or f"id={flt.get('id')}")
                    if "level" in flt and flt["level"] is not None:
                        f_names.append(f"{fname}({flt['level']})")
                    else:
                        f_names.append(fname)
                parts.append("+".join(f_names))
        except Exception:
            pass
    return " | ".join(parts) if parts else "contiguous"


def _format_attr_value(val: Any) -> str:
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    if hasattr(val, "tolist") and not isinstance(val, (str, bytes)):
        return repr(val.tolist())
    return str(val)


def _format_var_attrs(attrs: dict[str, Any]) -> str:
    if not attrs:
        return ""
    priority = ("units", "long_name", "standard_name", "calendar", "_FillValue")
    ordered_keys = [k for k in priority if k in attrs] + [k for k in attrs if k not in priority]
    return " | ".join(f"{k}={_format_attr_value(attrs[k])}" for k in ordered_keys)


def _build_group_tree_nodes(group_map: dict[str, Any]) -> tuple[list[Any], int]:
    from ._console import Text, TreeNode

    nodes: list[TreeNode] = []
    total = 0
    for name, grp in group_map.items():
        total += 1
        children, sub_count = _build_group_tree_nodes(getattr(grp, "groups", {}))
        total += sub_count
        lbl = Text(f"/{name}", "group").append(
            f"  dims={len(grp.dimensions)}, vars={len(grp.variables)}, attrs={len(grp.attrs)}",
            "dim",
        )
        nodes.append(TreeNode(lbl, children))
    return nodes, total


def _cmd_info(args: argparse.Namespace) -> int:
    from ._console import Column, Console, Panel, Table, Text, Tree
    from ._repr import display_source_name
    from .dataset import open as open_nc

    with open_nc(args.path, group=args.group, security=_security_from_args(args)) as ds:
        dims_info = {
            name: (None if dim.isunlimited() else int(dim.size)) for name, dim in ds.dimensions.items()
        }
        unlim_sizes = {name: int(dim.size) for name, dim in ds.dimensions.items() if dim.isunlimited()}
        vars_info: dict[str, dict[str, Any]] = {}
        aux_coords: set[str] = set()
        for var in ds.variables.values():
            coord_attr = getattr(var, "attrs", {}).get("coordinates")
            if isinstance(coord_attr, str):
                aux_coords.update(coord_attr.split())

        for name, var in ds.variables.items():
            entry: dict[str, Any] = {
                "dimensions": list(var.dimensions),
                "dtype": str(var.dtype),
                "shape": [int(d) for d in var.shape],
                "storage": _describe_var_storage(var),
                "attrs": dict(getattr(var, "attrs", {}) or {}),
                "is_coord": (len(var.dimensions) == 1 and var.dimensions[0] == name) or (name in aux_coords),
            }
            if args.values:
                entry["stats"] = _compute_var_stats(ds, name)
            vars_info[name] = entry
        groups_list = list(ds.groups)
        group_nodes, total_groups = _build_group_tree_nodes(ds.groups)
        global_attrs = dict(getattr(ds, "attrs", {}) or {})
        file_format = ds.file_format
        group_label = getattr(ds, "path", "/")

    if args.json:
        payload = {
            "path": args.path,
            "format": file_format,
            "dimensions": dims_info,
            "variables": {
                name: {k: v for k, v in entry.items() if k in ("dimensions", "dtype", "shape", "stats")}
                for name, entry in vars_info.items()
            },
            "groups": groups_list,
        }
        _emit_output(json.dumps(payload, indent=2), args.output)
        return 0

    is_plain = bool(getattr(args, "plain", False) or args.output is not None)
    color_mode = "never" if is_plain else getattr(args, "color", "auto")
    console = Console(
        file=sys.stdout,
        width=getattr(args, "width", None),
        color_mode=color_mode,
        plain=is_plain,
    )

    file_size = _format_byte_size(os.path.getsize(args.path)) if os.path.isfile(args.path) else "stream"
    coord_entries = [(n, e) for n, e in vars_info.items() if e["is_coord"]]
    data_entries = [(n, e) for n, e in vars_info.items() if not e["is_coord"]]

    summary_line = (
        Text("Path: ", "dim")
        .append(str(args.path), "body")
        .append("  Size: ", "dim")
        .append(file_size, "body")
        .append("  Group: ", "dim")
        .append(str(group_label), "group")
    )
    counts_line = (
        Text("Summary: ", "dim")
        .append(f"{len(dims_info)} dims", "dim_axis")
        .append(" | ", "border")
        .append(f"{len(coord_entries)} coords", "coord")
        .append(" | ", "border")
        .append(f"{len(data_entries)} data vars", "data_var")
        .append(" | ", "border")
        .append(f"{total_groups} groups", "group")
        .append(" | ", "border")
        .append(f"{len(global_attrs)} global attrs", "attr")
    )
    legend_line = (
        Text("Legend: ", "dim")
        .append("dims/axes", "dim_axis")
        .append("  ", "body")
        .append("coords/dtypes/shapes", "coord")
        .append("  ", "body")
        .append("data/storage", "data_var")
        .append("  ", "body")
        .append("attrs/UNLIMITED/CF", "attr")
        .append("  ", "body")
        .append("groups", "group")
    )
    panels: list[Panel] = [
        Panel(
            [summary_line, counts_line, legend_line],
            title=display_source_name(args.path) or args.path,
            badge=file_format,
            badge_style="healthy",
        )
    ]

    dim_rows = [
        [
            Text(name, "dim_axis"),
            Text(str(unlim_sizes[name] if size is None else size), "shape"),
            Text("UNLIMITED", "unlimited") if size is None else Text("fixed", "dim"),
        ]
        for name, size in dims_info.items()
    ]
    panels.append(
        Panel(
            [
                Table(
                    [
                        Column("Dimension", no_wrap=True),
                        Column("Size", no_wrap=True),
                        Column("Kind", no_wrap=True),
                    ],
                    dim_rows,
                )
            ],
            title=f"Dimensions ({len(dims_info)})",
        )
    )

    def _var_table(entries: list[tuple[str, dict[str, Any]]], name_style: str) -> Table:
        rows: list[list[Text]] = []
        for vname, entry in entries:
            sig = f"{vname}({', '.join(entry['dimensions'])})"
            rows.append(
                [
                    Text(sig, name_style),
                    Text(entry["dtype"], "dtype"),
                    Text(str(tuple(entry["shape"])), "shape"),
                    Text(entry["storage"], "storage"),
                    Text(_format_var_attrs(entry["attrs"]), "attr"),
                ]
            )
        return Table(
            [
                Column("Variable", no_wrap=True),
                Column("Dtype", no_wrap=True),
                Column("Shape", no_wrap=True),
                Column("Storage", min_width=12),
                Column("Attributes", min_width=16),
            ],
            rows,
        )

    if coord_entries:
        panels.append(
            Panel(
                [_var_table(coord_entries, "coord")],
                title=f"Coordinates ({len(coord_entries)})",
            )
        )

    data_body: list[Any] = [_var_table(data_entries, "data_var")]
    if args.values:
        stat_rows: list[list[Text]] = []
        for vname, entry in vars_info.items():
            if "stats" not in entry:
                continue
            st = entry["stats"]
            stat_rows.append(
                [
                    Text(vname, "coord" if entry["is_coord"] else "data_var"),
                    Text(str(st["min"]), "body"),
                    Text(str(st["max"]), "body"),
                    Text(f"{st['mean']:.6g}" if isinstance(st["mean"], float) else str(st["mean"]), "body"),
                    Text(f"{st['std']:.6g}" if isinstance(st["std"], float) else str(st["std"]), "body"),
                    Text(
                        f"finite={st['finite_count']} nan={st['nan_count']} fill={st['fill_count']}",
                        "dim",
                    ),
                ]
            )
        if stat_rows:
            data_body.append(Text())
            data_body.append(Text("Value Statistics:", "heading"))
            data_body.append(
                Table(
                    [
                        Column("Variable", no_wrap=True),
                        Column("Min", no_wrap=True),
                        Column("Max", no_wrap=True),
                        Column("Mean", no_wrap=True),
                        Column("Std", no_wrap=True),
                        Column("Counts", min_width=16),
                    ],
                    stat_rows,
                )
            )
    panels.append(Panel(data_body, title=f"Data Variables ({len(data_entries)})"))

    if group_nodes:
        panels.append(Panel([Tree(group_nodes)], title=f"Groups ({total_groups})"))

    if global_attrs:
        attr_lines = [
            Text(f"{k}", "cf" if k in ("Conventions", "history") else "attr")
            .append(" = ", "dim")
            .append(_format_attr_value(v), "body")
            for k, v in global_attrs.items()
        ]
        panels.append(Panel(attr_lines, title=f"Global Attributes ({len(global_attrs)})"))

    _emit_output(console.render(*panels), args.output, end="")
    return 0


def _cmd_stats(args: argparse.Namespace) -> int:
    from .dataset import open as open_nc

    wanted = _parse_csv(args.variables)
    result: dict[str, dict[str, Any]] = {}
    with open_nc(args.path, group=args.group, security=_security_from_args(args)) as ds:
        names = wanted if wanted is not None else list(ds.variables.keys())
        for name in names:
            if name not in ds.variables:
                raise KeyError(f"variable {name!r} not found")
            var = ds.variables[name]
            result[name] = {
                "dtype": str(var.dtype),
                "shape": [int(d) for d in var.shape],
                **_compute_var_stats(ds, name),
            }
    if args.json:
        _emit_output(json.dumps(result, indent=2), args.output)
        return 0
    lines = []
    for name, st in result.items():
        lines.append(
            f"{name} ({st['dtype']} {tuple(st['shape'])}): "
            f"min={st['min']} max={st['max']} mean={st['mean']} std={st['std']} "
            f"finite={st['finite_count']} nan={st['nan_count']} fill={st['fill_count']}"
        )
    _emit_output("\n".join(lines) + ("\n" if lines else ""), args.output, end="")
    return 0


_ARCHIVAL_ONLY_VALIDATE_FLAGS: tuple[tuple[str, str, bool], ...] = (
    ("check_bounds_values", "--check-bounds-values", False),
    ("no_acdd", "--no-acdd", False),
    ("acdd_required", "--acdd-required", True),
    ("no_hdf5_structure", "--no-hdf5-structure", False),
    ("no_sanitized_metadata", "--no-sanitized-metadata", False),
)


def _unsupported_non_archival_flags(args: argparse.Namespace) -> list[str]:
    found: list[str] = []
    for attr, flag, is_value_flag in _ARCHIVAL_ONLY_VALIDATE_FLAGS:
        val = getattr(args, attr, None if is_value_flag else False)
        if (val is not None) if is_value_flag else bool(val):
            found.append(flag)
    return found


def _make_integrity_sarif_result(path: str, message: str, variable: str | None = None) -> dict[str, Any]:
    fqn = f"/{variable}" if variable else "/"
    return {
        "ruleId": "STRUCT-INTEGRITY-001",
        "level": "error",
        "message": {"text": message},
        "locations": [
            {
                "physicalLocation": {"artifactLocation": {"uri": path}},
                "logicalLocations": [
                    {
                        "name": variable or "/",
                        "fullyQualifiedName": fqn,
                        "kind": "variable" if variable else "group",
                    }
                ],
            }
        ],
    }


def _merge_scan_integrity_into_sarif(
    sarif_text: str | None,
    path: str,
    scan_rep: dict[str, Any],
    *,
    cf_error: Exception | None = None,
) -> str:
    if sarif_text is not None:
        sarif: dict[str, Any] = json.loads(sarif_text)
    else:
        sarif = {
            "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
            "version": "2.1.0",
            "runs": [
                {
                    "tool": {
                        "driver": {
                            "name": "netcdf-rust-cf-lint",
                            "informationUri": "https://github.com/skyborn-org/netcdf-rust",
                            "rules": [],
                        }
                    },
                    "results": [],
                }
            ],
        }

    integrity_results: list[dict[str, Any]] = []
    raw_json = scan_rep.get("json")
    if isinstance(raw_json, str):
        try:
            integrity = json.loads(raw_json)
        except ValueError:
            integrity = {}
    else:
        integrity = {}

    events = integrity.get("events") if isinstance(integrity, dict) else None
    if isinstance(events, list):
        for ev in events:
            if not isinstance(ev, dict):
                continue
            var = ev.get("variable")
            var_name = str(var) if var is not None else None
            msg = str(ev.get("message") or "file integrity check failed")
            integrity_results.append(_make_integrity_sarif_result(path, msg, var_name))

    if not integrity_results:
        fallback_msg = (
            f"file integrity check failed: {cf_error}"
            if cf_error is not None
            else "file integrity check failed"
        )
        integrity_results.append(_make_integrity_sarif_result(path, fallback_msg))

    runs = sarif.setdefault("runs", [])
    if not runs:
        runs.append(
            {
                "tool": {
                    "driver": {
                        "name": "netcdf-rust-cf-lint",
                        "informationUri": "https://github.com/skyborn-org/netcdf-rust",
                        "rules": [],
                    }
                },
                "results": [],
            }
        )
    run = runs[0]
    driver = run.setdefault("tool", {}).setdefault("driver", {})
    rules = driver.setdefault("rules", [])
    if not any(isinstance(r, dict) and r.get("id") == "STRUCT-INTEGRITY-001" for r in rules):
        rules.append(
            {
                "id": "STRUCT-INTEGRITY-001",
                "defaultConfiguration": {"level": "error"},
                "shortDescription": {"text": integrity_results[0]["message"]["text"]},
            }
        )
    existing_results = run.setdefault("results", [])
    run["results"] = [*integrity_results, *existing_results]
    return json.dumps(sarif, allow_nan=False)


def _cmd_validate(args: argparse.Namespace) -> int:
    sec = _security_from_args(args)
    if getattr(args, "archival", False):
        from .cflint import AcddConfig, ArchivalValidationConfig, CfLintConfig, validate_archival

        acdd_req = tuple(_parse_csv(getattr(args, "acdd_required", None)) or ())
        acdd_cfg = AcddConfig(
            enabled=not bool(getattr(args, "no_acdd", False)),
            required_attrs=acdd_req,
        )
        lint_cfg = CfLintConfig(
            cf_version=args.cf_version,
            strict=bool(args.strict),
            check_coord_monotonic=bool(args.check_coord_monotonic),
            check_bounds_values=bool(getattr(args, "check_bounds_values", False)),
            standard_name_table_xml=getattr(args, "standard_name_table", None),
            acdd=acdd_cfg,
        )
        val_cfg = ArchivalValidationConfig(
            verify_decompress=not bool(args.no_verify_decompress),
            check_hdf5_structure=not bool(getattr(args, "no_hdf5_structure", False)),
            require_sanitized_metadata=not bool(getattr(args, "no_sanitized_metadata", False)),
            lint=lint_cfg,
        )
        report = validate_archival(args.path, config=val_cfg, security=sec)
        if args.json or args.format == "json":
            _emit_output(report.to_json(), args.output)
        elif args.format == "sarif":
            _emit_output(report.to_sarif(), args.output)
        else:
            _emit_output(report.to_text(), args.output, end="")
        return int(report.exit_code)

    unsupported_flags = _unsupported_non_archival_flags(args)
    if unsupported_flags:
        flag_list = ", ".join(unsupported_flags)
        verb = "requires" if len(unsupported_flags) == 1 else "require"
        return _handle_cli_error(
            args,
            ValueError(f"{flag_list} {verb} --archival; re-run `netcdf-rust validate` with --archival"),
            exit_code=2,
            preserve_exit_code=True,
        )

    from ._netcdfrust_rs import lint_cf, scan_file

    scan_rep = scan_file(args.path, verify_decompress=not args.no_verify_decompress, security=sec)
    scan_code = int(scan_rep["exit_code"])
    cf_rep: Any = None
    cf_error: Exception | None = None
    try:
        cf_rep = lint_cf(
            args.path,
            cf_version=args.cf_version,
            strict=args.strict,
            check_coord_monotonic=args.check_coord_monotonic,
            standard_name_table_xml=getattr(args, "standard_name_table", None),
            security=sec,
        )
    except BrokenPipeError:
        raise
    except Exception as exc:
        if scan_code == 0:
            raise
        cf_error = exc

    cf_code = int(cf_rep.exit_code(args.strict)) if cf_rep is not None else 1
    combined_code = 0 if (scan_code == 0 and cf_code == 0) else 1

    if args.json or args.format == "json":
        payload = {
            "path": args.path,
            "ok": combined_code == 0,
            "integrity": json.loads(scan_rep["json"]),
            "cf": json.loads(cf_rep.to_json()) if cf_rep is not None else None,
        }
        _emit_output(json.dumps(payload, indent=2), args.output)
    elif args.format == "sarif":
        if scan_code != 0:
            sarif_out = _merge_scan_integrity_into_sarif(
                cf_rep.to_sarif() if cf_rep is not None else None,
                args.path,
                scan_rep,
                cf_error=cf_error,
            )
        else:
            sarif_out = cf_rep.to_sarif()
        _emit_output(sarif_out, args.output)
    else:
        cf_text = cf_rep.to_text() if cf_rep is not None else f"CF check skipped: {cf_error}\n"
        text = scan_rep["text"] + cf_text
        _emit_output(text, args.output, end="")
    return combined_code


def _is_virtual_target(path: str) -> bool:
    from .remote import is_dap_url, is_nczarr_uri_or_path

    return is_dap_url(path) or is_nczarr_uri_or_path(path)


def _is_nczarr_write_path(path: str) -> bool:
    from .remote import is_nczarr_write_target

    return is_nczarr_write_target(path)


def _json_safe(value: Any) -> Any:
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if hasattr(value, "tolist"):
        return _json_safe(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return str(value)


def _cdl_dtype_name(dtype_str: str) -> str:
    return {
        "int8": "byte",
        "uint8": "ubyte",
        "int16": "short",
        "uint16": "ushort",
        "int32": "int",
        "uint32": "uint",
        "int64": "int64",
        "uint64": "uint64",
        "float32": "float",
        "float64": "double",
        "bool": "ubyte",
    }.get(dtype_str, dtype_str)


def _format_cdl_scalar(value: Any) -> str:
    if isinstance(value, bytes):
        return json.dumps(value.decode("utf-8", errors="replace"))
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (list, tuple)):
        return ", ".join(_format_cdl_scalar(v) for v in value)
    if hasattr(value, "tolist") and not isinstance(value, (int, float)):
        return _format_cdl_scalar(value.tolist())
    return str(value)


def _write_virtual_dataset(
    output_path: str,
    dims: list[tuple[str, int]],
    var_records: list[dict[str, Any]],
    global_attrs: dict[str, Any],
    *,
    kind: str | None = None,
    chunks: list[int] | None = None,
    deflate: int | None = None,
    shuffle: bool = False,
    fletcher32: bool = False,
    history_entry: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    if history_entry is not None:
        from .write import _prepend_history_attr

        _prepend_history_attr(global_attrs, history_entry)
    plan = {
        "output": output_path,
        "format": kind or ("nczarr_v2" if _is_nczarr_write_path(output_path) else "NETCDF4"),
        "dimensions": {name: size for name, size in dims},
        "variables": [r["name"] for r in var_records],
        "dry_run": bool(dry_run),
    }
    if dry_run:
        return plan

    import numpy as np  # noqa: TID251

    for rec in var_records:
        if np.asarray(rec["array"]).dtype.kind == "O":
            raise ValueError(
                f"cannot write object-dtype variable {rec['name']!r}; "
                "string and opaque object arrays are not supported by this output writer"
            )

    if _is_nczarr_write_path(output_path):
        from ._netcdfrust_rs import NczarrWriterHandle

        zfmt = (kind or "nczarr_v2").strip().lower()
        writer = NczarrWriterHandle.create(output_path, format=zfmt, consolidate=True)
        for dname, dsize in dims:
            writer.define_dimension("", dname, int(dsize), is_unlimited=False)
        for ak, av in global_attrs.items():
            writer.set_group_attribute("", ak, _json_safe(av))
        for rec in var_records:
            arr = np.asarray(rec["array"])
            le_dt = arr.dtype.newbyteorder("<")
            arr_le = (
                arr.astype(le_dt, copy=False) if arr.ndim == 0 else np.ascontiguousarray(arr, dtype=le_dt)
            )
            codecs: list[dict[str, Any]] = []
            if deflate is not None and deflate > 0:
                codec_name = "gzip" if zfmt in ("zarr_v3", "zarrv3", "zarr3", "v3", "zarr") else "zlib"
                codecs.append({"name": codec_name, "level": int(deflate)})
            var_chunks = None
            if chunks is not None and len(chunks) == arr.ndim:
                var_chunks = [max(1, min(int(c), int(s))) for c, s in zip(chunks, arr.shape, strict=True)]
            elif arr.ndim > 0:
                var_chunks = [max(1, int(s)) for s in arr.shape]
            clean_attrs = {k: _json_safe(v) for k, v in rec["attrs"].items()}
            fill_bytes: bytes | None = None
            if "_FillValue" in rec["attrs"]:
                try:
                    fill_bytes = np.asarray(rec["attrs"]["_FillValue"], dtype=le_dt).tobytes()
                except (TypeError, ValueError):
                    fill_bytes = None
            writer.define_variable(
                "",
                rec["name"],
                arr_le.dtype.str,
                list(rec["dims"]),
                chunk_shape=var_chunks,
                fill_value=fill_bytes,
                codecs=codecs or None,
                is_scalar=arr.ndim == 0,
                attrs=clean_attrs,
            )
            writer.write_variable(rec["name"], arr_le.tobytes())
        writer.finish()
        return plan

    from .write import to_netcdf

    payload: dict[str, Any] = {
        "dims": {name: int(size) for name, size in dims},
        "vars": {},
        "attrs": {k: _json_safe(v) for k, v in global_attrs.items()},
    }
    enc_map: dict[str, dict[str, Any]] = {}
    for rec in var_records:
        arr = np.asarray(rec["array"])
        if arr.dtype == np.bool_:
            arr = arr.astype(np.uint8)
        payload["vars"][rec["name"]] = (
            tuple(rec["dims"]),
            arr,
            dict(rec["attrs"]),
        )
        var_enc: dict[str, Any] = {}
        if chunks is not None and len(chunks) == arr.ndim:
            var_enc["chunksizes"] = tuple(
                max(1, min(int(c), int(s))) for c, s in zip(chunks, arr.shape, strict=True)
            )
        if deflate is not None:
            var_enc["zlib"] = deflate > 0
            var_enc["complevel"] = int(deflate)
        if shuffle:
            var_enc["shuffle"] = True
        if fletcher32:
            var_enc["fletcher32"] = True
        if var_enc:
            enc_map[rec["name"]] = var_enc
    res = to_netcdf(
        payload,
        output_path,
        format=kind or "NETCDF4",
        encoding=enc_map or None,
    )
    plan["result"] = _json_safe(res)
    return plan


def _transfer_virtual_dataset(
    input_path: str,
    output_path: str,
    *,
    variables: list[str] | None = None,
    groups: list[str] | None = None,
    hyperslab: dict[str, tuple[int | None, int | None, int | None]] | None = None,
    kind: str | None = None,
    chunks: list[int] | None = None,
    deflate: int | None = None,
    shuffle: bool = False,
    fletcher32: bool = False,
    history_entry: str | None = None,
    dry_run: bool = False,
    security: Any = None,
) -> dict[str, Any]:
    from .dataset import open as open_nc

    if groups and len(groups) > 1:
        raise ValueError(f"multiple groups are not supported in a single transfer: {groups}")
    group_arg = groups[0] if groups else None
    with open_nc(input_path, group=group_arg, security=security) as ds:
        if variables is not None:
            selected = list(variables)
            for name in list(selected):
                if name not in ds.variables:
                    raise KeyError(f"variable {name!r} not found")
                for dname in ds.variables[name].dimensions:
                    if dname in ds.variables and dname not in selected:
                        selected.append(dname)
        else:
            selected = list(ds.variables.keys())

        dim_sizes: dict[str, int] = {name: int(dim.size) for name, dim in ds.dimensions.items()}
        var_records: list[dict[str, Any]] = []
        used_dims: list[str] = []
        for name in selected:
            var = ds.variables[name]
            for dname in var.dimensions:
                if dname not in used_dims:
                    used_dims.append(dname)
            if dry_run:
                var_records.append({"name": name, "dims": list(var.dimensions), "attrs": dict(var.attrs)})
                continue
            if hyperslab:
                key_parts: list[slice] = []
                for dname in var.dimensions:
                    if dname in hyperslab:
                        st, sp, stride = hyperslab[dname]
                        key_parts.append(slice(st, sp, stride))
                    else:
                        key_parts.append(slice(None))
                key: Any = tuple(key_parts) if var.ndim > 0 else ()
                data = var[key]
            else:
                data = var.read()
            for dname, extent in zip(var.dimensions, data.shape, strict=True):
                dim_sizes[dname] = int(extent)
            var_records.append(
                {
                    "name": name,
                    "dims": list(var.dimensions),
                    "array": data,
                    "attrs": dict(var.attrs),
                }
            )
        dims_list = [(dname, dim_sizes[dname]) for dname in used_dims]
        return _write_virtual_dataset(
            output_path,
            dims_list,
            var_records,
            dict(ds.attrs),
            kind=kind,
            chunks=chunks,
            deflate=deflate,
            shuffle=shuffle,
            fletcher32=fletcher32,
            history_entry=history_entry,
            dry_run=dry_run,
        )


@dataclass(frozen=True)
class DumpTtyGuardConfig:
    """Typed configuration for interactive TTY output protection in ``dump``."""

    max_tty_elements: int = 10_000
    preview_lines: int = 80
    env_var: str = "NETCDFRUST_DUMP_MAX_TTY_ELEMENTS"

    @classmethod
    def from_args_and_env(cls, args: argparse.Namespace) -> DumpTtyGuardConfig:
        max_elems = getattr(args, "max_tty_elements", None)
        if max_elems is None:
            raw_env = os.environ.get(cls.env_var, "").strip()
            if raw_env:
                try:
                    max_elems = int(raw_env)
                except ValueError as exc:
                    raise ValueError(
                        f"{cls.env_var} must be a non-negative integer, got {raw_env!r}"
                    ) from exc
            else:
                max_elems = cls.max_tty_elements
        if max_elems < 0:
            raise ValueError(f"--max-tty-elements must be >= 0, got {max_elems}")
        preview = getattr(args, "preview_lines", None)
        if preview is None:
            preview = cls.preview_lines
        if preview < 1:
            raise ValueError(f"--preview-lines must be >= 1, got {preview}")
        return cls(max_tty_elements=int(max_elems), preview_lines=int(preview))


def _shape_numel(shape: list[int] | tuple[int, ...]) -> int:
    total = 1
    for dim_len in shape:
        total *= int(dim_len)
    return total


def _count_dump_elements(
    path: str,
    *,
    coord_only: bool,
    variables: list[str] | None,
    groups: list[str] | None,
    security: Any,
) -> int:
    from ._netcdfrust_rs import NcFileHandle

    handle = NcFileHandle.open(path, security=security)
    var_sel = {s.strip("/") for s in variables} if variables else None
    grp_sel = {s.strip("/") for s in groups} if groups else None
    total = 0
    stack: list[tuple[str, bool]] = [("", grp_sel is None or "" in grp_sel)]
    while stack:
        gpath, include_data_here = stack.pop()
        rel_arg = gpath or None
        _dims, vars_list, _attrs, children = handle.group_metadata(group_path=rel_arg, schema_version=2)
        if include_data_here:
            for entry in vars_list:
                vname = entry["name"]
                vpath = f"{gpath}/{vname}" if gpath else vname
                if var_sel is not None and vpath not in var_sel and vname not in var_sel:
                    continue
                if coord_only and not (len(entry["dims"]) == 1 and entry["dims"][0] == vname):
                    continue
                total += _shape_numel(entry["shape"])
        for cname in children:
            cpath = f"{gpath}/{cname}" if gpath else cname
            c_match = grp_sel is None or cpath in grp_sel or cname in grp_sel
            stack.append((cpath, c_match))
    return total


def _should_apply_tty_guard(args: argparse.Namespace) -> bool:
    if args.output is not None or args.header_only or args.kind:
        return False
    if bool(getattr(args, "full_data", False)):
        return False
    isatty = getattr(sys.stdout, "isatty", None)
    return bool(callable(isatty) and isatty())


def _emit_tty_guarded_preview(
    preview_text: str,
    total_elements: int,
    cfg: DumpTtyGuardConfig,
    output_format: str,
) -> None:
    if output_format == "cdl":
        lines = preview_text.splitlines()
        if len(lines) > cfg.preview_lines:
            clipped = lines[: cfg.preview_lines] + [
                f"  // ... ({len(lines) - cfg.preview_lines} more header lines omitted)"
            ]
            _emit_output("\n".join(clipped) + "\n", None, end="")
        else:
            _emit_output(preview_text, None, end="")
    else:
        _emit_output(preview_text, None, end="")
    sys.stderr.write(
        f"[netcdf-rust dump] interactive TTY guard: dataset would dump {total_elements} elements "
        f"(limit={cfg.max_tty_elements}). Showing header only; pass -h for headers, "
        "-v <var> to filter variables, or --full-data for full output.\n"
    )
    sys.stderr.flush()


def _emit_dump_result(
    text: str,
    args: argparse.Namespace,
    tty_guard_cfg: DumpTtyGuardConfig | None,
    tty_guard_total: int,
    output_format: str,
    *,
    end: str = "\n",
) -> None:
    if tty_guard_cfg is not None:
        _emit_tty_guarded_preview(text, tty_guard_total, tty_guard_cfg, output_format)
    else:
        _emit_output(text, args.output, end=end)


def _dump_virtual_dataset(args: argparse.Namespace) -> int:
    from xml.sax.saxutils import escape, quoteattr

    from .dataset import open as open_nc

    requested_groups = _parse_csv(args.groups)
    requested_vars = _parse_csv(args.variables)
    if requested_groups and len(requested_groups) > 1:
        raise ValueError(f"multiple groups are not supported in a single dump: {requested_groups}")
    group_arg = requested_groups[0] if requested_groups else None
    header_only = bool(args.header_only)
    coord_only = bool(args.coord_data_only or args.iso_times_coords)
    tty_guard_cfg: DumpTtyGuardConfig | None = None
    tty_guard_total = 0
    if _should_apply_tty_guard(args):
        tty_guard_cfg = DumpTtyGuardConfig.from_args_and_env(args)

    with open_nc(args.path, group=group_arg, security=_security_from_args(args)) as ds:
        fmt = ds.file_format
        if args.kind:
            _emit_output(f"{fmt}\n", args.output, end="")
            return 0
        dims = {name: int(dim.size) for name, dim in ds.dimensions.items()}
        global_attrs = dict(ds.attrs)
        if requested_vars is not None:
            names = [n for n in requested_vars if n in ds.variables]
            missing = [n for n in requested_vars if n not in ds.variables]
            if missing:
                raise KeyError(f"variable(s) not found: {', '.join(missing)}")
        else:
            names = list(ds.variables.keys())
        if tty_guard_cfg is not None:
            for name in names:
                var = ds.variables[name]
                is_coord = len(var.dimensions) == 1 and var.dimensions[0] == name
                if not coord_only or is_coord:
                    tty_guard_total += _shape_numel(var.shape)
            if tty_guard_total > tty_guard_cfg.max_tty_elements:
                header_only = True
            else:
                tty_guard_cfg = None
        vars_meta: list[dict[str, Any]] = []
        for name in names:
            var = ds.variables[name]
            is_coord = len(var.dimensions) == 1 and var.dimensions[0] == name
            include_data = (not header_only) and (not coord_only or is_coord)
            entry: dict[str, Any] = {
                "name": name,
                "dimensions": list(var.dimensions),
                "shape": [int(s) for s in var.shape],
                "dtype": str(var.dtype),
                "attrs": {k: _json_safe(v) for k, v in var.attrs.items()},
            }
            if include_data:
                entry["data"] = _json_safe(var.read())
            vars_meta.append(entry)

    if args.json:
        payload = {
            "path": args.path,
            "format": fmt,
            "dimensions": dims,
            "attributes": {k: _json_safe(v) for k, v in global_attrs.items()},
            "variables": vars_meta,
        }
        _emit_dump_result(
            json.dumps(payload, indent=2),
            args,
            tty_guard_cfg,
            tty_guard_total,
            "json",
        )
        return 0

    if args.ncml:
        lines = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            f'<netcdf xmlns="http://www.unidata.ucar.edu/namespaces/netcdf/ncml-2.2" location={quoteattr(args.path)}>',
        ]
        for dname, dsize in dims.items():
            lines.append(f'  <dimension name={quoteattr(dname)} length="{dsize}" />')
        for ak, av in global_attrs.items():
            lines.append(f"  <attribute name={quoteattr(ak)} value={quoteattr(str(_json_safe(av)))} />")
        for entry in vars_meta:
            shape_str = " ".join(entry["dimensions"])
            lines.append(
                f"  <variable name={quoteattr(entry['name'])} shape={quoteattr(shape_str)} "
                f"type={quoteattr(_cdl_dtype_name(entry['dtype']))}>"
            )
            for ak, av in entry["attrs"].items():
                lines.append(f"    <attribute name={quoteattr(ak)} value={quoteattr(str(av))} />")
            if "data" in entry:
                lines.append(f"    <values>{escape(_format_cdl_scalar(entry['data']))}</values>")
            lines.append("  </variable>")
        lines.append("</netcdf>")
        _emit_dump_result(
            "\n".join(lines) + "\n",
            args,
            tty_guard_cfg,
            tty_guard_total,
            "ncml",
            end="",
        )
        return 0

    base_name = args.path.split("#", 1)[0].split("?", 1)[0].rstrip("/").rsplit("/", 1)[-1] or "dataset"
    lines = [f"netcdf {base_name} {{", "dimensions:"]
    for dname, dsize in dims.items():
        lines.append(f"\t{dname} = {dsize} ;")
    lines.append("variables:")
    for entry in vars_meta:
        dim_list = ", ".join(entry["dimensions"])
        lines.append(f"\t{_cdl_dtype_name(entry['dtype'])} {entry['name']}({dim_list}) ;")
        for ak, av in entry["attrs"].items():
            lines.append(f"\t\t{entry['name']}:{ak} = {_format_cdl_scalar(av)} ;")
    if global_attrs:
        lines.append("\n// global attributes:")
        for ak, av in global_attrs.items():
            lines.append(f"\t\t:{ak} = {_format_cdl_scalar(av)} ;")
    if not header_only:
        lines.append("data:")
        for entry in vars_meta:
            if "data" in entry:
                lines.append(f" {entry['name']} = {_format_cdl_scalar(entry['data'])} ;")
    lines.append("}")
    _emit_dump_result(
        "\n".join(lines) + "\n",
        args,
        tty_guard_cfg,
        tty_guard_total,
        "cdl",
        end="",
    )
    return 0


def _cmd_copy(args: argparse.Namespace) -> int:
    from ._netcdfrust_rs import convert_netcdf_kind, rechunk_netcdf

    chunks = _parse_chunk_spec(args.chunks)
    sec = _security_from_args(args)
    append_hist = not bool(getattr(args, "no_history", False))
    hist_entry = getattr(args, "_cli_history_entry", None) if append_hist else None
    if _is_virtual_target(args.input) or _is_nczarr_write_path(args.output):
        rep = _transfer_virtual_dataset(
            args.input,
            args.output,
            kind=args.kind,
            chunks=chunks,
            deflate=args.deflate,
            shuffle=bool(args.shuffle),
            fletcher32=bool(args.fletcher32),
            history_entry=hist_entry,
            dry_run=args.dry_run,
            security=sec,
        )
        _emit_command_report(args, rep, output_path=args.output)
        return 0
    if args.kind is not None:
        rep = convert_netcdf_kind(
            args.input,
            args.output,
            args.kind,
            default_chunks=chunks,
            deflate_level=args.deflate,
            shuffle=args.shuffle,
            fletcher32=args.fletcher32,
            append_history=append_hist,
            history_entry=hist_entry,
            jobs=args.jobs,
            dry_run=args.dry_run,
            security=sec,
        )
    else:
        rep = rechunk_netcdf(
            args.input,
            args.output,
            default_chunks=chunks,
            deflate_level=args.deflate,
            shuffle=bool(args.shuffle),
            fletcher32=bool(args.fletcher32),
            append_history=append_hist,
            history_entry=hist_entry,
            jobs=args.jobs,
            dry_run=args.dry_run,
            security=sec,
        )
    _emit_command_report(args, rep, output_path=args.output)
    return 0


def _cmd_export_parquet(args: argparse.Namespace) -> int:
    from .dataframe import to_parquet

    if bool(args.time_start) != bool(args.time_end):
        raise ValueError("--time-start and --time-end must be specified together")
    time_range = (args.time_start, args.time_end) if args.time_start and args.time_end else None
    summary = to_parquet(
        args.input,
        args.output,
        variables=_parse_csv(args.variables),
        group=args.group,
        mode=args.mode,
        row_group_rows=args.row_group_rows,
        max_mem_bytes=args.max_mem,
        compression=args.compression,
        bbox=_parse_bbox(args.bbox),
        time_range=time_range,
        filters=_parse_coord_filters(args.filter),
        nan_as_null=bool(args.nan_as_null),
        include_coords=not bool(args.no_coords),
    )
    if args.json:
        _emit_output(json.dumps(summary, indent=2), None)
    else:
        _emit_output(
            f"Exported {summary['rows_written']} rows ({summary['row_groups']} row groups, "
            f"mode={summary['mode']}, skipped_chunks={summary['skipped_chunks']}) -> {summary['output_path']}",
            None,
        )
    return 0


def _cmd_capabilities(args: argparse.Namespace) -> int:
    from ._netcdfrust_rs import backend_info, capabilities

    payload = {"backend": backend_info(), "capabilities": capabilities()}
    if args.json:
        _emit_output(json.dumps(payload, indent=2), args.output)
        return 0
    lines = [
        f"{payload['backend']['name']} {payload['backend']['version']} (gil_free={payload['backend']['gil_free']})",
        f"formats: {', '.join(payload['backend']['supported_formats'])}",
        "capabilities:",
    ]
    for k, v in sorted(payload["capabilities"].items()):
        lines.append(f"  {k}: {v}")
    _emit_output("\n".join(lines) + "\n", args.output, end="")
    return 0


def _cmd_dump(args: argparse.Namespace) -> int:
    from ._netcdfrust_rs import dump_cdl

    mode_flags = sum([bool(args.kind), bool(args.ncml), bool(args.json)])
    if mode_flags > 1:
        return _handle_cli_error(
            args,
            ValueError("-k, -x, and --json are mutually exclusive"),
            exit_code=2,
            preserve_exit_code=True,
        )
    if _is_virtual_target(args.path):
        return _dump_virtual_dataset(args)
    output_format = "kind" if args.kind else "ncml" if args.ncml else "json" if args.json else "cdl"
    try:
        precision = _parse_precision(args.precision)
    except ValueError as exc:
        return _handle_cli_error(args, exc)

    eff_header_only = bool(args.header_only)
    eff_coord_only = bool(args.coord_data_only or args.iso_times_coords)
    req_vars = _parse_csv(args.variables)
    req_groups = _parse_csv(args.groups)
    sec = _security_from_args(args)
    tty_guard_cfg: DumpTtyGuardConfig | None = None
    tty_guard_total = 0
    if _should_apply_tty_guard(args):
        try:
            tty_guard_cfg = DumpTtyGuardConfig.from_args_and_env(args)
        except ValueError as exc:
            return _handle_cli_error(args, exc)
        tty_guard_total = _count_dump_elements(
            args.path,
            coord_only=eff_coord_only,
            variables=req_vars,
            groups=req_groups,
            security=sec,
        )
        if tty_guard_total > tty_guard_cfg.max_tty_elements:
            eff_header_only = True
        else:
            tty_guard_cfg = None

    text = dump_cdl(
        args.path,
        output_format=output_format,
        header_only=eff_header_only,
        coord_data_only=eff_coord_only,
        special_attrs=bool(args.special_attrs),
        iso_times=bool(args.iso_times or args.iso_times_coords),
        variables=req_vars,
        groups=req_groups,
        precision=precision,
        line_length=args.line_length,
        brief_annotation=args.brief_annotation,
        full_annotation=args.full_annotation,
        output_path=None,
        security=sec,
    )
    if text is not None:
        _emit_dump_result(text, args, tty_guard_cfg, tty_guard_total, output_format, end="")
    return 0


def _cmd_gen(args: argparse.Namespace) -> int:
    from ._netcdfrust_rs import compile_cdl

    if args.input == "-":
        cdl_text = sys.stdin.read()
        default_output = "output.nc"
    else:
        in_path = Path(args.input)
        cdl_text = in_path.read_text(encoding="utf-8")
        default_output = str(in_path.with_suffix(".nc"))

    out_path = args.output if args.output is not None else default_output
    written_fmt = compile_cdl(cdl_text, out_path, format=args.output_format)
    if getattr(args, "json", False):
        _emit_output(
            json.dumps(
                {
                    "input_path": args.input,
                    "output_path": out_path,
                    "format": written_fmt,
                },
                indent=2,
            ),
            None,
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(signal, "SIGPIPE"):
        signal.signal(signal.SIGPIPE, signal.SIG_IGN)
    raw_argv = list(sys.argv[1:]) if argv is None else list(argv)
    eff_argv = _rewrite_shortcut_argv(raw_argv)
    parser = _build_parser()
    args = parser.parse_args(eff_argv)
    if args.command in _TRANSFORM_COMMANDS and not bool(getattr(args, "no_history", False)):
        args._cli_history_entry = _build_cli_history_entry(args.command, eff_argv[1:])
    else:
        args._cli_history_entry = None
    wants_json = _wants_json_output(args)
    try:
        if args.command == "info":
            return _cmd_info(args)
        if args.command == "stats":
            return _cmd_stats(args)
        if args.command == "validate":
            return _cmd_validate(args)
        if args.command == "copy":
            return _cmd_copy(args)
        if args.command == "export-parquet":
            return _cmd_export_parquet(args)
        if args.command == "capabilities":
            return _cmd_capabilities(args)
        if args.command in ("diff", "compare"):
            return _run_diff(args)
        if args.command == "cf-check":
            return _run_cf_check(args)
        if args.command == "catalog":
            return _run_catalog(args)
        if args.command == "dump":
            return _cmd_dump(args)
        if args.command == "gen":
            return _cmd_gen(args)
        if args.command == "doctor":
            from .diagnostics import doctor, format_doctor_report

            sys.stdout.write(format_doctor_report(doctor(), as_json=bool(args.json)))
            return 0
        if args.command == "repack":
            from .ops import repack_netcdf

            append_hist = not bool(getattr(args, "no_history", False))
            rep = repack_netcdf(
                args.input,
                args.output,
                format=args.output_format,
                default_chunks=_parse_chunk_spec(args.chunks),
                deflate_level=args.deflate,
                shuffle=args.shuffle,
                fletcher32=args.fletcher32,
                fix_all_unlimited=bool(args.fix_all_unlimited),
                max_mem_bytes=args.max_mem,
                temp_dir=args.temp_dir,
                jobs=args.jobs,
                dry_run=bool(args.dry_run),
                append_history=append_hist,
                history_entry=getattr(args, "_cli_history_entry", None) if append_hist else None,
                security=_security_from_args(args),
            )
            _emit_command_report(args, rep, output_path=args.output)
            return 0
        if args.command == "watch":
            from .cli_watch import WatchConfig, run_watch

            req_vars = _parse_csv(args.variables)
            cfg = WatchConfig(
                path=args.path,
                interval=args.interval,
                once=bool(args.once),
                max_iterations=args.max_iterations,
                json_output=bool(args.json),
                variables=tuple(req_vars) if req_vars is not None else None,
                group=args.group,
                width=args.width,
                color_mode=args.color,
                plain=bool(args.plain),
                clear_screen=not bool(args.no_clear),
                profile_io=not bool(args.no_trace),
                trace_level=args.trace_level,
                history_window=args.history_window,
                security=_security_from_args(args),
            )
            return run_watch(cfg)
        if args.command in ("ensemble-mean", "ensemble-diff", "anomaly"):
            from .ops import ensemble_diff, ensemble_mean

            max_mem = args.max_mem
            append_hist = not bool(getattr(args, "no_history", False))
            hist_entry = getattr(args, "_cli_history_entry", None) if append_hist else None
            common_kwargs = {
                "variables": _parse_csv(args.variables),
                "include_coords": not bool(args.no_coords),
                "max_mem_bytes": max_mem,
                "auto_stream": args.auto_stream,
                "offline_storage_policy": args.offline_policy,
                "format": args.output_format,
                "deflate_level": args.deflate,
                "shuffle": args.shuffle,
                "fletcher32": args.fletcher32,
                "append_history": append_hist,
                "history_entry": hist_entry,
                "jobs": args.jobs,
                "dry_run": bool(args.dry_run),
                "security": _security_from_args(args),
            }
            if args.command == "ensemble-mean":
                rep = ensemble_mean(args.inputs, args.output, **common_kwargs)
            else:
                rep = ensemble_diff(args.left, args.right, args.output, op=args.op, **common_kwargs)
            _emit_command_report(args, rep, output_path=args.output)
            return 0
        if args.command == "extract":
            from .cli_extract import cmd_extract

            return cmd_extract(args)
        if args.command == "optimize":
            from .cli_optimize import cmd_optimize

            return cmd_optimize(args)
        if args.command in ("cat", "subset", "convert", "rechunk", "scan", "recover", "trace"):
            return _cmd_ops(args)
    except BrokenPipeError:
        try:
            devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull, sys.stdout.fileno())
            os.close(devnull)
        except OSError:
            pass
        return 0
    except Exception as exc:
        if wants_json:
            _emit_json_error(exc)
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
