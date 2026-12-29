"""``netcdfx optimize`` command-line interface and terminal summary rendering."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from ._console import Column, Console, Panel, Table, Text
from .cli import _add_security_args, _emit_output, _format_byte_size, _parse_csv, _security_from_args

_BYTES_PER_MIB = 1024 * 1024


def add_optimize_parser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register the ``optimize`` subcommand."""
    p = sub.add_parser(
        "optimize",
        help="Benchmark chunk/codec layouts, report compression ratio, latency and amplification, optionally repack.",
    )
    p.add_argument("input", help="Input NetCDF file.")
    p.add_argument(
        "--access",
        choices=("timeseries", "spatial", "balanced"),
        default=None,
        help="Dominant read pattern to optimise for.",
    )
    p.add_argument(
        "--target-chunk-mb", type=float, default=None, help="Target uncompressed chunk size in MiB."
    )
    p.add_argument(
        "--quantize",
        default=None,
        metavar="MODE:N",
        help="Explicit lossy opt-in: bitround:N or granular:N (default: lossless).",
    )
    p.add_argument(
        "-o", "--output", default=None, help="Repack with the recommended layout into this new NetCDF-4 file."
    )
    p.add_argument(
        "-v",
        "--vars",
        dest="variables",
        default=None,
        help="Comma-separated variable names/paths to analyse.",
    )
    p.add_argument(
        "--codec",
        action="append",
        dest="codecs",
        default=None,
        metavar="SPEC",
        help="Candidate codec preset such as 'shuffle+deflate:4' (repeatable; replaces the defaults).",
    )
    p.add_argument(
        "--sample-budget-mb", type=float, default=None, help="Per-variable benchmark sample budget in MiB."
    )
    p.add_argument("--time-dim", default=None, help="Name of the time dimension.")
    p.add_argument(
        "--probe-repeats", type=int, default=None, help="Cold read probe repetitions (median reported)."
    )
    p.add_argument(
        "--no-latency",
        action="store_true",
        help="Skip wall-clock latency probes (fully deterministic report).",
    )
    p.add_argument(
        "--min-variable-bytes", type=int, default=None, help="Skip variables smaller than this many bytes."
    )
    p.add_argument(
        "--no-current-layout",
        action="store_true",
        help="Do not include the file's current chunk layout as a candidate.",
    )
    p.add_argument(
        "--no-convert",
        action="store_true",
        help="Refuse to convert classic inputs to NetCDF-4 when repacking.",
    )
    p.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip the bit-exact round-trip check after a lossless repack.",
    )
    p.add_argument("--max-mem", type=int, default=None, help="Repack memory budget in bytes.")
    p.add_argument("--temp-dir", default=None, help="Staging directory for two-stage spill during repack.")
    p.add_argument("--jobs", type=int, default=None, help="Worker thread count.")
    p.add_argument("--no-history", action="store_true", help="Do not append a CF history entry.")
    p.add_argument("--json", action="store_true", help="Emit the JSON advisor report.")
    p.add_argument(
        "--plain", action="store_true", help="Render plain ASCII output without ANSI or Unicode boxes."
    )
    p.add_argument(
        "--color", choices=("auto", "always", "never"), default="auto", help="Control ANSI color output."
    )
    p.add_argument("--width", type=int, default=None, help="Override terminal width in columns.")
    _add_security_args(p)


def _config_from_args(args: argparse.Namespace) -> dict[str, Any]:
    cfg: dict[str, Any] = {}
    if args.access is not None:
        cfg["access"] = args.access
    if args.target_chunk_mb is not None:
        if args.target_chunk_mb <= 0:
            raise ValueError("--target-chunk-mb must be positive")
        cfg["target_chunk_bytes"] = int(args.target_chunk_mb * _BYTES_PER_MIB)
    if args.sample_budget_mb is not None:
        if args.sample_budget_mb <= 0:
            raise ValueError("--sample-budget-mb must be positive")
        cfg["sample_budget_bytes"] = int(args.sample_budget_mb * _BYTES_PER_MIB)
    if args.quantize is not None:
        cfg["quantize"] = args.quantize
    variables = _parse_csv(args.variables)
    if variables is not None:
        cfg["variables"] = variables
    if args.codecs:
        cfg["codecs"] = list(args.codecs)
    for key in ("time_dim", "probe_repeats", "min_variable_bytes", "temp_dir", "jobs"):
        value = getattr(args, key)
        if value is not None:
            cfg[key] = value
    if args.max_mem is not None:
        cfg["max_mem_bytes"] = args.max_mem
    if args.no_latency:
        cfg["measure_latency"] = False
    if args.no_current_layout:
        cfg["include_current_layout"] = False
    if args.no_convert:
        cfg["convert_classic_to_nc4"] = False
    if args.no_verify:
        cfg["verify_roundtrip"] = False
    if args.no_history:
        cfg["append_history"] = False
    else:
        entry = getattr(args, "_cli_history_entry", None)
        if entry is not None:
            cfg["history_entry"] = entry
    return cfg


def _fmt_ratio(value: float | None) -> str:
    return f"{value:.2f}x" if value is not None else "-"


def _fmt_ms(value: float | None) -> str:
    return f"{value:.2f} ms" if value is not None else "-"


def render_optimize_report(report: dict[str, Any], console: Console) -> str:
    """Render the advisor report as styled terminal panels."""
    quant = report.get("quantize")
    mode = Text("lossless", "healthy") if report.get("lossless") else Text(f"LOSSY quantize={quant}", "error")
    head = Text("access=", "dim").append(str(report["access"]), "attr")
    head.append(f"  target_chunk={_format_byte_size(report['target_chunk_bytes'])}", "body")
    head.append(f"  sample_budget={_format_byte_size(report['sample_budget_bytes'])}", "body")
    head.append("  ")
    for seg, st in mode.spans:
        head.append(seg, st)
    codecs_line = Text("codecs: ", "dim").append(", ".join(report["codecs"]), "coord")

    rows: list[list[Text]] = []
    notes: list[Text] = []
    for var in report["variables"]:
        shape = str(tuple(var["shape"]))
        if var["skipped"] is not None:
            rows.append(
                [Text(var["name"], "data_var"), Text(shape, "shape")]
                + [Text("-", "dim")] * 6
                + [Text(f"skipped: {var['skipped']}", "dim")]
            )
            continue
        best = var["candidates"][var["recommended"]] if var["recommended"] is not None else None
        current = var["current_chunks"]
        rows.append(
            [
                Text(var["name"], "data_var"),
                Text(shape, "shape"),
                Text(str(tuple(current)) if current else "contiguous", "dim"),
                Text(str(tuple(best["chunk_shape"])) if best else "-", "coord"),
                Text(f"{best['layout']}/{best['codec']}" if best else "-", "body"),
                Text(_fmt_ratio(best["compression_ratio"]) if best else "-", "attr"),
                Text(_fmt_ratio(best["access_amplification"]) if best else "-", "attr"),
                Text(_format_byte_size(best["estimated_stored_bytes"]) if best else "-", "body"),
                Text(
                    _fmt_ms(best["timeseries_latency_ms"]) + " / " + _fmt_ms(best["spatial_latency_ms"])
                    if best
                    else "-",
                    "dim",
                ),
            ]
        )
        notes.extend(Text(f"{var['name']}: {note}", "dim") for note in var["notes"])
        q_err = var.get("quantization")
        if q_err is not None:
            notes.append(Text(f"{var['name']}: sample max rel. error {q_err['max_rel_error']:.3e}", "attr"))

    table = Table(
        [
            Column("Variable", no_wrap=True),
            Column("Shape", no_wrap=True),
            Column("Current", no_wrap=True),
            Column("Recommended", no_wrap=True),
            Column("Layout/Codec", no_wrap=True),
            Column("Ratio", no_wrap=True),
            Column("Amp", no_wrap=True),
            Column("Est. size", no_wrap=True),
            Column("Latency ts / sp", min_width=8),
        ],
        rows,
    )
    panels: list[Panel] = [
        Panel([head, codecs_line], title=str(report["input_path"]), badge=str(report["format"])),
        Panel([table], title="Advisor"),
    ]
    if notes:
        panels.append(Panel(notes, title="Notes"))
    applied = report.get("applied")
    if applied is not None:
        verified = applied["roundtrip_verified"]
        status = (
            "bit-exact verified"
            if verified
            else ("lossy (quantized)" if applied["lossy_variables"] else "not verified")
        )
        ratio = applied["input_bytes"] / applied["output_bytes"] if applied["output_bytes"] else None
        line = (
            Text(f"{applied['output_path']}: ", "heading")
            .append(
                f"{_format_byte_size(applied['input_bytes'])} -> {_format_byte_size(applied['output_bytes'])} ",
                "body",
            )
            .append(f"({_fmt_ratio(ratio)}) ", "attr")
            .append(status, "healthy" if verified else "error")
        )
        panels.append(Panel([line], title="Repack"))
    return console.render(*panels)


def cmd_optimize(args: argparse.Namespace) -> int:
    """Run ``netcdfx optimize`` and return the process exit code."""
    from .optimize import optimize_netcdf

    try:
        report = optimize_netcdf(
            args.input,
            output=args.output,
            config=_config_from_args(args),
            security=_security_from_args(args),
        )
    except (ValueError, OSError, RuntimeError) as exc:
        if args.json:
            raise
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        _emit_output(json.dumps(report, indent=2), None)
        return 0
    console = Console(file=sys.stdout, width=args.width, color_mode=args.color, plain=bool(args.plain))
    sys.stdout.write(render_optimize_report(report, console))
    sys.stdout.flush()
    return 0
