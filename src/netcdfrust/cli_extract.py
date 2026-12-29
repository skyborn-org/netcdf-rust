"""``netcdfx extract`` CLI: chunk-pruning sparse points, trajectories, and mask reductions."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
from collections.abc import Iterator, Mapping
from typing import Any

_FORMATS = ("csv", "json", "npz", "parquet")
_SUFFIX_FORMATS = {".csv": "csv", ".json": "json", ".npz": "npz", ".parquet": "parquet", ".pq": "parquet"}


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    from .cli import _add_security_args

    parser.add_argument("files", nargs="+", help="Input NetCDF files (time concatenated in the given order).")
    parser.add_argument("-v", "--var", required=True, help="Variable to extract.")
    parser.add_argument(
        "--method", choices=("nearest", "bilinear"), default=None, help="Interpolation method."
    )
    parser.add_argument(
        "--x-dim", default=None, help="Longitude-like dimension (auto-detected from CF metadata)."
    )
    parser.add_argument(
        "--y-dim", default=None, help="Latitude-like dimension (auto-detected from CF metadata)."
    )
    parser.add_argument("--time-dim", default=None, help="Time dimension (auto-detected from CF metadata).")
    parser.add_argument(
        "--fix",
        action="append",
        default=[],
        metavar="DIM=INDEX",
        help="Fix a non-spatial, non-time dimension at an index (repeatable).",
    )
    parser.add_argument("--no-wrap-lon", action="store_true", help="Disable longitude wrap-around.")
    parser.add_argument(
        "--lon-wrap-period", type=float, default=None, help="Longitude wrap period in degrees."
    )
    parser.add_argument(
        "--lon-wrap-max-gap-ratio",
        type=float,
        default=None,
        help="Maximum seam-gap to grid-step ratio for global longitude wrapping.",
    )
    parser.add_argument(
        "--nearest-tolerance", type=float, default=None, help="Maximum nearest-cell distance (axis units)."
    )
    parser.add_argument(
        "--time-tolerance", type=float, default=None, help="Maximum nearest time-step distance (axis units)."
    )
    parser.add_argument(
        "--out-of-bounds", choices=("nan", "error"), default=None, help="Out-of-grid query policy."
    )
    parser.add_argument(
        "--max-mem", default=None, help="Memory budget (bytes or IEC size string like 64MiB)."
    )
    parser.add_argument(
        "--auto-stream", choices=("auto", "always", "never"), default=None, help="Wavefront streaming mode."
    )
    parser.add_argument(
        "--offline-policy",
        choices=("sequential", "warn_sequential", "fail_fast"),
        default=None,
        help="Offline/tape storage policy.",
    )
    parser.add_argument(
        "--storage-medium",
        choices=("solid_state", "rotational", "tape_or_offline", "unknown"),
        default=None,
        help="Override storage-medium detection.",
    )
    parser.add_argument(
        "--chunk-cache-bytes", type=int, default=None, help="Per-file chunk-cache byte budget."
    )
    parser.add_argument("--chunk-cache-slots", type=int, default=None, help="Per-file chunk-cache slot hint.")
    parser.add_argument(
        "--no-chunk-plan", action="store_true", help="Skip chunk-index accounting in the report."
    )
    parser.add_argument(
        "--profile-io", action="store_true", help="Attribute storage reads (payload/index/metadata bytes)."
    )
    parser.add_argument(
        "--format", choices=_FORMATS, default=None, help="Output format (default: from -o suffix, else csv)."
    )
    parser.add_argument("-o", "--output", default=None, help="Output file (default: stdout for csv/json).")
    parser.add_argument(
        "--report", default=None, help="Write the per-file execution reports as JSON to this path."
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON (shorthand for --format json).")
    _add_security_args(parser)


def add_extract_parser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register ``extract points|trajectory|mask`` on the top-level subparsers."""
    ext = sub.add_parser(
        "extract",
        help="Chunk-pruning sparse extraction of point series, trajectories, and mask reductions.",
    )
    kinds = ext.add_subparsers(dest="extract_kind", required=True)

    pts = kinds.add_parser("points", help="Station time series at (lat, lon) points.")
    _add_common_args(pts)
    pts.add_argument(
        "--point", action="append", default=[], metavar="LAT,LON", help="Point location (repeatable)."
    )
    pts.add_argument("--points-csv", default=None, help="CSV with lat and lon columns.")

    trk = kinds.add_parser("trajectory", help="Values along a (time, lat, lon) track.")
    _add_common_args(trk)
    trk.add_argument(
        "--track-csv", required=True, help="CSV with time, lat and lon columns (file time-axis units)."
    )

    msk = kinds.add_parser("mask", help="Per-time reduction over a 2-D (y, x) mask.")
    _add_common_args(msk)
    msk.add_argument("--mask", required=True, help="Path to a 2-D .npy mask (non-zero selects a cell).")
    msk.add_argument("--reduce", choices=("mean", "sum", "min", "max"), default=None, help="Mask reduction.")


def _read_csv_columns(path: str, wanted: tuple[tuple[str, ...], ...], labels: tuple[str, ...]) -> list[Any]:
    import numpy as np  # noqa: TID251

    with open(path, newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.reader(fh) if r and any(c.strip() for c in r)]
    if not rows:
        raise ValueError(f"{path} is empty")
    header = [c.strip().lower() for c in rows[0]]
    try:
        float(header[0])
        has_header = False
    except ValueError:
        has_header = True
    body = rows[1:] if has_header else rows
    cols: list[Any] = []
    for i, names in enumerate(wanted):
        if has_header:
            match = next((header.index(n) for n in names if n in header), None)
            if match is None:
                raise ValueError(f"{path} is missing a {labels[i]} column (expected one of {list(names)})")
            idx = match
        else:
            idx = i
        cols.append(np.asarray([float(r[idx]) for r in body], dtype=np.float64))
    return cols


def _parse_points(args: argparse.Namespace) -> tuple[Any, Any]:
    import numpy as np  # noqa: TID251

    lats: list[float] = []
    lons: list[float] = []
    for raw in args.point:
        parts = [p.strip() for p in raw.split(",")]
        if len(parts) != 2:
            raise ValueError(f"--point expects LAT,LON, got {raw!r}")
        lats.append(float(parts[0]))
        lons.append(float(parts[1]))
    lat = np.asarray(lats, dtype=np.float64)
    lon = np.asarray(lons, dtype=np.float64)
    if args.points_csv is not None:
        c_lat, c_lon = _read_csv_columns(
            args.points_csv, (("lat", "latitude"), ("lon", "longitude")), ("lat", "lon")
        )
        lat, lon = np.concatenate([lat, c_lat]), np.concatenate([lon, c_lon])
    if lat.size == 0:
        raise ValueError("provide at least one --point or --points-csv")
    return lat, lon


def _parse_fixed(items: list[str]) -> dict[str, int] | None:
    out: dict[str, int] = {}
    for raw in items:
        if "=" not in raw:
            raise ValueError(f"--fix expects DIM=INDEX, got {raw!r}")
        name, idx = raw.split("=", 1)
        out[name.strip()] = int(idx)
    return out or None


def _build_config(args: argparse.Namespace) -> Any:
    from .cli import _security_from_args
    from .extract import ExtractConfig

    return ExtractConfig(
        method=args.method,
        x_dim=args.x_dim,
        y_dim=args.y_dim,
        time_dim=args.time_dim,
        fixed_indices=_parse_fixed(args.fix),
        wrap_longitude=False if args.no_wrap_lon else None,
        lon_wrap_period=args.lon_wrap_period,
        lon_wrap_max_gap_ratio=args.lon_wrap_max_gap_ratio,
        nearest_tolerance=args.nearest_tolerance,
        time_tolerance=args.time_tolerance,
        out_of_bounds=args.out_of_bounds,
        max_mem_bytes=args.max_mem,
        auto_stream=args.auto_stream,
        offline_storage_policy=args.offline_policy,
        storage_medium=args.storage_medium,
        chunk_cache_bytes=args.chunk_cache_bytes,
        chunk_cache_slots=args.chunk_cache_slots,
        collect_chunk_plan=False if args.no_chunk_plan else None,
        profile_io=True if args.profile_io else None,
        security=_security_from_args(args),
    )


def _resolve_format(args: argparse.Namespace) -> str:
    if args.json:
        return "json"
    if args.format is not None:
        return str(args.format)
    if args.output is not None:
        suffix = os.path.splitext(str(args.output))[1].lower()
        if suffix in _SUFFIX_FORMATS:
            return _SUFFIX_FORMATS[suffix]
    return "csv"


def _json_clean(arr: Any) -> Any:
    import numpy as np  # noqa: TID251

    a = np.asarray(arr)
    if a.dtype.kind == "f":
        return [None if v != v else v for v in a.tolist()]
    return a.tolist()


def _empty_columns(kind: str) -> dict[str, Any]:
    import numpy as np  # noqa: TID251

    if kind == "points":
        return {
            "time": np.empty(0, dtype=np.float64),
            "point": np.empty(0, dtype=np.int64),
            "lat": np.empty(0, dtype=np.float64),
            "lon": np.empty(0, dtype=np.float64),
            "value": np.empty(0, dtype=np.float64),
        }
    if kind == "trajectory":
        return {
            "vertex": np.empty(0, dtype=np.int64),
            "time": np.empty(0, dtype=np.float64),
            "lat": np.empty(0, dtype=np.float64),
            "lon": np.empty(0, dtype=np.float64),
            "value": np.empty(0, dtype=np.float64),
        }
    return {
        "time": np.empty(0, dtype=np.float64),
        "value": np.empty(0, dtype=np.float64),
    }


class _Sink:
    """Streaming batch writer with atomic finalization for file outputs."""

    def __init__(self, fmt: str, output: str | None, *, kind: str) -> None:
        if fmt in ("npz", "parquet") and output is None:
            raise ValueError(f"--format {fmt} requires -o/--output")
        self.fmt = fmt
        self.output = output
        self._tmp: str | None = None
        self._fh: Any = None
        self._writer: Any = None
        self._pq_writer: Any = None
        self._header_done = False
        self._wrote_any = False
        self._acc: dict[str, list[Any]] = {}
        self._reports: list[dict[str, Any]] = []
        self._kind = kind
        if output is not None and fmt in ("csv", "parquet"):
            parent = os.path.dirname(os.path.abspath(output)) or "."
            os.makedirs(parent, exist_ok=True)
            fd, self._tmp = tempfile.mkstemp(prefix=".nc_extract_", suffix=".tmp", dir=parent)
            if fmt == "csv":
                self._fh = os.fdopen(fd, "w", encoding="utf-8", newline="")
            else:
                os.close(fd)
        elif fmt == "csv":
            self._fh = sys.stdout

    def write(self, columns: Mapping[str, Any], report: dict[str, Any], kind: str) -> None:
        self._reports.append(report)
        self._kind = kind
        self._wrote_any = True
        if self.fmt == "csv":
            if self._writer is None:
                self._writer = csv.writer(self._fh)
            if not self._header_done:
                self._writer.writerow(list(columns))
                self._header_done = True
            self._writer.writerows(zip(*[c.tolist() for c in columns.values()], strict=True))
        elif self.fmt == "parquet":
            import pyarrow as pa
            import pyarrow.parquet as pq

            table = pa.table(dict(columns))
            if self._pq_writer is None:
                self._pq_writer = pq.ParquetWriter(self._tmp, table.schema)
            self._pq_writer.write_table(table)
        else:
            for name, col in columns.items():
                self._acc.setdefault(name, []).append(col)

    def close(self, *, ok: bool) -> list[dict[str, Any]]:
        import numpy as np  # noqa: TID251

        try:
            if ok and not self._wrote_any:
                empty = _empty_columns(self._kind)
                if self.fmt == "csv":
                    if self._writer is None:
                        self._writer = csv.writer(self._fh)
                    if not self._header_done:
                        self._writer.writerow(list(empty))
                        self._header_done = True
                elif self.fmt == "parquet":
                    import pyarrow as pa
                    import pyarrow.parquet as pq

                    table = pa.table(empty)
                    self._pq_writer = pq.ParquetWriter(self._tmp, table.schema)
                    self._pq_writer.write_table(table)
                else:
                    for name, col in empty.items():
                        self._acc[name] = [col]
            if self._pq_writer is not None:
                self._pq_writer.close()
            if ok and self.fmt in ("json", "npz"):
                merged = {k: np.concatenate(v) for k, v in self._acc.items()}
                if self.fmt == "npz":
                    parent = os.path.dirname(os.path.abspath(str(self.output))) or "."
                    fd, tmp = tempfile.mkstemp(prefix=".nc_extract_", suffix=".npz", dir=parent)
                    os.close(fd)
                    try:
                        np.savez(tmp, **merged)  # type: ignore[arg-type]
                        os.replace(tmp, str(self.output))
                    finally:
                        if os.path.exists(tmp):
                            os.unlink(tmp)
                else:
                    payload = {
                        "kind": self._kind,
                        "columns": {k: _json_clean(v) for k, v in merged.items()},
                        "reports": self._reports,
                    }
                    text = json.dumps(payload)
                    if self.output is None:
                        sys.stdout.write(text + "\n")
                    else:
                        from .cli import _atomic_write_text

                        _atomic_write_text(self.output, text + "\n")
            if self._fh is not None and self._fh is not sys.stdout:
                self._fh.close()
            elif self._fh is sys.stdout and sys.stdout is not None:
                sys.stdout.flush()
            if ok and self._tmp is not None and self.output is not None:
                os.replace(self._tmp, self.output)
                self._tmp = None
        finally:
            if self._tmp is not None and os.path.exists(self._tmp):
                os.unlink(self._tmp)
        return self._reports


def cmd_extract(args: argparse.Namespace) -> int:
    """Execute ``netcdfx extract <kind>`` and stream batches to the selected sink."""
    from .extract import (
        batch_columns,
        iter_extract_mask,
        iter_extract_points,
        iter_extract_trajectory,
    )

    cfg = _build_config(args)
    kind = str(args.extract_kind)
    queries: dict[str, Any] = {}
    batches: Iterator[Any]
    if kind == "points":
        lat, lon = _parse_points(args)
        queries = {"lat": lat, "lon": lon}
        batches = iter_extract_points(args.files, var=args.var, points=queries, config=cfg)
    elif kind == "trajectory":
        t, lat, lon = _read_csv_columns(
            args.track_csv,
            (("time", "t"), ("lat", "latitude"), ("lon", "longitude")),
            ("time", "lat", "lon"),
        )
        queries = {"time": t, "lat": lat, "lon": lon}
        batches = iter_extract_trajectory(args.files, var=args.var, track=queries, config=cfg)
    else:
        import numpy as np  # noqa: TID251

        mask = np.load(args.mask, allow_pickle=False)
        batches = iter_extract_mask(args.files, var=args.var, mask=mask, config=cfg, reduce=args.reduce)

    sink = _Sink(_resolve_format(args), args.output, kind=kind)
    ok = False
    try:
        for batch in batches:
            sink.write(batch_columns(batch, queries), batch.report, kind)
        ok = True
    finally:
        reports = sink.close(ok=ok)
    if args.report is not None:
        from .cli import _atomic_write_text

        _atomic_write_text(args.report, json.dumps(reports) + "\n")
    return 0
