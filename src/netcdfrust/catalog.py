"""Opt-in persistent SQLite metadata catalog for large multi-file NetCDF archives.

Stores metadata exclusively at an explicit caller-provided SQLite database path
(WAL mode) so read-only data directories are never polluted with sidecar files.
Uses only the Python standard library at import time (no eager NumPy or xarray imports).
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import math
import os
import re
import sqlite3
import struct
import tempfile
import time
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "1"
STAC_VERSION = "1.0.0"
STAC_DATACUBE_EXTENSION = "https://stac-extensions.github.io/datacube/v2.2.0/schema.json"
_GEOPARQUET_VERSION = "1.0.0"
_ANTIMERIDIAN_MODES = frozenset({"split", "clamp", "wrap"})
_FULL_CIRCLE_DEG = 360.0
_FULL_CIRCLE_EPS = 1e-9
_ALLOWED_ORDER_COLUMNS = frozenset({"path", "time_start", "time_end", "size", "mtime_ns", "format"})

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS catalog_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS files (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT NOT NULL UNIQUE,
    mtime_ns INTEGER NOT NULL,
    size INTEGER NOT NULL,
    format TEXT NOT NULL,
    time_var TEXT,
    time_units TEXT,
    time_calendar TEXT,
    time_start TEXT,
    time_end TEXT,
    time_start_num REAL,
    time_end_num REAL,
    lat_min REAL,
    lat_max REAL,
    lon_min REAL,
    lon_max REAL,
    scanned_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS groups (
    file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    path TEXT NOT NULL,
    PRIMARY KEY (file_id, path)
);

CREATE TABLE IF NOT EXISTS dimensions (
    file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    group_path TEXT NOT NULL,
    name TEXT NOT NULL,
    size INTEGER NOT NULL,
    is_unlimited INTEGER NOT NULL,
    PRIMARY KEY (file_id, group_path, name)
);

CREATE TABLE IF NOT EXISTS variables (
    file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    group_path TEXT NOT NULL,
    name TEXT NOT NULL,
    dims_json TEXT NOT NULL,
    shape_json TEXT NOT NULL,
    chunk_shape_json TEXT,
    dtype TEXT NOT NULL,
    standard_name TEXT,
    units TEXT,
    long_name TEXT,
    PRIMARY KEY (file_id, group_path, name)
);

CREATE TABLE IF NOT EXISTS attrs (
    file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    PRIMARY KEY (file_id, key)
);

CREATE INDEX IF NOT EXISTS idx_variables_name ON variables(name);
CREATE INDEX IF NOT EXISTS idx_variables_stdname ON variables(standard_name);
CREATE INDEX IF NOT EXISTS idx_attrs_key_val ON attrs(key, value);
CREATE INDEX IF NOT EXISTS idx_files_time ON files(time_start, time_end);
CREATE INDEX IF NOT EXISTS idx_files_bbox ON files(lat_min, lat_max, lon_min, lon_max);
"""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _normalize_roots(paths: str | os.PathLike[str] | Iterable[str | os.PathLike[str]]) -> list[str]:
    if isinstance(paths, (str, os.PathLike)):
        raw = os.fspath(paths)
        if not raw:
            raise ValueError("paths must not be empty")
        return [raw]
    roots = [os.fspath(p) for p in paths]
    if not roots or any(not r for r in roots):
        raise ValueError("paths must be non-empty")
    return roots


def _path_under_root(path_str: str, root: str) -> bool:
    if any(ch in root for ch in "*?["):
        return fnmatch.fnmatch(path_str, root) or fnmatch.fnmatch(
            os.path.normpath(path_str), os.path.normpath(root)
        )
    norm_p = os.path.normpath(path_str)
    norm_r = os.path.normpath(root)
    return norm_p == norm_r or norm_p.startswith(norm_r.rstrip(os.sep) + os.sep)


def _normalize_time_bound(value: str, *, is_end: bool) -> str:
    norm = value.strip().replace(" ", "T", 1)
    if is_end and len(norm) == 10 and norm[4] == "-" and norm[7] == "-":
        return f"{norm}T23:59:59.999999999"
    return norm


def _normalize_order_by(order_by: str) -> str:
    parts = order_by.strip().split()
    if not parts or len(parts) > 2:
        raise ValueError(f"invalid order_by specification: {order_by!r}")
    col = parts[0]
    if col not in _ALLOWED_ORDER_COLUMNS:
        allowed = ", ".join(sorted(_ALLOWED_ORDER_COLUMNS))
        raise ValueError(f"unsupported order_by column {col!r}; expected one of: {allowed}")
    direction = parts[1].upper() if len(parts) == 2 else "ASC"
    if direction not in {"ASC", "DESC"}:
        raise ValueError(f"invalid order_by direction {direction!r}; expected ASC or DESC")
    return f"f.{col} {direction}"


def _same_attr_keys(stored: list[str] | None, requested: list[str] | None) -> bool:
    if stored is None or requested is None:
        return stored is None and requested is None
    return set(stored) == set(requested)


def _format_stac_datetime(value: str | None) -> str | None:
    if value is None:
        return None
    text = value.strip()
    if not text:
        return None
    text = text.replace(" ", "T", 1)
    if text.endswith(("Z", "z")):
        return f"{text[:-1]}Z"
    if re.search(r"[+-]\d{2}:?\d{2}$", text):
        return text
    if len(text) == 10 and text[4] == "-" and text[7] == "-":
        return f"{text}T00:00:00Z"
    return f"{text}Z"


def _mtime_ns_to_iso(mtime_ns: int | None) -> str | None:
    if mtime_ns is None:
        return None
    dt = datetime.fromtimestamp(float(mtime_ns) / 1_000_000_000.0, tz=timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _path_to_stac_href(path: str, href_prefix: str | None = None) -> str:
    if href_prefix is not None:
        return f"{href_prefix.rstrip('/')}/{Path(path).name}"
    if "://" in path:
        scheme = path.split("://", 1)[0].lower()
        if len(scheme) > 1 and scheme.replace("+", "").replace("-", "").isalnum():
            return path
    return Path(path).resolve().as_uri()


def _media_type_for_format(fmt: str | None) -> str:
    if fmt and "HDF5" in fmt.upper():
        return "application/x-netcdf"
    return "application/netcdf"


def _stable_item_id(path: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(path).stem).strip("._-") or "item"
    digest = hashlib.sha256(path.encode("utf-8", errors="replace")).hexdigest()[:8]
    return f"{stem}-{digest}"


def _normalize_lon_180(lon: float, *, upper: bool = False) -> float:
    wrapped = ((lon + 180.0) % _FULL_CIRCLE_DEG) - 180.0
    if upper and wrapped == -180.0 and lon > -180.0:
        return 180.0
    return wrapped


def _rect_polygon(west: float, south: float, east: float, north: float) -> dict[str, Any]:
    return {
        "type": "Polygon",
        "coordinates": [
            [
                [west, south],
                [east, south],
                [east, north],
                [west, north],
                [west, south],
            ]
        ],
    }


def _build_spatial_extent(
    lat_min: float | None,
    lat_max: float | None,
    lon_min: float | None,
    lon_max: float | None,
    *,
    antimeridian_mode: str = "split",
) -> tuple[list[float] | None, dict[str, Any] | None]:
    if antimeridian_mode not in _ANTIMERIDIAN_MODES:
        raise ValueError(
            f"unsupported antimeridian_mode {antimeridian_mode!r}; expected one of {sorted(_ANTIMERIDIAN_MODES)}"
        )
    vals = (lat_min, lat_max, lon_min, lon_max)
    if any(v is None or not math.isfinite(float(v)) for v in vals):
        return None, None
    assert lat_min is not None and lat_max is not None and lon_min is not None and lon_max is not None
    south = max(-90.0, min(90.0, float(min(lat_min, lat_max))))
    north = max(-90.0, min(90.0, float(max(lat_min, lat_max))))
    raw_lo = float(min(lon_min, lon_max))
    raw_hi = float(max(lon_min, lon_max))

    if raw_hi - raw_lo >= _FULL_CIRCLE_DEG - _FULL_CIRCLE_EPS:
        west, east = -180.0, 180.0
        crosses = False
    elif raw_lo == raw_hi:
        pt = 180.0 if raw_lo == 180.0 else _normalize_lon_180(raw_lo, upper=False)
        west = east = pt
        crosses = False
    else:
        west = _normalize_lon_180(raw_lo, upper=False)
        east = _normalize_lon_180(raw_hi, upper=True)
        crosses = west > east

    if crosses:
        if antimeridian_mode == "clamp":
            return [-180.0, south, 180.0, north], _rect_polygon(-180.0, south, 180.0, north)
        if antimeridian_mode == "wrap":
            return [west, south, east, north], _rect_polygon(west, south, east, north)
        geom = {
            "type": "MultiPolygon",
            "coordinates": [
                [[[west, south], [180.0, south], [180.0, north], [west, north], [west, south]]],
                [[[-180.0, south], [east, south], [east, north], [-180.0, north], [-180.0, south]]],
            ],
        }
        return [west, south, east, north], geom
    return [west, south, east, north], _rect_polygon(west, south, east, north)


def _merge_collection_bboxes(
    bboxes: Sequence[list[float]],
    *,
    antimeridian_mode: str = "split",
) -> list[list[float]]:
    if not bboxes:
        return [[-180.0, -90.0, 180.0, 90.0]]
    south = min(b[1] for b in bboxes)
    north = max(b[3] for b in bboxes)
    if all(b[0] <= b[2] for b in bboxes):
        return [[min(b[0] for b in bboxes), south, max(b[2] for b in bboxes), north]]
    if antimeridian_mode == "clamp":
        return [[-180.0, south, 180.0, north]]

    segments: list[tuple[float, float]] = []
    for bbox in bboxes:
        west, east = bbox[0], bbox[2]
        if west <= east:
            segments.append((west, east))
        else:
            segments.append((-180.0, east))
            segments.append((west, 180.0))
    segments.sort()
    merged: list[list[float]] = []
    for lo, hi in segments:
        if not merged or lo > merged[-1][1] + _FULL_CIRCLE_EPS:
            merged.append([lo, hi])
        else:
            merged[-1][1] = max(merged[-1][1], hi)
    if len(merged) == 1 and merged[0][1] - merged[0][0] >= _FULL_CIRCLE_DEG - _FULL_CIRCLE_EPS:
        return [[-180.0, south, 180.0, north]]

    best_gap = -1.0
    gap_start = -180.0
    gap_end = 180.0
    for idx in range(len(merged) - 1):
        g_start = merged[idx][1]
        g_end = merged[idx + 1][0]
        if g_end - g_start > best_gap:
            best_gap = g_end - g_start
            gap_start = g_start
            gap_end = g_end
    wrap_gap = (merged[0][0] + 180.0) + (180.0 - merged[-1][1])
    if wrap_gap > best_gap:
        best_gap = wrap_gap
        gap_start = merged[-1][1]
        gap_end = merged[0][0]
    if best_gap <= _FULL_CIRCLE_EPS:
        return [[-180.0, south, 180.0, north]]
    return [[gap_end, south, gap_start, north]]


def _build_datacube_metadata(
    record: Mapping[str, Any],
    bbox: list[float] | None,
    start_iso: str | None,
    end_iso: str | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    dimensions: dict[str, Any] = {}
    if bbox is not None:
        dimensions["x"] = {"type": "spatial", "axis": "x", "extent": [bbox[0], bbox[2]]}
        dimensions["y"] = {"type": "spatial", "axis": "y", "extent": [bbox[1], bbox[3]]}
    time_var = record.get("time_var")
    if time_var or start_iso is not None or end_iso is not None:
        t_dim: dict[str, Any] = {
            "type": "temporal",
            "extent": [start_iso, end_iso],
        }
        if record.get("time_units"):
            t_dim["units"] = record["time_units"]
        if record.get("time_calendar"):
            t_dim["calendar"] = record["time_calendar"]
        dimensions[str(time_var or "time")] = t_dim

    seen_dims: set[str] = set(dimensions)
    variables: dict[str, Any] = {}
    for var in record.get("variables") or ():
        vname = str(var["name"])
        vdims = [str(d) for d in var.get("dimensions") or ()]
        for dname, dsize in zip(vdims, var.get("shape") or ()):
            if dname not in seen_dims:
                seen_dims.add(dname)
                dimensions[dname] = {"type": "other", "extent": [0, max(0, int(dsize) - 1)]}
        ventry: dict[str, Any] = {
            "dimensions": vdims,
            "type": "data",
            "dtype": var.get("dtype"),
        }
        if var.get("units") is not None:
            ventry["unit"] = var["units"]
        if var.get("long_name") is not None:
            ventry["description"] = var["long_name"]
        elif var.get("standard_name") is not None:
            ventry["description"] = var["standard_name"]
        variables[vname] = ventry
    return dimensions, variables


def _encode_wkb_polygon(rings: Sequence[Sequence[Sequence[float]]]) -> bytes:
    parts = [struct.pack("<BII", 1, 3, len(rings))]
    for ring in rings:
        parts.append(struct.pack("<I", len(ring)))
        for pt in ring:
            parts.append(struct.pack("<dd", float(pt[0]), float(pt[1])))
    return b"".join(parts)


def _geojson_to_wkb(geom: Mapping[str, Any]) -> bytes:
    gtype = geom.get("type")
    coords = geom.get("coordinates") or ()
    if gtype == "Polygon":
        return _encode_wkb_polygon(coords)
    if gtype == "MultiPolygon":
        parts = [struct.pack("<BII", 1, 6, len(coords))]
        for poly in coords:
            parts.append(_encode_wkb_polygon(poly))
        return b"".join(parts)
    raise ValueError(f"unsupported GeoJSON geometry type for WKB encoding: {gtype!r}")


def _require_pyarrow_catalog() -> Any:
    try:
        import pyarrow as pa
    except ImportError as exc:
        raise ImportError(
            "pyarrow is required for GeoParquet/Iceberg catalog export; "
            "install with `pip install netcdf-rust[parquet]`"
        ) from exc
    return pa


def _require_pyiceberg() -> Any:
    try:
        import pyiceberg  # type: ignore[import-not-found,unused-ignore]
    except ImportError as exc:
        raise ImportError(
            "pyiceberg is required for Iceberg catalog export; install with `pip install pyiceberg pyarrow`"
        ) from exc
    return pyiceberg


class NetcdfCatalog:
    """Persistent SQLite WAL metadata catalog backed by a Rayon-parallel Rust header scanner.

    Parameters
    ----------
    db_path:
        Explicit filesystem path for the SQLite database file (or ``":memory:"``).
        No sidecar files are ever created inside scanned data directories.
    readonly:
        Open an existing catalog in read-only SQLite URI mode (prevents writes).
    """

    def __init__(self, db_path: str | os.PathLike[str], *, readonly: bool = False) -> None:
        raw = os.fspath(db_path)
        if not raw:
            raise ValueError("db_path must not be empty")
        self._db_path = raw
        self._readonly = readonly
        self._conn = self._open_connection(raw, readonly)
        try:
            if not readonly:
                self._init_schema()
        except BaseException:
            self._conn.close()
            raise

    @staticmethod
    def _open_connection(db_path: str, readonly: bool) -> sqlite3.Connection:
        if db_path == ":memory:":
            if readonly:
                raise ValueError("readonly=True cannot be used with ':memory:'")
            conn = sqlite3.connect(":memory:")
        elif readonly:
            abs_path = Path(db_path).resolve()
            if not abs_path.is_file():
                raise FileNotFoundError(f"catalog database does not exist: {db_path!r}")
            uri = f"{abs_path.as_uri()}?mode=ro"
            conn = sqlite3.connect(uri, uri=True)
        else:
            parent = Path(db_path).parent
            if str(parent) and not parent.exists():
                parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(db_path)
        try:
            if not readonly and db_path != ":memory:":
                conn.execute("PRAGMA journal_mode = WAL")
                conn.execute("PRAGMA synchronous = NORMAL")
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
        except BaseException:
            conn.close()
            raise
        return conn

    def _init_schema(self) -> None:
        self._conn.executescript(_SCHEMA_SQL)
        now = _utc_now_iso()
        self._conn.execute(
            "INSERT OR IGNORE INTO catalog_meta(key, value) VALUES (?, ?)",
            ("schema_version", SCHEMA_VERSION),
        )
        self._conn.execute(
            "INSERT OR IGNORE INTO catalog_meta(key, value) VALUES (?, ?)",
            ("created_at", now),
        )
        self._conn.commit()

    def _require_writable(self) -> None:
        if self._readonly:
            raise PermissionError(f"catalog {self._db_path!r} is open read-only")

    def _get_meta(self, key: str) -> str | None:
        row = self._conn.execute("SELECT value FROM catalog_meta WHERE key = ?", (key,)).fetchone()
        return str(row[0]) if row is not None else None

    def _set_meta(self, key: str, value: str) -> None:
        self._conn.execute(
            "INSERT INTO catalog_meta(key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    @property
    def db_path(self) -> str:
        """Explicit SQLite database path bound to this catalog."""
        return self._db_path

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    def __enter__(self) -> NetcdfCatalog:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _upsert_records(self, records: Sequence[dict[str, Any]], scanned_at: str) -> None:
        conn = self._conn
        for rec in records:
            row = conn.execute(
                """
                INSERT INTO files (
                    path, mtime_ns, size, format,
                    time_var, time_units, time_calendar,
                    time_start, time_end, time_start_num, time_end_num,
                    lat_min, lat_max, lon_min, lon_max, scanned_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(path) DO UPDATE SET
                    mtime_ns = excluded.mtime_ns,
                    size = excluded.size,
                    format = excluded.format,
                    time_var = excluded.time_var,
                    time_units = excluded.time_units,
                    time_calendar = excluded.time_calendar,
                    time_start = excluded.time_start,
                    time_end = excluded.time_end,
                    time_start_num = excluded.time_start_num,
                    time_end_num = excluded.time_end_num,
                    lat_min = excluded.lat_min,
                    lat_max = excluded.lat_max,
                    lon_min = excluded.lon_min,
                    lon_max = excluded.lon_max,
                    scanned_at = excluded.scanned_at
                RETURNING id
                """,
                (
                    rec["path"],
                    rec["mtime_ns"],
                    rec["size"],
                    rec["format"],
                    rec["time_var"],
                    rec["time_units"],
                    rec["time_calendar"],
                    rec["time_start"],
                    rec["time_end"],
                    rec["time_start_num"],
                    rec["time_end_num"],
                    rec["lat_min"],
                    rec["lat_max"],
                    rec["lon_min"],
                    rec["lon_max"],
                    scanned_at,
                ),
            ).fetchone()
            file_id = int(row[0])
            conn.execute("DELETE FROM groups WHERE file_id = ?", (file_id,))
            conn.execute("DELETE FROM dimensions WHERE file_id = ?", (file_id,))
            conn.execute("DELETE FROM variables WHERE file_id = ?", (file_id,))
            conn.execute("DELETE FROM attrs WHERE file_id = ?", (file_id,))

            groups = rec.get("groups") or []
            if groups:
                conn.executemany(
                    "INSERT INTO groups(file_id, path) VALUES (?, ?)",
                    [(file_id, g) for g in groups],
                )
            dims = rec.get("dimensions") or []
            if dims:
                conn.executemany(
                    "INSERT INTO dimensions(file_id, group_path, name, size, is_unlimited) "
                    "VALUES (?, ?, ?, ?, ?)",
                    [
                        (
                            file_id,
                            d["group_path"],
                            d["name"],
                            d["size"],
                            1 if d["is_unlimited"] else 0,
                        )
                        for d in dims
                    ],
                )
            variables = rec.get("variables") or []
            if variables:
                conn.executemany(
                    "INSERT INTO variables("
                    "file_id, group_path, name, dims_json, shape_json, chunk_shape_json, "
                    "dtype, standard_name, units, long_name"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [
                        (
                            file_id,
                            v["group_path"],
                            v["name"],
                            json.dumps(v["dimensions"]),
                            json.dumps(v["shape"]),
                            json.dumps(v["chunk_shape"]) if v["chunk_shape"] is not None else None,
                            v["dtype"],
                            v["standard_name"],
                            v["units"],
                            v["long_name"],
                        )
                        for v in variables
                    ],
                )
            global_attrs = rec.get("global_attrs") or {}
            if global_attrs:
                conn.executemany(
                    "INSERT INTO attrs(file_id, key, value) VALUES (?, ?, ?)",
                    [(file_id, str(k), str(v)) for k, v in global_attrs.items()],
                )

    def _run_scan(
        self,
        root_list: list[str],
        *,
        recursive: bool,
        attrs: Sequence[str] | None,
        num_threads: int | None,
        include_archives: bool,
        ignore_errors: bool,
        skip_unchanged: dict[str, tuple[int, int]] | None,
        max_archive_bytes: int | None,
    ) -> dict[str, Any]:
        from ._netcdfrust_rs import scan_catalog

        return scan_catalog(
            root_list,
            recursive=recursive,
            attrs=list(attrs) if attrs is not None else None,
            num_threads=num_threads,
            include_archives=include_archives,
            ignore_errors=ignore_errors,
            skip_unchanged=skip_unchanged,
            max_archive_bytes=max_archive_bytes,
        )

    def _finalize_scan(
        self,
        scan: dict[str, Any],
        *,
        stored_roots: list[str],
        attrs: Sequence[str] | None,
        removed: int,
        t0: float,
        update_attr_meta: bool = True,
    ) -> dict[str, Any]:
        now = _utc_now_iso()
        self._upsert_records(scan["records"], now)
        self._set_meta("roots", json.dumps(stored_roots))
        if update_attr_meta:
            self._set_meta("attr_keys", json.dumps(list(attrs) if attrs is not None else None))
        self._set_meta("updated_at", now)
        total_files = int(self._conn.execute("SELECT COUNT(*) FROM files").fetchone()[0])
        return {
            "db_path": self._db_path,
            "scanned": len(scan["records"]),
            "skipped": int(scan["skipped"]),
            "removed": removed,
            "errors": scan["errors"],
            "total_files": total_files,
            "elapsed_s": round(time.monotonic() - t0, 6),
        }

    def build(
        self,
        paths: str | os.PathLike[str] | Iterable[str | os.PathLike[str]],
        *,
        recursive: bool = True,
        attrs: Sequence[str] | None = None,
        num_threads: int | None = None,
        include_archives: bool = True,
        ignore_errors: bool = False,
        replace: bool = True,
        max_archive_bytes: int | None = None,
    ) -> dict[str, Any]:
        """Scan ``paths`` in parallel with Rust and populate the SQLite catalog."""
        self._require_writable()
        t0 = time.monotonic()
        root_list = _normalize_roots(paths)
        scan = self._run_scan(
            root_list,
            recursive=recursive,
            attrs=attrs,
            num_threads=num_threads,
            include_archives=include_archives,
            ignore_errors=ignore_errors,
            skip_unchanged=None,
            max_archive_bytes=max_archive_bytes,
        )
        with self._conn:
            if replace:
                self._conn.execute("DELETE FROM files")
                stored_roots = root_list
                update_attr_meta = True
            else:
                prev_raw = self._get_meta("roots")
                prev_roots: list[str] = json.loads(prev_raw) if prev_raw else []
                stored_roots = sorted(set(prev_roots) | set(root_list))
                prev_attr_raw = self._get_meta("attr_keys")
                update_attr_meta = not (attrs is None and prev_attr_raw is not None)
            return self._finalize_scan(
                scan,
                stored_roots=stored_roots,
                attrs=attrs,
                removed=0,
                t0=t0,
                update_attr_meta=update_attr_meta,
            )

    def update(
        self,
        paths: str | os.PathLike[str] | Iterable[str | os.PathLike[str]] | None = None,
        *,
        recursive: bool = True,
        attrs: Sequence[str] | None = None,
        num_threads: int | None = None,
        include_archives: bool = True,
        ignore_errors: bool = False,
        prune: bool = True,
        max_archive_bytes: int | None = None,
    ) -> dict[str, Any]:
        """Incrementally rescan ``paths``, skipping files with unchanged ``(mtime_ns, size)``."""
        self._require_writable()
        t0 = time.monotonic()
        raw_roots = self._get_meta("roots")
        prev_roots: list[str] = json.loads(raw_roots) if raw_roots else []
        if paths is None:
            root_list = prev_roots
            if not root_list:
                raise ValueError("no stored catalog roots found; pass paths explicitly")
            stored_roots = root_list
            scoped_prune = False
        else:
            root_list = _normalize_roots(paths)
            stored_roots = sorted(set(prev_roots) | set(root_list))
            scoped_prune = bool(prev_roots)

        raw_attrs = self._get_meta("attr_keys")
        stored_attrs: list[str] | None = json.loads(raw_attrs) if raw_attrs is not None else None
        if attrs is None:
            eff_attrs: Sequence[str] | None = stored_attrs if isinstance(stored_attrs, list) else None
            attrs_changed = False
        else:
            eff_attrs = list(attrs)
            attrs_changed = not _same_attr_keys(stored_attrs, list(eff_attrs))

        existing: dict[str, tuple[int, int]] = {
            str(row[0]): (int(row[1]), int(row[2]))
            for row in self._conn.execute("SELECT path, mtime_ns, size FROM files").fetchall()
        }
        scan = self._run_scan(
            root_list,
            recursive=recursive,
            attrs=eff_attrs,
            num_threads=num_threads,
            include_archives=include_archives,
            ignore_errors=ignore_errors,
            skip_unchanged=(None if attrs_changed else existing),
            max_archive_bytes=max_archive_bytes,
        )
        covers_all_existing = all(any(_path_under_root(p, r) for r in root_list) for p in existing)
        update_attr_meta = (not attrs_changed) or (covers_all_existing and not scan["errors"])
        removed = 0
        with self._conn:
            if prune:
                seen = set(scan["seen_paths"])
                stale = [
                    p
                    for p in existing
                    if p not in seen and (not scoped_prune or any(_path_under_root(p, r) for r in root_list))
                ]
                if stale:
                    self._conn.executemany("DELETE FROM files WHERE path = ?", [(p,) for p in stale])
                    removed = len(stale)
            return self._finalize_scan(
                scan,
                stored_roots=stored_roots,
                attrs=eff_attrs,
                removed=removed,
                t0=t0,
                update_attr_meta=update_attr_meta,
            )

    def query(
        self,
        *,
        variables: str | Sequence[str] | None = None,
        standard_name: str | None = None,
        format: str | None = None,
        attrs: Mapping[str, str | Sequence[str]] | None = None,
        time_start: str | None = None,
        time_end: str | None = None,
        lat_range: tuple[float, float] | None = None,
        lon_range: tuple[float, float] | None = None,
        where: str | None = None,
        params: Sequence[Any] = (),
        order_by: str = "path",
        limit: int | None = None,
        return_records: bool = False,
    ) -> list[Any]:
        """Run a SQL-pushdown query and return matching paths or metadata record dicts."""
        clauses: list[str] = []
        sql_params: list[Any] = []

        if variables is not None:
            var_list = [variables] if isinstance(variables, str) else list(variables)
            for vname in var_list:
                clauses.append("EXISTS (SELECT 1 FROM variables v WHERE v.file_id = f.id AND v.name = ?)")
                sql_params.append(vname)
        if standard_name is not None:
            clauses.append(
                "EXISTS (SELECT 1 FROM variables v WHERE v.file_id = f.id AND v.standard_name = ?)"
            )
            sql_params.append(standard_name)
        if format is not None:
            clauses.append("UPPER(f.format) = UPPER(?)")
            sql_params.append(format)
        if attrs is not None:
            for key, value in attrs.items():
                if isinstance(value, str):
                    clauses.append(
                        "EXISTS (SELECT 1 FROM attrs a WHERE a.file_id = f.id AND a.key = ? AND a.value = ?)"
                    )
                    sql_params.extend([key, value])
                else:
                    vals = list(value)
                    if not vals:
                        clauses.append("0 = 1")
                    else:
                        placeholders = ", ".join("?" for _ in vals)
                        clauses.append(
                            f"EXISTS (SELECT 1 FROM attrs a WHERE a.file_id = f.id "
                            f"AND a.key = ? AND a.value IN ({placeholders}))"
                        )
                        sql_params.append(key)
                        sql_params.extend(str(v) for v in vals)
        if time_start is not None:
            clauses.append("f.time_end IS NOT NULL AND f.time_end >= ?")
            sql_params.append(_normalize_time_bound(time_start, is_end=False))
        if time_end is not None:
            clauses.append("f.time_start IS NOT NULL AND f.time_start <= ?")
            sql_params.append(_normalize_time_bound(time_end, is_end=True))
        if lat_range is not None:
            lat_lo, lat_hi = min(lat_range), max(lat_range)
            clauses.append("f.lat_min IS NOT NULL AND f.lat_max >= ? AND f.lat_min <= ?")
            sql_params.extend([lat_lo, lat_hi])
        if lon_range is not None:
            lon_lo, lon_hi = min(lon_range), max(lon_range)
            clauses.append("f.lon_min IS NOT NULL AND f.lon_max >= ? AND f.lon_min <= ?")
            sql_params.extend([lon_lo, lon_hi])
        if where is not None:
            clauses.append(f"({where})")
            sql_params.extend(params)

        order_sql = _normalize_order_by(order_by)
        where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        limit_sql = ""
        if limit is not None:
            if limit < 0:
                raise ValueError("limit must be >= 0")
            limit_sql = " LIMIT ?"
            sql_params.append(int(limit))

        if not return_records:
            rows = self._conn.execute(
                f"SELECT f.path FROM files f{where_sql} ORDER BY {order_sql}{limit_sql}",
                sql_params,
            ).fetchall()
            return [str(r[0]) for r in rows]

        rows = self._conn.execute(
            f"SELECT f.* FROM files f{where_sql} ORDER BY {order_sql}{limit_sql}",
            sql_params,
        ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            fid = int(row["id"])
            attr_rows = self._conn.execute(
                "SELECT key, value FROM attrs WHERE file_id = ? ORDER BY key", (fid,)
            ).fetchall()
            var_rows = self._conn.execute(
                "SELECT group_path, name, dims_json, shape_json, chunk_shape_json, "
                "dtype, standard_name, units, long_name "
                "FROM variables WHERE file_id = ? ORDER BY group_path, name",
                (fid,),
            ).fetchall()
            results.append(
                {
                    "path": row["path"],
                    "mtime_ns": row["mtime_ns"],
                    "size": row["size"],
                    "format": row["format"],
                    "time_var": row["time_var"],
                    "time_units": row["time_units"],
                    "time_calendar": row["time_calendar"],
                    "time_start": row["time_start"],
                    "time_end": row["time_end"],
                    "time_start_num": row["time_start_num"],
                    "time_end_num": row["time_end_num"],
                    "lat_min": row["lat_min"],
                    "lat_max": row["lat_max"],
                    "lon_min": row["lon_min"],
                    "lon_max": row["lon_max"],
                    "global_attrs": {str(r["key"]): str(r["value"]) for r in attr_rows},
                    "variables": [
                        {
                            "group_path": r["group_path"],
                            "name": r["name"],
                            "dimensions": json.loads(r["dims_json"]),
                            "shape": json.loads(r["shape_json"]),
                            "chunk_shape": (
                                json.loads(r["chunk_shape_json"])
                                if r["chunk_shape_json"] is not None
                                else None
                            ),
                            "dtype": r["dtype"],
                            "standard_name": r["standard_name"],
                            "units": r["units"],
                            "long_name": r["long_name"],
                        }
                        for r in var_rows
                    ],
                }
            )
        return results

    def info(self) -> dict[str, Any]:
        """Return summary statistics for this catalog database."""
        stats = self._conn.execute(
            """
            SELECT
                COUNT(*),
                COALESCE(SUM(size), 0),
                MIN(time_start),
                MAX(time_end),
                MIN(lat_min),
                MAX(lat_max),
                MIN(lon_min),
                MAX(lon_max)
            FROM files
            """
        ).fetchone()
        fmt_rows = self._conn.execute(
            "SELECT format, COUNT(*) FROM files GROUP BY format ORDER BY format"
        ).fetchall()
        var_rows = self._conn.execute("SELECT DISTINCT name FROM variables ORDER BY name").fetchall()
        attr_rows = self._conn.execute(
            "SELECT key, COUNT(DISTINCT value) FROM attrs GROUP BY key ORDER BY key"
        ).fetchall()
        raw_roots = self._get_meta("roots")
        return {
            "db_path": self._db_path,
            "schema_version": self._get_meta("schema_version") or SCHEMA_VERSION,
            "created_at": self._get_meta("created_at"),
            "updated_at": self._get_meta("updated_at"),
            "roots": json.loads(raw_roots) if raw_roots else [],
            "file_count": int(stats[0]),
            "total_bytes": int(stats[1]),
            "formats": {str(r[0]): int(r[1]) for r in fmt_rows},
            "variables": [str(r[0]) for r in var_rows],
            "attr_cardinality": {str(r[0]): int(r[1]) for r in attr_rows},
            "time_start": stats[2],
            "time_end": stats[3],
            "bbox": {
                "lat_min": stats[4],
                "lat_max": stats[5],
                "lon_min": stats[6],
                "lon_max": stats[7],
            },
        }

    def _repr_summary(self) -> tuple[str | None, list[str], list[tuple[str, Any]], bool]:
        from ._repr import display_source_name, format_bytes, format_value_list

        label = ":memory:" if self._db_path == ":memory:" else display_source_name(self._db_path)
        if getattr(self, "_conn", None) is None:
            return label, [], [], True
        try:
            st = self.info()
        except sqlite3.ProgrammingError:
            return label, [], [], True

        badges = [f"{st['file_count']} files", format_bytes(st["total_bytes"])]
        if self._readonly:
            badges.append("readonly")

        fields: list[tuple[str, Any]] = [
            ("db_path", st["db_path"]),
            ("files", st["file_count"]),
            ("total_size", format_bytes(st["total_bytes"])),
        ]
        if st["formats"]:
            fields.append(("formats", ", ".join(f"{fmt}={cnt}" for fmt, cnt in st["formats"].items())))
        if st["variables"]:
            fields.append(("variables", format_value_list(st["variables"])))
        if st["time_start"] is not None or st["time_end"] is not None:
            fields.append(("time_extent", f"{st['time_start']} .. {st['time_end']}"))
        bbox = st["bbox"]
        if any(bbox[k] is not None for k in ("lat_min", "lat_max", "lon_min", "lon_max")):
            fields.append(
                (
                    "bbox",
                    f"lat=[{bbox['lat_min']}, {bbox['lat_max']}], lon=[{bbox['lon_min']}, {bbox['lon_max']}]",
                )
            )
        return label, badges, fields, False

    def __repr__(self) -> str:
        from ._repr import render_closed_text, render_summary_text

        label, badges, fields, is_closed = self._repr_summary()
        if is_closed:
            return render_closed_text("netcdfrust.NetcdfCatalog", label)
        return render_summary_text("netcdfrust.NetcdfCatalog", subtitle=label, badges=badges, fields=fields)

    def _repr_html_(self) -> str:
        from ._repr import render_closed_html, render_summary_html

        label, badges, fields, is_closed = self._repr_summary()
        if is_closed:
            return render_closed_html("netcdfrust.NetcdfCatalog", label)
        return render_summary_html("netcdfrust.NetcdfCatalog", subtitle=label, badges=badges, fields=fields)

    def to_mfdataset(
        self,
        query_kwargs: Mapping[str, Any] | None = None,
        **open_mfdataset_kwargs: Any,
    ) -> Any:
        """Query matching files and pass them straight to :func:`netcdfrust.open_mfdataset`."""
        kwargs = dict(query_kwargs) if query_kwargs is not None else {}
        kwargs["return_records"] = False
        matched_paths = self.query(**kwargs)
        if not matched_paths:
            raise ValueError("catalog query matched zero files")
        from .mfdataset import open_mfdataset

        return open_mfdataset(matched_paths, **open_mfdataset_kwargs)

    def _resolve_record(
        self, record_or_path: Mapping[str, Any] | str | os.PathLike[str]
    ) -> Mapping[str, Any]:
        if isinstance(record_or_path, Mapping):
            return record_or_path
        target = os.fspath(record_or_path)
        matches = self.query(where="f.path = ?", params=(target,), return_records=True, limit=1)
        if not matches:
            raise FileNotFoundError(f"path not found in catalog: {target!r}")
        return dict(matches[0])

    def to_stac_item(
        self,
        record_or_path: Mapping[str, Any] | str | os.PathLike[str],
        *,
        item_id: str | None = None,
        collection_id: str | None = None,
        asset_key: str = "data",
        media_type: str | None = None,
        href_prefix: str | None = None,
        antimeridian_mode: str = "split",
        include_datacube: bool = True,
        fallback_datetime: str | None = None,
        stac_extensions: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Convert a catalog record or indexed path into a STAC v1.0 Item dict (pure stdlib)."""
        rec = self._resolve_record(record_or_path)
        path = str(rec["path"])
        bbox, geom = _build_spatial_extent(
            rec.get("lat_min"),
            rec.get("lat_max"),
            rec.get("lon_min"),
            rec.get("lon_max"),
            antimeridian_mode=antimeridian_mode,
        )

        start_iso = _format_stac_datetime(rec.get("time_start"))
        end_iso = _format_stac_datetime(rec.get("time_end"))
        props: dict[str, Any] = {}
        if start_iso is not None and end_iso is not None:
            if start_iso == end_iso:
                props["datetime"] = start_iso
            else:
                props["datetime"] = None
                props["start_datetime"] = start_iso
                props["end_datetime"] = end_iso
        elif start_iso is not None or end_iso is not None:
            props["datetime"] = None
            if start_iso is not None:
                props["start_datetime"] = start_iso
            if end_iso is not None:
                props["end_datetime"] = end_iso
        else:
            dt_val: str | None = None
            if fallback_datetime == "mtime":
                dt_val = _mtime_ns_to_iso(rec.get("mtime_ns"))
            elif fallback_datetime is not None:
                dt_val = _format_stac_datetime(fallback_datetime)
            props["datetime"] = dt_val
            if dt_val is None:
                props["netcdf:timeless"] = True

        props["netcdf:format"] = rec.get("format")
        props["netcdf:size_bytes"] = int(rec.get("size") or 0)
        if rec.get("time_var") is not None:
            props["cf:time_var"] = rec["time_var"]
        if rec.get("time_units") is not None:
            props["cf:time_units"] = rec["time_units"]
        if rec.get("time_calendar") is not None:
            props["cf:calendar"] = rec["time_calendar"]
        if rec.get("time_start_num") is not None:
            props["cf:time_start_num"] = float(rec["time_start_num"])
        if rec.get("time_end_num") is not None:
            props["cf:time_end_num"] = float(rec["time_end_num"])

        variables = rec.get("variables") or ()
        var_names = [str(v["name"]) for v in variables]
        std_names = sorted({str(v["standard_name"]) for v in variables if v.get("standard_name")})
        props["netcdf:variables"] = var_names
        if std_names:
            props["cf:standard_names"] = std_names
        global_attrs = dict(rec.get("global_attrs") or {})
        if global_attrs:
            props["netcdf:global_attrs"] = global_attrs
            if "title" in global_attrs and "title" not in props:
                props["title"] = global_attrs["title"]

        extensions: list[str] = list(stac_extensions) if stac_extensions is not None else []
        if include_datacube:
            cube_dims, cube_vars = _build_datacube_metadata(rec, bbox, start_iso, end_iso)
            props["cube:dimensions"] = cube_dims
            props["cube:variables"] = cube_vars
            if STAC_DATACUBE_EXTENSION not in extensions:
                extensions.append(STAC_DATACUBE_EXTENSION)

        href = _path_to_stac_href(path, href_prefix=href_prefix)
        eff_media = media_type or _media_type_for_format(rec.get("format"))
        resolved_id = item_id or _stable_item_id(path)
        links: list[dict[str, Any]] = []
        if collection_id is not None:
            links.append({"rel": "collection", "href": f"./{collection_id}.json", "type": "application/json"})

        item: dict[str, Any] = {
            "type": "Feature",
            "stac_version": STAC_VERSION,
            "stac_extensions": extensions,
            "id": resolved_id,
            "geometry": geom,
            "properties": props,
            "links": links,
            "assets": {
                asset_key: {
                    "href": href,
                    "type": eff_media,
                    "title": Path(path).name,
                    "roles": ["data"],
                    "file:size": int(rec.get("size") or 0),
                }
            },
        }
        if bbox is not None:
            item["bbox"] = bbox
        if collection_id is not None:
            item["collection"] = collection_id
        return item

    def to_stac_items(
        self,
        query_kwargs: Mapping[str, Any] | None = None,
        *,
        collection_id: str | None = None,
        asset_key: str = "data",
        media_type: str | None = None,
        href_prefix: str | None = None,
        antimeridian_mode: str = "split",
        include_datacube: bool = True,
        fallback_datetime: str | None = None,
        stac_extensions: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Query catalog records and convert each matching file into a STAC v1.0 Item."""
        kwargs = dict(query_kwargs) if query_kwargs is not None else {}
        kwargs["return_records"] = True
        records = self.query(**kwargs)
        return [
            self.to_stac_item(
                rec,
                collection_id=collection_id,
                asset_key=asset_key,
                media_type=media_type,
                href_prefix=href_prefix,
                antimeridian_mode=antimeridian_mode,
                include_datacube=include_datacube,
                fallback_datetime=fallback_datetime,
                stac_extensions=stac_extensions,
            )
            for rec in records
        ]

    def to_stac_collection(
        self,
        query_kwargs: Mapping[str, Any] | None = None,
        *,
        collection_id: str = "netcdf-catalog",
        title: str | None = None,
        description: str = "NetCDF archive catalog exported by netcdf-rust",
        license: str = "other",
        item_asset_key: str = "data",
        media_type: str | None = None,
        href_prefix: str | None = None,
        antimeridian_mode: str = "split",
        include_datacube: bool = True,
        include_items: bool = False,
        fallback_datetime: str | None = None,
        stac_extensions: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Export catalog metadata (or a filtered query) as a STAC v1.0 Collection dict."""
        kwargs = dict(query_kwargs) if query_kwargs is not None else {}
        kwargs["return_records"] = True
        records = self.query(**kwargs)

        items = [
            self.to_stac_item(
                rec,
                collection_id=collection_id,
                asset_key=item_asset_key,
                media_type=media_type,
                href_prefix=href_prefix,
                antimeridian_mode=antimeridian_mode,
                include_datacube=include_datacube,
                fallback_datetime=fallback_datetime,
                stac_extensions=stac_extensions,
            )
            for rec in records
        ]

        bboxes = [it["bbox"] for it in items if "bbox" in it]
        spatial_bboxes = _merge_collection_bboxes(bboxes, antimeridian_mode=antimeridian_mode)

        starts: list[str] = []
        ends: list[str] = []
        for it in items:
            p = it["properties"]
            s = p.get("start_datetime") or p.get("datetime")
            e = p.get("end_datetime") or p.get("datetime")
            if isinstance(s, str) and s:
                starts.append(s)
            if isinstance(e, str) and e:
                ends.append(e)
        temporal_interval: list[str | None] = [
            min(starts) if starts else None,
            max(ends) if ends else None,
        ]

        formats = sorted({str(r["format"]) for r in records if r.get("format")})
        variables = sorted({str(v["name"]) for r in records for v in (r.get("variables") or ())})
        std_names = sorted(
            {
                str(v["standard_name"])
                for r in records
                for v in (r.get("variables") or ())
                if v.get("standard_name")
            }
        )
        calendars = sorted({str(r["time_calendar"]) for r in records if r.get("time_calendar")})
        summaries: dict[str, Any] = {
            "netcdf:file_count": len(records),
            "netcdf:total_bytes": sum(int(r.get("size") or 0) for r in records),
            "netcdf:format": formats,
            "netcdf:variables": variables,
        }
        if std_names:
            summaries["cf:standard_names"] = std_names
        if calendars:
            summaries["cf:calendars"] = calendars

        extensions: list[str] = list(stac_extensions) if stac_extensions is not None else []
        if include_datacube and STAC_DATACUBE_EXTENSION not in extensions:
            extensions.append(STAC_DATACUBE_EXTENSION)

        links: list[dict[str, Any]] = [
            {"rel": "self", "href": f"./{collection_id}.json", "type": "application/json"},
            {"rel": "root", "href": f"./{collection_id}.json", "type": "application/json"},
        ]
        for it in items:
            links.append(
                {
                    "rel": "item",
                    "href": f"./items/{it['id']}.json",
                    "type": "application/geo+json",
                }
            )

        collection: dict[str, Any] = {
            "type": "Collection",
            "stac_version": STAC_VERSION,
            "stac_extensions": extensions,
            "id": collection_id,
            "title": title or collection_id,
            "description": description,
            "license": license,
            "extent": {
                "spatial": {"bbox": spatial_bboxes},
                "temporal": {"interval": [temporal_interval]},
            },
            "summaries": summaries,
            "links": links,
        }
        if include_items:
            collection["items"] = items
        return collection

    def to_stac_dict(
        self,
        query_kwargs: Mapping[str, Any] | None = None,
        *,
        collection_id: str = "netcdf-catalog",
        title: str | None = None,
        description: str = "NetCDF archive catalog exported by netcdf-rust",
        license: str = "other",
        item_asset_key: str = "data",
        media_type: str | None = None,
        href_prefix: str | None = None,
        antimeridian_mode: str = "split",
        include_datacube: bool = True,
        fallback_datetime: str | None = None,
        stac_extensions: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Export both the STAC v1.0 Collection and its Items as ``{'collection': ..., 'items': [...]}``."""
        col = self.to_stac_collection(
            query_kwargs,
            collection_id=collection_id,
            title=title,
            description=description,
            license=license,
            item_asset_key=item_asset_key,
            media_type=media_type,
            href_prefix=href_prefix,
            antimeridian_mode=antimeridian_mode,
            include_datacube=include_datacube,
            include_items=True,
            fallback_datetime=fallback_datetime,
            stac_extensions=stac_extensions,
        )
        items = col.pop("items")
        return {"collection": col, "items": items}

    def to_iceberg_records(
        self,
        query_kwargs: Mapping[str, Any] | None = None,
        *,
        antimeridian_mode: str = "split",
        href_prefix: str | None = None,
        fallback_datetime: str | None = None,
    ) -> list[dict[str, Any]]:
        """Build flat Iceberg/GeoParquet-ready metadata rows from catalog records (pure stdlib)."""
        kwargs = dict(query_kwargs) if query_kwargs is not None else {}
        kwargs["return_records"] = True
        records = self.query(**kwargs)
        rows: list[dict[str, Any]] = []
        for rec in records:
            item = self.to_stac_item(
                rec,
                antimeridian_mode=antimeridian_mode,
                include_datacube=False,
                href_prefix=href_prefix,
                fallback_datetime=fallback_datetime,
            )
            props = item["properties"]
            bbox = item.get("bbox")
            geom = item.get("geometry")
            rows.append(
                {
                    "id": item["id"],
                    "path": str(rec["path"]),
                    "href": item["assets"]["data"]["href"],
                    "format": rec.get("format"),
                    "size_bytes": int(rec.get("size") or 0),
                    "datetime": props.get("datetime"),
                    "start_datetime": props.get("start_datetime") or props.get("datetime"),
                    "end_datetime": props.get("end_datetime") or props.get("datetime"),
                    "time_calendar": rec.get("time_calendar"),
                    "time_units": rec.get("time_units"),
                    "west": float(bbox[0]) if bbox is not None else None,
                    "south": float(bbox[1]) if bbox is not None else None,
                    "east": float(bbox[2]) if bbox is not None else None,
                    "north": float(bbox[3]) if bbox is not None else None,
                    "geometry_wkb": _geojson_to_wkb(geom) if geom is not None else None,
                    "variables": list(props.get("netcdf:variables") or ()),
                    "standard_names": list(props.get("cf:standard_names") or ()),
                    "assets_json": json.dumps(item["assets"], sort_keys=True),
                    "global_attrs_json": json.dumps(rec.get("global_attrs") or {}, sort_keys=True),
                }
            )
        return rows

    def _build_metadata_arrow_table(
        self,
        pa: Any,
        rows: Sequence[Mapping[str, Any]],
        *,
        include_geoparquet_meta: bool,
    ) -> Any:
        schema = pa.schema(
            [
                pa.field("id", pa.string(), nullable=False),
                pa.field("path", pa.string(), nullable=False),
                pa.field("href", pa.string(), nullable=False),
                pa.field("format", pa.string(), nullable=True),
                pa.field("size_bytes", pa.int64(), nullable=False),
                pa.field("datetime", pa.string(), nullable=True),
                pa.field("start_datetime", pa.string(), nullable=True),
                pa.field("end_datetime", pa.string(), nullable=True),
                pa.field("time_calendar", pa.string(), nullable=True),
                pa.field("time_units", pa.string(), nullable=True),
                pa.field("west", pa.float64(), nullable=True),
                pa.field("south", pa.float64(), nullable=True),
                pa.field("east", pa.float64(), nullable=True),
                pa.field("north", pa.float64(), nullable=True),
                pa.field("geometry", pa.binary(), nullable=True),
                pa.field("variables", pa.list_(pa.string()), nullable=False),
                pa.field("standard_names", pa.list_(pa.string()), nullable=False),
                pa.field("assets_json", pa.string(), nullable=False),
                pa.field("global_attrs_json", pa.string(), nullable=False),
            ]
        )
        columns = {
            "id": [r["id"] for r in rows],
            "path": [r["path"] for r in rows],
            "href": [r["href"] for r in rows],
            "format": [r["format"] for r in rows],
            "size_bytes": [r["size_bytes"] for r in rows],
            "datetime": [r["datetime"] for r in rows],
            "start_datetime": [r["start_datetime"] for r in rows],
            "end_datetime": [r["end_datetime"] for r in rows],
            "time_calendar": [r["time_calendar"] for r in rows],
            "time_units": [r["time_units"] for r in rows],
            "west": [r["west"] for r in rows],
            "south": [r["south"] for r in rows],
            "east": [r["east"] for r in rows],
            "north": [r["north"] for r in rows],
            "geometry": [r["geometry_wkb"] for r in rows],
            "variables": [r["variables"] for r in rows],
            "standard_names": [r["standard_names"] for r in rows],
            "assets_json": [r["assets_json"] for r in rows],
            "global_attrs_json": [r["global_attrs_json"] for r in rows],
        }
        table = pa.Table.from_pydict(columns, schema=schema)
        if include_geoparquet_meta:
            geo_payload = {
                "version": _GEOPARQUET_VERSION,
                "primary_column": "geometry",
                "columns": {
                    "geometry": {
                        "encoding": "WKB",
                        "geometry_types": ["Polygon", "MultiPolygon"],
                    }
                },
            }
            meta = dict(table.schema.metadata or {})
            meta[b"geo"] = json.dumps(geo_payload).encode("utf-8")
            table = table.replace_schema_metadata(meta)
        return table

    def to_geoparquet(
        self,
        output_path: str | os.PathLike[str],
        *,
        query_kwargs: Mapping[str, Any] | None = None,
        compression: str | None = "zstd",
        atomic: bool = True,
        antimeridian_mode: str = "split",
        href_prefix: str | None = None,
        fallback_datetime: str | None = None,
    ) -> dict[str, Any]:
        """Export catalog spatio-temporal asset metadata to GeoParquet (requires ``pyarrow``)."""
        pa = _require_pyarrow_catalog()
        import pyarrow.parquet as pq

        rows = self.to_iceberg_records(
            query_kwargs,
            antimeridian_mode=antimeridian_mode,
            href_prefix=href_prefix,
            fallback_datetime=fallback_datetime,
        )
        table = self._build_metadata_arrow_table(pa, rows, include_geoparquet_meta=True)
        out_path = os.fspath(output_path)
        parent_dir = os.path.dirname(os.path.abspath(out_path)) or "."
        os.makedirs(parent_dir, exist_ok=True)
        comp = None if (compression is None or compression.lower() == "none") else compression

        tmp_path: str | None = None
        try:
            target_path = out_path
            if atomic:
                fd, tmp_path = tempfile.mkstemp(prefix=".nc_stac_", suffix=".parquet.tmp", dir=parent_dir)
                os.close(fd)
                target_path = tmp_path
            pq.write_table(table, target_path, compression=comp)
            if atomic and tmp_path is not None:
                with open(tmp_path, "r+b") as fh:
                    os.fsync(fh.fileno())
                os.replace(tmp_path, out_path)
                tmp_path = None
        finally:
            if tmp_path is not None and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
        return {
            "output_path": out_path,
            "rows_written": len(rows),
            "bytes_written": os.path.getsize(out_path) if os.path.exists(out_path) else 0,
            "geoparquet": True,
        }

    def to_iceberg(
        self,
        target: Any,
        *,
        table_name: str | None = None,
        query_kwargs: Mapping[str, Any] | None = None,
        mode: str = "append",
        antimeridian_mode: str = "split",
        href_prefix: str | None = None,
        fallback_datetime: str | None = None,
    ) -> Any:
        """Export catalog metadata rows into an Apache Iceberg table (requires ``pyiceberg`` + ``pyarrow``)."""
        _require_pyiceberg()
        pa = _require_pyarrow_catalog()
        if mode not in {"append", "overwrite"}:
            raise ValueError(f"unsupported Iceberg write mode {mode!r}; expected 'append' or 'overwrite'")

        rows = self.to_iceberg_records(
            query_kwargs,
            antimeridian_mode=antimeridian_mode,
            href_prefix=href_prefix,
            fallback_datetime=fallback_datetime,
        )
        table_data = self._build_metadata_arrow_table(pa, rows, include_geoparquet_meta=False)

        if table_name is not None and hasattr(target, "create_table_if_not_exists"):
            iceberg_tbl = target.create_table_if_not_exists(table_name, schema=table_data.schema)
        elif hasattr(target, "append") and hasattr(target, "overwrite") and table_name is None:
            iceberg_tbl = target
        elif hasattr(target, "create_table_if_not_exists"):
            raise ValueError("table_name is required when target is a pyiceberg Catalog")
        else:
            raise TypeError(
                "target must be a pyiceberg Table or Catalog exposing create_table_if_not_exists(...)"
            )

        if mode == "overwrite":
            iceberg_tbl.overwrite(table_data)
        else:
            iceberg_tbl.append(table_data)
        return iceberg_tbl
