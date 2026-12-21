"""Opt-in persistent SQLite metadata catalog for large multi-file NetCDF archives.

Stores metadata exclusively at an explicit caller-provided SQLite database path
(WAL mode) so read-only data directories are never polluted with sidecar files.
Uses only the Python standard library at import time (no eager NumPy or xarray imports).
"""

from __future__ import annotations

import fnmatch
import json
import os
import sqlite3
import time
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "1"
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
        covers_all_existing = all(
            any(_path_under_root(p, r) for r in root_list) for p in existing
        )
        update_attr_meta = (not attrs_changed) or (covers_all_existing and not scan["errors"])
        removed = 0
        with self._conn:
            if prune:
                seen = set(scan["seen_paths"])
                stale = [
                    p
                    for p in existing
                    if p not in seen
                    and (not scoped_prune or any(_path_under_root(p, r) for r in root_list))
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
                clauses.append(
                    "EXISTS (SELECT 1 FROM variables v WHERE v.file_id = f.id AND v.name = ?)"
                )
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
        var_rows = self._conn.execute(
            "SELECT DISTINCT name FROM variables ORDER BY name"
        ).fetchall()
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
