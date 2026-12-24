"""Streaming NetCDF to Arrow / Parquet / GeoParquet / Polars / DuckDB bridge.

All heavy optional engines (``pyarrow``, ``polars``, ``duckdb``) are imported
lazily inside functions so ``import netcdfrust`` incurs zero dependency bloat.
"""

from __future__ import annotations

import glob as _glob
import json
import os
import re
import tempfile
from collections.abc import Iterable, Sequence
from typing import Any

from ._netcdfrust_rs import open_arrow_stream
from .budget import active_max_mem


def _effective_max_mem(max_mem_bytes: int | None) -> int | None:
    if max_mem_bytes is not None and max_mem_bytes < 1:
        raise ValueError(f"max_mem_bytes must be >= 1, got {max_mem_bytes}")
    return active_max_mem(max_mem_bytes)


def _normalize_filters(
    filters: Sequence[tuple[str, float, float]] | None,
) -> list[tuple[str, float, float]] | None:
    if not filters:
        return None
    out: list[tuple[str, float, float]] = []
    for dim, lo, hi in filters:
        if lo > hi:
            raise ValueError(f"filter range for {dim!r} has min > max ({lo} > {hi})")
        out.append((str(dim), float(lo), float(hi)))
    return out


def _normalize_bbox(
    bbox: tuple[float, float, float, float] | None,
) -> tuple[float, float, float, float] | None:
    if bbox is None:
        return None
    min_lon, min_lat, max_lon, max_lat = (float(x) for x in bbox)
    if min_lat > max_lat:
        raise ValueError(f"invalid bbox {bbox!r}: min_lat must be <= max_lat")
    return (min_lon, min_lat, max_lon, max_lat)


def to_arrow_stream(
    path: str | os.PathLike[str],
    *,
    variables: Iterable[str] | None = None,
    group: str | None = None,
    mode: str = "auto",
    row_group_rows: int = 65_536,
    max_mem_bytes: int | None = None,
    filters: Sequence[tuple[str, float, float]] | None = None,
    bbox: tuple[float, float, float, float] | None = None,
    time_range: tuple[str, str] | None = None,
    mask_fill: bool = True,
    scale_values: bool = True,
    nan_as_null: bool = False,
    include_coords: bool = True,
    include_geometry: bool = True,
) -> Any:
    """Open a bounded-memory pure-Rust Arrow C Stream over a NetCDF file.

    The returned ``ArrowTableStream`` implements ``__arrow_c_schema__`` and
    ``__arrow_c_stream__`` for zero-copy handoff to PyArrow, Polars, DuckDB,
    and DataFusion without importing those libraries at module load time.
    """
    eff_mem = _effective_max_mem(max_mem_bytes)
    var_list = list(variables) if variables is not None else None
    norm_filters = _normalize_filters(filters)
    norm_bbox = _normalize_bbox(bbox)
    norm_time = (str(time_range[0]), str(time_range[1])) if time_range is not None else None
    return open_arrow_stream(
        os.fspath(path),
        variables=var_list,
        group_path=group,
        mode=mode,
        row_group_rows=row_group_rows,
        max_mem_bytes=eff_mem,
        filters=norm_filters,
        bbox=norm_bbox,
        time_range=norm_time,
        mask_fill=mask_fill,
        scale_values=scale_values,
        nan_as_null=nan_as_null,
        include_coords=include_coords,
        include_geometry=include_geometry,
    )


def _require_pyarrow() -> Any:
    try:
        import pyarrow as pa
    except ImportError as exc:
        raise ImportError(
            "pyarrow is required for Arrow Table / Parquet export; install with `pip install netcdf-rust[parquet]`"
        ) from exc
    return pa


def _require_polars() -> Any:
    try:
        import polars as pl
    except ImportError as exc:
        raise ImportError(
            "polars is required for `to_polars`; install with `pip install netcdf-rust[polars]`"
        ) from exc
    return pl


def _require_duckdb() -> Any:
    try:
        import duckdb
    except ImportError as exc:
        raise ImportError(
            "duckdb is required for `register_duckdb`; install with `pip install netcdf-rust[duckdb]`"
        ) from exc
    return duckdb


def _wkt_to_projjson(crs_wkt: str) -> dict[str, Any] | None:
    try:
        import pyproj  # type: ignore[import-not-found,unused-ignore]  # noqa: TID251

        return dict(pyproj.CRS.from_wkt(crs_wkt).to_json_dict())
    except Exception:
        pass

    name_match = re.search(r'(?:GEOGCRS|GEOGCS|PROJCRS|PROJCS)\["([^"]+)"', crs_wkt)
    crs_name = name_match.group(1) if name_match else "Unknown CRS"
    id_matches = re.findall(r'(?:ID|AUTHORITY)\["([^"]+)"\s*,\s*"?(\d+)"?\]', crs_wkt)
    crs_id = (
        {"authority": id_matches[-1][0], "code": int(id_matches[-1][1])}
        if id_matches
        else None
    )
    if re.search(r"\b(?:GEOGCRS|GEOGCS)\[", crs_wkt):
        doc: dict[str, Any] = {
            "$schema": "https://proj.org/schemas/v0.7/projjson.schema.json",
            "type": "GeographicCRS",
            "name": crs_name,
            "datum": {"type": "GeodeticReferenceFrame", "name": crs_name},
            "coordinate_system": {
                "subtype": "ellipsoidal",
                "axis": [
                    {
                        "name": "Geodetic latitude",
                        "abbreviation": "Lat",
                        "direction": "north",
                        "unit": "degree",
                    },
                    {
                        "name": "Geodetic longitude",
                        "abbreviation": "Lon",
                        "direction": "east",
                        "unit": "degree",
                    },
                ],
            },
        }
        sph_match = re.search(
            r'SPHEROID\["([^"]+)"\s*,\s*([0-9.eE+-]+)\s*,\s*([0-9.eE+-]+)',
            crs_wkt,
        )
        if sph_match:
            doc["datum"]["ellipsoid"] = {
                "name": sph_match.group(1),
                "semi_major_axis": float(sph_match.group(2)),
                "inverse_flattening": float(sph_match.group(3)),
            }
        if crs_id is not None:
            doc["id"] = crs_id
        return doc
    if re.search(r"\b(?:PROJCRS|PROJCS)\[", crs_wkt):
        doc = {
            "$schema": "https://proj.org/schemas/v0.7/projjson.schema.json",
            "type": "ProjectedCRS",
            "name": crs_name,
        }
        if crs_id is not None:
            doc["id"] = crs_id
        return doc
    return None


def _build_geoparquet_meta(schema_metadata: dict[str, str]) -> dict[bytes, bytes] | None:
    geom_type = schema_metadata.get("geo:geometry_type")
    if not geom_type:
        return None
    col_meta: dict[str, Any] = {
        "encoding": "WKB",
        "geometry_types": [geom_type],
    }
    crs_wkt = schema_metadata.get("geo:crs_wkt")
    if crs_wkt:
        projjson = _wkt_to_projjson(crs_wkt)
        if projjson is not None:
            col_meta["crs"] = projjson
    geo_payload = {
        "version": "1.0.0",
        "primary_column": "geometry",
        "columns": {"geometry": col_meta},
    }
    return {b"geo": json.dumps(geo_payload).encode("utf-8")}


def _record_batch_reader_from_stream(pa: Any, stream: Any) -> Any:
    """Create a ``pyarrow.RecordBatchReader`` from an Arrow C Stream provider."""
    reader_cls = getattr(pa, "RecordBatchReader", None)
    if reader_cls is not None:
        if hasattr(reader_cls, "from_stream"):
            return reader_cls.from_stream(stream)
        if hasattr(reader_cls, "_import_from_c_capsule"):
            return reader_cls._import_from_c_capsule(stream.__arrow_c_stream__())
    raise ImportError(
        "pyarrow>=15.0 is required for Arrow C Stream ingestion "
        f"(RecordBatchReader.from_stream is unavailable in pyarrow {getattr(pa, '__version__', 'unknown')}); "
        "upgrade with `pip install 'pyarrow>=15.0'`"
    )


def to_arrow_table(
    path: str | os.PathLike[str],
    **kwargs: Any,
) -> Any:
    """Materialize a NetCDF stream into a ``pyarrow.Table`` via ``__arrow_c_stream__``."""
    pa = _require_pyarrow()
    stream = to_arrow_stream(path, **kwargs)
    try:
        reader = _record_batch_reader_from_stream(pa, stream)
        return reader.read_all()
    finally:
        stream.close()


def to_polars(
    path: str | os.PathLike[str],
    **kwargs: Any,
) -> Any:
    """Read a NetCDF file into a ``polars.DataFrame`` via Arrow C Stream PyCapsules."""
    pl = _require_polars()
    stream = to_arrow_stream(path, **kwargs)
    try:
        return pl.from_arrow(stream)
    finally:
        stream.close()


def _expand_paths(
    path_or_paths: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
) -> list[str]:
    if isinstance(path_or_paths, (str, os.PathLike)):
        raw = os.fspath(path_or_paths)
        if _glob.has_magic(raw):
            matched = sorted(_glob.glob(raw, recursive=True))
            if not matched:
                raise FileNotFoundError(f"no files matched pattern {raw!r}")
            return matched
        return [raw]
    out = [os.fspath(p) for p in path_or_paths]
    if not out:
        raise ValueError("paths must be non-empty")
    return out


def _register_duckdb_stream(conn: Any, name: str, path: str, kwargs: dict[str, Any]) -> None:
    stream = to_arrow_stream(path, **kwargs)
    try:
        conn.register(name, stream)
    finally:
        stream.close()


def register_duckdb(
    conn: Any,
    name: str,
    path_or_paths: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    **kwargs: Any,
) -> Any:
    """Register one or more NetCDF files in DuckDB for zero-copy SQL querying.

    Single files are registered directly through the Arrow C Stream interface;
    multiple files are registered as per-file relations combined via a SQL
    ``UNION ALL`` view named ``name``.
    """
    _require_duckdb()
    if not name or not name.replace("_", "").isalnum() or name[0].isdigit():
        raise ValueError(f"invalid DuckDB relation identifier: {name!r}")
    paths = _expand_paths(path_or_paths)
    if len(paths) == 1:
        _register_duckdb_stream(conn, name, paths[0], kwargs)
        return conn
    part_names: list[str] = []
    registered_parts: list[str] = []
    try:
        for idx, p in enumerate(paths):
            part_name = f"__nc_part_{name}_{idx}"
            _register_duckdb_stream(conn, part_name, p, kwargs)
            registered_parts.append(part_name)
            part_names.append(f'SELECT * FROM "{part_name}"')
        union_sql = " UNION ALL ".join(part_names)
        conn.execute(f'CREATE OR REPLACE TEMP VIEW "{name}" AS {union_sql}')
    except BaseException:
        for part_name in registered_parts:
            try:
                conn.unregister(part_name)
            except Exception:
                pass
        raise
    return conn


def to_parquet(
    path: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
    *,
    compression: str | None = "zstd",
    row_group_size: int | None = None,
    atomic: bool = True,
    **kwargs: Any,
) -> dict[str, Any]:
    """Stream a NetCDF file directly to Parquet (or GeoParquet) row-group by row-group.

    Never materializes the full table in memory. When ``atomic=True``, writes to
    a sibling temporary file, calls ``fsync``, and replaces ``output_path``
    atomically via ``os.replace``.
    """
    pa = _require_pyarrow()
    import pyarrow.parquet as pq

    out_path = os.fspath(output_path)
    parent_dir = os.path.dirname(os.path.abspath(out_path)) or "."
    os.makedirs(parent_dir, exist_ok=True)
    stream = to_arrow_stream(path, **kwargs)
    tmp_path: str | None = None
    writer: Any = None
    try:
        schema_meta = stream.schema_metadata
        geo_meta = _build_geoparquet_meta(schema_meta)
        reader = _record_batch_reader_from_stream(pa, stream)
        schema = reader.schema
        if geo_meta:
            merged = dict(schema.metadata or {})
            merged.update(geo_meta)
            schema = schema.with_metadata(merged)

        comp_arg = None if (compression is None or compression.lower() == "none") else compression
        target_path = out_path
        if atomic:
            fd, tmp_path = tempfile.mkstemp(prefix=".nc_parquet_", suffix=".tmp", dir=parent_dir)
            os.close(fd)
            target_path = tmp_path

        rows_written = 0
        row_groups = 0
        writer = pq.ParquetWriter(target_path, schema, compression=comp_arg)
        for batch in reader:
            if batch.num_rows == 0:
                continue
            writer.write_batch(batch, row_group_size=row_group_size)
            rows_written += batch.num_rows
            row_groups += 1
        writer.close()
        writer = None
        if atomic and tmp_path is not None:
            with open(tmp_path, "r+b") as fh:
                os.fsync(fh.fileno())
            os.replace(tmp_path, out_path)
            tmp_path = None
        stats = stream.pushdown_stats()
    except Exception:
        if writer is not None:
            try:
                writer.close()
            except Exception:
                pass
        if tmp_path is not None and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise
    finally:
        stream.close()
    bytes_written = os.path.getsize(out_path) if os.path.exists(out_path) else 0
    return {
        "output_path": out_path,
        "rows_written": rows_written,
        "row_groups": row_groups,
        "bytes_written": bytes_written,
        "geoparquet": bool(geo_meta),
        "mode": stats["mode"],
        "skipped_chunks": stats["skipped_chunks"],
        "read_chunks": stats["read_chunks"],
        "skipped_windows": stats["skipped_windows"],
        "read_windows": stats["read_windows"],
    }


__all__ = [
    "register_duckdb",
    "to_arrow_stream",
    "to_arrow_table",
    "to_parquet",
    "to_polars",
]
