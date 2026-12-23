"""Chunk-pruning sparse extraction of station series, trajectories, and regional masks.

``extract_points``, ``extract_trajectory`` and ``extract_mask`` read only the
physical HDF5 chunks that contain requested cells (see ``netcdf-ops``
``extract``), process one file at a time (bounded memory across multi-file
runs), and visit chunks in ascending file offset so rotational disks and tape
media stay sequential.

Every tunable lives in :class:`ExtractConfig`; ``None`` always means "use the
Rust default" so the Python layer never duplicates a hidden constant.
Coordinate arguments are interpreted in the units of the file coordinates
(for trajectories, ``time`` is the numeric value of the file's time axis, for
example days since the epoch declared by its ``units`` attribute).
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from typing import Any

__all__ = [
    "ExtractBatch",
    "ExtractConfig",
    "ExtractResult",
    "batch_columns",
    "extract_mask",
    "extract_points",
    "extract_trajectory",
    "iter_extract_mask",
    "iter_extract_points",
    "iter_extract_trajectory",
]

_LAT_KEYS = ("lat", "latitude", "y")
_LON_KEYS = ("lon", "longitude", "x")
_TIME_KEYS = ("time", "t")


@dataclass(frozen=True)
class ExtractConfig:
    """Typed extraction settings; ``None`` selects the Rust-side default."""

    method: str | None = None
    x_dim: str | None = None
    y_dim: str | None = None
    time_dim: str | None = None
    fixed_indices: Mapping[str, int] | None = None
    wrap_longitude: bool | None = None
    lon_wrap_period: float | None = None
    lon_wrap_max_gap_ratio: float | None = None
    nearest_tolerance: float | None = None
    time_tolerance: float | None = None
    out_of_bounds: str | None = None
    mask_reduce: str | None = None
    mask_default_fill: bool | None = None
    max_mem_bytes: int | float | str | None = None
    auto_stream: str | None = None
    offline_storage_policy: str | None = None
    storage_medium: str | None = None
    chunk_cache_bytes: int | None = None
    chunk_cache_slots: int | None = None
    collect_chunk_plan: bool | None = None
    profile_io: bool | None = None
    security: Any = None

    def replace(self, **changes: Any) -> ExtractConfig:
        """Return a copy with ``changes`` applied."""
        return replace(self, **changes)

    def to_mapping(self) -> dict[str, Any]:
        """Return the non-default settings as the mapping consumed by the Rust binding."""
        out: dict[str, Any] = {}
        for f in fields(self):
            if f.name == "security":
                continue
            val = getattr(self, f.name)
            if val is None:
                continue
            if f.name == "fixed_indices":
                val = {str(k): int(v) for k, v in dict(val).items()}
            elif f.name == "max_mem_bytes":
                from .budget import parse_memory_size_bytes

                val = parse_memory_size_bytes(val, name="max_mem_bytes")
            out[f.name] = val
        return out


@dataclass
class ExtractBatch:
    """Result of extracting one input file."""

    path: str
    kind: str
    values: Any
    times: Any
    time_units: str | None
    time_calendar: str | None
    handled: Any
    mask_cells: int
    report: dict[str, Any]
    query_index: Any = None


@dataclass
class ExtractResult:
    """Concatenated multi-file extraction result."""

    kind: str
    files: list[str]
    values: Any
    times: Any
    time_units: str | None
    time_calendar: str | None
    queries: dict[str, Any]
    reports: list[dict[str, Any]]
    mask_cells: int = 0
    batches: list[ExtractBatch] = field(default_factory=list, repr=False)

    def summary(self) -> dict[str, Any]:
        """Aggregate chunk-pruning and storage counters across all files."""

        def total(key: str) -> int:
            return sum(int(r[key]) for r in self.reports if r.get(key) is not None)

        io_reports = [r["io"] for r in self.reports if r.get("io")]
        return {
            "kind": self.kind,
            "files": len(self.files),
            "planned_chunks": total("planned_chunks"),
            "pruned_chunks": total("pruned_chunks"),
            "total_chunks": total("total_chunks"),
            "planned_stored_bytes": total("planned_stored_bytes"),
            "total_stored_bytes": total("total_stored_bytes"),
            "boxes_read": total("boxes_read"),
            "elements_read": total("elements_read"),
            "payload_bytes": sum(int(io["payload_bytes"]) for io in io_reports),
            "chunks_decoded": sum(int(io.get("chunks_decoded", 0)) for io in io_reports),
            "peak_buffer_bytes": max((int(r["peak_buffer_bytes"]) for r in self.reports), default=0),
        }

    def to_columns(self) -> dict[str, Any]:
        """Return the long-format table columns (NumPy arrays) for this result."""
        cols = _long_columns(self.kind, self.values, self.times, self.queries, query_offset=0)
        return cols

    def to_arrow(self) -> Any:
        """Return a ``pyarrow.Table`` (requires the optional ``pyarrow`` dependency)."""
        pa = _require_pyarrow()
        return pa.table(self.to_columns())

    def to_parquet(self, path: str | os.PathLike[str]) -> None:
        """Write the long-format table to Parquet (requires ``pyarrow``)."""
        _require_pyarrow()
        import pyarrow.parquet as pq

        pq.write_table(self.to_arrow(), os.fspath(path))


def _require_pyarrow() -> Any:
    try:
        import pyarrow as pa
    except ImportError as exc:  # pragma: no cover - exercised only without pyarrow
        raise ImportError(
            "Arrow/Parquet output requires the optional 'pyarrow' package "
            "(pip install 'netcdf-rust[arrow]')"
        ) from exc
    return pa


def _file_list(files: str | os.PathLike[str] | Sequence[str | os.PathLike[str]]) -> list[str]:
    if isinstance(files, (str, os.PathLike)):
        out = [os.fspath(files)]
    else:
        out = [os.fspath(f) for f in files]
    if not out:
        raise ValueError("files must contain at least one path")
    return out


def _f64_bytes(arr: Any) -> bytes:
    import numpy as np  # noqa: TID251

    return np.ascontiguousarray(arr, dtype="<f8").tobytes()


def _lookup(mapping: Mapping[str, Any], keys: Sequence[str], label: str) -> Any:
    for key in keys:
        if key in mapping:
            return mapping[key]
    raise ValueError(f"{label} requires one of the keys {list(keys)}")


def _coord_array(values: Any, label: str) -> Any:
    import numpy as np  # noqa: TID251

    arr = np.asarray(values)
    if arr.dtype.kind == "M":
        raise TypeError(
            f"{label} must be numeric in the file's coordinate units; convert datetimes first "
            "(for example with netcdfrust.date2num)"
        )
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim != 1:
        raise ValueError(f"{label} must be one-dimensional, got shape {out.shape}")
    return out


def _as_points(points: Any) -> tuple[Any, Any]:
    import numpy as np  # noqa: TID251

    if isinstance(points, Mapping):
        lat = _coord_array(_lookup(points, _LAT_KEYS, "points"), "points lat")
        lon = _coord_array(_lookup(points, _LON_KEYS, "points"), "points lon")
    else:
        arr = np.asarray(points, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError("points must be an (N, 2) array of (lat, lon) or a mapping with lat/lon")
        lat, lon = arr[:, 0], arr[:, 1]
    if lat.shape != lon.shape:
        raise ValueError("points lat and lon must have the same length")
    return lat, lon


def _as_track(track: Any) -> tuple[Any, Any, Any]:
    import numpy as np  # noqa: TID251

    if isinstance(track, Mapping):
        t = _coord_array(_lookup(track, _TIME_KEYS, "track"), "track time")
        lat = _coord_array(_lookup(track, _LAT_KEYS, "track"), "track lat")
        lon = _coord_array(_lookup(track, _LON_KEYS, "track"), "track lon")
    else:
        arr = np.asarray(track)
        if arr.ndim != 2 or arr.shape[1] != 3:
            raise ValueError("track must be an (N, 3) array of (time, lat, lon) or a mapping")
        t = _coord_array(arr[:, 0], "track time")
        lat = _coord_array(arr[:, 1], "track lat")
        lon = _coord_array(arr[:, 2], "track lon")
    if not (t.shape == lat.shape == lon.shape):
        raise ValueError("track time, lat and lon must have the same length")
    return t, lat, lon


def _resolve_config(
    config: ExtractConfig | Mapping[str, Any] | None,
    overrides: Mapping[str, Any],
) -> ExtractConfig:
    if config is None:
        cfg = ExtractConfig()
    elif isinstance(config, ExtractConfig):
        cfg = config
    else:
        cfg = ExtractConfig(**dict(config))
    live = {k: v for k, v in overrides.items() if v is not None}
    if live:
        cfg = cfg.replace(**live)
    if cfg.max_mem_bytes is None or cfg.offline_storage_policy is None:
        from .budget import get_resource_budget

        active = get_resource_budget()
        if active is not None:
            updates: dict[str, Any] = {}
            if cfg.max_mem_bytes is None and active.max_mem is not None:
                updates["max_mem_bytes"] = active.max_mem
            if (
                cfg.offline_storage_policy is None
                and active.policy is not None
                and active.policy.offline_storage_policy is not None
            ):
                updates["offline_storage_policy"] = active.policy.offline_storage_policy
            if updates:
                cfg = cfg.replace(**updates)
    if cfg.profile_io is None:
        from .ops import _active_trace_report

        if _active_trace_report() is not None:
            cfg = cfg.replace(profile_io=True)
    return cfg


def _record_trace(batch: ExtractBatch) -> None:
    from .ops import _active_trace_report

    active = _active_trace_report()
    if active is not None:
        active.add_profile({"json": json.dumps(batch.report)})


def _decode_batch(raw: Mapping[str, Any], path: str, kind: str) -> ExtractBatch:
    import numpy as np  # noqa: TID251

    n_time, n_query = int(raw["n_time"]), int(raw["n_query"])
    values = np.frombuffer(raw["values"], dtype="<f8").reshape(n_time, n_query).astype(np.float64)
    times = None
    if raw["times"] is not None:
        times = np.frombuffer(raw["times"], dtype="<f8").astype(np.float64)
    handled = None
    if raw["handled"] is not None:
        handled = np.frombuffer(raw["handled"], dtype=np.uint8).astype(bool)
    return ExtractBatch(
        path=path,
        kind=kind,
        values=values,
        times=times,
        time_units=raw["time_units"],
        time_calendar=raw["time_calendar"],
        handled=handled,
        mask_cells=int(raw["mask_cells"]),
        report=json.loads(raw["report_json"]),
    )


def iter_extract_points(
    files: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    *,
    var: str,
    points: Any,
    config: ExtractConfig | Mapping[str, Any] | None = None,
    method: str | None = None,
) -> Iterator[ExtractBatch]:
    """Yield one :class:`ExtractBatch` per file (``values`` shape ``(n_time, n_points)``)."""
    from ._netcdfrust_rs import extract_points_file

    cfg = _resolve_config(config, {"method": method})
    lat, lon = _as_points(points)
    mapping = cfg.to_mapping()
    for path in _file_list(files):
        raw = extract_points_file(
            path, var, _f64_bytes(lat), _f64_bytes(lon), config=mapping, security=cfg.security
        )
        batch = _decode_batch(raw, path, "points")
        _record_trace(batch)
        yield batch


def iter_extract_trajectory(
    files: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    *,
    var: str,
    track: Any,
    config: ExtractConfig | Mapping[str, Any] | None = None,
    method: str | None = None,
) -> Iterator[ExtractBatch]:
    """Yield one batch per file for the track vertices that file answers.

    Each batch carries ``query_index`` (global vertex indices) and ``values`` of shape ``(1, n_answered)``.
    Vertices already answered by an earlier file are not re-read, and iteration stops
    once every vertex is answered, so later files are never opened.
    """
    import numpy as np  # noqa: TID251

    from ._netcdfrust_rs import extract_trajectory_file

    cfg = _resolve_config(config, {"method": method})
    t, lat, lon = _as_track(track)
    mapping = cfg.to_mapping()
    claimed = np.zeros(t.shape[0], dtype=bool)
    for path in _file_list(files):
        pending = np.flatnonzero(~claimed)
        if pending.size == 0:
            break
        raw = extract_trajectory_file(
            path,
            var,
            _f64_bytes(t[pending]),
            _f64_bytes(lat[pending]),
            _f64_bytes(lon[pending]),
            config=mapping,
            security=cfg.security,
        )
        batch = _decode_batch(raw, path, "trajectory")
        _record_trace(batch)
        answered = batch.handled
        if answered is None or not answered.any():
            continue
        global_idx = pending[answered]
        claimed[global_idx] = True
        batch.values = batch.values[:, answered]
        batch.query_index = global_idx
        batch.handled = None
        yield batch


def iter_extract_mask(
    files: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    *,
    var: str,
    mask: Any,
    config: ExtractConfig | Mapping[str, Any] | None = None,
    reduce: str | None = None,
) -> Iterator[ExtractBatch]:
    """Yield one batch per file (``values`` shape ``(n_time, 1)``)."""
    import numpy as np  # noqa: TID251

    from ._netcdfrust_rs import extract_mask_file

    cfg = _resolve_config(config, {"mask_reduce": reduce})
    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError(f"mask must be a 2-D (y, x) array, got shape {arr.shape}")
    mask_bytes = np.ascontiguousarray(arr != 0, dtype=np.uint8).tobytes()
    mapping = cfg.to_mapping()
    for path in _file_list(files):
        raw = extract_mask_file(path, var, mask_bytes, config=mapping, security=cfg.security)
        batch = _decode_batch(raw, path, "mask")
        _record_trace(batch)
        yield batch


def _concat_times(batches: Sequence[ExtractBatch]) -> Any:
    import numpy as np  # noqa: TID251

    if not batches or any(b.times is None for b in batches):
        return None
    return np.concatenate([b.times for b in batches])


def _first(batches: Sequence[ExtractBatch], attr: str) -> Any:
    for b in batches:
        val = getattr(b, attr)
        if val is not None:
            return val
    return None


def extract_points(
    files: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    *,
    var: str,
    points: Any,
    method: str | None = None,
    config: ExtractConfig | Mapping[str, Any] | None = None,
) -> ExtractResult:
    """Extract full time series at ``points`` (``(N, 2)`` lat/lon pairs or a mapping).

    ``values`` has shape ``(total_time, N)``; ``method`` is ``"nearest"`` or ``"bilinear"``.
    """
    import numpy as np  # noqa: TID251

    lat, lon = _as_points(points)
    batches = list(iter_extract_points(files, var=var, points=points, config=config, method=method))
    return ExtractResult(
        kind="points",
        files=[b.path for b in batches],
        values=np.concatenate([b.values for b in batches], axis=0),
        times=_concat_times(batches),
        time_units=_first(batches, "time_units"),
        time_calendar=_first(batches, "time_calendar"),
        queries={"lat": lat, "lon": lon},
        reports=[b.report for b in batches],
        batches=batches,
    )


def extract_trajectory(
    files: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    *,
    var: str,
    track: Any,
    method: str | None = None,
    config: ExtractConfig | Mapping[str, Any] | None = None,
) -> ExtractResult:
    """Extract one value per ``(time, lat, lon)`` track vertex (``NaN`` when unanswered).

    ``values`` has shape ``(N,)``. Bilinear mode interpolates linearly in time as well.
    """
    import numpy as np  # noqa: TID251

    t, lat, lon = _as_track(track)
    batches = list(iter_extract_trajectory(files, var=var, track=track, config=config, method=method))
    values = np.full(t.shape[0], np.nan, dtype=np.float64)
    for b in batches:
        values[b.query_index] = b.values[0]
    return ExtractResult(
        kind="trajectory",
        files=[b.path for b in batches],
        values=values,
        times=None,
        time_units=_first(batches, "time_units"),
        time_calendar=_first(batches, "time_calendar"),
        queries={"time": t, "lat": lat, "lon": lon},
        reports=[b.report for b in batches],
        batches=batches,
    )


def extract_mask(
    files: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    *,
    var: str,
    mask: Any,
    reduce: str | None = None,
    config: ExtractConfig | Mapping[str, Any] | None = None,
) -> ExtractResult:
    """Reduce the cells selected by a 2-D ``(y, x)`` boolean ``mask`` at every time step.

    ``values`` has shape ``(total_time,)``; ``reduce`` is ``mean``, ``sum``, ``min`` or ``max``.
    """
    import numpy as np  # noqa: TID251

    batches = list(iter_extract_mask(files, var=var, mask=mask, config=config, reduce=reduce))
    return ExtractResult(
        kind="mask",
        files=[b.path for b in batches],
        values=np.concatenate([b.values[:, 0] for b in batches], axis=0),
        times=_concat_times(batches),
        time_units=_first(batches, "time_units"),
        time_calendar=_first(batches, "time_calendar"),
        queries={},
        reports=[b.report for b in batches],
        mask_cells=batches[0].mask_cells if batches else 0,
        batches=batches,
    )


def _long_columns(
    kind: str,
    values: Any,
    times: Any,
    queries: Mapping[str, Any],
    *,
    query_offset: int,
    query_index: Any = None,
) -> dict[str, Any]:
    """Build long-format columns for one batch or a full result."""
    import numpy as np  # noqa: TID251

    if kind == "points":
        n_time, n_query = values.shape
        cols: dict[str, Any] = {}
        if times is not None:
            cols["time"] = np.repeat(times, n_query)
        cols["point"] = np.tile(np.arange(query_offset, query_offset + n_query, dtype=np.int64), n_time)
        cols["lat"] = np.tile(queries["lat"], n_time)
        cols["lon"] = np.tile(queries["lon"], n_time)
        cols["value"] = values.reshape(-1)
        return cols
    if kind == "trajectory":
        idx = np.arange(values.shape[-1], dtype=np.int64) if query_index is None else query_index
        flat = values.reshape(-1)
        return {
            "vertex": np.asarray(idx, dtype=np.int64),
            "time": queries["time"][idx],
            "lat": queries["lat"][idx],
            "lon": queries["lon"][idx],
            "value": flat,
        }
    cols = {}
    if times is not None:
        cols["time"] = np.asarray(times)
    cols["value"] = values.reshape(-1)
    return cols


def batch_columns(batch: ExtractBatch, queries: Mapping[str, Any], *, query_offset: int = 0) -> dict[str, Any]:
    """Long-format columns for a single streamed batch."""
    return _long_columns(
        batch.kind,
        batch.values,
        batch.times,
        queries,
        query_offset=query_offset,
        query_index=batch.query_index,
    )
