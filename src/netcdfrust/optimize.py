"""Typed Python front-end for the ``netcdfx optimize`` advisor and verified repacker."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any

_BYTES_PER_MIB = 1024 * 1024


@dataclass(frozen=True)
class OptimizeConfig:
    """Advisor configuration; ``None`` keeps the Rust :class:`OptimizeConfig` default.

    Every tunable lives here (or in the Rust defaults echoed by :func:`optimize_defaults`);
    nothing is hard-coded in the advisor. Lossy quantization is never implied: ``quantize``
    must be set explicitly (``"bitround:N"`` or ``"granular:N"``).
    """

    access: str | None = None
    target_chunk_bytes: int | None = None
    sample_budget_bytes: int | None = None
    codecs: Sequence[str] | None = None
    quantize: str | None = None
    variables: Sequence[str] | None = None
    time_dim: str | None = None
    probe_repeats: int | None = None
    measure_latency: bool | None = None
    min_variable_bytes: int | None = None
    include_current_layout: bool | None = None
    convert_classic_to_nc4: bool | None = None
    verify_roundtrip: bool | None = None
    verify_slab_bytes: int | None = None
    max_mem_bytes: int | None = None
    temp_dir: str | os.PathLike[str] | None = None
    append_history: bool | None = None
    history_entry: str | None = None
    jobs: int | None = None

    def to_mapping(self) -> dict[str, Any]:
        """Return the non-default fields as a plain mapping for the Rust binding."""
        out: dict[str, Any] = {}
        for fld in fields(self):
            value = getattr(self, fld.name)
            if value is None:
                continue
            if fld.name in ("codecs", "variables"):
                value = [str(v) for v in value]
            elif fld.name == "temp_dir":
                value = os.fspath(value)
            out[fld.name] = value
        return out

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> OptimizeConfig:
        """Build a config from a mapping, rejecting unknown keys."""
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(mapping) - known)
        if unknown:
            raise ValueError(f"unknown optimize config key(s): {', '.join(unknown)}")
        return cls(**dict(mapping))

    def replace(self, **changes: Any) -> OptimizeConfig:
        """Return a copy with ``changes`` applied."""
        merged = {f.name: getattr(self, f.name) for f in fields(self)}
        merged.update(changes)
        return OptimizeConfig.from_mapping(merged)


def optimize_defaults() -> dict[str, Any]:
    """Return the Rust defaults of every advisor tunable."""
    from ._netcdfrust_rs import optimize_defaults as rs_optimize_defaults

    return dict(rs_optimize_defaults())


def optimize_netcdf(
    path: str | os.PathLike[str],
    *,
    output: str | os.PathLike[str] | None = None,
    config: OptimizeConfig | Mapping[str, Any] | None = None,
    target_chunk_mb: float | None = None,
    security: Any = None,
    **overrides: Any,
) -> dict[str, Any]:
    """Benchmark candidate chunk/codec layouts and optionally repack with the winner.

    The advisor samples each eligible numeric variable, benchmarks layouts and codec presets
    in memory, and ranks them deterministically (analytic chunk amplification for the
    configured access pattern, then compressed size). With ``output`` set, every variable is
    rewritten with its top-ranked layout and codec; lossless runs (``quantize`` unset) are
    verified bit for bit unless ``verify_roundtrip=False``.

    Args:
        path: Input NetCDF file.
        output: Optional repacked output path (must differ from ``path``).
        config: :class:`OptimizeConfig` or mapping of tunables.
        target_chunk_mb: Convenience for ``target_chunk_bytes`` (MiB).
        security: Optional security limits forwarded to the readers.
        **overrides: Individual :class:`OptimizeConfig` fields.

    Returns:
        The JSON-decoded advisor report.
    """
    from ._netcdfrust_rs import optimize_netcdf_file

    if config is None:
        cfg = OptimizeConfig()
    elif isinstance(config, OptimizeConfig):
        cfg = config
    else:
        cfg = OptimizeConfig.from_mapping(config)
    changes = dict(overrides)
    if target_chunk_mb is not None:
        if target_chunk_mb <= 0:
            raise ValueError("target_chunk_mb must be positive")
        changes["target_chunk_bytes"] = int(target_chunk_mb * _BYTES_PER_MIB)
    if changes:
        cfg = cfg.replace(**changes)
    raw = optimize_netcdf_file(
        os.fspath(path),
        output=os.fspath(output) if output is not None else None,
        config=cfg.to_mapping(),
        security=security,
    )
    parsed = json.loads(raw["json"])
    if not isinstance(parsed, dict):
        raise RuntimeError("optimize report is not a JSON object")
    return parsed
