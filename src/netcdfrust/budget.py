"""Thread- and async-safe ``contextvars``-backed resource budget scoping.

This module uses only the Python standard library so importing it never triggers
NumPy, xarray, dask, pandas, or native extension imports.
"""

from __future__ import annotations

from collections.abc import Mapping
import contextvars
from dataclasses import dataclass, fields
import math
import numbers
import os
import re
from typing import Any, Literal

AutoStreamLiteral = Literal["auto", "always", "never"]
OfflineStorageLiteral = Literal["sequential", "warn_sequential", "fail_fast"]

_ACTIVE_RESOURCE_BUDGET: contextvars.ContextVar[ResourceBudget | None] = contextvars.ContextVar(
    "netcdfrust_active_resource_budget", default=None
)

_THREAD_ENV_NAMES: tuple[str, ...] = ("NETCDFRUST_NUM_THREADS", "SKYBORN_NUM_THREADS")
_MAX_MEM_ENV_NAME = "NETCDFRUST_MAX_MEM_BYTES"
_AUTO_STREAM_ENV_NAME = "NETCDFRUST_AUTO_STREAM"

_SIZE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([a-zA-Z]*)\s*$")
_UNIT_MULTIPLIERS: dict[str, int] = {
    "": 1,
    "b": 1,
    "k": 1024,
    "kb": 1024,
    "kib": 1024,
    "m": 1024**2,
    "mb": 1024**2,
    "mib": 1024**2,
    "g": 1024**3,
    "gb": 1024**3,
    "gib": 1024**3,
    "t": 1024**4,
    "tb": 1024**4,
    "tib": 1024**4,
}

_RATIO_FIELDS: tuple[str, ...] = (
    "node_headroom_ratio",
    "auto_budget_ratio",
    "high_watermark_ratio",
    "spike_budget_ratio",
    "coalesce_ratio",
    "grow_ratio",
    "open_read_fraction",
    "open_chunk_fraction",
    "open_header_fraction",
)
_BYTES_FIELDS: frozenset[str] = frozenset(
    {
        "low_ram_ceiling_bytes",
        "ultra_low_ram_ceiling_bytes",
        "worker_min_budget_bytes",
        "auto_floor_bytes",
        "knee_cap_bytes",
        "knee_cap_per_cpu_bytes",
        "knee_cap_min_bytes",
        "knee_cap_max_bytes",
        "mf_target_chunk_bytes",
        "default_write_batch_bytes",
        "default_io_prefetch_bytes",
    }
)
_INT_FIELDS: frozenset[str] = frozenset(
    {
        "default_scan_io_workers",
        "default_max_open_files",
        "nofile_headroom_divisor",
        "default_io_concurrency",
        "rotational_io_concurrency",
        "tape_io_concurrency",
        "network_io_concurrency",
    }
)
_BOOL_FIELDS: frozenset[str] = frozenset({"auto_detect_storage_io"})
_OFFLINE_POLICY_VALUES: frozenset[str] = frozenset({"sequential", "warn_sequential", "fail_fast"})


def _parse_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or int(value) <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _parse_nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or int(value) < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return int(value)


def _parse_unit_ratio(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    ratio = float(value)
    if not math.isfinite(ratio) or ratio <= 0.0 or ratio > 1.0:
        raise ValueError(f"{name} must lie in (0.0, 1.0], got {ratio}")
    return ratio


def parse_memory_size_bytes(value: int | float | str, *, name: str = "max_mem") -> int:
    """Parse a positive byte budget from an integer, float, or IEC size string."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer, float, or size string, got {value!r}")
    if isinstance(value, numbers.Integral):
        out = int(value)
        if out <= 0:
            raise ValueError(f"{name} must be positive, got {value!r}")
        return out
    if isinstance(value, numbers.Real):
        fval = float(value)
        if not math.isfinite(fval) or fval < 1.0:
            raise ValueError(f"{name} must be finite and >= 1, got {value!r}")
        return int(math.floor(fval))
    if isinstance(value, str):
        match = _SIZE_RE.match(value)
        if match is None:
            raise ValueError(f"{name} has invalid memory size syntax: {value!r}")
        num_str, unit_raw = match.groups()
        mult = _UNIT_MULTIPLIERS.get(unit_raw.lower())
        if mult is None:
            raise ValueError(f"{name} has unsupported memory unit: {unit_raw!r}")
        if "." in num_str:
            fval = float(num_str)
            if not math.isfinite(fval) or fval <= 0.0:
                raise ValueError(f"{name} must be positive, got {value!r}")
            out = int(math.floor(fval * mult))
        else:
            out = int(num_str) * mult
        if out <= 0:
            raise ValueError(f"{name} must be positive, got {value!r}")
        return out
    raise TypeError(f"{name} must be int, float, or str, got {type(value).__name__!r}")


def parse_auto_stream(value: str | bool, *, name: str = "auto_stream") -> AutoStreamLiteral:
    """Normalize ``auto_stream`` (``'auto'``, ``'always'``, ``'never'``, or ``bool``)."""
    if isinstance(value, bool):
        return "always" if value else "never"
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in {"auto", "always", "never"}:
            return norm  # type: ignore[return-value]
    raise ValueError(f"{name} must be 'auto', 'always', 'never', or bool; got {value!r}")


def parse_offline_storage_policy(
    value: str, *, name: str = "PlannerPolicy.offline_storage_policy"
) -> OfflineStorageLiteral:
    """Normalize ``offline_storage_policy`` (``'sequential'``, ``'warn_sequential'``, ``'fail_fast'``)."""
    if isinstance(value, str):
        norm = value.strip().lower().replace("-", "_")
        if norm in _OFFLINE_POLICY_VALUES:
            return norm  # type: ignore[return-value]
    raise ValueError(
        f"{name} must be 'sequential', 'warn_sequential', or 'fail_fast'; got {value!r}"
    )


def _read_env_positive_int(env_names: tuple[str, ...]) -> int | None:
    for env_name in env_names:
        raw = os.environ.get(env_name)
        if raw is None:
            continue
        trimmed = raw.strip()
        if not trimmed:
            continue
        try:
            parsed = int(trimmed)
        except ValueError as exc:
            raise ValueError(f"{env_name} must be a positive integer, got {trimmed!r}") from exc
        if parsed <= 0:
            raise ValueError(f"{env_name} must be a positive integer, got {trimmed!r}")
        return parsed
    return None


@dataclass(frozen=True, slots=True)
class PlannerPolicy:
    """Tunable ratios and byte ceilings mirroring ``netcdf_planner::PlannerPolicy``."""

    node_headroom_ratio: float = 0.70
    auto_budget_ratio: float = 0.50
    high_watermark_ratio: float = 0.80
    spike_multiplier: float = 2.0
    spike_budget_ratio: float = 0.45
    coalesce_ratio: float = 0.25
    grow_ratio: float = 0.35
    low_ram_ceiling_bytes: int = 32 * 1024**3
    ultra_low_ram_ceiling_bytes: int = 4 * 1024**3
    worker_min_budget_bytes: int = 64 * 1024**2
    auto_floor_bytes: int = 16 * 1024**2
    knee_cap_bytes: int | None = None
    knee_cap_per_cpu_bytes: int = 8 * 1024**2
    knee_cap_min_bytes: int = 64 * 1024**2
    knee_cap_max_bytes: int = 256 * 1024**2
    open_read_fraction: float = 0.50
    open_chunk_fraction: float = 0.25
    open_header_fraction: float = 0.125
    default_scan_io_workers: int = 8
    default_max_open_files: int = 256
    nofile_headroom_divisor: int = 2
    mf_target_chunk_bytes: int = 16 * 1024**2
    default_write_batch_bytes: int = 32 * 1024**2
    default_io_concurrency: int | None = None
    rotational_io_concurrency: int = 1
    tape_io_concurrency: int = 1
    network_io_concurrency: int | None = None
    default_io_prefetch_bytes: int = 64 * 1024**2
    auto_detect_storage_io: bool = True
    offline_storage_policy: OfflineStorageLiteral = "sequential"

    def __post_init__(self) -> None:
        for field_name in _RATIO_FIELDS:
            _parse_unit_ratio(getattr(self, field_name), f"PlannerPolicy.{field_name}")
        if isinstance(self.spike_multiplier, bool) or not isinstance(self.spike_multiplier, numbers.Real):
            raise ValueError(
                f"PlannerPolicy.spike_multiplier must be a real number, got {self.spike_multiplier!r}"
            )
        sm = float(self.spike_multiplier)
        if not math.isfinite(sm) or sm <= 0.0:
            raise ValueError(f"PlannerPolicy.spike_multiplier must be finite and > 0.0, got {sm}")
        _parse_nonneg_int(self.low_ram_ceiling_bytes, "PlannerPolicy.low_ram_ceiling_bytes")
        _parse_nonneg_int(self.ultra_low_ram_ceiling_bytes, "PlannerPolicy.ultra_low_ram_ceiling_bytes")
        _parse_nonneg_int(self.auto_floor_bytes, "PlannerPolicy.auto_floor_bytes")
        for field_name in (
            "worker_min_budget_bytes",
            "knee_cap_per_cpu_bytes",
            "knee_cap_min_bytes",
            "default_scan_io_workers",
            "default_max_open_files",
            "nofile_headroom_divisor",
            "mf_target_chunk_bytes",
            "default_write_batch_bytes",
            "rotational_io_concurrency",
            "tape_io_concurrency",
            "default_io_prefetch_bytes",
        ):
            _parse_positive_int(getattr(self, field_name), f"PlannerPolicy.{field_name}")
        for opt_field in ("default_io_concurrency", "network_io_concurrency"):
            opt_val = getattr(self, opt_field)
            if opt_val is not None:
                _parse_positive_int(opt_val, f"PlannerPolicy.{opt_field}")
        if not isinstance(self.auto_detect_storage_io, bool):
            raise ValueError(
                f"PlannerPolicy.auto_detect_storage_io must be a bool, got {self.auto_detect_storage_io!r}"
            )
        object.__setattr__(
            self,
            "offline_storage_policy",
            parse_offline_storage_policy(
                self.offline_storage_policy,
                name="PlannerPolicy.offline_storage_policy",
            ),
        )
        _parse_positive_int(self.knee_cap_max_bytes, "PlannerPolicy.knee_cap_max_bytes")
        if self.knee_cap_bytes is not None:
            _parse_positive_int(self.knee_cap_bytes, "PlannerPolicy.knee_cap_bytes")
        if self.knee_cap_max_bytes < self.knee_cap_min_bytes:
            raise ValueError(
                f"PlannerPolicy.knee_cap_max_bytes ({self.knee_cap_max_bytes}) must be >= "
                f"knee_cap_min_bytes ({self.knee_cap_min_bytes})"
            )

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dict matching ``netcdf_planner::PlannerPolicy`` fields."""
        return {f.name: getattr(self, f.name) for f in fields(self)}


_DEFAULT_PLANNER_POLICY = PlannerPolicy()
_PLANNER_POLICY_FIELD_NAMES = frozenset(f.name for f in fields(PlannerPolicy))


def coerce_planner_policy(
    policy: PlannerPolicy | Mapping[str, Any] | str | None,
) -> PlannerPolicy | None:
    """Normalize ``policy`` (``None``, ``'auto'``, mapping, or :class:`PlannerPolicy`)."""
    if policy is None:
        return None
    if isinstance(policy, PlannerPolicy):
        return policy
    if isinstance(policy, str):
        if policy.strip().lower() == "auto":
            return _DEFAULT_PLANNER_POLICY
        raise ValueError(f"policy string must be 'auto', got {policy!r}")
    if isinstance(policy, Mapping):
        resolved: dict[str, Any] = {}
        for key, raw_val in policy.items():
            if key not in _PLANNER_POLICY_FIELD_NAMES:
                raise ValueError(f"Unknown PlannerPolicy field: {key!r}")
            if raw_val is None or (isinstance(raw_val, str) and raw_val.strip().lower() == "auto"):
                resolved[key] = getattr(_DEFAULT_PLANNER_POLICY, key)
            elif key in _BYTES_FIELDS:
                resolved[key] = parse_memory_size_bytes(raw_val, name=f"PlannerPolicy.{key}")
            elif key in _INT_FIELDS:
                resolved[key] = _parse_positive_int(raw_val, f"PlannerPolicy.{key}")
            elif key in _BOOL_FIELDS:
                if not isinstance(raw_val, bool):
                    raise ValueError(f"PlannerPolicy.{key} must be a bool, got {raw_val!r}")
                resolved[key] = raw_val
            elif key == "offline_storage_policy":
                resolved[key] = parse_offline_storage_policy(
                    raw_val, name="PlannerPolicy.offline_storage_policy"
                )
            else:
                if isinstance(raw_val, bool) or not isinstance(raw_val, numbers.Real):
                    raise ValueError(f"PlannerPolicy.{key} must be a real number, got {raw_val!r}")
                resolved[key] = float(raw_val)
        return PlannerPolicy(**resolved)
    raise TypeError(
        f"policy must be a PlannerPolicy, Mapping, 'auto', or None; got {type(policy).__name__!r}"
    )


@dataclass(frozen=True, slots=True)
class ResourceBudget:
    """Resolved overrides active inside ``with resource_budget(...):``."""

    max_mem: int | None = None
    num_threads: int | None = None
    auto_stream: AutoStreamLiteral | None = None
    num_workers: int | None = None
    shared_mmap_bytes: int | None = None
    extra_private_bytes: int | None = None
    clamp_low_ram: bool | None = None
    prefer_physical_cores: bool | None = None
    prefetch_buffers: int | None = None
    io_concurrency: int | None = None
    io_prefetch_bytes: int | None = None
    shared_chunk_cache_bytes: int | None = None
    cooperative_ledger: bool | str | os.PathLike[str] | None = None
    policy: PlannerPolicy | None = None

    def __post_init__(self) -> None:
        if self.max_mem is not None:
            object.__setattr__(self, "max_mem", parse_memory_size_bytes(self.max_mem, name="max_mem"))
        if self.num_threads is not None:
            object.__setattr__(self, "num_threads", _parse_positive_int(self.num_threads, "num_threads"))
        if self.auto_stream is not None:
            object.__setattr__(
                self, "auto_stream", parse_auto_stream(self.auto_stream, name="auto_stream")
            )
        if self.num_workers is not None:
            object.__setattr__(self, "num_workers", _parse_positive_int(self.num_workers, "num_workers"))
        if self.shared_mmap_bytes is not None:
            object.__setattr__(
                self,
                "shared_mmap_bytes",
                _parse_nonneg_int(self.shared_mmap_bytes, "shared_mmap_bytes"),
            )
        if self.extra_private_bytes is not None:
            object.__setattr__(
                self,
                "extra_private_bytes",
                _parse_nonneg_int(self.extra_private_bytes, "extra_private_bytes"),
            )
        if self.prefetch_buffers is not None:
            object.__setattr__(
                self,
                "prefetch_buffers",
                _parse_positive_int(self.prefetch_buffers, "prefetch_buffers"),
            )
        if self.io_concurrency is not None:
            object.__setattr__(
                self,
                "io_concurrency",
                _parse_positive_int(self.io_concurrency, "io_concurrency"),
            )
        if self.io_prefetch_bytes is not None:
            object.__setattr__(
                self,
                "io_prefetch_bytes",
                parse_memory_size_bytes(self.io_prefetch_bytes, name="io_prefetch_bytes"),
            )
        if self.shared_chunk_cache_bytes is not None:
            val = self.shared_chunk_cache_bytes
            parsed_sc = (
                0
                if (isinstance(val, numbers.Integral) and not isinstance(val, bool) and int(val) == 0)
                else parse_memory_size_bytes(val, name="shared_chunk_cache_bytes")
            )
            object.__setattr__(self, "shared_chunk_cache_bytes", parsed_sc)


def get_active_resource_budget() -> ResourceBudget | None:
    """Return the currently active :class:`ResourceBudget`, or ``None``."""
    return _ACTIVE_RESOURCE_BUDGET.get()


def get_resource_budget() -> ResourceBudget | None:
    """Return the currently active :class:`ResourceBudget`, or ``None``."""
    return _ACTIVE_RESOURCE_BUDGET.get()


def resolve_budget_value(
    explicit: Any,
    budget: ResourceBudget | None,
    attr: str,
    default: Any = None,
    *,
    is_default: bool = False,
) -> Any:
    """Resolve an option with ``explicit > active ResourceBudget > default`` precedence."""
    if not is_default and explicit is not None:
        return explicit
    if budget is not None:
        bval = getattr(budget, attr, None)
        if bval is not None:
            return bval
    return explicit if (is_default and explicit is not None) else default


def _extract_budget_mapping(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, ResourceBudget):
        return {f.name: getattr(obj, f.name) for f in fields(obj) if getattr(obj, f.name) is not None}
    getter = obj.get if isinstance(obj, Mapping) else lambda k: getattr(obj, k, None)
    out: dict[str, Any] = {}
    raw_max_mem = getter("max_mem")
    raw_budget_bytes = getter("budget_bytes")
    if raw_max_mem is not None:
        out["max_mem"] = parse_memory_size_bytes(raw_max_mem, name="max_mem")
    elif raw_budget_bytes is not None:
        out["max_mem"] = _parse_positive_int(raw_budget_bytes, "budget_bytes")
    for tkey in ("num_threads", "threads_per_worker", "max_threads", "rayon_threads_per_worker"):
        tval = getter(tkey)
        if tval is not None:
            out["num_threads"] = _parse_positive_int(tval, "num_threads")
            break
    raw_auto_stream = getter("auto_stream")
    if raw_auto_stream is not None:
        out["auto_stream"] = parse_auto_stream(raw_auto_stream, name="auto_stream")
    for ikey in ("num_workers", "prefetch_buffers", "io_concurrency"):
        ival = getter(ikey)
        if ival is not None:
            out[ikey] = _parse_positive_int(ival, ikey)
    raw_io_prefetch = getter("io_prefetch_bytes")
    if raw_io_prefetch is not None:
        out["io_prefetch_bytes"] = parse_memory_size_bytes(
            raw_io_prefetch, name="io_prefetch_bytes"
        )
    raw_shared_cache = getter("shared_chunk_cache_bytes")
    if raw_shared_cache is not None:
        out["shared_chunk_cache_bytes"] = (
            0
            if (
                isinstance(raw_shared_cache, numbers.Integral)
                and not isinstance(raw_shared_cache, bool)
                and int(raw_shared_cache) == 0
            )
            else parse_memory_size_bytes(raw_shared_cache, name="shared_chunk_cache_bytes")
        )
    for nkey in ("shared_mmap_bytes", "extra_private_bytes"):
        nval = getter(nkey)
        if nval is not None:
            out[nkey] = _parse_nonneg_int(nval, nkey)
    for bkey in ("clamp_low_ram", "prefer_physical_cores"):
        bval = getter(bkey)
        if bval is not None:
            out[bkey] = bool(bval)
    if getter("cooperative_ledger") is not None:
        out["cooperative_ledger"] = getter("cooperative_ledger")
    if getter("policy") is not None:
        out["policy"] = coerce_planner_policy(getter("policy"))
    return out


class resource_budget:
    """Nestable ``contextvars`` context manager for scoped resource budgets.

    Precedence:
    ``explicit per-call arg > active resource_budget > env vars > auto-planner``.
    """

    __slots__ = ("_stack", "budget")

    def __init__(
        self,
        plan_or_budget: ResourceBudget | Mapping[str, Any] | Any | None = None,
        *,
        max_mem: int | float | str | None = None,
        num_threads: int | None = None,
        threads_per_worker: int | None = None,
        auto_stream: AutoStreamLiteral | bool | None = None,
        num_workers: int | None = None,
        shared_mmap_bytes: int | None = None,
        extra_private_bytes: int | None = None,
        clamp_low_ram: bool | None = None,
        prefer_physical_cores: bool | None = None,
        prefetch_buffers: int | None = None,
        io_concurrency: int | None = None,
        io_prefetch_bytes: int | float | str | None = None,
        shared_chunk_cache_bytes: int | float | str | None = None,
        cooperative_ledger: bool | str | os.PathLike[str] | None = None,
        policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
    ) -> None:
        parent = get_active_resource_budget()
        merged: dict[str, Any] = _extract_budget_mapping(parent)
        merged.update(_extract_budget_mapping(plan_or_budget))

        if num_threads is not None and threads_per_worker is not None:
            parsed_nt = _parse_positive_int(num_threads, "num_threads")
            parsed_tpw = _parse_positive_int(threads_per_worker, "threads_per_worker")
            if parsed_nt != parsed_tpw:
                raise ValueError(
                    f"Conflicting num_threads ({parsed_nt}) and threads_per_worker ({parsed_tpw})"
                )
            eff_threads: int | None = parsed_nt
        elif num_threads is not None:
            eff_threads = _parse_positive_int(num_threads, "num_threads")
        elif threads_per_worker is not None:
            eff_threads = _parse_positive_int(threads_per_worker, "threads_per_worker")
        else:
            eff_threads = None

        overrides: dict[str, Any] = {
            "max_mem": parse_memory_size_bytes(max_mem, name="max_mem") if max_mem is not None else None,
            "num_threads": eff_threads,
            "auto_stream": parse_auto_stream(auto_stream, name="auto_stream")
            if auto_stream is not None
            else None,
            "num_workers": _parse_positive_int(num_workers, "num_workers")
            if num_workers is not None
            else None,
            "shared_mmap_bytes": _parse_nonneg_int(shared_mmap_bytes, "shared_mmap_bytes")
            if shared_mmap_bytes is not None
            else None,
            "extra_private_bytes": _parse_nonneg_int(extra_private_bytes, "extra_private_bytes")
            if extra_private_bytes is not None
            else None,
            "clamp_low_ram": bool(clamp_low_ram) if clamp_low_ram is not None else None,
            "prefer_physical_cores": bool(prefer_physical_cores)
            if prefer_physical_cores is not None
            else None,
            "prefetch_buffers": _parse_positive_int(prefetch_buffers, "prefetch_buffers")
            if prefetch_buffers is not None
            else None,
            "io_concurrency": _parse_positive_int(io_concurrency, "io_concurrency")
            if io_concurrency is not None
            else None,
            "io_prefetch_bytes": parse_memory_size_bytes(
                io_prefetch_bytes, name="io_prefetch_bytes"
            )
            if io_prefetch_bytes is not None
            else None,
            "shared_chunk_cache_bytes": (
                0
                if (
                    isinstance(shared_chunk_cache_bytes, numbers.Integral)
                    and not isinstance(shared_chunk_cache_bytes, bool)
                    and int(shared_chunk_cache_bytes) == 0
                )
                else parse_memory_size_bytes(
                    shared_chunk_cache_bytes, name="shared_chunk_cache_bytes"
                )
            )
            if shared_chunk_cache_bytes is not None
            else None,
            "cooperative_ledger": cooperative_ledger,
            "policy": coerce_planner_policy(policy) if policy is not None else None,
        }
        for key, val in overrides.items():
            if val is not None:
                merged[key] = val

        self.budget = ResourceBudget(**merged)
        self._stack: list[
            tuple[contextvars.Token[ResourceBudget | None], bool, int | None, int | None]
        ] = []

    def _effective_shared_cache_limit(self) -> int | None:
        if self.budget.shared_chunk_cache_bytes is not None:
            return self.budget.shared_chunk_cache_bytes
        if self.budget.max_mem is not None:
            pol = self.budget.policy if self.budget.policy is not None else _DEFAULT_PLANNER_POLICY
            return min(self.budget.max_mem, max(0, int(self.budget.max_mem * pol.open_chunk_fraction)))
        return None

    def __enter__(self) -> ResourceBudget:
        token = _ACTIVE_RESOURCE_BUDGET.set(self.budget)
        rust_touched = False
        rust_prev: int | None = None
        shared_cache_token: int | None = None
        try:
            if self.budget.num_threads is not None:
                from ._netcdfrust_rs import set_scoped_threads

                rust_prev = set_scoped_threads(self.budget.num_threads)
                rust_touched = True
            shared_limit = self._effective_shared_cache_limit()
            if shared_limit is not None:
                from ._netcdfrust_rs import push_shared_chunk_cache_budget

                shared_cache_token = push_shared_chunk_cache_budget(shared_limit)
        except BaseException:
            if shared_cache_token is not None:
                from ._netcdfrust_rs import pop_shared_chunk_cache_budget

                pop_shared_chunk_cache_budget(shared_cache_token)
            if rust_touched:
                from ._netcdfrust_rs import set_scoped_threads

                set_scoped_threads(rust_prev)
            _ACTIVE_RESOURCE_BUDGET.reset(token)
            raise
        self._stack.append((token, rust_touched, rust_prev, shared_cache_token))
        return self.budget

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if not self._stack:
            return
        token, rust_touched, rust_prev, shared_cache_token = self._stack.pop()
        try:
            if shared_cache_token is not None:
                from ._netcdfrust_rs import pop_shared_chunk_cache_budget

                pop_shared_chunk_cache_budget(shared_cache_token)
        finally:
            try:
                if rust_touched:
                    from ._netcdfrust_rs import set_scoped_threads

                    set_scoped_threads(rust_prev)
            finally:
                _ACTIVE_RESOURCE_BUDGET.reset(token)


class scoped_threads:
    """Convenience nestable context manager setting only ``num_threads``."""

    __slots__ = ("_inner",)

    def __init__(self, num_threads: int | None = None) -> None:
        self._inner = resource_budget(num_threads=num_threads) if num_threads is not None else None

    def __enter__(self) -> int | None:
        if self._inner is not None:
            self._inner.__enter__()
        return active_num_threads()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._inner is not None:
            self._inner.__exit__(exc_type, exc, tb)


def set_num_threads(n: int | None) -> int | None:
    """Set or clear the calling thread's scoped Rayon thread count override."""
    parsed = _parse_positive_int(n, "num_threads") if n is not None else None
    from ._netcdfrust_rs import set_scoped_threads

    return set_scoped_threads(parsed)


def get_num_threads() -> int | None:
    """Return the effective thread count override (active budget > scoped > env > ``None``)."""
    budget = get_resource_budget()
    if budget is not None and budget.num_threads is not None:
        return budget.num_threads
    from ._netcdfrust_rs import current_scoped_threads

    scoped = current_scoped_threads()
    if scoped is not None:
        return scoped
    return _read_env_positive_int(_THREAD_ENV_NAMES)


def active_num_threads(num_threads: int | None = None) -> int | None:
    """Resolve effective thread count: explicit > active budget > scoped > env > ``None``."""
    if num_threads is not None:
        return _parse_positive_int(num_threads, "num_threads")
    return get_num_threads()


def active_max_mem(max_mem: int | float | str | None = None) -> int | None:
    """Resolve effective memory ceiling in bytes: explicit > active budget > env > ``None``."""
    if max_mem is not None:
        return parse_memory_size_bytes(max_mem, name="max_mem")
    budget = get_active_resource_budget()
    if budget is not None and budget.max_mem is not None:
        return budget.max_mem
    raw = os.environ.get(_MAX_MEM_ENV_NAME)
    if raw is None or not raw.strip():
        return None
    return parse_memory_size_bytes(raw, name=_MAX_MEM_ENV_NAME)


def active_auto_stream(auto_stream: AutoStreamLiteral | bool | None = None) -> AutoStreamLiteral:
    """Resolve effective streaming mode: explicit > active budget > env > ``'auto'``."""
    if auto_stream is not None:
        return parse_auto_stream(auto_stream, name="auto_stream")
    budget = get_active_resource_budget()
    if budget is not None and budget.auto_stream is not None:
        return budget.auto_stream
    raw = os.environ.get(_AUTO_STREAM_ENV_NAME)
    if raw is None or not raw.strip():
        return "auto"
    return parse_auto_stream(raw, name=_AUTO_STREAM_ENV_NAME)


def shared_chunk_cache_stats() -> dict[str, Any]:
    """Return hit/miss/eviction telemetry for the process-level ``SharedChunkCache``."""
    from ._netcdfrust_rs import shared_chunk_cache_stats as _rs_stats

    return _rs_stats()


def shared_chunk_cache_config() -> dict[str, Any]:
    """Return active configuration for the process-level ``SharedChunkCache``."""
    from ._netcdfrust_rs import shared_chunk_cache_config as _rs_config

    return _rs_config()


def configure_shared_chunk_cache(
    *,
    max_bytes: int | float | str | None = None,
    max_slots: int | None = None,
    preemption: float | None = None,
) -> dict[str, Any]:
    """Configure capacity and preemption for the process-level ``SharedChunkCache``.

    Pass ``max_bytes=0`` to disable cross-handle chunk caching. Accepts IEC byte
    strings such as ``"128MiB"`` or integer byte counts.
    """
    eff_bytes: int | None
    if max_bytes is None:
        eff_bytes = None
    elif (
        isinstance(max_bytes, numbers.Integral)
        and not isinstance(max_bytes, bool)
        and int(max_bytes) == 0
    ):
        eff_bytes = 0
    else:
        eff_bytes = parse_memory_size_bytes(max_bytes, name="max_bytes")
    eff_slots = _parse_positive_int(max_slots, "max_slots") if max_slots is not None else None
    eff_w0: float | None = None
    if preemption is not None:
        if isinstance(preemption, bool) or not isinstance(preemption, numbers.Real):
            raise ValueError(f"preemption must be a float in [0.0, 1.0], got {preemption!r}")
        eff_w0 = float(preemption)
        if not math.isfinite(eff_w0) or not (0.0 <= eff_w0 <= 1.0):
            raise ValueError(f"preemption must be finite and in [0.0, 1.0], got {preemption!r}")
    from ._netcdfrust_rs import configure_shared_chunk_cache as _rs_configure

    return _rs_configure(max_bytes=eff_bytes, max_slots=eff_slots, preemption=eff_w0)


def clear_shared_chunk_cache() -> None:
    """Evict all entries from the process-level ``SharedChunkCache``."""
    from ._netcdfrust_rs import clear_shared_chunk_cache as _rs_clear

    _rs_clear()


def invalidate_shared_chunk_cache(path: str | os.PathLike[str]) -> int:
    """Evict all ``SharedChunkCache`` entries associated with ``path``."""
    from ._netcdfrust_rs import invalidate_shared_chunk_cache as _rs_invalidate

    return _rs_invalidate(os.fspath(path))


class SharedChunkCache:
    """Process-level, bounded, ``resource_budget``-aware cross-handle chunk cache facade."""

    __slots__ = ()

    @classmethod
    def global_cache(cls) -> SharedChunkCache:
        """Return a handle to the process-wide ``SharedChunkCache``."""
        return cls()

    @staticmethod
    def stats() -> dict[str, Any]:
        """Return hit/miss/eviction and memory-residency counters."""
        return shared_chunk_cache_stats()

    @staticmethod
    def config() -> dict[str, Any]:
        """Return configured and effective budget-clamped cache limits."""
        return shared_chunk_cache_config()

    @staticmethod
    def configure(
        *,
        max_bytes: int | float | str | None = None,
        max_slots: int | None = None,
        preemption: float | None = None,
    ) -> dict[str, Any]:
        """Reconfigure cache bounds and preemption (``rdcc_w0``), evicting excess entries."""
        return configure_shared_chunk_cache(
            max_bytes=max_bytes,
            max_slots=max_slots,
            preemption=preemption,
        )

    @staticmethod
    def clear() -> None:
        """Evict all cached chunks from the shared cache."""
        clear_shared_chunk_cache()

    @staticmethod
    def invalidate(path: str | os.PathLike[str]) -> int:
        """Evict all cached chunks belonging to ``path``."""
        return invalidate_shared_chunk_cache(path)


__all__ = [
    "AutoStreamLiteral",
    "OfflineStorageLiteral",
    "PlannerPolicy",
    "ResourceBudget",
    "SharedChunkCache",
    "active_auto_stream",
    "active_max_mem",
    "active_num_threads",
    "clear_shared_chunk_cache",
    "coerce_planner_policy",
    "configure_shared_chunk_cache",
    "get_active_resource_budget",
    "get_num_threads",
    "get_resource_budget",
    "invalidate_shared_chunk_cache",
    "parse_auto_stream",
    "parse_memory_size_bytes",
    "parse_offline_storage_policy",
    "resolve_budget_value",
    "resource_budget",
    "scoped_threads",
    "set_num_threads",
    "shared_chunk_cache_config",
    "shared_chunk_cache_stats",
]
