"""High-level CF time, timedelta, CDO day-as-format, and WRF character time helpers.

Uses pure-Rust ``i64`` epoch packing directly into NumPy ``datetime64[unit]`` /
``timedelta64[unit]`` arrays when the calendar and range are compatible, and
deterministically falls back to ``cftime`` (imported lazily) otherwise.
"""

from __future__ import annotations

from typing import Any, Literal

from ._netcdfrust_rs import (
    classify_cf_time_units,
    decode_cf_datetime64,
    decode_cf_day_as_format,
    decode_cf_timedelta64,
    decode_cf_timedeltas,
    decode_cf_times,
)

TimeUnit = Literal["s", "ms", "us", "ns", "auto"]


def _resolve_handle(source: Any) -> Any:
    handle = getattr(source, "_handle", None)
    if handle is not None:
        return handle
    if hasattr(source, "decode_wrf_times"):
        return source
    raise TypeError(f"Expected NcFileHandle or NetcdfDataset, got {type(source).__name__!r}")


def _load_cftime() -> Any:
    import cftime  # type: ignore[import-untyped]

    return cftime


def decode_cf_datetime(
    values: Any,
    units: str,
    calendar: str = "standard",
    *,
    time_unit: TimeUnit = "ns",
    allow_rounding: bool = False,
    use_cftime: bool | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Decode CF time offsets into ``(array, diagnostics)`` with deterministic ``cftime`` fallback.

    Returns ``(numpy.ndarray[datetime64[unit]], diag)`` when the pure-Rust fast path
    succeeds (zero Python tuple allocations). When ``use_cftime=True`` or when the
    diagnostics report a non-Gregorian calendar, pre-1582 ``standard`` cutover,
    out-of-range year for ``time_unit``, or sub-unit precision loss, falls back to
    ``cftime.num2date`` and records ``diag["used_cftime"] = True``.
    """
    if use_cftime is True:
        cftime = _load_cftime()

        cftime_vals = cftime.num2date(values, units, calendar=calendar)
        return cftime_vals, {
            "ok": True,
            "used_cftime": True,
            "unit": time_unit,
            "calendar": calendar,
            "fallback_reason": "requested_cftime",
            "index": None,
            "detail": None,
        }

    arr, diag = decode_cf_datetime64(
        values,
        units,
        calendar=calendar,
        time_unit=time_unit,
        allow_rounding=allow_rounding,
    )
    if arr is not None:
        diag["used_cftime"] = False
        return arr, diag

    reason = diag.get("fallback_reason")
    if use_cftime is False or reason in {"calendar_none", "non_finite_value"}:
        raise ValueError(f"{reason}: {diag.get('detail')}")

    cftime = _load_cftime()

    cftime_vals = cftime.num2date(values, units, calendar=calendar)
    diag["used_cftime"] = True
    return cftime_vals, diag


def decode_wrf_times(
    source: Any,
    var_name: str = "Times",
    *,
    group: str | None = None,
    time_unit: TimeUnit | None = None,
    allow_rounding: bool = False,
) -> Any:
    """Decode a WRF rank-2 ``NC_CHAR`` timestamp variable (e.g. ``Times(Time, DateStrLen)``)."""
    handle = _resolve_handle(source)
    return handle.decode_wrf_times(
        var_name,
        group_path=group,
        time_unit=time_unit,
        allow_rounding=allow_rounding,
    )


__all__ = [
    "TimeUnit",
    "classify_cf_time_units",
    "decode_cf_datetime",
    "decode_cf_datetime64",
    "decode_cf_day_as_format",
    "decode_cf_timedelta64",
    "decode_cf_timedeltas",
    "decode_cf_times",
    "decode_wrf_times",
]
