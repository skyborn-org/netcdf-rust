"""Drop-in ``netCDF4-python`` and ``h5netcdf`` compatibility layer backed by pure Rust.

Imported lazily through ``netcdfrust.__getattr__`` so that ``import netcdfrust``
does not import NumPy or xarray eagerly.
"""

from __future__ import annotations

import datetime as _dt
import glob as _glob
import os
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from ._netcdfrust_rs import (
    MfNcStore,
    Nc4Editor,
    NcFileHandle,
    classify_cf_time_units,
    decode_cf_times,
    write_nc_dataset_spec,
)
from .dataset import (
    NetcdfDimension,
    data_model_from_format,
    dtype_from_tag,
    encode_outer_axes,
    normalize_phony_dims,
    open_handle,
    read_var_slice,
)

Dimension = NetcdfDimension

NC_FILL = 0
NC_NOFILL = 0x100

default_fillvals: dict[str, Any] = {
    "S1": "\x00",
    "i1": np.int8(-127),
    "u1": np.uint8(255),
    "i2": np.int16(-32767),
    "u2": np.uint16(65535),
    "i4": np.int32(-2147483647),
    "u4": np.uint32(4294967295),
    "i8": np.int64(-9223372036854775806),
    "u8": np.uint64(18446744073709551614),
    "f4": np.float32(9.969209968386869e36),
    "f8": np.float64(9.969209968386869e36),
}

_FORMAT_ALIASES: dict[str, str] = {
    "NETCDF4": "NETCDF4",
    "NETCDF4_CLASSIC": "NETCDF4_CLASSIC",
    "NETCDF3_CLASSIC": "NETCDF3_CLASSIC",
    "CLASSIC": "NETCDF3_CLASSIC",
    "NETCDF3_64BIT_OFFSET": "NETCDF3_64BIT_OFFSET",
    "NETCDF3_64BIT": "NETCDF3_64BIT_OFFSET",
    "OFFSET64": "NETCDF3_64BIT_OFFSET",
    "NETCDF3_64BIT_DATA": "NETCDF3_64BIT_DATA",
    "CDF5": "NETCDF3_64BIT_DATA",
}

_WRITE_DTYPE_ALIASES: dict[str, str] = {
    "b": "i1",
    "i1": "i1",
    "int8": "i1",
    "byte": "i1",
    "B": "u1",
    "u1": "u1",
    "uint8": "u1",
    "ubyte": "u1",
    "h": "i2",
    "i2": "i2",
    "int16": "i2",
    "short": "i2",
    "H": "u2",
    "u2": "u2",
    "uint16": "u2",
    "ushort": "u2",
    "i": "i4",
    "l": "i4",
    "i4": "i4",
    "int32": "i4",
    "int": "i4",
    "I": "u4",
    "L": "u4",
    "u4": "u4",
    "uint32": "u4",
    "uint": "u4",
    "q": "i8",
    "i8": "i8",
    "int64": "i8",
    "Q": "u8",
    "u8": "u8",
    "uint64": "u8",
    "f": "f4",
    "f4": "f4",
    "float32": "f4",
    "float": "f4",
    "d": "f8",
    "f8": "f8",
    "float64": "f8",
    "double": "f8",
    "c": "S1",
    "S1": "S1",
    "char": "S1",
    "str": "string",
    "string": "string",
}

_TIME_UNIT_SECONDS: dict[str, float] = {
    "nanoseconds": 1e-9,
    "microseconds": 1e-6,
    "milliseconds": 1e-3,
    "seconds": 1.0,
    "minutes": 60.0,
    "hours": 3600.0,
    "days": 86400.0,
    "weeks": 7.0 * 86400.0,
}

_CALENDAR_ALIASES: dict[str, str] = {
    "standard": "standard",
    "gregorian": "standard",
    "proleptic_gregorian": "proleptic_gregorian",
    "noleap": "noleap",
    "365_day": "noleap",
    "all_leap": "all_leap",
    "366_day": "all_leap",
    "360_day": "360_day",
    "julian": "julian",
}


class CompoundType:
    """User-defined NetCDF-4 compound datatype descriptor."""

    def __init__(self, group: Group, dtype: Any, name: str) -> None:
        self._group = group
        self.dtype = np.dtype(dtype)
        self.name = name

    def _to_spec(self) -> dict[str, Any]:
        fields: list[dict[str, Any]] = []
        assert self.dtype.fields is not None
        for fname in self.dtype.names or ():
            fdt, offset = self.dtype.fields[fname][:2]
            fields.append(
                {
                    "name": str(fname),
                    "offset": int(offset),
                    "dtype": _normalize_compound_field_dtype(fdt),
                }
            )
        return {"kind": "compound", "size": int(self.dtype.itemsize), "fields": fields}

    def __repr__(self) -> str:
        return f"<CompoundType name={self.name!r} dtype={self.dtype}>"


class EnumType:
    """User-defined NetCDF-4 enum datatype descriptor."""

    def __init__(self, group: Group, dtype: Any, name: str, enum_dict: Mapping[str, int]) -> None:
        self._group = group
        self.dtype = np.dtype(dtype)
        self.name = name
        self.enum_dict = {str(k): int(v) for k, v in enum_dict.items()}

    def _to_spec(self) -> dict[str, Any]:
        base_tag, _ = _normalize_write_dtype(self.dtype)
        return {"kind": "enum", "base": base_tag, "members": dict(self.enum_dict)}

    def __repr__(self) -> str:
        return f"<EnumType name={self.name!r} dtype={self.dtype} enum_dict={self.enum_dict}>"


class VLType:
    """User-defined NetCDF-4 variable-length sequence datatype descriptor."""

    def __init__(self, group: Group, dtype: Any, name: str) -> None:
        self._group = group
        self.dtype = np.dtype(dtype)
        self.name = name

    def _to_spec(self) -> dict[str, Any]:
        base_tag, _ = _normalize_write_dtype(self.dtype)
        return {"kind": "vlen", "base": base_tag}

    def __repr__(self) -> str:
        return f"<VLType name={self.name!r} dtype={self.dtype}>"


def chartostring(b: Any, encoding: str = "utf-8") -> Any:
    """Convert trailing-axis ``S1`` character arrays into string arrays matching ``netCDF4``."""
    is_masked = np.ma.isMaskedArray(b)
    char_mask = np.ma.getmaskarray(b) if is_masked else None
    arr = np.asarray(b.data if is_masked else b)
    if arr.dtype.kind == "S" and arr.dtype.itemsize > 1:
        orig_itemsize = arr.dtype.itemsize
        arr = np.ascontiguousarray(arr).view("S1").reshape((*arr.shape, orig_itemsize))
        if char_mask is not None and char_mask.shape != arr.shape:
            char_mask = np.broadcast_to(char_mask[..., np.newaxis], arr.shape)
    elif arr.dtype.kind != "S" or arr.dtype.itemsize != 1:
        arr = arr.astype("S1")
    if arr.ndim == 0:
        if char_mask is not None and bool(char_mask.item()):
            return np.ma.masked
        return arr.item().rstrip(b"\x00").decode(encoding)
    width = arr.shape[-1]
    out_shape = arr.shape[:-1]
    flat = np.ascontiguousarray(arr).reshape(-1, width)
    decoded = [row.tobytes().split(b"\x00", 1)[0].decode(encoding) for row in flat]
    max_len = max((len(s) for s in decoded), default=0)
    out = np.array(decoded, dtype=f"U{max(1, max_len)}" if max_len == 0 else f"U{max_len}").reshape(
        out_shape
    )
    if char_mask is not None and char_mask.shape == arr.shape:
        row_mask = np.all(char_mask, axis=-1)
        if out_shape == ():
            return np.ma.masked if bool(row_mask.item()) else str(out.item())
        if bool(np.any(row_mask)):
            return np.ma.MaskedArray(out, mask=row_mask)
    if out_shape == ():
        return str(out.item())
    return out


def stringtochar(a: Any, encoding: str = "utf-8") -> np.ndarray:
    """Convert string array of shape ``S`` into ``S1`` array of shape ``S + (nchar,)``."""
    arr = np.asarray(a)
    if arr.dtype.kind == "U":
        raw_strs = [str(s).encode(encoding) for s in arr.ravel()]
        nchar = max((len(s) for s in raw_strs), default=1)
        out = np.zeros((arr.size, nchar), dtype="S1")
        for idx, encoded in enumerate(raw_strs):
            if encoded:
                out[idx, : len(encoded)] = np.frombuffer(encoded, dtype="S1")
        return out.reshape((*arr.shape, nchar))
    if arr.dtype.kind == "S":
        nchar = max(1, arr.dtype.itemsize)
        bytes_arr = np.ascontiguousarray(arr, dtype=f"S{nchar}")
        return bytes_arr.view("S1").reshape((*arr.shape, nchar))
    raise TypeError(f"stringtochar expects string or bytes array, got dtype {arr.dtype!r}")


def stringtoarr(string: str | bytes, numchars: int, dtype: str | np.dtype[Any] = "S") -> np.ndarray:
    """Pack a scalar string into a fixed-length 1-D character array padded with NULs."""
    if numchars < 0:
        raise ValueError(f"numchars must be non-negative, got {numchars}")
    dt = np.dtype(dtype)
    encoded = string.encode("utf-8") if isinstance(string, str) else bytes(string)
    out = np.zeros(numchars, dtype=f"{dt.kind}1" if dt.kind in {"S", "U"} else dt)
    take = min(len(encoded), numchars)
    if out.dtype.kind == "S" and take > 0:
        out[:take] = np.frombuffer(encoded[:take], dtype="S1")
    elif out.dtype.kind == "U":
        text = string[:numchars] if isinstance(string, str) else encoded.decode("utf-8", errors="ignore")[:numchars]
        for idx, ch in enumerate(text):
            out[idx] = ch
    elif take > 0:
        out[:take] = np.frombuffer(encoded[:take], dtype=np.uint8)
    return out


def _load_cftime_optional() -> Any | None:
    import importlib

    try:
        return importlib.import_module("cftime")
    except ImportError:
        return None


def _make_datetime_object(
    tup: tuple[int, int, int, int, int, int, int],
    calendar: str,
    *,
    use_cftime: bool,
    cftime_mod: Any | None,
    has_year_zero: bool | None = None,
) -> Any:
    year, month, day, hour, minute, second, nanos = tup
    usec = int(round(nanos / 1000.0))
    carry_sec, usec = divmod(usec, 1_000_000)
    if use_cftime and cftime_mod is not None:
        if has_year_zero is not None:
            dt_obj = cftime_mod.datetime(
                year, month, day, hour, minute, second, usec, calendar=calendar, has_year_zero=has_year_zero
            )
        else:
            dt_obj = cftime_mod.datetime(year, month, day, hour, minute, second, usec, calendar=calendar)
    else:
        dt_obj = _dt.datetime(year, month, day, hour, minute, second, usec)
    if carry_sec:
        dt_obj = dt_obj + _dt.timedelta(seconds=carry_sec)
    return dt_obj


def num2date(
    times: Any,
    units: str,
    calendar: str = "standard",
    only_use_cftime_datetimes: bool = True,
    only_use_python_datetimes: bool = False,
    has_year_zero: bool | None = None,
) -> Any:
    """Convert numeric CF time offsets to ``cftime.datetime`` or ``datetime.datetime``."""
    norm_cal = _CALENDAR_ALIASES.get(calendar.strip().lower(), calendar.strip().lower())
    cftime_mod = _load_cftime_optional()
    use_cftime = bool(only_use_cftime_datetimes and not only_use_python_datetimes and cftime_mod is not None)
    if norm_cal not in {"standard", "proleptic_gregorian"}:
        if only_use_python_datetimes or (cftime_mod is not None and not use_cftime):
            raise ValueError(f"calendar {calendar!r} cannot be represented with Python datetime")
        if not use_cftime:
            raise ImportError(f"calendar {calendar!r} requires cftime to be installed")
    if has_year_zero is not None and not use_cftime:
        if cftime_mod is not None:
            raise ValueError("has_year_zero requires cftime datetime output")
        raise ImportError("has_year_zero requires cftime to be installed")
    is_scalar = np.ndim(times) == 0
    arr = np.asarray(times, dtype=np.float64)
    shape = arr.shape
    tuples = decode_cf_times(arr.ravel(), units, calendar=norm_cal)
    out = [
        _make_datetime_object(
            t,
            norm_cal,
            use_cftime=use_cftime,
            cftime_mod=cftime_mod,
            has_year_zero=has_year_zero,
        )
        for t in tuples
    ]
    if is_scalar:
        return out[0]
    return np.array(out, dtype=object).reshape(shape)


def _date_to_days_noleap(y: int, m: int, d: int) -> int:
    mdays = (0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334)
    return y * 365 + mdays[m - 1] + (d - 1)


def _date_to_days_all_leap(y: int, m: int, d: int) -> int:
    mdays = (0, 31, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335)
    return y * 366 + mdays[m - 1] + (d - 1)


def _date_to_days_360(y: int, m: int, d: int) -> int:
    return y * 360 + (m - 1) * 30 + (d - 1)


def _date_to_seconds_offset(dt_obj: Any, epoch: tuple[int, ...], calendar: str) -> float:
    y, mo, d = int(dt_obj.year), int(dt_obj.month), int(dt_obj.day)
    h, mi, s = int(dt_obj.hour), int(dt_obj.minute), int(dt_obj.second)
    us = int(getattr(dt_obj, "microsecond", 0))
    ey, emo, ed, eh, emi, es, enanos = epoch
    eus = enanos / 1000.0
    if calendar in {"standard", "proleptic_gregorian"}:
        ref_dt = _dt.datetime(ey, emo, ed, eh, emi, es, int(round(eus)))
        cur_dt = _dt.datetime(y, mo, d, h, mi, s, us)
        return (cur_dt - ref_dt).total_seconds()
    if calendar == "noleap":
        day_diff = _date_to_days_noleap(y, mo, d) - _date_to_days_noleap(ey, emo, ed)
    elif calendar == "all_leap":
        day_diff = _date_to_days_all_leap(y, mo, d) - _date_to_days_all_leap(ey, emo, ed)
    elif calendar == "360_day":
        day_diff = _date_to_days_360(y, mo, d) - _date_to_days_360(ey, emo, ed)
    else:
        raise ValueError(f"unsupported calendar without cftime: {calendar!r}")
    sec_diff = (h - eh) * 3600.0 + (mi - emi) * 60.0 + (s - es) + (us - eus) * 1e-6
    return day_diff * 86400.0 + sec_diff


def date2num(
    dates: Any,
    units: str,
    calendar: str | None = None,
    has_year_zero: bool | None = None,
) -> Any:
    """Convert date objects into numeric CF offsets matching ``netCDF4.date2num``."""
    is_seq = isinstance(dates, (list, tuple, np.ndarray))
    if is_seq:
        dates_arr = np.asarray(dates, dtype=object)
        if dates_arr.size == 0:
            return np.array([], dtype=np.float64).reshape(dates_arr.shape)
    else:
        dates_arr = None
    eff_cal = calendar
    if eff_cal is None:
        sample = dates_arr.ravel()[0] if dates_arr is not None else dates
        eff_cal = getattr(sample, "calendar", None) or "standard"
    norm_cal = _CALENDAR_ALIASES.get(str(eff_cal).strip().lower(), str(eff_cal).strip().lower())
    cftime_mod = _load_cftime_optional()
    if cftime_mod is not None:
        return cftime_mod.date2num(dates, units, calendar=norm_cal, has_year_zero=has_year_zero)
    if has_year_zero is not None:
        raise ImportError("has_year_zero requires cftime to be installed")
    meta = classify_cf_time_units(units, calendar=norm_cal)
    if meta is None or meta.get("kind") != "since":
        raise ValueError(f"invalid CF time units: {units!r}")
    unit_sec = _TIME_UNIT_SECONDS.get(str(meta["unit"]))
    if unit_sec is None:
        raise ValueError(f"unsupported time unit {meta['unit']!r} without cftime installed")
    epoch = tuple(int(x) for x in meta["epoch"])
    flat = [dates] if dates_arr is None else list(dates_arr.ravel())
    out = np.array(
        [_date_to_seconds_offset(item, epoch, norm_cal) / unit_sec for item in flat],
        dtype=np.float64,
    )
    if dates_arr is None:
        return out.item()
    return out.reshape(dates_arr.shape)


def date2index(
    dates: Any,
    nctime: Any,
    calendar: str | None = None,
    select: str = "exact",
    has_year_zero: bool | None = None,
) -> Any:
    """Return index/indices into CF time variable ``nctime`` matching ``netCDF4.date2index``."""
    if select not in {"exact", "before", "after", "nearest"}:
        raise ValueError(f"select must be 'exact', 'before', 'after', or 'nearest'; got {select!r}")
    units = nctime.getncattr("units") if hasattr(nctime, "getncattr") else nctime.units
    if calendar is None:
        try:
            calendar = nctime.getncattr("calendar") if hasattr(nctime, "getncattr") else getattr(nctime, "calendar", "standard")
        except AttributeError:
            calendar = "standard"
    targets = date2num(dates, units, calendar=calendar, has_year_zero=has_year_zero)
    is_scalar = np.ndim(targets) == 0
    target_arr = np.atleast_1d(np.asarray(targets, dtype=np.float64))
    raw_time = nctime[:]
    is_masked = np.ma.isMaskedArray(raw_time)
    if is_masked:
        valid_mask = ~np.ma.getmaskarray(raw_time)
        raw_vals = np.asarray(raw_time.data, dtype=np.float64)
        valid_indices = np.flatnonzero(valid_mask)
        time_vals = raw_vals[valid_indices]
    else:
        time_vals = np.asarray(raw_time, dtype=np.float64)
        valid_indices = np.arange(time_vals.size, dtype=np.int64)
    if time_vals.size == 0:
        raise ValueError("time variable is empty")
    is_asc = time_vals.size <= 1 or bool(np.all(np.diff(time_vals) >= 0))
    is_desc = not is_asc and bool(np.all(np.diff(time_vals) <= 0))
    if not is_asc and not is_desc:
        raise ValueError("time variable values must be monotonic for date2index")
    search_vals = time_vals[::-1] if is_desc else time_vals
    n_valid = search_vals.size
    indices: list[int] = []
    for val in target_arr.ravel():
        pos = int(np.searchsorted(search_vals, val, side="left"))
        if select == "exact":
            if pos >= n_valid or not np.isclose(search_vals[pos], val, rtol=0.0, atol=1e-9):
                raise ValueError(f"date offset {val} not found in time variable")
            s_idx = pos
        elif select == "before":
            if pos < n_valid and np.isclose(search_vals[pos], val, rtol=0.0, atol=1e-9):
                s_idx = pos
            elif pos == 0:
                raise ValueError(f"date offset {val} precedes first time value")
            else:
                s_idx = pos - 1
        elif select == "after":
            if pos >= n_valid:
                raise ValueError(f"date offset {val} follows last time value")
            s_idx = pos
        else:
            if pos == 0:
                s_idx = 0
            elif pos >= n_valid:
                s_idx = n_valid - 1
            else:
                left_dist = abs(val - search_vals[pos - 1])
                right_dist = abs(search_vals[pos] - val)
                s_idx = pos - 1 if left_dist <= right_dist else pos
        orig_pos = (n_valid - 1 - s_idx) if is_desc else s_idx
        indices.append(int(valid_indices[orig_pos]))
    if is_scalar:
        return int(indices[0])
    return np.asarray(indices, dtype=np.int64).reshape(np.asarray(targets).shape)


def _normalize_compound_field_dtype(fdt: np.dtype[Any]) -> str | dict[str, Any]:
    if fdt.subdtype is not None:
        base_dt, sub_shape = fdt.subdtype
        return {
            "kind": "array",
            "base": _normalize_compound_field_dtype(np.dtype(base_dt)),
            "dims": [int(d) for d in sub_shape],
        }
    if fdt.kind == "S" and fdt.itemsize > 1:
        return {"kind": "array", "base": "S1", "dims": [int(fdt.itemsize)]}
    if fdt.fields is not None:
        fields = [
            {
                "name": str(name),
                "offset": int(fdt.fields[name][1]),
                "dtype": _normalize_compound_field_dtype(fdt.fields[name][0]),
            }
            for name in (fdt.names or ())
        ]
        return {"kind": "compound", "size": int(fdt.itemsize), "fields": fields}
    return _normalize_write_dtype(fdt)[0]


def _encode_udt_payload(
    staged: Any,
    dtype_spec: Any,
    var_dtype: np.dtype[Any],
    *,
    fill_value: Any = None,
) -> Any:
    if dtype_spec == "string":
        return ["" if x is None else str(x) for x in np.asarray(staged, dtype=object).ravel()]
    if isinstance(dtype_spec, dict) and dtype_spec["kind"] == "enum":
        default_enum = 0 if fill_value is None else int(fill_value)
        return [default_enum if x is None else int(x) for x in np.asarray(staged, dtype=object).ravel()]
    if isinstance(dtype_spec, dict) and dtype_spec["kind"] == "vlen":
        elem_dt = var_dtype.newbyteorder("<")
        return [
            b"" if item is None else np.ascontiguousarray(item, dtype=elem_dt).tobytes()
            for item in np.asarray(staged, dtype=object).ravel()
        ]
    if isinstance(dtype_spec, dict) and dtype_spec["kind"] == "opaque":
        size = int(dtype_spec["size"])
        arr = np.asarray(staged)
        if arr.dtype != object:
            return np.ascontiguousarray(arr).tobytes()
        chunks: list[bytes] = []
        for item in arr.ravel():
            if item is None:
                chunks.append(bytes(size))
            elif isinstance(item, (bytes, bytearray, memoryview)):
                b = bytes(item)
                if len(b) != size:
                    raise ValueError(f"opaque element length {len(b)} != {size}")
                chunks.append(b)
            else:
                b = np.ascontiguousarray(item).tobytes()
                if len(b) != size:
                    raise ValueError(f"opaque element length {len(b)} != {size}")
                chunks.append(b)
        return b"".join(chunks)
    if isinstance(dtype_spec, dict) and dtype_spec["kind"] == "compound":
        le_dt = var_dtype.newbyteorder("<")
        arr = np.asarray(staged)
        if arr.dtype != object:
            return np.ascontiguousarray(arr, dtype=le_dt).tobytes()
        out = np.zeros(arr.shape, dtype=le_dt)
        for idx in np.ndindex(arr.shape):
            item = arr[idx]
            if item is None:
                continue
            if isinstance(item, Mapping):
                for fname, fval in item.items():
                    out[idx][fname] = fval
            else:
                out[idx] = item
        return out.tobytes()
    return _to_le_bytes(staged, var_dtype)


def _normalize_write_dtype(datatype: Any) -> tuple[str | dict[str, Any], np.dtype[Any]]:
    if isinstance(datatype, (CompoundType, EnumType, VLType)):
        return datatype._to_spec(), datatype.dtype
    if isinstance(datatype, str):
        stripped = datatype.strip()
        if stripped in _WRITE_DTYPE_ALIASES:
            tag = _WRITE_DTYPE_ALIASES[stripped]
            return tag, (np.dtype(object) if tag == "string" else np.dtype(tag))
        if stripped.startswith(("S", "U")) and len(stripped) > 1 and stripped[1:].isdigit():
            if stripped == "S1":
                return "S1", np.dtype("S1")
            return "string", np.dtype(object)
        dt = np.dtype(stripped)
        return _normalize_write_dtype(dt)
    if datatype is str:
        return "string", np.dtype(object)
    dt = np.dtype(datatype)
    short = f"{dt.kind}{dt.itemsize}"
    if dt.kind == "S" and dt.itemsize == 1:
        return "S1", np.dtype("S1")
    if short in _WRITE_DTYPE_ALIASES:
        tag = _WRITE_DTYPE_ALIASES[short]
        return tag, np.dtype(tag)
    raise TypeError(f"Unsupported NetCDF variable dtype: {datatype!r}")


def _attr_value_and_tag(value: Any) -> tuple[str | None, Any]:
    if isinstance(value, str):
        return "str", value
    if isinstance(value, bytes):
        return "u1", [int(b) for b in value]
    if isinstance(value, (bool, np.bool_)):
        return "i1", [int(bool(value))]
    if isinstance(value, np.generic):
        tag = f"{value.dtype.kind}{value.dtype.itemsize}"
        if tag in {"i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", "f4", "f8"}:
            return tag, [value.item()]
    if isinstance(value, int):
        if -(1 << 31) <= value < (1 << 31):
            return "i4", [value]
        return "i8", [value]
    if isinstance(value, float):
        return "f8", [value]
    if isinstance(value, np.ndarray):
        if value.dtype.kind in {"U", "S"}:
            if value.ndim == 0:
                raw = value.item()
                return "str", raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
            return "strings", [
                x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in value.ravel()
            ]
        tag = f"{value.dtype.kind}{value.dtype.itemsize}"
        if tag in {"i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", "f4", "f8"}:
            return tag, value.ravel().tolist()
    if isinstance(value, (list, tuple)):
        if not value:
            return "f8", []
        if all(isinstance(x, str) for x in value):
            return "strings", list(value)
        if all(isinstance(x, int) and not isinstance(x, bool) for x in value):
            if all(-(1 << 31) <= x < (1 << 31) for x in value):
                return "i4", [int(x) for x in value]
            return "i8", [int(x) for x in value]
        arr = np.asarray(value)
        return _attr_value_and_tag(arr)
    raise TypeError(f"Unsupported NetCDF attribute value type: {type(value).__name__!r}")


def _to_le_bytes(data: Any, dtype: np.dtype[Any]) -> bytes:
    arr = np.ascontiguousarray(data, dtype=dtype.newbyteorder("<"))
    return arr.tobytes()


def _var_attr_tuples(
    attrs: Mapping[str, Any],
    dtype_spec: Any,
    fill_le: bytes | None,
) -> list[tuple[str, str | None, Any]]:
    out: list[tuple[str, str | None, Any]] = []
    for ak, av in attrs.items():
        if ak == "_FillValue" and fill_le is not None:
            continue
        if ak == "_FillValue" and dtype_spec == "S1":
            char_val = av.decode("latin-1") if isinstance(av, (bytes, np.bytes_)) else str(av)
            out.append((ak, "chars", char_val))
            continue
        at, aval = _attr_value_and_tag(av)
        out.append((ak, at, aval))
    return out


def _qualify_path(group_path: str, name: str) -> str:
    gp = group_path.strip("/")
    nm = name.strip("/")
    if not gp:
        return nm
    if not nm:
        return gp
    return f"{gp}/{nm}"


def _parse_indexing_key(
    key: Any,
    shape: tuple[int, ...],
) -> tuple[list[Any], np.ndarray | None, list[int]]:
    if not isinstance(key, tuple):
        key_tuple: tuple[Any, ...] = (key,)
    else:
        key_tuple = key
    if len(key_tuple) == 1 and isinstance(key_tuple[0], (np.ndarray, list, tuple)):
        cand = np.asarray(key_tuple[0])
        if cand.dtype == np.bool_ and cand.shape == shape and len(shape) > 1:
            return [slice(None)] * len(shape), cand, []
    expanded: list[Any] = []
    ellipsis_seen = False
    for elem in key_tuple:
        if elem is Ellipsis:
            if ellipsis_seen:
                raise IndexError("an index can only have a single ellipsis ('...')")
            ellipsis_seen = True
            fill = len(shape) - sum(1 for x in key_tuple if x is not Ellipsis)
            if fill < 0:
                raise IndexError("too many indices for array")
            expanded.extend([slice(None)] * fill)
        else:
            expanded.append(elem)
    if len(expanded) < len(shape):
        expanded.extend([slice(None)] * (len(shape) - len(expanded)))
    elif len(expanded) > len(shape):
        raise IndexError(f"too many indices for array of rank {len(shape)}")
    normalized: list[Any] = []
    scalar_axes: list[int] = []
    for axis, elem in enumerate(expanded):
        dim_len = shape[axis]
        if isinstance(elem, (bool, np.bool_)):
            raise IndexError("scalar boolean indexing is not supported")
        if isinstance(elem, (int, np.integer)):
            idx = int(elem)
            if idx < 0:
                idx += dim_len
            if idx < 0 or idx >= dim_len:
                raise IndexError(f"index {elem} out of bounds for axis {axis} with size {dim_len}")
            normalized.append(idx)
            scalar_axes.append(axis)
        elif isinstance(elem, slice):
            normalized.append(elem)
        elif isinstance(elem, (np.ndarray, list, tuple)):
            arr = np.asarray(elem)
            if arr.dtype == np.bool_:
                if arr.ndim != 1 or arr.shape[0] != dim_len:
                    raise IndexError(
                        f"boolean index shape {arr.shape} does not match axis {axis} length {dim_len}"
                    )
                normalized.append(np.flatnonzero(arr).astype(np.int64))
            elif arr.dtype.kind in {"i", "u"}:
                if arr.ndim == 0:
                    idx = int(arr.item())
                    normalized.append(idx + dim_len if idx < 0 else idx)
                    scalar_axes.append(axis)
                elif arr.ndim == 1:
                    idxs = arr.astype(np.int64, copy=True)
                    idxs[idxs < 0] += dim_len
                    normalized.append(idxs)
                else:
                    raise IndexError(f"fancy index array must be 1-D, got {arr.ndim}-D")
            else:
                raise IndexError(f"unsupported index array dtype {arr.dtype!r}")
        else:
            raise IndexError(f"unsupported index element type {type(elem).__name__!r}")
    return normalized, None, scalar_axes


def _preferred_scaled_dtype(raw_dtype: np.dtype[Any], attrs: Mapping[str, Any]) -> np.dtype[Any]:
    scale_raw = attrs.get("scale_factor")
    offset_raw = attrs.get("add_offset")
    has_f64 = False
    for attr in (scale_raw, offset_raw):
        if attr is not None:
            dt = np.asarray(attr).dtype
            if dt.kind == "f" and dt.itemsize >= 8:
                has_f64 = True
            elif dt.kind in {"i", "u"} and dt.itemsize >= 4:
                has_f64 = True
    if raw_dtype.itemsize >= 8 or raw_dtype.kind in {"i", "u"} and raw_dtype.itemsize >= 4:
        has_f64 = True
    return np.dtype(np.float64 if has_f64 else np.float32)


def _cast_fill_scalar(
    raw_val: Any,
    raw_dtype: np.dtype[Any],
    working_dtype: np.dtype[Any],
    *,
    is_unsigned_attr: bool,
) -> Any:
    if is_unsigned_attr and raw_dtype.kind == "i" and working_dtype.kind == "u":
        scalar = np.asarray(raw_val).item()
        if isinstance(scalar, (int, np.integer)) and int(scalar) < 0:
            return np.asarray(scalar, dtype=raw_dtype).view(working_dtype).item()
    return np.asarray(raw_val, dtype=working_dtype).item()


def _apply_mask_and_scale(
    raw: np.ndarray,
    dtype_tag: str,
    attrs: Mapping[str, Any],
    *,
    auto_mask: bool,
    auto_scale: bool,
    always_mask: bool,
) -> Any:
    if dtype_tag in {"S1", "object"}:
        return raw
    is_unsigned_attr = str(attrs.get("_Unsigned", "")).strip().lower() == "true"
    working = raw
    if is_unsigned_attr and working.dtype.kind == "i":
        working = working.view(np.dtype(f"u{working.dtype.itemsize}"))

    mask: np.ndarray | None = None
    fill_val: Any = None
    if auto_mask:
        mask_arr = np.zeros(working.shape, dtype=bool)
        if "_FillValue" in attrs:
            fv_cast = _cast_fill_scalar(
                attrs["_FillValue"],
                raw.dtype,
                working.dtype,
                is_unsigned_attr=is_unsigned_attr,
            )
            fill_val = fv_cast
            if np.issubdtype(working.dtype, np.floating) and np.isnan(fv_cast):
                mask_arr |= np.isnan(working)
            else:
                mask_arr |= working == fv_cast
        elif not is_unsigned_attr and dtype_tag in default_fillvals and dtype_tag not in {"i1", "S1"}:
            fill_val = default_fillvals[dtype_tag]
            fv_cast = np.asarray(fill_val, dtype=working.dtype).item()
            mask_arr |= working == fv_cast
        if "missing_value" in attrs:
            for mv in np.atleast_1d(np.asarray(attrs["missing_value"])):
                mv_cast = _cast_fill_scalar(
                    mv,
                    raw.dtype,
                    working.dtype,
                    is_unsigned_attr=is_unsigned_attr,
                )
                if np.issubdtype(working.dtype, np.floating) and np.isnan(mv_cast):
                    mask_arr |= np.isnan(working)
                else:
                    mask_arr |= working == mv_cast
        if "valid_range" in attrs:
            vr = np.asarray(attrs["valid_range"]).ravel()
            if vr.size == 2:
                mask_arr |= (working < vr[0]) | (working > vr[1])
        else:
            if "valid_min" in attrs:
                mask_arr |= working < np.asarray(attrs["valid_min"]).item()
            if "valid_max" in attrs:
                mask_arr |= working > np.asarray(attrs["valid_max"]).item()
        if mask_arr.any() or always_mask:
            mask = mask_arr

    has_scale = "scale_factor" in attrs or "add_offset" in attrs
    if auto_scale and has_scale:
        target_dt = _preferred_scaled_dtype(working.dtype, attrs)
        out = working.astype(target_dt, copy=True)
        if "scale_factor" in attrs:
            out = out * target_dt.type(np.asarray(attrs["scale_factor"]).item())
        if "add_offset" in attrs:
            out = out + target_dt.type(np.asarray(attrs["add_offset"]).item())
        if mask is not None:
            return np.ma.MaskedArray(out, mask=mask, fill_value=fill_val if fill_val is not None else default_fillvals.get(f"{out.dtype.kind}{out.dtype.itemsize}"))
        return out

    if mask is not None:
        return np.ma.MaskedArray(working, mask=mask, fill_value=fill_val)
    return working


class _AttrObject:
    """Shared dynamic attribute and ``*ncattr*`` accessors for groups and variables."""

    _RESERVED_NAMES: frozenset[str] = frozenset()

    def _attr_store(self) -> dict[str, Any]:
        raise NotImplementedError

    def _on_set_attr(self, name: str, value: Any) -> None:
        raise NotImplementedError

    def _on_del_attr(self, name: str) -> None:
        raise NotImplementedError

    def ncattrs(self) -> list[str]:
        return list(self._attr_store().keys())

    def getncattr(self, name: str, encoding: str = "utf-8") -> Any:
        store = self._attr_store()
        if name not in store:
            raise AttributeError(f"NetCDF: Attribute not found: {name!r}")
        val = store[name]
        if isinstance(val, bytes):
            return val.decode(encoding)
        return val

    def setncattr(self, name: str, value: Any) -> None:
        self._on_set_attr(name, value)

    def setncattr_string(self, name: str, value: str) -> None:
        self._on_set_attr(name, str(value))

    def setncatts(self, attdict: Mapping[str, Any]) -> None:
        for k, v in attdict.items():
            self._on_set_attr(str(k), v)

    def delncattr(self, name: str) -> None:
        self._on_del_attr(name)

    def renameAttribute(self, oldname: str, newname: str) -> None:
        store = self._attr_store()
        if oldname not in store:
            raise AttributeError(f"NetCDF: Attribute not found: {oldname!r}")
        val = store[oldname]
        self._on_del_attr(oldname)
        self._on_set_attr(newname, val)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        store = object.__getattribute__(self, "_attr_store")()
        if name in store:
            return store[name]
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def __setattr__(self, name: str, value: Any) -> None:
        if name.startswith("_") or name in self._RESERVED_NAMES:
            object.__setattr__(self, name, value)
            return
        self._on_set_attr(name, value)

    def __delattr__(self, name: str) -> None:
        if name.startswith("_") or name in self._RESERVED_NAMES:
            object.__delattr__(self, name)
            return
        self._on_del_attr(name)


class Variable(_AttrObject):
    """``netCDF4``-compatible variable supporting auto-mask/scale, fancy indexing, and writes."""

    _RESERVED_NAMES = frozenset(
        {"name", "dimensions", "dtype", "datatype", "_group"}
    )

    def __init__(
        self,
        group: Group,
        name: str,
        dimensions: tuple[str, ...],
        dtype_tag: str,
        np_dtype: np.dtype[Any],
        attrs: dict[str, Any],
        *,
        storage: Mapping[str, Any] | None = None,
        write_spec: dict[str, Any] | None = None,
        staged_data: np.ndarray | None = None,
        auto_mask: bool = True,
        auto_scale: bool = True,
        always_mask: bool = False,
    ) -> None:
        object.__setattr__(self, "_group", group)
        object.__setattr__(self, "_attrs", attrs)
        object.__setattr__(self, "_dtype_tag", dtype_tag)
        object.__setattr__(self, "_storage", dict(storage) if storage is not None else None)
        object.__setattr__(self, "_write_spec", write_spec)
        object.__setattr__(self, "_staged_data", staged_data)
        object.__setattr__(self, "_auto_mask", bool(auto_mask))
        object.__setattr__(self, "_auto_scale", bool(auto_scale))
        object.__setattr__(self, "_always_mask", bool(always_mask))
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "dimensions", dimensions)
        object.__setattr__(self, "dtype", np_dtype)
        object.__setattr__(self, "datatype", np_dtype)

    def _attr_store(self) -> dict[str, Any]:
        return object.__getattribute__(self, "_attrs")

    def _full_path(self) -> str:
        return _qualify_path(self._group.path, self.name)

    def _on_set_attr(self, name: str, value: Any) -> None:
        root = self._group._root()
        if root._mode == "r":
            raise RuntimeError("Dataset is opened read-only")
        dt_tag, norm_val = _attr_value_and_tag(value)
        if root._editor is not None:
            root._editor.set_attribute(self._full_path(), name, norm_val, dtype_tag=dt_tag)
        self._attrs[name] = value
        root._dirty = True

    def _on_del_attr(self, name: str) -> None:
        root = self._group._root()
        if root._mode == "r":
            raise RuntimeError("Dataset is opened read-only")
        if name not in self._attrs:
            raise AttributeError(f"NetCDF: Attribute not found: {name!r}")
        if root._editor is not None:
            root._editor.delete_attribute(self._full_path(), name)
        del self._attrs[name]
        root._dirty = True

    def group(self) -> Group:
        return self._group

    @property
    def shape(self) -> tuple[int, ...]:
        dims_out: list[int] = []
        for dname in self.dimensions:
            dim = self._group._lookup_dimension(dname)
            dims_out.append(dim.size)
        return tuple(dims_out)

    @property
    def ndim(self) -> int:
        return len(self.dimensions)

    @property
    def size(self) -> int:
        total = 1
        for d in self.shape:
            total *= d
        return total

    @property
    def mask(self) -> bool:
        return self._auto_mask

    @property
    def scale(self) -> bool:
        return self._auto_scale

    @property
    def always_mask(self) -> bool:
        return self._always_mask

    def set_auto_mask(self, value: bool) -> None:
        object.__setattr__(self, "_auto_mask", bool(value))

    def set_auto_scale(self, value: bool) -> None:
        object.__setattr__(self, "_auto_scale", bool(value))

    def set_auto_maskandscale(self, value: bool) -> None:
        flag = bool(value)
        object.__setattr__(self, "_auto_mask", flag)
        object.__setattr__(self, "_auto_scale", flag)

    def set_always_mask(self, value: bool) -> None:
        object.__setattr__(self, "_always_mask", bool(value))

    def chunking(self) -> str | list[int]:
        if self._storage is not None and self._storage.get("layout") == "chunked":
            chunks = self._storage.get("chunks")
            if chunks is not None:
                return [int(c) for c in chunks]
        if self._write_spec is not None and self._write_spec.get("chunks"):
            return [int(c) for c in self._write_spec["chunks"]]
        return "contiguous"

    def filters(self) -> dict[str, Any] | None:
        root = self._group._root()
        if root.data_model in {"NETCDF3_CLASSIC", "NETCDF3_64BIT_OFFSET", "NETCDF3_64BIT_DATA"}:
            return None
        out: dict[str, Any] = {
            "zlib": False,
            "szip": False,
            "zstd": False,
            "bzip2": False,
            "blosc": False,
            "shuffle": False,
            "complevel": 0,
            "fletcher32": False,
        }
        if self._storage is not None:
            for flt in self._storage.get("filters") or []:
                fid = int(flt.get("id", 0))
                cdata = flt.get("client_data") or []
                if fid == 1:
                    out["zlib"] = True
                    out["complevel"] = int(flt.get("level", cdata[0] if cdata else 4))
                elif fid == 2:
                    out["shuffle"] = True
                elif fid == 3:
                    out["fletcher32"] = True
                elif fid == 4:
                    out["szip"] = True
                elif fid == 307:
                    out["bzip2"] = True
                elif fid == 32015:
                    out["zstd"] = True
                elif fid in {32001, 32026}:
                    out["blosc"] = True
        elif self._write_spec is not None:
            lvl = self._write_spec.get("deflate_level")
            out["zlib"] = lvl is not None
            out["complevel"] = int(lvl) if lvl is not None else 0
            out["shuffle"] = bool(self._write_spec.get("shuffle", False))
            out["fletcher32"] = bool(self._write_spec.get("fletcher32", False))
        return out

    def endian(self) -> str:
        if self._storage is not None and self._storage.get("byte_order") in {"little", "big"}:
            return str(self._storage["byte_order"])
        return "native"

    def get_var_chunk_cache(self) -> tuple[int, int, float] | None:
        handle = self._group._root()._handle
        if handle is not None and hasattr(handle, "get_var_chunk_cache"):
            return handle.get_var_chunk_cache(self.name, group_path=self._group._rel_path())
        return None

    def set_var_chunk_cache(
        self,
        size: int | None = None,
        nelems: int | None = None,
        preemption: float | None = None,
    ) -> None:
        handle = self._group._root()._handle
        if handle is not None and hasattr(handle, "set_var_chunk_cache"):
            handle.set_var_chunk_cache(
                self.name,
                size=size,
                nelems=nelems,
                preemption=preemption,
                group_path=self._group._rel_path(),
            )

    def getValue(self) -> Any:
        return self[()]

    def assignValue(self, val: Any) -> None:
        self[...] = val

    def _read_raw(self, key: Any) -> np.ndarray:
        root = self._group._root()
        cur_shape = self.shape
        if self._staged_data is not None:
            return np.asarray(self._staged_data[key])
        if root._handle is None and root._editor is not None:
            return root._with_read_handle(lambda h: self._read_raw_from_handle(h, key, cur_shape))
        handle = root._handle
        if handle is None:
            raise RuntimeError("Dataset is closed")
        return self._read_raw_from_handle(handle, key, cur_shape)

    def _read_raw_from_handle(
        self,
        handle: NcFileHandle,
        key: Any,
        cur_shape: tuple[int, ...],
    ) -> np.ndarray:
        if self._dtype_tag == "object":
            full = np.asarray(
                handle.read_variable(self.name, group_path=self._group._rel_path())
            )
            return np.asarray(full[key])
        normalized, bool_full, _scalar_axes = _parse_indexing_key(key, cur_shape)
        if bool_full is not None:
            full = np.asarray(
                handle.read_variable(self.name, group_path=self._group._rel_path())
            )
            if self._dtype_tag == "S1":
                full = full.view("S1")
            return full[bool_full]
        if len(cur_shape) == 0:
            out = np.asarray(
                handle.read_variable(self.name, group_path=self._group._rel_path())
            )
            if self._dtype_tag == "S1":
                out = out.view("S1")
            return out
        return read_var_slice(
            handle,
            self.name,
            cur_shape,
            self._dtype_tag,
            tuple(normalized),
            group_path=self._group._rel_path(),
        )

    def __getitem__(self, key: Any) -> Any:
        raw = self._read_raw(key)
        if not self._auto_mask and not self._auto_scale:
            return raw
        return _apply_mask_and_scale(
            raw,
            self._dtype_tag,
            self._attrs,
            auto_mask=self._auto_mask,
            auto_scale=self._auto_scale,
            always_mask=self._always_mask,
        )

    def _init_staged_buffer(self, shape: tuple[int, ...]) -> np.ndarray:
        spec = (self._write_spec or {}).get("dtype_spec", self._dtype_tag)
        if isinstance(spec, dict) and spec.get("kind") == "compound":
            return np.zeros(shape, dtype=self.dtype)
        if self._dtype_tag in {"object", "string"}:
            return np.empty(shape, dtype=object)
        fill = self._attrs.get("_FillValue", default_fillvals.get(self._dtype_tag, 0))
        return np.full(shape, fill, dtype=self.dtype)

    def _sync_sibling_staged_for_dim(self, dim: Dimension, new_size: int) -> None:
        dim.size = new_size
        stack: list[Group] = [self._group._root()]
        while stack:
            grp = stack.pop()
            for var in grp.variables.values():
                if var is self or var._staged_data is None:
                    continue
                if not any(grp._lookup_dimension(dn) is dim for dn in var.dimensions):
                    continue
                cur = var._staged_data.shape
                target = tuple(
                    new_size if grp._lookup_dimension(dn) is dim else cur[ax]
                    for ax, dn in enumerate(var.dimensions)
                )
                if target != cur:
                    resized = var._init_staged_buffer(target)
                    old_slices = tuple(slice(0, s) for s in cur)
                    resized[old_slices] = var._staged_data
                    object.__setattr__(var, "_staged_data", resized)
            stack.extend(grp.groups.values())

    def _value_shape(self, value: Any, spec: Any) -> tuple[int, ...]:
        is_compound = isinstance(spec, dict) and spec.get("kind") == "compound"
        is_vlen = isinstance(spec, dict) and spec.get("kind") == "vlen"
        if isinstance(value, (Mapping, bytes, bytearray, memoryview)) or value is None:
            return ()
        if is_vlen and isinstance(value, (list, tuple)):
            if value and all(isinstance(el, (list, tuple, np.ndarray)) or el is None for el in value):
                return (len(value),)
        if is_compound or self._dtype_tag == "object":
            try:
                return np.asarray(value).shape
            except (TypeError, ValueError):
                return ()
        return np.asarray(value).shape

    def __setitem__(self, key: Any, value: Any) -> None:
        root = self._group._root()
        if root._mode == "r":
            raise RuntimeError("Dataset is opened read-only")
        cur_shape = self.shape
        if root._editor is not None:
            self._write_inplace(root._editor, key, value, cur_shape)
            root._dirty = True
            return
        if self._staged_data is None:
            object.__setattr__(self, "_staged_data", self._init_staged_buffer(cur_shape))
        assert self._staged_data is not None
        spec = (self._write_spec or {}).get("dtype_spec", self._dtype_tag)
        is_compound = isinstance(spec, dict) and spec.get("kind") == "compound"
        val_shape = self._value_shape(value, spec)
        key_tup = key if isinstance(key, tuple) else (key,)
        # Expand Ellipsis so unlimited-dimension growth also applies to `var[..., i]`.
        if self.ndim > 0:
            expanded_key: list[Any] = []
            ellipsis_seen = False
            for elem in key_tup:
                if elem is Ellipsis:
                    if ellipsis_seen:
                        raise IndexError("an index can only have a single ellipsis ('...')")
                    ellipsis_seen = True
                    fill_n = self.ndim - sum(1 for x in key_tup if x is not Ellipsis)
                    if fill_n < 0:
                        raise IndexError("too many indices for array")
                    expanded_key.extend([slice(None)] * fill_n)
                else:
                    expanded_key.append(elem)
            if len(expanded_key) <= self.ndim:
                padded_key = tuple(expanded_key) + (slice(None),) * (self.ndim - len(expanded_key))
                new_shape = list(self._staged_data.shape)
                non_int_axes = [
                    i for i, e in enumerate(padded_key) if not isinstance(e, (int, np.integer))
                ]
                for ax, elem in enumerate(padded_key):
                    dim = self._group._lookup_dimension(self.dimensions[ax])
                    if not dim.isunlimited():
                        continue
                    if isinstance(elem, slice):
                        if elem.stop is not None and elem.stop > new_shape[ax]:
                            new_shape[ax] = int(elem.stop)
                        elif elem.stop is None and len(val_shape) > 0:
                            pos = non_int_axes.index(ax)
                            val_ax = pos - (len(non_int_axes) - len(val_shape))
                            if 0 <= val_ax < len(val_shape):
                                req = int(elem.start or 0) + int(val_shape[val_ax])
                                if req > new_shape[ax]:
                                    new_shape[ax] = req
                    elif isinstance(elem, (int, np.integer)) and int(elem) >= new_shape[ax]:
                        new_shape[ax] = int(elem) + 1
                if tuple(new_shape) != self._staged_data.shape:
                    resized = self._init_staged_buffer(tuple(new_shape))
                    old_slices = tuple(slice(0, s) for s in self._staged_data.shape)
                    resized[old_slices] = self._staged_data
                    object.__setattr__(self, "_staged_data", resized)
                    for ax, size in enumerate(new_shape):
                        dim = self._group._lookup_dimension(self.dimensions[ax])
                        if size > dim.size:
                            self._sync_sibling_staged_for_dim(dim, size)
        if is_compound and isinstance(value, Mapping):
            target_slot = self._staged_data[key]
            for fname, fval in value.items():
                target_slot[fname] = fval
        else:
            self._staged_data[key] = value
        root._dirty = True

    def _write_inplace(
        self,
        editor: Nc4Editor,
        key: Any,
        value: Any,
        cur_shape: tuple[int, ...],
    ) -> None:
        dtype_spec = (self._write_spec or {}).get("dtype_spec", self._dtype_tag)
        if dtype_spec == "string" or (isinstance(dtype_spec, dict) and dtype_spec.get("kind") == "vlen"):
            raise NotImplementedError("in-place writes for variable-length string/vlen variables are not supported")
        normalized, bool_full, scalar_axes = _parse_indexing_key(key, cur_shape)
        is_udt_fixed = isinstance(dtype_spec, dict) and dtype_spec.get("kind") in {
            "opaque",
            "compound",
        }
        if bool_full is not None:
            if not bool(np.any(bool_full)):
                return
            root = self._group._root()
            full = np.array(
                root._with_read_handle(
                    lambda h: self._read_raw_from_handle(h, slice(None), cur_shape)
                ),
                copy=True,
            )
            # `_with_read_handle` closes the previous editor and reopens a fresh one.
            if root._editor is None:
                raise RuntimeError("Dataset editor is unavailable after read")
            editor = root._editor
            if isinstance(dtype_spec, dict) and dtype_spec.get("kind") == "compound" and isinstance(value, Mapping) and full.dtype.kind == "V":
                for fname, fval in value.items():
                    full[fname][bool_full] = fval
            else:
                full[bool_full] = value
            origin = [0] * len(cur_shape)
            slab_shape = list(cur_shape)
            target_arr = full
        elif len(cur_shape) == 0:
            origin = []
            slab_shape = []
            if is_udt_fixed:
                target_arr = np.empty((), dtype=object)
                target_arr[()] = value
            else:
                target_arr = np.asarray(value, dtype=self.dtype).reshape(())
        else:
            origin = []
            slab_shape = []
            val_shape = self._value_shape(value, dtype_spec)
            scalar_set = set(scalar_axes)
            non_scalar_axes = [ax for ax in range(len(cur_shape)) if ax not in scalar_set]
            for ax, elem in enumerate(normalized):
                dim_len = cur_shape[ax]
                dim = self._group._lookup_dimension(self.dimensions[ax])
                if isinstance(elem, int):
                    origin.append(elem)
                    slab_shape.append(1)
                elif isinstance(elem, slice):
                    step = 1 if elem.step is None else int(elem.step)
                    if step != 1:
                        raise NotImplementedError("in-place strided slice writes require step=1")
                    if dim.isunlimited() and (elem.stop is None or int(elem.stop) >= 0):
                        raw_start = 0 if elem.start is None else int(elem.start)
                        start = max(0, raw_start + dim_len) if raw_start < 0 else raw_start
                        if elem.stop is None:
                            stop = dim_len
                            if len(val_shape) > 0:
                                pos = non_scalar_axes.index(ax)
                                val_ax = pos - (len(non_scalar_axes) - len(val_shape))
                                if 0 <= val_ax < len(val_shape):
                                    stop = max(stop, start + int(val_shape[val_ax]))
                        else:
                            stop = int(elem.stop)
                    else:
                        start, stop, _ = elem.indices(dim_len)
                    origin.append(start)
                    slab_shape.append(max(0, stop - start))
                else:
                    raise NotImplementedError("in-place fancy slice writes are not supported")
            if any(s == 0 for s in slab_shape):
                return
            bcast_shape = tuple(slab_shape[ax] for ax in non_scalar_axes)
            if is_udt_fixed:
                if isinstance(value, (Mapping, bytes, bytearray, memoryview)) or value is None:
                    bcast_arr = np.empty(bcast_shape, dtype=object)
                    bcast_arr.fill(value)
                elif isinstance(value, np.ndarray) and value.dtype != object:
                    bcast_arr = np.broadcast_to(np.asarray(value, dtype=self.dtype), bcast_shape)
                elif len(bcast_shape) == 1 and isinstance(value, (list, tuple)) and len(value) == bcast_shape[0]:
                    bcast_arr = np.empty(bcast_shape, dtype=object)
                    for i, item in enumerate(value):
                        bcast_arr[i] = item
                else:
                    bcast_arr = np.broadcast_to(np.asarray(value, dtype=object), bcast_shape)
            else:
                bcast_arr = np.broadcast_to(np.asarray(value, dtype=self.dtype), bcast_shape)
            target_arr = bcast_arr.reshape(tuple(slab_shape))
        if is_udt_fixed:
            raw_le = _encode_udt_payload(
                target_arr,
                dtype_spec,
                self.dtype,
                fill_value=self._attrs.get("_FillValue"),
            )
        else:
            raw_le = _to_le_bytes(target_arr, self.dtype)
        editor.write_region(self._full_path(), dtype_spec, origin, slab_shape, raw_le)
        for ax, (orig, slen) in enumerate(zip(origin, slab_shape, strict=True)):
            dim = self._group._lookup_dimension(self.dimensions[ax])
            if dim.isunlimited() and orig + slen > dim.size:
                dim.size = orig + slen

    def __repr__(self) -> str:
        return (
            f"<Variable {self.name!r} dims={self.dimensions} "
            f"shape={self.shape} dtype={self.dtype}>"
        )


class Group(_AttrObject):
    """``netCDF4``-compatible group holding dimensions, variables, subgroups, and UDTs."""

    _RESERVED_NAMES = frozenset(
        {
            "name",
            "path",
            "parent",
            "dimensions",
            "variables",
            "groups",
            "cmptypes",
            "enumtypes",
            "vltypes",
            "data_model",
            "file_format",
        }
    )

    def __init__(self, parent: Group | None, name: str, path: str) -> None:
        object.__setattr__(self, "_attrs", {})
        object.__setattr__(self, "_auto_mask", True)
        object.__setattr__(self, "_auto_scale", True)
        object.__setattr__(self, "_always_mask", False)
        object.__setattr__(self, "parent", parent)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "path", path)
        object.__setattr__(self, "dimensions", {})
        object.__setattr__(self, "variables", {})
        object.__setattr__(self, "groups", {})
        object.__setattr__(self, "cmptypes", {})
        object.__setattr__(self, "enumtypes", {})
        object.__setattr__(self, "vltypes", {})

    def _root(self) -> Dataset:
        cur: Group = self
        while cur.parent is not None:
            cur = cur.parent
        assert isinstance(cur, Dataset)
        return cur

    def _rel_path(self) -> str | None:
        trimmed = self.path.strip("/")
        return trimmed or None

    def _attr_store(self) -> dict[str, Any]:
        return object.__getattribute__(self, "_attrs")

    def _lookup_dimension(self, name: str) -> Dimension:
        cur: Group | None = self
        while cur is not None:
            if name in cur.dimensions:
                return cur.dimensions[name]
            cur = cur.parent
        raise KeyError(f"dimension {name!r} not found in group {self.path!r}")

    def _on_set_attr(self, name: str, value: Any) -> None:
        root = self._root()
        if root._mode == "r":
            raise RuntimeError("Dataset is opened read-only")
        dt_tag, norm_val = _attr_value_and_tag(value)
        if root._editor is not None:
            root._editor.set_attribute(self.path, name, norm_val, dtype_tag=dt_tag)
        self._attrs[name] = value
        root._dirty = True

    def _on_del_attr(self, name: str) -> None:
        root = self._root()
        if root._mode == "r":
            raise RuntimeError("Dataset is opened read-only")
        if name not in self._attrs:
            raise AttributeError(f"NetCDF: Attribute not found: {name!r}")
        if root._editor is not None:
            root._editor.delete_attribute(self.path, name)
        del self._attrs[name]
        root._dirty = True

    def set_auto_mask(self, value: bool) -> None:
        flag = bool(value)
        object.__setattr__(self, "_auto_mask", flag)
        for v in self.variables.values():
            v.set_auto_mask(flag)
        for g in self.groups.values():
            g.set_auto_mask(flag)

    def set_auto_scale(self, value: bool) -> None:
        flag = bool(value)
        object.__setattr__(self, "_auto_scale", flag)
        for v in self.variables.values():
            v.set_auto_scale(flag)
        for g in self.groups.values():
            g.set_auto_scale(flag)

    def set_auto_maskandscale(self, value: bool) -> None:
        self.set_auto_mask(value)
        self.set_auto_scale(value)

    def set_always_mask(self, value: bool) -> None:
        flag = bool(value)
        object.__setattr__(self, "_always_mask", flag)
        for v in self.variables.values():
            v.set_always_mask(flag)
        for g in self.groups.values():
            g.set_always_mask(flag)

    def set_fill_on(self) -> int:
        root = self._root()
        prev = root._fill_mode
        root._fill_mode = NC_FILL
        return prev

    def set_fill_off(self) -> int:
        root = self._root()
        prev = root._fill_mode
        root._fill_mode = NC_NOFILL
        return prev

    def createDimension(self, dimname: str, size: int | None = None) -> Dimension:
        root = self._root()
        if root._mode == "r":
            raise RuntimeError("Dataset is opened read-only")
        if dimname in self.dimensions:
            raise RuntimeError(f"NetCDF: String match to name in use: {dimname!r}")
        is_unlim = size is None or size == 0
        eff_size = 0 if (size is None or size == 0) else int(size)
        if root._editor is not None:
            root._editor.add_dimension(
                _qualify_path(self.path, dimname),
                eff_size,
                is_unlim,
            )
        dim = Dimension(dimname, eff_size, is_unlimited=is_unlim, owner=self)
        self.dimensions[dimname] = dim
        root._dirty = True
        return dim

    def createGroup(self, groupname: str) -> Group:
        root = self._root()
        if root._mode == "r":
            raise RuntimeError("Dataset is opened read-only")
        parts = [p for p in groupname.strip("/").split("/") if p]
        if not parts:
            return self
        cur: Group = root if groupname.startswith("/") else self
        for part in parts:
            if part not in cur.groups:
                child_path = f"{cur.path.rstrip('/')}/{part}" if cur.path != "/" else f"/{part}"
                if root._editor is not None:
                    root._editor.create_group(child_path)
                child = Group(cur, part, child_path)
                object.__setattr__(child, "_auto_mask", cur._auto_mask)
                object.__setattr__(child, "_auto_scale", cur._auto_scale)
                object.__setattr__(child, "_always_mask", cur._always_mask)
                cur.groups[part] = child
                root._dirty = True
            cur = cur.groups[part]
        return cur

    def createCompoundType(self, datatype: Any, datatype_name: str) -> CompoundType:
        ct = CompoundType(self, datatype, datatype_name)
        self.cmptypes[datatype_name] = ct
        return ct

    def createEnumType(
        self,
        datatype: Any,
        datatype_name: str,
        enum_dict: Mapping[str, int],
    ) -> EnumType:
        et = EnumType(self, datatype, datatype_name, enum_dict)
        self.enumtypes[datatype_name] = et
        return et

    def createVLType(self, datatype: Any, datatype_name: str) -> VLType:
        vt = VLType(self, datatype, datatype_name)
        self.vltypes[datatype_name] = vt
        return vt

    def createVariable(
        self,
        varname: str,
        datatype: Any,
        dimensions: str | Sequence[str] = (),
        *,
        zlib: bool = False,
        complevel: int = 4,
        shuffle: bool = True,
        fletcher32: bool = False,
        contiguous: bool = False,
        chunksizes: Sequence[int] | None = None,
        endian: str = "native",
        least_significant_digit: int | None = None,
        significant_digits: int | None = None,
        quantize_mode: str | None = None,
        fill_value: Any = None,
        compression: str | None = None,
        **kwargs: Any,
    ) -> Variable:
        _ = kwargs
        import sys

        if endian not in {"native", "little", "big"}:
            raise ValueError(f"unsupported endian value {endian!r}")
        if endian != "native" and endian != sys.byteorder:
            raise NotImplementedError(
                f"non-native endian={endian!r} is not supported by Dataset.createVariable"
            )
        if compression is not None and compression.lower() not in {"zlib", "deflate"}:
            raise NotImplementedError(
                f"compression={compression!r} is not supported by Dataset.createVariable"
            )
        root = self._root()
        if root._mode == "r":
            raise RuntimeError("Dataset is opened read-only")
        if "/" in varname.strip("/"):
            gpath, leaf = varname.strip("/").rsplit("/", 1)
            target_group = self.createGroup(gpath) if not varname.startswith("/") else root.createGroup(gpath)
            return target_group.createVariable(
                leaf,
                datatype,
                dimensions,
                zlib=zlib,
                complevel=complevel,
                shuffle=shuffle,
                fletcher32=fletcher32,
                contiguous=contiguous,
                chunksizes=chunksizes,
                endian=endian,
                least_significant_digit=least_significant_digit,
                significant_digits=significant_digits,
                quantize_mode=quantize_mode,
                fill_value=fill_value,
                compression=compression,
            )
        if varname in self.variables:
            raise RuntimeError(f"NetCDF: String match to name in use: {varname!r}")
        dim_tuple = (dimensions,) if isinstance(dimensions, str) else tuple(dimensions)
        for dn in dim_tuple:
            _ = self._lookup_dimension(dn)
        dtype_spec, np_dtype = _normalize_write_dtype(datatype)
        dtype_tag = dtype_spec if isinstance(dtype_spec, str) else "object"

        eff_deflate: int | None = None
        if zlib or (compression is not None and compression.lower() in {"zlib", "deflate"}):
            eff_deflate = int(complevel)
        eff_shuffle = bool(shuffle and (eff_deflate is not None or fletcher32))
        eff_chunks = None if contiguous else ([int(c) for c in chunksizes] if chunksizes is not None else None)
        eff_digits = significant_digits if significant_digits is not None else least_significant_digit
        no_fill = fill_value is False or (fill_value is None and root._fill_mode == NC_NOFILL)
        fill_le: bytes | None = None
        attrs: dict[str, Any] = {}
        if fill_value is not None and fill_value is not False:
            attrs["_FillValue"] = np_dtype.type(fill_value) if dtype_tag not in {"string", "object"} else fill_value
            if isinstance(dtype_spec, str) and dtype_spec not in {"string", "S1"}:
                fill_le = np.asarray(fill_value, dtype=np_dtype.newbyteorder("<")).tobytes()

        write_spec: dict[str, Any] = {
            "dtype_spec": dtype_spec,
            "chunks": eff_chunks,
            "deflate_level": eff_deflate,
            "shuffle": eff_shuffle,
            "fletcher32": bool(fletcher32),
            "no_fill": no_fill,
            "fill_value_le": fill_le,
            "quantize_digits": int(eff_digits) if eff_digits is not None else None,
            "quantize_mode": quantize_mode,
        }
        storage_dict: dict[str, Any] = {
            "layout": "chunked" if eff_chunks is not None else "contiguous",
            "chunks": eff_chunks,
            "filters": [],
            "byte_order": None,
        }
        if eff_shuffle:
            storage_dict["filters"].append({"id": 2, "name": "shuffle", "client_data": []})
        if eff_deflate is not None:
            storage_dict["filters"].append(
                {"id": 1, "name": "deflate", "client_data": [eff_deflate], "level": eff_deflate}
            )
        if fletcher32:
            storage_dict["filters"].append({"id": 3, "name": "fletcher32", "client_data": []})

        if root._editor is not None:
            dim_objs = [self._lookup_dimension(dn) for dn in dim_tuple]
            dim_paths = [_qualify_path(d.group().path, d.name) for d in dim_objs]
            init_raw: bytes | None = None
            if (
                eff_chunks is None
                and isinstance(dtype_spec, str)
                and dtype_spec != "string"
                and not any(d.isunlimited() for d in dim_objs)
            ):
                total_elems = 1
                for d in dim_objs:
                    total_elems *= len(d)
                if total_elems > 0:
                    if fill_le is not None:
                        elem_fill = fill_le
                    elif dtype_spec == "S1" and fill_value is not None and fill_value is not False:
                        elem_fill = np.asarray(fill_value, dtype="S1").tobytes()
                    elif not no_fill and dtype_tag != "S1" and dtype_tag in default_fillvals:
                        elem_fill = np.asarray(
                            default_fillvals[dtype_tag],
                            dtype=np_dtype.newbyteorder("<"),
                        ).tobytes()
                    else:
                        elem_fill = bytes(np_dtype.itemsize)
                    init_raw = elem_fill * total_elems
            attr_tuples = _var_attr_tuples(attrs, dtype_spec, fill_le)
            root._editor.add_variable(
                _qualify_path(self.path, varname),
                dim_paths,
                dtype_spec,
                raw_le_bytes=init_raw,
                chunks=eff_chunks,
                deflate_level=eff_deflate,
                shuffle=eff_shuffle,
                fletcher32=bool(fletcher32),
                no_fill=no_fill,
                fill_value_le=fill_le,
                quantize_digits=write_spec["quantize_digits"],
                quantize_mode=write_spec["quantize_mode"],
                attrs=attr_tuples or None,
            )

        var = Variable(
            self,
            varname,
            dim_tuple,
            dtype_tag,
            np_dtype,
            attrs,
            storage=storage_dict,
            write_spec=write_spec,
            auto_mask=self._auto_mask,
            auto_scale=self._auto_scale,
            always_mask=self._always_mask,
        )
        self.variables[varname] = var
        root._dirty = True
        return var

    def renameDimension(self, oldname: str, newname: str) -> None:
        if self._root()._editor is not None:
            raise NotImplementedError("renameDimension is not yet supported for in-place NetCDF-4 edits")
        if oldname not in self.dimensions:
            raise KeyError(oldname)
        dim = self.dimensions.pop(oldname)
        dim.name = newname
        self.dimensions[newname] = dim
        for var in self.variables.values():
            if oldname in var.dimensions:
                object.__setattr__(
                    var,
                    "dimensions",
                    tuple(newname if d == oldname else d for d in var.dimensions),
                )

    def renameVariable(self, oldname: str, newname: str) -> None:
        if self._root()._editor is not None:
            raise NotImplementedError("renameVariable is not yet supported for in-place NetCDF-4 edits")
        if oldname not in self.variables:
            raise KeyError(oldname)
        var = self.variables.pop(oldname)
        object.__setattr__(var, "name", newname)
        self.variables[newname] = var

    def renameGroup(self, oldname: str, newname: str) -> None:
        if self._root()._editor is not None:
            raise NotImplementedError("renameGroup is not yet supported for in-place NetCDF-4 edits")
        if oldname not in self.groups:
            raise KeyError(oldname)
        grp = self.groups.pop(oldname)
        object.__setattr__(grp, "name", newname)
        new_path = f"{self.path.rstrip('/')}/{newname}" if self.path != "/" else f"/{newname}"
        object.__setattr__(grp, "path", new_path)
        self.groups[newname] = grp

    def __getitem__(self, key: str) -> Any:
        if key in self.variables:
            return self.variables[key]
        if key in self.groups:
            return self.groups[key]
        parts = [p for p in key.strip("/").split("/") if p]
        if not parts and key.startswith("/"):
            return self._root()
        cur: Group = self._root() if key.startswith("/") else self
        for idx, part in enumerate(parts):
            is_last = idx == len(parts) - 1
            if is_last and part in cur.variables:
                return cur.variables[part]
            if part in cur.groups:
                cur = cur.groups[part]
                continue
            raise IndexError(f"{key!r} not found in group {self.path!r}")
        return cur

    def __contains__(self, key: object) -> bool:
        return key in self.variables or key in self.groups

    def _populate_from_handle(self, handle: NcFileHandle) -> None:
        dims_list, vars_list, attrs, child_names = handle.group_metadata(
            group_path=self._rel_path(),
            schema_version=2,
        )
        self.dimensions.clear()
        for dname, dsize, is_unlim in dims_list:
            self.dimensions[dname] = Dimension(dname, dsize, is_unlimited=bool(is_unlim), owner=self)
        self._attrs.clear()
        self._attrs.update(attrs)
        self.variables.clear()
        for entry in vars_list:
            vname = entry["name"]
            vdims = tuple(entry["dims"])
            vdtype_tag = entry["dtype"]
            self.variables[vname] = Variable(
                self,
                vname,
                vdims,
                vdtype_tag,
                dtype_from_tag(vdtype_tag),
                dict(entry["attrs"]),
                storage=entry.get("storage"),
                auto_mask=self._auto_mask,
                auto_scale=self._auto_scale,
                always_mask=self._always_mask,
            )
        self.groups.clear()
        for cname in child_names:
            cpath = f"{self.path.rstrip('/')}/{cname}" if self.path != "/" else f"/{cname}"
            child = Group(self, cname, cpath)
            object.__setattr__(child, "_auto_mask", self._auto_mask)
            object.__setattr__(child, "_auto_scale", self._auto_scale)
            object.__setattr__(child, "_always_mask", self._always_mask)
            child._populate_from_handle(handle)
            self.groups[cname] = child

    def _collect_spec(
        self,
        dims_out: list[tuple[str, int, bool]],
        attrs_out: list[tuple[str, str | None, str | None, Any]],
        vars_out: list[dict[str, Any]],
        groups_out: list[str],
    ) -> None:
        if self.path != "/":
            groups_out.append(self.path)
        for dname, dim in self.dimensions.items():
            dims_out.append((_qualify_path(self.path, dname), dim.size, dim.isunlimited()))
        for ak, av in self._attrs.items():
            at, aval = _attr_value_and_tag(av)
            attrs_out.append((self.path, ak, at, aval))
        for vname, var in self.variables.items():
            spec = var._write_spec or {}
            dtype_spec = spec.get("dtype_spec", var._dtype_tag)
            data_payload: Any = None
            staged = var._staged_data
            if staged is not None:
                data_payload = _encode_udt_payload(
                    staged,
                    dtype_spec,
                    var.dtype,
                    fill_value=var._attrs.get("_FillValue"),
                )
            var_attrs = _var_attr_tuples(var._attrs, dtype_spec, spec.get("fill_value_le"))
            dim_paths = [_qualify_path(self._lookup_dimension(dn).group().path, dn) for dn in var.dimensions]
            vars_out.append(
                {
                    "name": _qualify_path(self.path, vname),
                    "dims": dim_paths,
                    "dtype": dtype_spec,
                    "data": data_payload,
                    "chunks": spec.get("chunks"),
                    "deflate_level": spec.get("deflate_level"),
                    "shuffle": spec.get("shuffle"),
                    "fletcher32": spec.get("fletcher32"),
                    "no_fill": spec.get("no_fill"),
                    "fill_value_le": spec.get("fill_value_le"),
                    "quantize_digits": spec.get("quantize_digits"),
                    "quantize_mode": spec.get("quantize_mode"),
                    "attrs": var_attrs,
                }
            )
        for child in self.groups.values():
            child._collect_spec(dims_out, attrs_out, vars_out, groups_out)

    def __repr__(self) -> str:
        return (
            f"<Group {self.path!r} dims={len(self.dimensions)} "
            f"vars={len(self.variables)} groups={len(self.groups)}>"
        )


class Dataset(Group):
    """Drop-in ``netCDF4.Dataset`` backed by pure-Rust reader, writer, and in-place editor."""

    def __init__(
        self,
        filename: Any,
        mode: str = "r",
        clobber: bool = True,
        format: str = "NETCDF4",
        diskless: bool = False,
        persist: bool = False,
        keepweakref: bool = False,
        memory: Any = None,
        *,
        phony_dims: str | None = None,
        filter_registry: Any = None,
        chunk_cache_bytes: int = 64 * 1024 * 1024,
        chunk_cache_slots: int = 521,
        lossy_metadata: bool = False,
    ) -> None:
        super().__init__(None, "/", "/")
        _ = keepweakref
        if mode not in {"r", "w", "x", "a", "r+"}:
            raise ValueError(f"unsupported NetCDF open mode {mode!r}")
        fmt_norm = _FORMAT_ALIASES.get(format.strip().upper())
        if fmt_norm is None:
            raise ValueError(f"unsupported NetCDF format {format!r}")
        path_str = os.fspath(filename) if isinstance(filename, (str, os.PathLike)) else ""
        object.__setattr__(self, "_filename", path_str)
        object.__setattr__(self, "_mode", mode)
        object.__setattr__(self, "_format", fmt_norm)
        object.__setattr__(self, "_diskless", bool(diskless))
        object.__setattr__(self, "_persist", bool(persist))
        object.__setattr__(self, "_phony_dims", normalize_phony_dims(phony_dims))
        object.__setattr__(self, "_filter_registry", filter_registry)
        object.__setattr__(self, "_chunk_cache_bytes", chunk_cache_bytes)
        object.__setattr__(self, "_chunk_cache_slots", chunk_cache_slots)
        object.__setattr__(self, "_lossy_metadata", lossy_metadata)
        object.__setattr__(self, "_handle", None)
        object.__setattr__(self, "_editor", None)
        object.__setattr__(self, "_closed", False)
        object.__setattr__(self, "_dirty", False)
        object.__setattr__(self, "_fill_mode", NC_FILL)
        object.__setattr__(self, "_memory_bytes", None)

        if mode == "r":
            src = memory if memory is not None else filename
            handle, resolved_path = open_handle(
                src,
                chunk_cache_bytes=chunk_cache_bytes,
                chunk_cache_slots=chunk_cache_slots,
                lossy_metadata=lossy_metadata,
                phony_dims=self._phony_dims,
                filter_registry=filter_registry,
            )
            if resolved_path is not None:
                object.__setattr__(self, "_filename", resolved_path)
            object.__setattr__(self, "_handle", handle)
            object.__setattr__(self, "_format", data_model_from_format(handle.format))
            self._populate_from_handle(handle)
            return

        if mode == "x" or (mode == "w" and not clobber):
            if path_str and os.path.exists(path_str) and not diskless:
                raise FileExistsError(f"File already exists: {path_str!r}")
        if mode == "r+" and not (path_str and os.path.exists(path_str)):
            raise FileNotFoundError(f"No such file: {path_str!r}")
        if mode in {"r+", "a"} and path_str and os.path.exists(path_str) and not diskless:
            handle, _ = open_handle(
                path_str,
                chunk_cache_bytes=chunk_cache_bytes,
                chunk_cache_slots=chunk_cache_slots,
                lossy_metadata=lossy_metadata,
                phony_dims=self._phony_dims,
                filter_registry=filter_registry,
            )
            model = data_model_from_format(handle.format)
            object.__setattr__(self, "_format", model)
            object.__setattr__(self, "_handle", handle)
            self._populate_from_handle(handle)
            if model in {"NETCDF4", "NETCDF4_CLASSIC"}:
                object.__setattr__(self, "_handle", None)
                del handle
                object.__setattr__(self, "_editor", Nc4Editor.open(path_str))
            else:
                # Stage Classic variables in memory until classic in-place rewrite lands.
                self._stage_existing_variables(handle)
                object.__setattr__(self, "_handle", None)
                del handle

    def _stage_existing_variables(self, handle: NcFileHandle) -> None:
        def _load(grp: Group) -> None:
            for var in grp.variables.values():
                raw = np.asarray(handle.read_variable(var.name, group_path=grp._rel_path()))
                if var._dtype_tag == "S1":
                    raw = raw.view("S1")
                object.__setattr__(var, "_staged_data", raw.copy())
            for child in grp.groups.values():
                _load(child)

        _load(self)

    def _with_read_handle(self, reader: Any) -> Any:
        if self._editor is None:
            raise RuntimeError("Dataset is closed")
        self._editor.close()
        object.__setattr__(self, "_editor", None)
        handle: NcFileHandle | None = None
        orig_exc: BaseException | None = None
        try:
            handle, _ = open_handle(
                self._filename,
                chunk_cache_bytes=self._chunk_cache_bytes,
                chunk_cache_slots=self._chunk_cache_slots,
                lossy_metadata=self._lossy_metadata,
                phony_dims=self._phony_dims,
                filter_registry=self._filter_registry,
            )
            result = reader(handle)
            object.__setattr__(self, "_dirty", False)
            return result
        except BaseException as exc:
            orig_exc = exc
            raise
        finally:
            del handle
            try:
                object.__setattr__(self, "_editor", Nc4Editor.open(self._filename))
            except Exception:
                object.__setattr__(self, "_closed", True)
                if orig_exc is None:
                    raise

    @property
    def data_model(self) -> str:
        if self._closed:
            raise RuntimeError("Dataset is closed")
        return self._format

    @property
    def file_format(self) -> str:
        return self.data_model

    def filepath(self, encoding: str = "utf-8") -> str:
        _ = encoding
        return self._filename

    def isopen(self) -> bool:
        return not self._closed

    def _build_write_spec(self) -> dict[str, Any]:
        dims_out: list[tuple[str, int, bool]] = []
        attrs_out: list[tuple[str, str | None, str | None, Any]] = []
        vars_out: list[dict[str, Any]] = []
        groups_out: list[str] = []
        self._collect_spec(dims_out, attrs_out, vars_out, groups_out)
        return {
            "format": self._format,
            "fill_mode": "no_fill" if self._fill_mode == NC_NOFILL else "fill",
            "dims": dims_out,
            "attrs": attrs_out,
            "vars": vars_out,
            "groups": groups_out,
        }

    def sync(self) -> None:
        if self._closed:
            raise RuntimeError("Dataset is closed")
        if self._mode == "r":
            return
        if self._editor is not None:
            self._editor.close()
            object.__setattr__(self, "_editor", Nc4Editor.open(self._filename))
            object.__setattr__(self, "_dirty", False)
            return
        spec = self._build_write_spec()
        if self._diskless and not self._persist:
            raw = write_nc_dataset_spec(None, spec, diskless_bytes=True)
            object.__setattr__(self, "_memory_bytes", raw)
        else:
            write_nc_dataset_spec(self._filename, spec, diskless_bytes=False)
        object.__setattr__(self, "_dirty", False)

    def close(self) -> Any:
        if self._closed:
            return None
        mem_out: bytes | None = None
        if self._mode != "r":
            if self._editor is not None:
                self._editor.close()
                object.__setattr__(self, "_editor", None)
            elif self._dirty or self._mode in {"w", "x"}:
                spec = self._build_write_spec()
                if self._diskless and not self._persist:
                    mem_out = write_nc_dataset_spec(None, spec, diskless_bytes=True)
                    object.__setattr__(self, "_memory_bytes", mem_out)
                else:
                    write_nc_dataset_spec(self._filename, spec, diskless_bytes=False)
        object.__setattr__(self, "_handle", None)
        object.__setattr__(self, "_closed", True)
        object.__setattr__(self, "_dirty", False)
        return memoryview(mem_out) if mem_out is not None else None

    def __enter__(self) -> Dataset:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def __repr__(self) -> str:
        state = "CLOSED" if self._closed else f"data_model={self._format!r}"
        return (
            f"<Dataset {self._filename!r} {state} dims={len(self.dimensions)} "
            f"vars={len(self.variables)} groups={len(self.groups)}>"
        )


class _MFVariable:
    """Concatenated variable view inside ``MFDataset``."""

    def __init__(
        self,
        mf: MFDataset,
        name: str,
        dimensions: tuple[str, ...],
        shape: tuple[int, ...],
        dtype_tag: str,
        attrs: dict[str, Any],
        concat_axis: int | None,
        file_lengths: tuple[int, ...],
    ) -> None:
        self._mf = mf
        self.name = name
        self.dimensions = dimensions
        self.shape = shape
        self._dtype_tag = dtype_tag
        self.dtype = dtype_from_tag(dtype_tag)
        self._attrs = attrs
        self._concat_axis = concat_axis
        self._file_lengths = file_lengths

    def ncattrs(self) -> list[str]:
        return list(self._attrs.keys())

    def getncattr(self, name: str) -> Any:
        if name not in self._attrs:
            raise AttributeError(f"NetCDF: Attribute not found: {name!r}")
        return self._attrs[name]

    def __getattr__(self, name: str) -> Any:
        if name in self._attrs:
            return self._attrs[name]
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def __getitem__(self, key: Any) -> Any:
        store = self._mf._store
        if store is None:
            raise RuntimeError("MFDataset is closed")
        normalized, bool_full, _scalar = _parse_indexing_key(key, self.shape)
        if bool_full is not None:
            full_axes = encode_outer_axes(tuple([slice(None)] * len(self.shape)), self.shape)
            if self._concat_axis is not None:
                raw = np.asarray(
                    store.read_concat_slice(self.name, self._concat_axis, list(self._file_lengths), full_axes)
                )
            else:
                raw = np.asarray(store.read_file_slice(0, self.name, full_axes))
            raw = raw[bool_full]
        else:
            axes = encode_outer_axes(tuple(normalized), self.shape)
            if self._concat_axis is not None:
                raw = np.asarray(
                    store.read_concat_slice(self.name, self._concat_axis, list(self._file_lengths), axes)
                )
            else:
                raw = np.asarray(store.read_file_slice(0, self.name, axes))
        if self._dtype_tag == "S1":
            raw = raw.view("S1")
        if not self._mf._auto_mask and not self._mf._auto_scale:
            return raw
        return _apply_mask_and_scale(
            raw,
            self._dtype_tag,
            self._attrs,
            auto_mask=self._mf._auto_mask,
            auto_scale=self._mf._auto_scale,
            always_mask=self._mf._always_mask,
        )


class MFDataset(_AttrObject):
    """``netCDF4.MFDataset`` backed by parallel Rust ``MfNcStore`` scanning."""

    _RESERVED_NAMES = frozenset({"dimensions", "variables", "data_model"})

    def __init__(
        self,
        files: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
        check: bool = False,
        aggdim: str | None = None,
        exclude: Iterable[str] = (),
        master_file: str | os.PathLike[str] | None = None,
    ) -> None:
        _ = (check, master_file)
        if isinstance(files, (str, os.PathLike)):
            pat = os.fspath(files)
            paths = sorted(_glob.glob(pat)) if _glob.has_magic(pat) else [pat]
            if not paths:
                raise OSError(f"no files matched pattern {pat!r}")
        else:
            paths = [os.fspath(p) for p in files]
        if not paths:
            raise OSError("no files provided to MFDataset")
        store = MfNcStore.open(paths)
        metas = store.metadata()
        if not metas:
            raise OSError("no metadata returned for MFDataset inputs")
        excluded = set(exclude)
        eff_aggdim = aggdim
        if eff_aggdim is None:
            first_dims = metas[0][2]
            unlim = [dname for dname, _sz, is_unlim in first_dims if is_unlim]
            if unlim:
                eff_aggdim = unlim[0]
            elif first_dims:
                eff_aggdim = first_dims[0][0]
            else:
                eff_aggdim = None
        if eff_aggdim is not None:
            lengths: list[int] = []
            for fidx, m in enumerate(metas):
                found = next((int(sz) for dname, sz, _u in m[2] if dname == eff_aggdim), None)
                if found is None:
                    raise ValueError(
                        f"aggregation dimension {eff_aggdim!r} not found in file {paths[fidx]!r}"
                    )
                lengths.append(found)
            file_lengths = tuple(lengths)
            total_len = sum(file_lengths)
        else:
            file_lengths = ()
            total_len = 0
        object.__setattr__(self, "_store", store)
        object.__setattr__(self, "_attrs", dict(metas[0][4]))
        object.__setattr__(self, "_format", data_model_from_format(metas[0][1]))
        object.__setattr__(self, "_auto_mask", True)
        object.__setattr__(self, "_auto_scale", True)
        object.__setattr__(self, "_always_mask", False)
        dims: dict[str, Dimension] = {}
        for dname, dsize, is_unlim in metas[0][2]:
            sz = total_len if dname == eff_aggdim else int(dsize)
            dims[dname] = Dimension(dname, sz, is_unlimited=bool(is_unlim), owner=self)
        object.__setattr__(self, "dimensions", dims)
        variables: dict[str, _MFVariable] = {}
        for vname, vdims, vshape, vdtype, vattrs, *_extra in metas[0][3]:
            if vname in excluded:
                continue
            vdims_t = tuple(vdims)
            if eff_aggdim in vdims_t:
                caxis: int | None = vdims_t.index(eff_aggdim)
                vshape_t = tuple(total_len if i == caxis else int(s) for i, s in enumerate(vshape))
            else:
                caxis = None
                vshape_t = tuple(int(s) for s in vshape)
            variables[vname] = _MFVariable(
                self, vname, vdims_t, vshape_t, vdtype, dict(vattrs), caxis, file_lengths
            )
        object.__setattr__(self, "variables", variables)

    def _attr_store(self) -> dict[str, Any]:
        return object.__getattribute__(self, "_attrs")

    def _on_set_attr(self, name: str, value: Any) -> None:
        raise RuntimeError("MFDataset is read-only")

    def _on_del_attr(self, name: str) -> None:
        raise RuntimeError("MFDataset is read-only")

    @property
    def data_model(self) -> str:
        return self._format

    def isopen(self) -> bool:
        return self._store is not None

    def close(self) -> None:
        object.__setattr__(self, "_store", None)

    def set_auto_maskandscale(self, value: bool) -> None:
        flag = bool(value)
        object.__setattr__(self, "_auto_mask", flag)
        object.__setattr__(self, "_auto_scale", flag)

    def __enter__(self) -> MFDataset:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


__all__ = [
    "CompoundType",
    "Dataset",
    "Dimension",
    "EnumType",
    "Group",
    "MFDataset",
    "NC_FILL",
    "NC_NOFILL",
    "VLType",
    "Variable",
    "chartostring",
    "date2index",
    "date2num",
    "default_fillvals",
    "num2date",
    "stringtoarr",
    "stringtochar",
]
