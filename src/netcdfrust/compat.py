"""Drop-in ``netCDF4-python`` and ``h5netcdf`` compatibility layer backed by pure Rust.

Imported lazily through ``netcdfrust.__getattr__`` so that ``import netcdfrust``
does not import NumPy or xarray eagerly.
"""

from __future__ import annotations

import datetime as _dt
import errno
import glob as _glob
import importlib
import math
import os
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from . import compat_h5netcdf as h5netcdf
    from . import compat_h5py as h5py

import numpy as np

from ._netcdfrust_rs import (
    MfNcStore,
    Nc4Editor,
    NcFileHandle,
    classify_cf_time_units,
    compile_cdl,
    decode_cf_times,
    dump_cdl,
    write_nc_dataset_spec,
)
from .dataset import (
    DEFAULT_CHUNK_CACHE_BYTES,
    NetcdfDimension,
    _resolve_mf_open_kwargs,
    data_model_from_format,
    disk_format_from_format,
    dtype_from_tag,
    encode_outer_axes,
    normalize_phony_dims,
    open_handle,
    read_var_slice,
    resolve_dtype_from_tag,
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

_CDL_COMPILE_FORMATS: dict[str, str] = {
    "NETCDF4": "netcdf4",
    "NETCDF4_CLASSIC": "nc4_classic",
    "NETCDF3_CLASSIC": "classic",
    "NETCDF3_64BIT_OFFSET": "offset64",
    "NETCDF3_64BIT_DATA": "cdf5",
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
    flat = np.ascontiguousarray(arr).reshape(math.prod(out_shape), width)
    row_mask = (
        (np.all(char_mask, axis=-1) if width > 0 else np.zeros(out_shape, dtype=bool))
        if (char_mask is not None and char_mask.shape == arr.shape)
        else None
    )
    if row_mask is not None:
        flat_mask = np.ascontiguousarray(row_mask).reshape(-1)
        decoded = [
            "" if bool(is_m) else row.tobytes().split(b"\x00", 1)[0].decode(encoding)
            for row, is_m in zip(flat, flat_mask, strict=True)
        ]
    else:
        decoded = [row.tobytes().split(b"\x00", 1)[0].decode(encoding) for row in flat]
    max_len = max((len(s) for s in decoded), default=0)
    out = np.array(decoded, dtype=f"U{max(1, max_len)}" if max_len == 0 else f"U{max_len}").reshape(out_shape)
    if row_mask is not None:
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
        text = (
            string[:numchars]
            if isinstance(string, str)
            else encoded.decode("utf-8", errors="ignore")[:numchars]
        )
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
    wants_cftime = bool(only_use_cftime_datetimes and not only_use_python_datetimes)
    if wants_cftime and cftime_mod is None:
        raise ImportError(
            "cftime is required when only_use_cftime_datetimes=True and "
            "only_use_python_datetimes=False; install cftime or set "
            "only_use_cftime_datetimes=False to return Python datetime.datetime objects"
        )
    use_cftime = bool(wants_cftime and cftime_mod is not None)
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
            calendar = (
                nctime.getncattr("calendar")
                if hasattr(nctime, "getncattr")
                else getattr(nctime, "calendar", "standard")
            )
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


def _spec_to_numpy_dtype(spec: Any) -> np.dtype[Any] | None:
    if isinstance(spec, str):
        if spec == "string":
            return np.dtype(object)
        return np.dtype(spec)
    if isinstance(spec, dict) and spec.get("kind") == "compound":
        fields = [
            (str(f["name"]), _spec_to_numpy_dtype(f["dtype"]), int(f["offset"])) for f in spec["fields"]
        ]
        if any(fdt is None for _, fdt, _ in fields):
            return None
        dt_dict: dict[str, Any] = {
            "names": [name for name, _, _ in fields],
            "formats": [fdt for _, fdt, _ in fields],
            "offsets": [off for _, _, off in fields],
            "itemsize": int(spec["size"]),
        }
        return np.dtype(cast(Any, dt_dict))
    if isinstance(spec, dict) and spec.get("kind") == "array":
        base = _spec_to_numpy_dtype(spec["base"])
        if base is None:
            return None
        return np.dtype((base, tuple(int(d) for d in spec["dims"])))
    if isinstance(spec, dict) and spec.get("kind") == "enum":
        return _spec_to_numpy_dtype(spec["base"])
    return None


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
        base_dt = _spec_to_numpy_dtype(dtype_spec.get("base"))
        elem_dt = (base_dt if base_dt is not None else var_dtype).newbyteorder("<")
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
        resolved_dt = _spec_to_numpy_dtype(dtype_spec) if var_dtype == np.dtype(object) else var_dtype
        le_dt = (resolved_dt if resolved_dt is not None else var_dtype).newbyteorder("<")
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


_NC4_CLASSIC_VAR_DTYPES: frozenset[str] = frozenset({"i1", "S1", "i2", "i4", "f4", "f8"})
_NC4_CLASSIC_ATTR_DTYPES: frozenset[str] = frozenset({"str", "chars", "i1", "i2", "i4", "f4", "f8"})


def _validate_nc4_classic_attr(root: Dataset, name: str, dt_tag: str | None) -> None:
    if root._format == "NETCDF4_CLASSIC" and dt_tag not in _NC4_CLASSIC_ATTR_DTYPES:
        raise ValueError(
            f"attribute {name!r} with type {dt_tag!r} is incompatible with format='NETCDF4_CLASSIC'"
        )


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
            return "strings", [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in value.ravel()]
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
        if ak == "_FillValue" and dtype_spec == "string":
            str_val = bytes(av).decode("utf-8") if isinstance(av, (bytes, bytearray, np.bytes_)) else str(av)
            out.append((ak, "strings", [str_val]))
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


def _extract_scalar_int_index(elem: Any) -> int | None:
    if isinstance(elem, (bool, np.bool_)):
        return None
    if isinstance(elem, (int, np.integer)):
        return int(elem)
    if isinstance(elem, np.ndarray) and elem.ndim == 0 and elem.dtype.kind in {"i", "u"}:
        return int(elem.item())
    return None


def _normalize_scalar_index(
    raw: int,
    dim_len: int,
    axis: int,
    *,
    unlimited_axes: set[int] | None,
) -> int:
    idx = raw + dim_len if raw < 0 else raw
    is_unlim = unlimited_axes is not None and axis in unlimited_axes
    if idx < 0 or (idx >= dim_len and not is_unlim):
        raise IndexError(f"index {raw} out of bounds for axis {axis} with size {dim_len}")
    return idx


def _parse_indexing_key(
    key: Any,
    shape: tuple[int, ...],
    *,
    unlimited_axes: set[int] | None = None,
) -> tuple[list[Any], np.ndarray | None, list[int]]:
    if not isinstance(key, tuple):
        key_tuple: tuple[Any, ...] = (key,)
    else:
        key_tuple = key
    if len(shape) == 0 and (key_tuple == () or key_tuple == (slice(None),) or key_tuple == (Ellipsis,)):
        return [], None, []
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
        scalar_raw = _extract_scalar_int_index(elem)
        if scalar_raw is not None:
            idx = _normalize_scalar_index(scalar_raw, dim_len, axis, unlimited_axes=unlimited_axes)
            normalized.append(idx)
            scalar_axes.append(axis)
        elif isinstance(elem, slice):
            normalized.append(elem)
        elif isinstance(elem, (np.ndarray, list, tuple)):
            arr = np.asarray(elem)
            if arr.size == 0 and arr.ndim == 1:
                normalized.append(np.empty(0, dtype=np.int64))
            elif arr.dtype == np.bool_:
                if arr.ndim != 1 or arr.shape[0] != dim_len:
                    raise IndexError(
                        f"boolean index shape {arr.shape} does not match axis {axis} length {dim_len}"
                    )
                normalized.append(np.flatnonzero(arr).astype(np.int64))
            elif arr.dtype.kind in {"i", "u"}:
                if arr.ndim == 1:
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


def _axis_val_len(
    ax: int,
    non_scalar_axes: list[int],
    val_shape: tuple[int, ...],
) -> int | None:
    if not val_shape:
        return None
    pos = non_scalar_axes.index(ax)
    val_ax = pos - (len(non_scalar_axes) - len(val_shape))
    if 0 <= val_ax < len(val_shape):
        return int(val_shape[val_ax])
    return None


def _resolve_write_slice_range(
    elem: slice,
    dim_len: int,
    *,
    is_unlimited: bool,
    val_len: int | None,
) -> tuple[range, int]:
    """Resolve slice indices and step for variable writes, handling unlimited growth."""
    step = 1 if elem.step is None else int(elem.step)
    if step == 0:
        raise ValueError("slice step cannot be zero")
    if step > 0 and is_unlimited and (elem.stop is None or int(elem.stop) >= 0):
        raw_start = 0 if elem.start is None else int(elem.start)
        start = max(0, raw_start + dim_len) if raw_start < 0 else raw_start
        if elem.stop is None:
            stop = dim_len
            if val_len is not None:
                req = start + (val_len - 1) * step + 1 if val_len > 0 else start
                stop = max(stop, req)
        else:
            stop = int(elem.stop)
        return range(start, stop, step), step
    start, stop, step = elem.indices(dim_len)
    return range(start, stop, step), step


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


def _resolve_valid_bound(
    raw_val: Any,
    raw_dtype: np.dtype[Any],
    working_dtype: np.dtype[Any],
    *,
    is_unsigned_attr: bool,
) -> Any:
    if not is_unsigned_attr:
        return np.asarray(raw_val).item()
    scalar = np.asarray(raw_val).item()
    if isinstance(scalar, float):
        return scalar
    try:
        return _cast_fill_scalar(
            raw_val,
            raw_dtype,
            working_dtype,
            is_unsigned_attr=is_unsigned_attr,
        )
    except OverflowError:
        return scalar


def _normalize_s1_fill(raw_val: Any) -> np.bytes_ | None:
    if isinstance(raw_val, (bytes, np.bytes_)):
        raw_bytes = bytes(raw_val)
    elif isinstance(raw_val, str):
        raw_bytes = raw_val.encode("latin-1")
    else:
        return None
    return np.bytes_(raw_bytes[:1] if raw_bytes else b"\x00")


def _attr_value_matches(actual: Any, expected: Any) -> bool:
    if isinstance(actual, np.ndarray) or isinstance(expected, np.ndarray):
        a_arr = np.asarray(actual)
        e_arr = np.asarray(expected)
        if a_arr.shape != e_arr.shape:
            return False
        try:
            return bool(np.all(a_arr == e_arr))
        except (TypeError, ValueError):
            return False
    try:
        return bool(actual == expected)
    except (TypeError, ValueError):
        return False


def _filter_variables_by_attributes(variables: Iterable[Any], filters: Mapping[str, Any]) -> list[Any]:
    if not filters:
        return []
    matches: list[Any] = []
    for var in variables:
        present_attrs = set(var.ncattrs())
        matched = True
        for key, expected in filters.items():
            present = key in present_attrs
            if callable(expected):
                actual = var.getncattr(key) if present else None
                if not expected(actual):
                    matched = False
                    break
            elif expected is None:
                if present:
                    matched = False
                    break
            else:
                if not present or not _attr_value_matches(var.getncattr(key), expected):
                    matched = False
                    break
        if matched:
            matches.append(var)
    return matches


def _decode_encoding_attr(attrs: Mapping[str, Any]) -> str | None:
    if "_Encoding" not in attrs:
        return None
    raw_enc = attrs["_Encoding"]
    if isinstance(raw_enc, (bytes, bytearray, np.bytes_)):
        return bytes(raw_enc).decode("ascii")
    return str(raw_enc)


def _is_full_trailing_slice(elem: Any, dim_len: int, *, is_unlimited: bool) -> bool:
    if not isinstance(elem, slice):
        return False
    step = 1 if elem.step is None else int(elem.step)
    if step != 1:
        return False
    if is_unlimited:
        if elem.stop is None:
            return elem.start is None or int(elem.start) == 0
        return dim_len > 0 and (elem.start is None or int(elem.start) == 0) and int(elem.stop) == dim_len
    start, stop, step_i = elem.indices(dim_len)
    return step_i == 1 and start == 0 and stop == dim_len


def _maybe_decode_chartostring(
    result: Any,
    *,
    key: Any,
    cur_shape: tuple[int, ...],
    attrs: Mapping[str, Any],
    auto_chartostring: bool,
) -> Any:
    if not auto_chartostring or len(cur_shape) == 0:
        return result
    encoding = _decode_encoding_attr(attrs)
    if encoding is None:
        return result
    normalized, bool_full, scalar_axes = _parse_indexing_key(key, cur_shape)
    if bool_full is not None:
        return result
    last_ax = len(cur_shape) - 1
    if last_ax in scalar_axes:
        return result
    if not _is_full_trailing_slice(normalized[last_ax], cur_shape[last_ax], is_unlimited=False):
        return result
    res_shape = np.shape(result)
    if len(res_shape) == 0 or res_shape[-1] != cur_shape[-1]:
        return result
    return chartostring(result, encoding=encoding)


def _align_encoded_chars(chars: np.ndarray, target_width: int, *, last_dim_unlimited: bool) -> np.ndarray:
    width = chars.shape[-1]
    if width == target_width:
        return chars
    if width > target_width:
        if last_dim_unlimited:
            return chars
        raise ValueError(
            f"encoded character payload width {width} exceeds fixed dimension size {target_width}"
        )
    out = np.zeros((*chars.shape[:-1], target_width), dtype="S1")
    if width > 0:
        out[..., :width] = chars
    return out


def _encode_unicode_elementwise_s1(arr: np.ndarray, encoding: str) -> np.ndarray:
    """Encode an array of single-character Unicode strings into ``S1`` elements."""
    out = np.empty(arr.shape, dtype="S1")
    for idx, item in np.ndenumerate(arr):
        encoded = str(item).encode(encoding)
        if len(encoded) > 1:
            raise ValueError(f"encoded character {item!r} ({len(encoded)} bytes) exceeds single S1 element")
        out[idx] = encoded
    return out


def _build_outer_index_tuple(
    elems: Sequence[Any],
    shape: tuple[int, ...],
    scalar_axes: Sequence[int],
) -> tuple[Any, ...]:
    scalar_set = set(scalar_axes)
    non_scalar_axes = [ax for ax in range(len(shape)) if ax not in scalar_set]
    n_ns = len(non_scalar_axes)
    outer_idx: list[Any] = []
    ns_pos = 0
    for ax, loc in enumerate(elems):
        if ax in scalar_set:
            outer_idx.append(loc)
        else:
            vec = loc if isinstance(loc, np.ndarray) else np.arange(*loc.indices(shape[ax]), dtype=np.int64)
            shape_vec = [1] * n_ns
            shape_vec[ns_pos] = int(vec.size)
            outer_idx.append(vec.reshape(shape_vec))
            ns_pos += 1
    return tuple(outer_idx)


def _coerce_compound_value(value: Any, dt: np.dtype[Any]) -> Any:
    """Convert sequences or object arrays of field-name mappings into a structured array."""
    if isinstance(value, np.ndarray) and value.dtype != np.dtype(object):
        return value
    if not isinstance(value, (list, tuple, np.ndarray)):
        return value
    arr = np.asarray(value, dtype=object)
    if not any(isinstance(item, Mapping) for item in arr.ravel()):
        return value
    out = np.zeros(arr.shape, dtype=dt)
    for idx in np.ndindex(arr.shape):
        item = arr[idx]
        if isinstance(item, Mapping):
            for fname, fval in item.items():
                out[idx][fname] = fval
        elif item is not None:
            out[idx] = item
    return out


def _or_mask(mask_arr: np.ndarray | None, cond: np.ndarray) -> np.ndarray:
    if mask_arr is None:
        return cond
    np.logical_or(mask_arr, cond, out=mask_arr)
    return mask_arr


def _apply_mask_and_scale(
    raw: np.ndarray,
    dtype_tag: str,
    attrs: Mapping[str, Any],
    *,
    auto_mask: bool,
    auto_scale: bool,
    always_mask: bool,
) -> Any:
    if dtype_tag in {"object", "string"} or raw.dtype.kind == "V" or raw.dtype == np.dtype(object):
        return raw
    if dtype_tag == "S1":
        if not auto_mask or ("_FillValue" not in attrs and "missing_value" not in attrs and not always_mask):
            return raw
        mask_arr: np.ndarray | None = None
        fill_s1: np.bytes_ | None = None
        if "_FillValue" in attrs:
            fill_s1 = _normalize_s1_fill(attrs["_FillValue"])
            if fill_s1 is not None:
                mask_arr = raw == fill_s1
        if "missing_value" in attrs:
            for mv in np.atleast_1d(np.asarray(attrs["missing_value"])):
                mv_s1 = _normalize_s1_fill(mv)
                if mv_s1 is not None:
                    mask_arr = _or_mask(mask_arr, raw == mv_s1)
        if always_mask or (mask_arr is not None and bool(mask_arr.any())):
            eff_mask = mask_arr if mask_arr is not None else np.zeros(raw.shape, dtype=bool)
            if raw.ndim == 0 and bool(eff_mask.item()):
                return np.ma.masked
            return np.ma.MaskedArray(
                raw,
                mask=eff_mask,
                fill_value=fill_s1 if fill_s1 is not None else np.bytes_(b"\x00"),
            )
        return raw
    is_unsigned_attr = str(attrs.get("_Unsigned", "")).strip().lower() == "true"
    working = raw
    if is_unsigned_attr and working.dtype.kind == "i":
        working = working.view(np.dtype(f"u{working.dtype.itemsize}"))

    mask: np.ndarray | None = None
    fill_val: Any = None
    if auto_mask:
        mask_arr = None
        if "_FillValue" in attrs:
            fv_cast = _cast_fill_scalar(
                attrs["_FillValue"],
                raw.dtype,
                working.dtype,
                is_unsigned_attr=is_unsigned_attr,
            )
            fill_val = fv_cast
            if np.issubdtype(working.dtype, np.floating) and np.isnan(fv_cast):
                mask_arr = np.isnan(working)
            else:
                mask_arr = working == fv_cast
        elif not is_unsigned_attr and dtype_tag in default_fillvals and dtype_tag != "S1":
            fill_val = default_fillvals[dtype_tag]
            fv_cast = np.asarray(fill_val, dtype=working.dtype).item()
            mask_arr = working == fv_cast
        if "missing_value" in attrs:
            for mv in np.atleast_1d(np.asarray(attrs["missing_value"])):
                mv_cast = _cast_fill_scalar(
                    mv,
                    raw.dtype,
                    working.dtype,
                    is_unsigned_attr=is_unsigned_attr,
                )
                if np.issubdtype(working.dtype, np.floating) and np.isnan(mv_cast):
                    cond = np.isnan(working)
                else:
                    cond = working == mv_cast
                mask_arr = _or_mask(mask_arr, cond)
        if "valid_range" in attrs:
            vr = np.asarray(attrs["valid_range"]).ravel()
            if vr.size == 2:
                lo = _resolve_valid_bound(vr[0], raw.dtype, working.dtype, is_unsigned_attr=is_unsigned_attr)
                hi = _resolve_valid_bound(vr[1], raw.dtype, working.dtype, is_unsigned_attr=is_unsigned_attr)
                mask_arr = _or_mask(mask_arr, (working < lo) | (working > hi))
        else:
            if "valid_min" in attrs:
                vmin = _resolve_valid_bound(
                    attrs["valid_min"],
                    raw.dtype,
                    working.dtype,
                    is_unsigned_attr=is_unsigned_attr,
                )
                mask_arr = _or_mask(mask_arr, working < vmin)
            if "valid_max" in attrs:
                vmax = _resolve_valid_bound(
                    attrs["valid_max"],
                    raw.dtype,
                    working.dtype,
                    is_unsigned_attr=is_unsigned_attr,
                )
                mask_arr = _or_mask(mask_arr, working > vmax)
        if always_mask:
            mask = mask_arr if mask_arr is not None else np.zeros(working.shape, dtype=bool)
        elif mask_arr is not None and bool(mask_arr.any()):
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
            if out.ndim == 0 and bool(mask.item()):
                return np.ma.masked
            return np.ma.MaskedArray(
                out,
                mask=mask,
                fill_value=fill_val
                if fill_val is not None
                else default_fillvals.get(f"{out.dtype.kind}{out.dtype.itemsize}"),
            )
        return out

    if mask is not None:
        if working.ndim == 0 and bool(mask.item()):
            return np.ma.masked
        return np.ma.MaskedArray(working, mask=mask, fill_value=fill_val)
    return working


_QUANTIZE_MODE_ATTRS: dict[str, str] = {
    "bitgroom": "_QuantizeBitGroomNumberOfSignificantDigits",
    "granularbitround": "_QuantizeGranularBitRoundNumberOfSignificantDigits",
    "granular_bitround": "_QuantizeGranularBitRoundNumberOfSignificantDigits",
    "granular_bit_round": "_QuantizeGranularBitRoundNumberOfSignificantDigits",
    "bitround": "_QuantizeBitRoundNumberOfSignificantBits",
    "bit_round": "_QuantizeBitRoundNumberOfSignificantBits",
}

_QUANTIZE_CANONICAL_MODES: dict[str, str] = {
    "bitgroom": "BitGroom",
    "granularbitround": "GranularBitRound",
    "granular_bitround": "GranularBitRound",
    "granular_bit_round": "GranularBitRound",
    "bitround": "BitRound",
    "bit_round": "BitRound",
}

_QUANTIZE_ATTR_TO_MODE: dict[str, str] = {
    "_QuantizeBitGroomNumberOfSignificantDigits": "BitGroom",
    "_QuantizeGranularBitRoundNumberOfSignificantDigits": "GranularBitRound",
    "_QuantizeBitRoundNumberOfSignificantBits": "BitRound",
}


def _build_extra_filter_entry(
    comp_name: str,
    elem_size: int,
    complevel: int | None,
    *,
    blosc_shuffle: int | None = None,
    last_chunk: int | None = None,
) -> dict[str, Any] | None:
    level = 5 if complevel is None else int(complevel)
    if comp_name == "zstd":
        return {"id": 32015, "name": "zstd", "client_data": [max(1, level)]}
    if comp_name == "bzip2":
        return {"id": 307, "name": "bzip2", "client_data": [max(1, min(9, level))]}
    if comp_name == "szip":
        ppb = 16
        scanline = min(ppb * 4096, max(ppb, int(last_chunk))) if last_chunk is not None else ppb * 8
        return {
            "id": 4,
            "name": "szip",
            "client_data": [40, ppb, max(1, elem_size) * 8, scanline],
        }
    if comp_name == "lz4":
        return {"id": 32004, "name": "lz4", "client_data": []}
    if comp_name.startswith(("blosc2", "blosc")):
        from .write import _BLOSC_CNAME_TO_CODE

        cid = 32026 if comp_name.startswith("blosc2") else 32001
        b_shuf = 1 if blosc_shuffle is None else int(blosc_shuffle)
        cname_code = next(
            (code for suf, code in _BLOSC_CNAME_TO_CODE.items() if suf and comp_name.endswith(suf)),
            0,
        )
        return {
            "id": cid,
            "name": comp_name,
            "client_data": [
                2,
                1,
                max(1, elem_size),
                0,
                min(9, max(0, level)),
                b_shuf,
                cname_code,
            ],
        }
    if comp_name.startswith("bitshuffle"):
        from .write import _BITSHUFFLE_MODE_TO_CODE

        comp_code = _BITSHUFFLE_MODE_TO_CODE.get(comp_name, 0)
        client_data = [0, 0, max(1, elem_size), 0, comp_code]
        if comp_name == "bitshuffle_zstd":
            client_data.append(max(1, int(level)))
        return {
            "id": 32008,
            "name": comp_name,
            "client_data": client_data,
        }
    return None


def _coerce_variable_array(
    data: Any,
    *,
    dtype: Any = None,
    copy: bool | None = None,
    backing_array: np.ndarray | None = None,
) -> np.ndarray:
    arr = np.asanyarray(data)
    if dtype is not None:
        arr = np.asanyarray(arr, dtype=dtype)
    if copy and backing_array is not None:
        raw_view = arr.data if np.ma.isMaskedArray(arr) else arr
        if np.shares_memory(raw_view, backing_array):
            return arr.copy()
    return arr


_COMPAT_UDT_READ_KWARGS: dict[str, Any] = {
    "decode_complex": False,
    "compound_mode": "structured",
    "enum_mode": "int",
}


class _AttrObject:
    """Shared dynamic attribute and ``*ncattr*`` accessors for groups and variables."""

    _RESERVED_NAMES: frozenset[str] = frozenset()
    _INTERNAL_ATTRS: frozenset[str] = frozenset()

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

    def _is_internal_or_reserved(self, name: str) -> bool:
        return (
            (name.startswith("__") and name.endswith("__"))
            or name in self._INTERNAL_ATTRS
            or name in self._RESERVED_NAMES
        )

    def __getattr__(self, name: str) -> Any:
        if self._is_internal_or_reserved(name):
            raise AttributeError(name)
        store = object.__getattribute__(self, "_attr_store")()
        if name in store:
            return store[name]
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def __setattr__(self, name: str, value: Any) -> None:
        if self._is_internal_or_reserved(name):
            object.__setattr__(self, name, value)
            return
        self._on_set_attr(name, value)

    def __delattr__(self, name: str) -> None:
        if self._is_internal_or_reserved(name):
            object.__delattr__(self, name)
            return
        self._on_del_attr(name)


class Variable(_AttrObject):
    """``netCDF4``-compatible variable supporting auto-mask/scale, fancy indexing, and writes."""

    _RESERVED_NAMES = frozenset({"name", "dimensions", "dtype", "datatype"})
    _INTERNAL_ATTRS = frozenset(
        {
            "_group",
            "_attrs",
            "_dtype_tag",
            "_udt_info",
            "_storage",
            "_write_spec",
            "_staged_data",
            "_auto_mask",
            "_auto_scale",
            "_always_mask",
            "_auto_chartostring",
        }
    )

    def __init__(
        self,
        group: Group,
        name: str,
        dimensions: tuple[str, ...],
        dtype_tag: str,
        np_dtype: Any,
        attrs: dict[str, Any] | None = None,
        *,
        datatype: Any = None,
        udt_info: Mapping[str, Any] | None = None,
        storage: Mapping[str, Any] | None = None,
        write_spec: dict[str, Any] | None = None,
        staged_data: np.ndarray | None = None,
        auto_mask: bool = True,
        auto_scale: bool = True,
        always_mask: bool = False,
        auto_chartostring: bool = True,
    ) -> None:
        self.__dict__.update(
            {
                "_group": group,
                "_attrs": attrs,
                "_dtype_tag": dtype_tag,
                "_udt_info": dict(udt_info) if udt_info is not None else None,
                "_storage": dict(storage) if storage is not None else None,
                "_write_spec": write_spec,
                "_staged_data": staged_data,
                "_auto_mask": bool(auto_mask),
                "_auto_scale": bool(auto_scale),
                "_always_mask": bool(always_mask),
                "_auto_chartostring": bool(auto_chartostring),
                "name": name,
                "dimensions": dimensions,
                "dtype": np_dtype,
                "datatype": np_dtype if datatype is None else datatype,
            }
        )

    def _udt_kind(self) -> str | None:
        if self._udt_info is not None:
            kind = self._udt_info.get("kind")
            if kind is not None:
                return str(kind)
        if self._dtype_tag == "string":
            return "string"
        return None

    def _attr_store(self) -> dict[str, Any]:
        root = self._group._root()
        if root._closed:
            raise RuntimeError("Dataset is closed")
        attrs = self.__dict__["_attrs"]
        if attrs is None:
            handle = root._handle
            if handle is not None and hasattr(handle, "variable_attrs"):
                attrs = dict(handle.variable_attrs(self.name, group_path=self._group._rel_path()))
            else:
                attrs = {}
            self.__dict__["_attrs"] = attrs
        return attrs

    def _ensure_storage(self) -> dict[str, Any] | None:
        root = self._group._root()
        if root._closed:
            raise RuntimeError("Dataset is closed")
        storage = self.__dict__["_storage"]
        if storage is None and self._write_spec is None:
            handle = root._handle
            if handle is not None and hasattr(handle, "variable_storage_meta"):
                storage = dict(handle.variable_storage_meta(self.name, group_path=self._group._rel_path()))
                self.__dict__["_storage"] = storage
        return storage

    def _full_path(self) -> str:
        return _qualify_path(self._group.path, self.name)

    def _require_writable_root(self) -> Dataset:
        root = self._group._root()
        if root._closed:
            raise RuntimeError("Dataset is closed")
        if root._mode == "r":
            raise RuntimeError("Dataset is opened read-only")
        return root

    def _on_set_attr(self, name: str, value: Any) -> None:
        root = self._require_writable_root()
        dt_tag, norm_val = _attr_value_and_tag(value)
        _validate_nc4_classic_attr(root, name, dt_tag)
        if root._editor is not None:
            root._editor.set_attribute(self._full_path(), name, norm_val, dtype_tag=dt_tag)
        self._attr_store()[name] = value
        root._dirty = True

    def _on_del_attr(self, name: str) -> None:
        root = self._require_writable_root()
        store = self._attr_store()
        if name not in store:
            raise AttributeError(f"NetCDF: Attribute not found: {name!r}")
        if root._editor is not None:
            root._editor.delete_attribute(self._full_path(), name)
        del store[name]
        root._dirty = True

    def group(self) -> Group:
        return self._group

    def get_dims(self) -> tuple[Dimension, ...]:
        if self._group._root()._closed:
            raise RuntimeError("Dataset is closed")
        return tuple(self._group._lookup_dimension(dname) for dname in self.dimensions)

    def get_fill_value(self) -> Any:
        return self._effective_fill_value()

    def quantization(self) -> tuple[int, str] | None:
        if self._group._root()._closed:
            raise RuntimeError("Dataset is closed")
        if self._write_spec is not None and self._write_spec.get("quantize_digits") is not None:
            digits = int(self._write_spec["quantize_digits"])
            raw_mode = self._write_spec.get("quantize_mode")
            mode_key = (str(raw_mode) if raw_mode is not None else "bitgroom").strip().lower()
            mode = _QUANTIZE_CANONICAL_MODES.get(
                mode_key, str(raw_mode) if raw_mode is not None else "BitGroom"
            )
            return (digits, mode)
        attrs = self._attr_store()
        for attr_name, mode_name in _QUANTIZE_ATTR_TO_MODE.items():
            if attr_name in attrs:
                return (int(np.asarray(attrs[attr_name]).item()), mode_name)
        return None

    def __len__(self) -> int:
        if self.ndim == 0:
            raise TypeError("len() of unsized object")
        return self.shape[0]

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
        return _coerce_variable_array(
            self[...],
            dtype=dtype,
            copy=copy,
            backing_array=self._staged_data,
        )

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

    @property
    def chartostring(self) -> bool:
        return self._auto_chartostring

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

    def set_auto_chartostring(self, value: bool) -> None:
        object.__setattr__(self, "_auto_chartostring", bool(value))

    def chunking(self) -> str | list[int]:
        storage = self._ensure_storage()
        if storage is not None and storage.get("layout") == "chunked":
            chunks = storage.get("chunks")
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
        storage = self._ensure_storage()
        if storage is not None:
            for flt in storage.get("filters") or []:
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
                    if cdata:
                        out["complevel"] = int(flt.get("level", cdata[0]))
                elif fid == 32015:
                    out["zstd"] = True
                    if cdata:
                        out["complevel"] = int(flt.get("level", cdata[0]))
                elif fid in {32001, 32026}:
                    out["blosc"] = True
                    if len(cdata) >= 5:
                        out["complevel"] = int(cdata[4])
                    elif cdata:
                        out["complevel"] = int(cdata[0])
        elif self._write_spec is not None:
            lvl = self._write_spec.get("deflate_level")
            comp = str(self._write_spec.get("compression") or "").strip().lower()
            out["zlib"] = lvl is not None
            spec_lvl = self._write_spec.get("complevel")
            if lvl is not None:
                out["complevel"] = int(lvl)
            elif spec_lvl is not None and (
                comp in {"zlib", "deflate", "zstd", "bzip2"} or comp.startswith("blosc")
            ):
                out["complevel"] = int(spec_lvl)
            else:
                out["complevel"] = 0
            out["shuffle"] = bool(self._write_spec.get("shuffle", False))
            out["fletcher32"] = bool(self._write_spec.get("fletcher32", False))
            if comp == "zstd":
                out["zstd"] = True
            elif comp == "bzip2":
                out["bzip2"] = True
            elif comp.startswith("blosc"):
                out["blosc"] = True
            elif comp == "szip":
                out["szip"] = True
        return out

    def endian(self) -> str:
        storage = self._ensure_storage()
        if storage is not None and storage.get("byte_order") in {"little", "big"}:
            return str(storage["byte_order"])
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

    def _staged_index(self, key: Any, cur_shape: tuple[int, ...]) -> tuple[Any, bool]:
        if len(cur_shape) == 0:
            if (
                key is Ellipsis
                or (isinstance(key, tuple) and len(key) == 0)
                or (isinstance(key, slice) and key == slice(None))
            ):
                return ((), False)
            _parse_indexing_key(key, cur_shape)
            return ((), False)
        normalized, bool_full, scalar_axes = _parse_indexing_key(key, cur_shape)
        if bool_full is not None:
            return (bool_full, True)
        for ax, elem in enumerate(normalized):
            if isinstance(elem, np.ndarray):
                dim_len = cur_shape[ax]
                if bool(np.any(elem < 0)) or bool(np.any(elem >= dim_len)):
                    raise IndexError(f"fancy index out of bounds for axis {ax} with size {dim_len}")
        has_fancy = any(isinstance(e, np.ndarray) for e in normalized)
        if not has_fancy:
            return (tuple(normalized), False)
        return (_build_outer_index_tuple(normalized, cur_shape, scalar_axes), True)

    def _read_raw(self, key: Any) -> np.ndarray:
        root = self._group._root()
        if root._closed:
            raise RuntimeError("Dataset is closed")
        cur_shape = self.shape
        if self._staged_data is not None:
            staged_key, _ = self._staged_index(key, self._staged_data.shape)
            return np.asarray(self._staged_data[staged_key])
        if root._handle is None and root._editor is not None:
            return root._with_read_handle(lambda h: self._read_raw_from_handle(h, key, cur_shape))
        handle = root._handle
        if handle is not None:
            return self._read_raw_from_handle(handle, key, cur_shape)
        staged_buf = self._init_staged_buffer(cur_shape)
        staged_key, _ = self._staged_index(key, staged_buf.shape)
        return np.asarray(staged_buf[staged_key])

    def _read_raw_from_handle(
        self,
        handle: NcFileHandle,
        key: Any,
        cur_shape: tuple[int, ...],
    ) -> np.ndarray:
        udt_kind = self._udt_kind()
        is_udt_or_str = udt_kind is not None or self._dtype_tag in {"object", "string"}
        udt_kwargs: dict[str, Any] = _COMPAT_UDT_READ_KWARGS if is_udt_or_str else {}
        normalized, bool_full, _scalar_axes = _parse_indexing_key(key, cur_shape)
        is_full_native_udt = (
            bool_full is None
            and len(cur_shape) > 0
            and udt_kind in {"enum", "compound"}
            and all(
                isinstance(elem, slice) and elem.indices(cur_shape[ax]) == (0, cur_shape[ax], 1)
                for ax, elem in enumerate(normalized)
            )
        )
        if bool_full is not None or len(cur_shape) == 0 or is_full_native_udt:
            full = np.asarray(
                handle.read_variable(
                    self.name,
                    group_path=self._group._rel_path(),
                    **udt_kwargs,
                )
            )
            if self._dtype_tag == "S1":
                full = full.view("S1")
            return full[bool_full] if bool_full is not None else full
        if is_udt_or_str:
            axes = encode_outer_axes(tuple(normalized), cur_shape)
            return np.asarray(
                handle.read_outer(
                    self.name,
                    axes,
                    group_path=self._group._rel_path(),
                    **udt_kwargs,
                )
            )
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
        udt_kind = self._udt_kind()
        if udt_kind == "string":
            if raw.ndim == 0:
                val = raw.item()
                return "" if val is None else str(val)
            return raw
        if udt_kind == "vlen":
            if raw.ndim == 0 and raw.dtype == np.dtype(object):
                return raw.item()
            return raw
        if udt_kind == "compound":
            if self.ndim > 0 and raw.ndim == 0:
                if raw.dtype.kind == "V":
                    return raw[()]
                if raw.dtype == np.dtype(object):
                    return raw.item()
            return raw
        if udt_kind in {"opaque", "array"}:
            if self.ndim > 0 and raw.ndim == 0 and raw.dtype == np.dtype(object):
                return raw.item()
            return raw
        if udt_kind == "enum":
            if not self._auto_mask:
                return raw
            base_tag = (
                str(self._udt_info["base"])
                if self._udt_info and "base" in self._udt_info
                else self._dtype_tag
            )
            return _apply_mask_and_scale(
                raw,
                base_tag,
                self._attr_store(),
                auto_mask=self._auto_mask,
                auto_scale=False,
                always_mask=self._always_mask,
            )
        if self._auto_mask or self._auto_scale:
            attrs = self._attr_store()
            result: Any = _apply_mask_and_scale(
                raw,
                self._dtype_tag,
                attrs,
                auto_mask=self._auto_mask,
                auto_scale=self._auto_scale,
                always_mask=self._always_mask,
            )
        else:
            attrs = self._attr_store() if (self._dtype_tag == "S1" and self._auto_chartostring) else {}
            result = raw
        if self._dtype_tag == "S1" and self._auto_chartostring:
            return _maybe_decode_chartostring(
                result,
                key=key,
                cur_shape=self.shape,
                attrs=attrs,
                auto_chartostring=self._auto_chartostring,
            )
        return result

    def _init_staged_buffer(self, shape: tuple[int, ...]) -> np.ndarray:
        spec = (self._write_spec or {}).get("dtype_spec", self._dtype_tag)
        if isinstance(spec, dict) and spec.get("kind") == "compound":
            fill_le = (self._write_spec or {}).get("fill_value_le")
            if isinstance(fill_le, (bytes, bytearray)) and len(fill_le) == self.dtype.itemsize:
                fill_elem = np.frombuffer(fill_le, dtype=self.dtype.newbyteorder("<"))[0]
                return np.full(shape, fill_elem, dtype=self.dtype)
            return np.zeros(shape, dtype=self.dtype)
        if isinstance(spec, dict) and spec.get("kind") == "enum":
            fill = self._attr_store().get("_FillValue", 0)
            return np.full(shape, fill, dtype=self.dtype)
        if self._dtype_tag in {"object", "string"}:
            arr = np.empty(shape, dtype=object)
            if self._udt_kind() == "string" or self._dtype_tag == "string":
                arr.fill(self._attr_store().get("_FillValue", ""))
            else:
                arr.fill(None)
            return arr
        fill = self._attr_store().get("_FillValue", default_fillvals.get(self._dtype_tag, 0))
        if self._dtype_tag == "S1" and isinstance(fill, str):
            fill = fill.encode("latin-1")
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

    def _effective_fill_value(self) -> Any:
        attrs = self._attr_store()
        if "_FillValue" in attrs:
            return attrs["_FillValue"]
        udt_kind = self._udt_kind()
        if udt_kind == "string" or self._dtype_tag == "string":
            return ""
        if udt_kind in {"vlen", "opaque", "array"} or (
            self._dtype_tag == "object"
            and isinstance(self.dtype, np.dtype)
            and self.dtype == np.dtype(object)
        ):
            spec = (self._write_spec or {}).get("dtype_spec", self._dtype_tag)
            return "" if spec == "string" else None
        if udt_kind == "enum" and self._udt_info and "base" in self._udt_info:
            return default_fillvals.get(str(self._udt_info["base"]), 0)
        return default_fillvals.get(self._dtype_tag, 0)

    def _pack_for_write(self, arr: np.ndarray, *, is_unsigned_attr: bool) -> np.ndarray:
        attrs = self._attr_store()
        out = np.asarray(arr, dtype=np.float64)
        if "add_offset" in attrs:
            out = out - float(np.asarray(attrs["add_offset"]).item())
        if "scale_factor" in attrs:
            out = out / float(np.asarray(attrs["scale_factor"]).item())
        target_dtype = (
            np.dtype(f"u{self.dtype.itemsize}") if is_unsigned_attr and self.dtype.kind == "i" else self.dtype
        )
        if target_dtype.kind in {"i", "u"}:
            out = np.rint(out)
        packed = out.astype(target_dtype)
        return packed.view(self.dtype) if target_dtype != self.dtype else packed

    def _pack_scalar_or_array(self, arr: np.ndarray, *, should_scale: bool, is_unsigned_attr: bool) -> Any:
        if not should_scale:
            return arr
        packed = self._pack_for_write(arr, is_unsigned_attr=is_unsigned_attr)
        return packed.item() if arr.ndim == 0 else packed

    def _apply_s1_unicode_mask(
        self,
        out: np.ndarray,
        value: np.ma.MaskedArray[Any, Any],
        data: np.ndarray,
    ) -> np.ndarray:
        if not self._auto_mask:
            return out
        mask = np.ma.getmaskarray(value)
        fill_s1 = _normalize_s1_fill(self._effective_fill_value())
        fill_byte = fill_s1 if fill_s1 is not None else np.bytes_(b"\x00")
        if data.ndim == 0:
            if bool(mask.item()):
                out[...] = fill_byte
        elif bool(np.any(mask)):
            out[mask, ...] = fill_byte
        return out

    def _encode_s1_unicode_value(
        self,
        value: Any,
        encoding: str,
        *,
        key: Any,
        cur_shape: tuple[int, ...],
    ) -> Any | None:
        if self.ndim == 0:
            return None
        unlim_axes = {
            ax for ax, dn in enumerate(self.dimensions) if self._group._lookup_dimension(dn).isunlimited()
        }
        normalized, bool_full, scalar_axes = _parse_indexing_key(key, cur_shape, unlimited_axes=unlim_axes)
        last_ax = self.ndim - 1
        last_dim_unlim = last_ax in unlim_axes
        target_width = cur_shape[last_ax]
        is_full_last = (
            bool_full is None
            and last_ax not in scalar_axes
            and _is_full_trailing_slice(normalized[last_ax], target_width, is_unlimited=last_dim_unlim)
        )
        target_prefix_ndim = len([ax for ax in range(last_ax) if ax not in set(scalar_axes)])

        is_masked = np.ma.isMaskedArray(value)
        arr: np.ndarray | None
        if is_masked:
            if value is np.ma.masked:
                return None
            arr = np.asarray(value.data)
            if arr.dtype.kind != "U":
                return None
        elif isinstance(value, str):
            arr = None
        elif isinstance(value, np.ndarray):
            if value.dtype.kind != "U":
                return None
            arr = value
        elif isinstance(value, (list, tuple)):
            try:
                arr = np.asarray(value)
            except ValueError:
                return None
            if arr.dtype.kind != "U":
                return None
        else:
            return None

        if isinstance(value, str):
            if is_full_last:
                chars = stringtochar(np.asarray(value, dtype=f"U{max(1, len(value))}"), encoding=encoding)
                return _align_encoded_chars(chars, target_width, last_dim_unlimited=last_dim_unlim)
            encoded = value.encode(encoding)
            if bool_full is not None or last_ax in scalar_axes:
                if len(encoded) > 1:
                    raise ValueError(
                        f"encoded character {value!r} ({len(encoded)} bytes) exceeds single S1 element"
                    )
                return np.asarray(encoded, dtype="S1")
            return np.frombuffer(encoded, dtype="S1").copy()

        assert arr is not None
        if is_full_last and arr.ndim <= target_prefix_ndim:
            chars = stringtochar(arr, encoding=encoding)
            out = _align_encoded_chars(chars, target_width, last_dim_unlimited=last_dim_unlim)
            return self._apply_s1_unicode_mask(out, value, arr) if is_masked else out

        if bool_full is None and last_ax not in scalar_axes and arr.ndim <= target_prefix_ndim:
            elem = normalized[last_ax]
            chars = stringtochar(arr, encoding=encoding)
            if isinstance(elem, slice):
                allow_unlim = (
                    last_dim_unlim and elem.stop is None and (elem.step is None or int(elem.step) > 0)
                )
                idxs, _step = _resolve_write_slice_range(
                    elem,
                    target_width,
                    is_unlimited=last_dim_unlim,
                    val_len=chars.shape[-1] if allow_unlim else None,
                )
                slice_width = len(idxs)
            else:
                allow_unlim = False
                slice_width = int(np.asarray(elem).size)
            out = _align_encoded_chars(chars, slice_width, last_dim_unlimited=allow_unlim)
            return self._apply_s1_unicode_mask(out, value, arr) if is_masked else out

        out = _encode_unicode_elementwise_s1(arr, encoding)
        return self._apply_s1_unicode_mask(out, value, arr) if is_masked else out

    def _prepare_write_value(
        self, value: Any, *, key: Any = slice(None), cur_shape: tuple[int, ...] = ()
    ) -> Any:
        attrs = self._attr_store()
        if self._dtype_tag == "S1" and self._auto_chartostring:
            encoding = _decode_encoding_attr(attrs)
            if encoding is not None:
                encoded = self._encode_s1_unicode_value(
                    value, encoding, key=key, cur_shape=cur_shape or self.shape
                )
                if encoded is not None:
                    return encoded
        spec = (self._write_spec or {}).get("dtype_spec", self._dtype_tag)
        udt_kind = self._udt_kind()
        is_udt = isinstance(spec, dict) or udt_kind is not None
        is_obj_target = (
            udt_kind in {"string", "vlen", "opaque", "array"}
            or self._dtype_tag == "string"
            or (
                self._dtype_tag == "object"
                and (not isinstance(self.dtype, np.dtype) or self.dtype == np.dtype(object))
            )
        )
        should_scale = (
            self._auto_scale
            and not is_udt
            and not is_obj_target
            and self._dtype_tag != "S1"
            and ("scale_factor" in attrs or "add_offset" in attrs)
        )
        is_unsigned_attr = str(attrs.get("_Unsigned", "")).strip().lower() == "true"
        if not np.ma.isMaskedArray(value):
            if not should_scale:
                return value
            return self._pack_scalar_or_array(
                np.asarray(value), should_scale=True, is_unsigned_attr=is_unsigned_attr
            )
        if not self._auto_mask:
            return self._pack_scalar_or_array(
                np.asarray(value.data),
                should_scale=should_scale,
                is_unsigned_attr=is_unsigned_attr,
            )
        fill = self._effective_fill_value()
        mask = np.ma.getmaskarray(value)
        if is_obj_target:
            if value is np.ma.masked:
                return fill
            data = np.asarray(value.data, dtype=object)
            if data.ndim == 0:
                return fill if bool(mask.item()) else data.item()
            out = data.copy()
            out[mask] = fill
            return out
        if self._dtype_tag == "S1":
            if isinstance(fill, str):
                fill_s1 = fill.encode("latin-1")
            elif isinstance(fill, (bytes, np.bytes_)):
                fill_s1 = bytes(fill)
            else:
                fill_s1 = bytes(np.asarray(fill, dtype="S1").tobytes())
            if value is np.ma.masked:
                return np.asarray(fill_s1, dtype="S1")
            data = np.asarray(value.data, dtype="S1")
            if data.ndim == 0:
                return np.asarray(fill_s1 if bool(mask.item()) else data.item(), dtype="S1")
            out = data.copy()
            if bool(np.any(mask)):
                out[mask] = np.asarray(fill_s1, dtype="S1")
            return out
        if is_unsigned_attr and self.dtype.kind == "i":
            raw_fill = np.asarray(fill).item()
            if isinstance(raw_fill, (int, np.integer)) and int(raw_fill) > int(np.iinfo(self.dtype).max):
                fill_scalar = np.asarray(raw_fill, dtype=f"u{self.dtype.itemsize}").view(self.dtype).item()
            else:
                fill_scalar = np.asarray(fill, dtype=self.dtype).item()
        else:
            fill_scalar = np.asarray(fill, dtype=self.dtype).item()
        if value is np.ma.masked:
            return fill_scalar
        data = np.asarray(value.data)
        if data.ndim == 0:
            if bool(mask.item()):
                return fill_scalar
            return (
                self._pack_for_write(data, is_unsigned_attr=is_unsigned_attr).item()
                if should_scale
                else np.asarray(data.item(), dtype=self.dtype).item()
            )
        has_masked = bool(np.any(mask))
        if not has_masked:
            return (
                self._pack_for_write(data, is_unsigned_attr=is_unsigned_attr)
                if should_scale
                else np.asarray(data, dtype=self.dtype)
            )
        out = np.empty(data.shape, dtype=self.dtype)
        out[mask] = fill_scalar
        unmasked = ~mask
        if bool(np.any(unmasked)):
            out[unmasked] = (
                self._pack_for_write(data[unmasked], is_unsigned_attr=is_unsigned_attr)
                if should_scale
                else np.asarray(data[unmasked], dtype=self.dtype)
            )
        return out

    def __setitem__(self, key: Any, value: Any) -> None:
        root = self._require_writable_root()
        cur_shape = self.shape
        value = self._prepare_write_value(value, key=key, cur_shape=cur_shape)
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
        staged_key_input: Any = key
        if self.ndim > 0:
            cur_staged_shape = self._staged_data.shape
            unlim_axes = {
                ax for ax, dn in enumerate(self.dimensions) if self._group._lookup_dimension(dn).isunlimited()
            }
            normalized, bool_full, scalar_axes = _parse_indexing_key(
                key,
                cur_staged_shape,
                unlimited_axes=unlim_axes,
            )
            if bool_full is not None:
                if not bool(np.any(bool_full)):
                    return
            else:
                new_shape = list(cur_staged_shape)
                non_scalar_axes = [ax for ax in range(self.ndim) if ax not in set(scalar_axes)]
                resolved_elems = list(normalized)
                for ax, elem in enumerate(normalized):
                    is_unlim = ax in unlim_axes
                    if isinstance(elem, int):
                        if is_unlim and elem >= new_shape[ax]:
                            new_shape[ax] = elem + 1
                    elif isinstance(elem, slice):
                        idxs, step = _resolve_write_slice_range(
                            elem,
                            cur_staged_shape[ax],
                            is_unlimited=is_unlim,
                            val_len=_axis_val_len(ax, non_scalar_axes, val_shape),
                        )
                        if len(idxs) == 0:
                            return
                        if is_unlim and step > 0:
                            req_end = idxs[-1] + 1
                            if req_end > new_shape[ax]:
                                new_shape[ax] = req_end
                            resolved_elems[ax] = slice(idxs[0], idxs[-1] + 1, step)
                    elif isinstance(elem, np.ndarray) and elem.size == 0:
                        return
                if tuple(new_shape) != cur_staged_shape:
                    resized = self._init_staged_buffer(tuple(new_shape))
                    old_slices = tuple(slice(0, s) for s in cur_staged_shape)
                    resized[old_slices] = self._staged_data
                    object.__setattr__(self, "_staged_data", resized)
                    for ax, size in enumerate(new_shape):
                        dim = self._group._lookup_dimension(self.dimensions[ax])
                        if size > dim.size:
                            self._sync_sibling_staged_for_dim(dim, size)
                    staged_key_input = tuple(resolved_elems)
        staged_key, is_fancy_copy = self._staged_index(staged_key_input, self._staged_data.shape)
        if is_compound and isinstance(value, Mapping):
            if is_fancy_copy:
                cur_slot = self._staged_data[staged_key].copy()
                for fname, fval in value.items():
                    cur_slot[fname] = fval
                self._staged_data[staged_key] = cur_slot
            else:
                target_slot = self._staged_data[staged_key]
                for fname, fval in value.items():
                    target_slot[fname] = fval
        elif is_compound and self._staged_data.dtype.kind == "V":
            self._staged_data[staged_key] = _coerce_compound_value(value, self._staged_data.dtype)
        else:
            self._staged_data[staged_key] = value
        root._dirty = True

    def _build_object_payload_array(
        self,
        value: Any,
        target_shape: tuple[int, ...],
        *,
        is_vlen: bool,
        is_string: bool,
        is_scalar_target: bool = False,
    ) -> np.ndarray:
        if is_scalar_target or len(target_shape) == 0:
            out = np.empty(target_shape, dtype=object)
            out[()] = value
            return out
        if is_string:
            if isinstance(value, str) or value is None:
                out = np.empty(target_shape, dtype=object)
                out.fill(value)
                return out
            arr = np.asarray(value, dtype=object)
            return np.broadcast_to(arr, target_shape).copy()
        if is_vlen:
            if (
                isinstance(value, np.ndarray)
                and value.dtype != object
                and value.ndim == 1
                and len(target_shape) == 1
                and value.shape[0] != target_shape[0]
            ):
                out = np.empty(target_shape, dtype=object)
                out.fill(value)
                return out
            if isinstance(value, (list, tuple)) and len(target_shape) == 1 and len(value) == target_shape[0]:
                out = np.empty(target_shape, dtype=object)
                for i, item in enumerate(value):
                    out[i] = item
                return out
            if value is None or isinstance(value, (bytes, bytearray, memoryview)):
                out = np.empty(target_shape, dtype=object)
                out.fill(value)
                return out
            arr = (
                np.empty(len(value), dtype=object)
                if isinstance(value, (list, tuple))
                else np.asarray(value, dtype=object)
            )
            if isinstance(value, (list, tuple)):
                for i, item in enumerate(value):
                    arr[i] = item
            return np.broadcast_to(arr, target_shape).copy()
        if isinstance(value, (Mapping, bytes, bytearray, memoryview)) or value is None:
            out = np.empty(target_shape, dtype=object)
            out.fill(value)
            return out
        if isinstance(value, np.ndarray) and value.dtype != object:
            return np.broadcast_to(np.asarray(value, dtype=self.dtype), target_shape)
        if len(target_shape) == 1 and isinstance(value, (list, tuple)) and len(value) == target_shape[0]:
            out = np.empty(target_shape, dtype=object)
            for i, item in enumerate(value):
                out[i] = item
            return out
        return np.broadcast_to(np.asarray(value, dtype=object), target_shape)

    def _emit_inplace_region(
        self,
        editor: Nc4Editor,
        dtype_spec: Any,
        origin: list[int],
        slab_shape: list[int],
        target_arr: np.ndarray,
        *,
        is_udt_fixed: bool,
        is_vlen_or_str: bool,
    ) -> None:
        if is_vlen_or_str:
            payload = _encode_udt_payload(
                target_arr,
                dtype_spec,
                self.dtype,
                fill_value=self._attr_store().get("_FillValue"),
            )
            editor.write_vlen_region(self._full_path(), dtype_spec, origin, slab_shape, payload)
        elif is_udt_fixed:
            raw_le = _encode_udt_payload(
                target_arr,
                dtype_spec,
                self.dtype,
                fill_value=self._attr_store().get("_FillValue"),
            )
            editor.write_region(self._full_path(), dtype_spec, origin, slab_shape, raw_le)
        else:
            raw_le = _to_le_bytes(target_arr, self.dtype)
            editor.write_region(self._full_path(), dtype_spec, origin, slab_shape, raw_le)
        for ax, (orig, slen) in enumerate(zip(origin, slab_shape, strict=True)):
            dim = self._group._lookup_dimension(self.dimensions[ax])
            if dim.isunlimited() and orig + slen > dim.size:
                dim.size = orig + slen

    def _write_inplace_rmw(
        self,
        root: Dataset,
        dtype_spec: Any,
        cur_shape: tuple[int, ...],
        origin: list[int],
        slab_shape: list[int],
        local_idx: tuple[Any, ...],
        value: Any,
        *,
        is_udt_fixed: bool,
        is_vlen_or_str: bool,
        bool_full: np.ndarray | None = None,
    ) -> None:
        is_vlen = isinstance(dtype_spec, dict) and dtype_spec.get("kind") == "vlen"
        is_string = dtype_spec == "string"
        is_compound = isinstance(dtype_spec, dict) and dtype_spec.get("kind") == "compound"
        rank = len(cur_shape)
        read_hi = [min(origin[ax] + slab_shape[ax], cur_shape[ax]) for ax in range(rank)]
        needs_read = all(read_hi[ax] > origin[ax] for ax in range(rank))
        if needs_read:
            bbox_key = tuple(slice(origin[ax], read_hi[ax]) for ax in range(rank))
            read_arr = root._with_read_handle(lambda h: self._read_raw_from_handle(h, bbox_key, cur_shape))
            if root._editor is None:
                raise RuntimeError("Dataset editor is unavailable after read")
            editor = root._editor
            if is_vlen_or_str:
                read_shape = tuple(read_hi[ax] - origin[ax] for ax in range(rank))
                read_buf = np.empty(read_shape, dtype=object)
                if read_arr.dtype == object and read_arr.shape == read_shape:
                    for idx in np.ndindex(read_shape):
                        read_buf[idx] = read_arr[idx]
                else:
                    for idx, item in zip(
                        np.ndindex(read_shape), np.asarray(read_arr, dtype=object).ravel(), strict=False
                    ):
                        read_buf[idx] = item
                read_arr = read_buf
            else:
                read_arr = np.array(read_arr, copy=True)
        else:
            if root._editor is None:
                raise RuntimeError("Dataset editor is unavailable after read")
            editor = root._editor
            read_arr = None

        if read_arr is not None and read_arr.shape == tuple(slab_shape):
            buf = read_arr
        else:
            if is_vlen_or_str:
                buf = np.empty(tuple(slab_shape), dtype=object)
                buf.fill("" if is_string else None)
            elif is_compound:
                resolved_dt = (
                    _spec_to_numpy_dtype(dtype_spec) if self.dtype == np.dtype(object) else self.dtype
                )
                buf = np.zeros(
                    tuple(slab_shape), dtype=resolved_dt if resolved_dt is not None else self.dtype
                )
            elif is_udt_fixed:
                buf = np.empty(tuple(slab_shape), dtype=object)
                buf.fill(None)
            else:
                fill = self._attr_store().get("_FillValue", default_fillvals.get(self._dtype_tag, 0))
                buf = np.full(tuple(slab_shape), fill, dtype=self.dtype)
            if read_arr is not None:
                dst_slices = tuple(slice(0, read_hi[ax] - origin[ax]) for ax in range(rank))
                buf[dst_slices] = read_arr

        sel = bool_full if bool_full is not None else local_idx
        if is_compound and isinstance(value, Mapping):
            if buf.dtype.kind != "V":
                resolved_dt = (
                    _spec_to_numpy_dtype(dtype_spec) if self.dtype == np.dtype(object) else self.dtype
                )
                if resolved_dt is not None and resolved_dt.kind == "V":
                    raw_buf = _encode_udt_payload(buf, dtype_spec, self.dtype)
                    if isinstance(raw_buf, bytes):
                        buf = (
                            np.frombuffer(raw_buf, dtype=resolved_dt.newbyteorder("<"))
                            .reshape(tuple(slab_shape))
                            .copy()
                        )
            if buf.dtype.kind != "V":
                raise TypeError("Mapping assignment requires a fixed-field compound dtype")
            for fname, fval in value.items():
                buf[fname][sel] = fval
        elif is_compound and buf.dtype.kind == "V":
            buf[sel] = _coerce_compound_value(value, buf.dtype)
        elif is_vlen_or_str:
            rhs_shape = (int(np.count_nonzero(bool_full)),) if bool_full is not None else buf[local_idx].shape
            rhs_arr = self._build_object_payload_array(
                value,
                rhs_shape,
                is_vlen=is_vlen,
                is_string=is_string,
            )
            buf[sel] = rhs_arr
        else:
            buf[sel] = value

        self._emit_inplace_region(
            editor,
            dtype_spec,
            origin,
            slab_shape,
            buf,
            is_udt_fixed=is_udt_fixed,
            is_vlen_or_str=is_vlen_or_str,
        )

    def _write_inplace(
        self,
        editor: Nc4Editor,
        key: Any,
        value: Any,
        cur_shape: tuple[int, ...],
    ) -> None:
        root = self._group._root()
        if self._write_spec is not None and "dtype_spec" in self._write_spec:
            dtype_spec = self._write_spec["dtype_spec"]
        elif self._dtype_tag == "object":
            dtype_spec = editor.variable_dtype_spec(self._full_path())
        else:
            dtype_spec = self._dtype_tag
        is_string = dtype_spec == "string"
        is_vlen = isinstance(dtype_spec, dict) and dtype_spec.get("kind") == "vlen"
        is_vlen_or_str = is_string or is_vlen
        is_udt_fixed = isinstance(dtype_spec, dict) and dtype_spec.get("kind") in {
            "opaque",
            "compound",
        }
        unlim_axes = {
            ax for ax, dn in enumerate(self.dimensions) if self._group._lookup_dimension(dn).isunlimited()
        }
        normalized, bool_full, scalar_axes = _parse_indexing_key(key, cur_shape, unlimited_axes=unlim_axes)
        if bool_full is not None:
            if not bool(np.any(bool_full)):
                return
            nz = np.nonzero(bool_full)
            origin = [int(ax_idx.min()) for ax_idx in nz]
            slab_shape = [int(ax_idx.max()) - orig + 1 for ax_idx, orig in zip(nz, origin, strict=True)]
            sub_mask = bool_full[tuple(slice(o, o + s) for o, s in zip(origin, slab_shape, strict=True))]
            self._write_inplace_rmw(
                root,
                dtype_spec,
                cur_shape,
                origin,
                slab_shape,
                (),
                value,
                is_udt_fixed=is_udt_fixed,
                is_vlen_or_str=is_vlen_or_str,
                bool_full=sub_mask,
            )
            return

        if len(cur_shape) == 0:
            if is_udt_fixed or is_vlen_or_str:
                target_arr = self._build_object_payload_array(
                    value,
                    (),
                    is_vlen=is_vlen,
                    is_string=is_string,
                    is_scalar_target=True,
                )
            else:
                target_arr = np.asarray(value, dtype=self.dtype).reshape(())
            self._emit_inplace_region(
                editor,
                dtype_spec,
                [],
                [],
                target_arr,
                is_udt_fixed=is_udt_fixed,
                is_vlen_or_str=is_vlen_or_str,
            )
            return

        origin = []
        slab_shape = []
        local_elems: list[Any] = []
        needs_rmw = False
        scalar_set = set(scalar_axes)
        non_scalar_axes = [ax for ax in range(len(cur_shape)) if ax not in scalar_set]
        all_scalar = not non_scalar_axes
        val_shape = () if (is_vlen and all_scalar) else self._value_shape(value, dtype_spec)

        for ax, elem in enumerate(normalized):
            dim_len = cur_shape[ax]
            dim = self._group._lookup_dimension(self.dimensions[ax])
            if isinstance(elem, int):
                origin.append(elem)
                slab_shape.append(1)
                local_elems.append(0)
            elif isinstance(elem, slice):
                idxs, step = _resolve_write_slice_range(
                    elem,
                    dim_len,
                    is_unlimited=dim.isunlimited(),
                    val_len=_axis_val_len(ax, non_scalar_axes, val_shape),
                )
                if len(idxs) == 0:
                    return
                if step == 1:
                    origin.append(idxs[0])
                    slab_shape.append(len(idxs))
                    local_elems.append(slice(0, len(idxs), 1))
                else:
                    needs_rmw = True
                    if step > 0:
                        lo, hi = idxs[0], idxs[-1] + 1
                        local_elems.append(slice(0, hi - lo, step))
                    else:
                        lo, hi = idxs[-1], idxs[0] + 1
                        local_elems.append(slice(idxs[0] - lo, None, step))
                    origin.append(lo)
                    slab_shape.append(hi - lo)
            else:
                idxs_arr = np.asarray(elem, dtype=np.int64)
                if idxs_arr.size == 0:
                    return
                if bool(np.any(idxs_arr < 0)) or bool(np.any(idxs_arr >= dim_len)):
                    raise IndexError(f"fancy index out of bounds for axis {ax} with size {dim_len}")
                needs_rmw = True
                lo = int(idxs_arr.min())
                hi = int(idxs_arr.max()) + 1
                origin.append(lo)
                slab_shape.append(hi - lo)
                local_elems.append(idxs_arr - lo)

        if any(s == 0 for s in slab_shape):
            return

        if needs_rmw:
            has_fancy = any(isinstance(e, np.ndarray) for e in local_elems)
            if has_fancy:
                local_key = _build_outer_index_tuple(local_elems, tuple(slab_shape), scalar_axes)
            else:
                local_key = tuple(local_elems)
            self._write_inplace_rmw(
                root,
                dtype_spec,
                cur_shape,
                origin,
                slab_shape,
                local_key,
                value,
                is_udt_fixed=is_udt_fixed,
                is_vlen_or_str=is_vlen_or_str,
            )
            return

        bcast_shape = tuple(slab_shape[ax] for ax in non_scalar_axes)
        if is_udt_fixed or is_vlen_or_str:
            bcast_arr = self._build_object_payload_array(
                value,
                bcast_shape,
                is_vlen=is_vlen,
                is_string=is_string,
                is_scalar_target=all_scalar,
            )
        else:
            bcast_arr = np.broadcast_to(np.asarray(value, dtype=self.dtype), bcast_shape)
        target_arr = bcast_arr.reshape(tuple(slab_shape))
        self._emit_inplace_region(
            editor,
            dtype_spec,
            origin,
            slab_shape,
            target_arr,
            is_udt_fixed=is_udt_fixed,
            is_vlen_or_str=is_vlen_or_str,
        )

    def __repr__(self) -> str:
        from ._repr import render_closed_text, render_variable_text

        if getattr(self._group._root(), "_closed", False):
            return render_closed_text("netcdfrust.compat.Variable", self.name)
        return render_variable_text(
            "netcdfrust.compat.Variable",
            self.name,
            dims=self.dimensions,
            shape=self.shape,
            dtype=str(self.dtype),
            attrs=self._attr_store(),
        )

    def _repr_html_(self) -> str:
        from ._repr import render_closed_html, render_variable_html

        if getattr(self._group._root(), "_closed", False):
            return render_closed_html("netcdfrust.compat.Variable", self.name)
        return render_variable_html(
            "netcdfrust.compat.Variable",
            self.name,
            dims=self.dimensions,
            shape=self.shape,
            dtype=str(self.dtype),
            attrs=self._attr_store(),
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
            "disk_format",
        }
    )
    _INTERNAL_ATTRS = frozenset({"_attrs", "_auto_mask", "_auto_scale", "_always_mask", "_auto_chartostring"})

    def __init__(self, parent: Group | None, name: str, path: str) -> None:
        object.__setattr__(self, "_attrs", {})
        object.__setattr__(self, "_auto_mask", True)
        object.__setattr__(self, "_auto_scale", True)
        object.__setattr__(self, "_always_mask", False)
        object.__setattr__(self, "_auto_chartostring", True)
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
        if self._root()._closed:
            raise RuntimeError("Dataset is closed")
        return object.__getattribute__(self, "_attrs")

    def _require_writable_root(self) -> Dataset:
        root = self._root()
        if root._closed:
            raise RuntimeError("Dataset is closed")
        if root._mode == "r":
            raise RuntimeError("Dataset is opened read-only")
        return root

    def _lookup_dimension(self, name: str) -> Dimension:
        cur: Group | None = self
        while cur is not None:
            if name in cur.dimensions:
                return cur.dimensions[name]
            cur = cur.parent
        raise KeyError(f"dimension {name!r} not found in group {self.path!r}")

    def _on_set_attr(self, name: str, value: Any) -> None:
        root = self._require_writable_root()
        dt_tag, norm_val = _attr_value_and_tag(value)
        _validate_nc4_classic_attr(root, name, dt_tag)
        if root._editor is not None:
            root._editor.set_attribute(self.path, name, norm_val, dtype_tag=dt_tag)
        self._attrs[name] = value
        root._dirty = True

    def _on_del_attr(self, name: str) -> None:
        root = self._require_writable_root()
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

    def set_auto_chartostring(self, value: bool) -> None:
        flag = bool(value)
        object.__setattr__(self, "_auto_chartostring", flag)
        for v in self.variables.values():
            v.set_auto_chartostring(flag)
        for g in self.groups.values():
            g.set_auto_chartostring(flag)

    def get_variables_by_attributes(self, **kwargs: Any) -> list[Variable]:
        if self._root()._closed:
            raise RuntimeError("Dataset is closed")
        return _filter_variables_by_attributes(self.variables.values(), kwargs)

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

    def _create_dimension(
        self,
        dimname: str,
        size: int | None = None,
        *,
        zero_is_unlimited: bool = True,
    ) -> Dimension:
        root = self._require_writable_root()
        if dimname in self.dimensions:
            raise RuntimeError(f"NetCDF: String match to name in use: {dimname!r}")
        if size is not None:
            if isinstance(size, bool) or not isinstance(size, (int, np.integer)):
                raise TypeError(f"Dimension size must be an integer or None, got {type(size).__name__}")
            if int(size) < 0:
                raise ValueError(f"Dimension size must be non-negative, got {size!r}")
        is_unlim = size is None or (zero_is_unlimited and int(size) == 0)
        if root._format == "NETCDF4_CLASSIC" and is_unlim:
            if any(d.isunlimited() for d in self.dimensions.values()):
                raise ValueError("classic NetCDF supports at most one unlimited dimension")
        eff_size = 0 if (size is None or int(size) == 0) else int(size)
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

    def createDimension(self, dimname: str, size: int | None = None) -> Dimension:
        return self._create_dimension(dimname, size, zero_is_unlimited=True)

    def _resize_dimension(self, dimname: str, size: int) -> None:
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ValueError(f"Dimension size must be a non-negative integer, got {size!r}")
        dim_obj = self._lookup_dimension(dimname)
        if not dim_obj.isunlimited():
            raise ValueError(f"Dimension {dimname!r} is not unlimited and thus cannot be resized.")
        root = self._root()
        if root._closed:
            raise ValueError("I/O operation on closed file")
        if root._mode == "r":
            raise PermissionError("Cannot resize dimension on a read-only file")

        old_size = int(dim_obj.size)
        if size == old_size:
            return

        owner_grp = dim_obj.group() if callable(getattr(dim_obj, "group", None)) else self
        search_root = owner_grp if isinstance(owner_grp, Group) else self
        ref_vars: list[tuple[Group, Variable]] = []
        stack: list[Group] = [search_root]
        while stack:
            grp = stack.pop()
            for raw_var in grp.variables.values():
                if dimname in raw_var.dimensions and grp._lookup_dimension(dimname) is dim_obj:
                    ref_vars.append((grp, raw_var))
            stack.extend(grp.groups.values())

        if root._editor is not None:
            if ref_vars:
                dim_obj.size = size
                for grp, raw_var in ref_vars:
                    root._editor.resize_dataset(
                        _qualify_path(grp.path, raw_var.name),
                        list(raw_var.shape),
                    )
            else:
                dim_path = _qualify_path(search_root.path, dimname)
                if size > old_size:
                    root._editor.append_along_dim(dim_path, size - old_size, [])
                    root._editor.set_attribute(
                        dim_path,
                        "NAME",
                        f"This is a netCDF dimension but not a netCDF variable.{size:>10}",
                        dtype_tag="chars",
                    )
                    dim_obj.size = size
                else:
                    raise NotImplementedError(
                        f"Shrinking unreferenced unlimited dimension {dimname!r} in place is not supported"
                    )
        else:
            dim_obj.size = size
            for _grp, raw_var in ref_vars:
                staged = getattr(raw_var, "_staged_data", None)
                if staged is None or tuple(staged.shape) == raw_var.shape:
                    continue
                resized = raw_var._init_staged_buffer(raw_var.shape)
                overlap = tuple(slice(0, min(o, n)) for o, n in zip(staged.shape, raw_var.shape, strict=True))
                if all(s.stop > 0 for s in overlap):
                    resized[overlap] = staged[overlap]
                object.__setattr__(raw_var, "_staged_data", resized)

        object.__setattr__(root, "_dirty", True)

    def createGroup(self, groupname: str) -> Group:
        root = self._require_writable_root()
        parts = [p for p in groupname.strip("/").split("/") if p]
        if not parts:
            return self
        if root._format == "NETCDF4_CLASSIC":
            raise ValueError("groups are not supported in NETCDF4_CLASSIC format")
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
                object.__setattr__(child, "_auto_chartostring", cur._auto_chartostring)
                cur.groups[part] = child
                root._dirty = True
            cur = cur.groups[part]
        return cur

    def createCompoundType(self, datatype: Any, datatype_name: str) -> CompoundType:
        if self._root()._format == "NETCDF4_CLASSIC":
            raise ValueError("user-defined types are not supported in NETCDF4_CLASSIC format")
        ct = CompoundType(self, datatype, datatype_name)
        self.cmptypes[datatype_name] = ct
        return ct

    def createEnumType(
        self,
        datatype: Any,
        datatype_name: str,
        enum_dict: Mapping[str, int],
    ) -> EnumType:
        if self._root()._format == "NETCDF4_CLASSIC":
            raise ValueError("user-defined types are not supported in NETCDF4_CLASSIC format")
        et = EnumType(self, datatype, datatype_name, enum_dict)
        self.enumtypes[datatype_name] = et
        return et

    def createVLType(self, datatype: Any, datatype_name: str) -> VLType:
        if self._root()._format == "NETCDF4_CLASSIC":
            raise ValueError("user-defined types are not supported in NETCDF4_CLASSIC format")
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
        deflate_profile: Any = None,
        **kwargs: Any,
    ) -> Variable:
        return self._create_variable(
            varname,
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
            deflate_profile=deflate_profile,
            **kwargs,
        )

    def _create_variable(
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
        deflate_profile: Any = None,
        raw_fill_value_le: bytes | None = None,
        post_fill_attr: tuple[str, list[Any], Any] | None = None,
        **kwargs: Any,
    ) -> Variable:
        from .write import _normalize_deflate_profile_value

        _allowed_kwargs = {"blosc_shuffle", "blocksize"}
        unknown_kwargs = sorted(k for k in kwargs if k not in _allowed_kwargs)
        if unknown_kwargs:
            unexpected = ", ".join(repr(k) for k in unknown_kwargs)
            raise TypeError(
                f"Group.createVariable() got unexpected keyword argument(s): {unexpected}. "
                "Remove unsupported keyword arguments; extra kwargs only accept "
                "'blosc_shuffle' and 'blocksize'."
            )
        if endian not in {"native", "little", "big"}:
            raise ValueError(f"unsupported endian value {endian!r}")
        comp_norm = compression.strip().lower() if compression is not None else None
        if comp_norm in {"", "none"}:
            comp_norm = None
        blosc_shuffle = kwargs.get("blosc_shuffle")
        blocksize = kwargs.get("blocksize")
        root = self._require_writable_root()
        if "/" in varname.strip("/"):
            gpath, leaf = varname.strip("/").rsplit("/", 1)
            target_group = self.createGroup(gpath) if not varname.startswith("/") else root.createGroup(gpath)
            return target_group._create_variable(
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
                deflate_profile=deflate_profile,
                raw_fill_value_le=raw_fill_value_le,
                post_fill_attr=post_fill_attr,
                **kwargs,
            )
        eff_deflate_profile = _normalize_deflate_profile_value(varname, deflate_profile)
        if varname in self.variables:
            raise RuntimeError(f"NetCDF: String match to name in use: {varname!r}")
        dim_tuple = (dimensions,) if isinstance(dimensions, str) else tuple(dimensions)
        dim_objs_checked = [self._lookup_dimension(dn) for dn in dim_tuple]
        dtype_spec, np_dtype = _normalize_write_dtype(datatype)
        if root._format == "NETCDF4_CLASSIC":
            if not isinstance(dtype_spec, str) or dtype_spec not in _NC4_CLASSIC_VAR_DTYPES:
                raise ValueError(f"datatype {datatype!r} is incompatible with format='NETCDF4_CLASSIC'")
            if any(d.isunlimited() for d in dim_objs_checked[1:]):
                raise ValueError(f"record dimension must be first for variable {varname!r}")
        dtype_tag = dtype_spec if isinstance(dtype_spec, str) else "object"

        eff_deflate: int | None = None
        eff_extra_comp: str | None = None
        if zlib or comp_norm in {"zlib", "deflate"}:
            eff_deflate = int(complevel)
        elif comp_norm is not None:
            eff_extra_comp = comp_norm
        uses_h5_shuffle = (
            eff_deflate is not None
            or fletcher32
            or (eff_extra_comp is not None and not eff_extra_comp.startswith(("blosc", "bitshuffle", "szip")))
        )
        eff_shuffle = bool(shuffle and uses_h5_shuffle)
        eff_chunks = (
            None if contiguous else ([int(c) for c in chunksizes] if chunksizes is not None else None)
        )
        eff_digits = significant_digits if significant_digits is not None else least_significant_digit
        no_fill = (
            False
            if raw_fill_value_le is not None
            else (fill_value is False or (fill_value is None and root._fill_mode == NC_NOFILL))
        )
        fill_le: bytes | None = raw_fill_value_le
        attrs: dict[str, Any] = {}
        if raw_fill_value_le is None and fill_value is not None and fill_value is not False:
            if isinstance(datatype, EnumType) or dtype_tag not in {"string", "object"}:
                attrs["_FillValue"] = np_dtype.type(fill_value)
            else:
                attrs["_FillValue"] = fill_value
            if isinstance(dtype_spec, str) and dtype_spec not in {"string", "S1"}:
                fill_le = np.asarray(fill_value, dtype=np_dtype.newbyteorder("<")).tobytes()

        eff_byte_order = None if endian == "native" else endian
        from .write import _default_blosc_shuffle

        eff_blosc_shuffle = _default_blosc_shuffle(
            eff_extra_comp,
            int(blosc_shuffle) if blosc_shuffle is not None else None,
            bool(shuffle),
        )
        write_spec: dict[str, Any] = {
            "dtype_spec": dtype_spec,
            "chunks": eff_chunks,
            "deflate_level": eff_deflate,
            "deflate_profile": eff_deflate_profile,
            "shuffle": eff_shuffle,
            "fletcher32": bool(fletcher32),
            "no_fill": no_fill,
            "fill_value_le": fill_le,
            "quantize_digits": int(eff_digits) if eff_digits is not None else None,
            "quantize_mode": quantize_mode,
            "compression": eff_extra_comp,
            "complevel": int(complevel) if eff_extra_comp is not None and complevel is not None else None,
            "blosc_shuffle": eff_blosc_shuffle,
            "blocksize": int(blocksize) if blocksize is not None else None,
            "endian": eff_byte_order,
        }
        storage_dict: dict[str, Any] = {
            "layout": "chunked" if eff_chunks is not None else "contiguous",
            "chunks": eff_chunks,
            "filters": [],
            "byte_order": eff_byte_order,
        }
        if eff_shuffle:
            storage_dict["filters"].append({"id": 2, "name": "shuffle", "client_data": []})
        if eff_deflate is not None:
            storage_dict["filters"].append(
                {"id": 1, "name": "deflate", "client_data": [eff_deflate], "level": eff_deflate}
            )
        if eff_extra_comp is not None:
            elem_sz = int(np_dtype.itemsize) if dtype_tag not in {"string", "object"} else 16
            flt_entry = _build_extra_filter_entry(
                eff_extra_comp,
                elem_sz,
                complevel,
                blosc_shuffle=eff_blosc_shuffle,
                last_chunk=eff_chunks[-1] if eff_chunks else None,
            )
            if flt_entry is not None:
                storage_dict["filters"].append(flt_entry)
        if fletcher32:
            storage_dict["filters"].append({"id": 3, "name": "fletcher32", "client_data": []})

        if root._editor is not None:
            dim_objs = [self._lookup_dimension(dn) for dn in dim_tuple]
            dim_paths = [_qualify_path(d.group().path, d.name) for d in dim_objs]
            init_raw: bytes | None = None
            is_vlen_or_str = dtype_spec == "string" or (
                isinstance(dtype_spec, dict) and dtype_spec.get("kind") == "vlen"
            )
            if eff_chunks is None and not any(d.isunlimited() for d in dim_objs):
                total_elems = 1
                for d in dim_objs:
                    total_elems *= len(d)
                if total_elems > 0:
                    if is_vlen_or_str:
                        if not (dtype_spec == "string" and "_FillValue" in attrs and not no_fill):
                            init_raw = bytes(16 * total_elems)
                    elif isinstance(dtype_spec, str):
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
                compression=eff_extra_comp,
                complevel=write_spec["complevel"],
                blosc_shuffle=write_spec["blosc_shuffle"],
                blocksize=write_spec["blocksize"],
                endian=endian,
                deflate_profile=eff_deflate_profile,
            )
            if post_fill_attr is not None:
                pf_tag, pf_vals, pf_py = post_fill_attr
                root._editor.set_attribute(
                    _qualify_path(self.path, varname),
                    "_FillValue",
                    pf_vals,
                    dtype_tag=pf_tag,
                )
                attrs["_FillValue"] = pf_py
        elif post_fill_attr is not None:
            attrs["_FillValue"] = post_fill_attr[2]
        if write_spec["quantize_digits"] is not None:
            q_mode_key = (quantize_mode or "bitgroom").strip().lower()
            q_attr_name = _QUANTIZE_MODE_ATTRS.get(q_mode_key)
            if q_attr_name is not None and q_attr_name not in attrs:
                attrs[q_attr_name] = np.int32(write_spec["quantize_digits"])

        if isinstance(datatype, (CompoundType, EnumType, VLType)):
            var_dtype: Any = datatype.dtype
            var_datatype: Any = datatype
            var_udt_info: Mapping[str, Any] | None = dtype_spec if isinstance(dtype_spec, dict) else None
        elif dtype_tag == "string":
            var_dtype = str
            var_datatype = str
            var_udt_info = {"kind": "string"}
        else:
            var_dtype = np_dtype
            var_datatype = np_dtype
            var_udt_info = None

        var = Variable(
            self,
            varname,
            dim_tuple,
            dtype_tag,
            var_dtype,
            attrs,
            datatype=var_datatype,
            udt_info=var_udt_info,
            storage=storage_dict,
            write_spec=write_spec,
            auto_mask=self._auto_mask,
            auto_scale=self._auto_scale,
            always_mask=self._always_mask,
            auto_chartostring=self._auto_chartostring,
        )
        self.variables[varname] = var
        root._dirty = True
        return var

    def renameDimension(self, oldname: str, newname: str) -> None:
        root = self._require_writable_root()
        if oldname not in self.dimensions:
            raise KeyError(oldname)
        if newname in self.dimensions and newname != oldname:
            raise RuntimeError(f"NetCDF: String match to name in use: {newname!r}")
        if oldname == newname:
            return
        old_full = _qualify_path(self.path, oldname)
        new_full = _qualify_path(self.path, newname)
        if root._editor is not None:
            had_old_var = old_full in root._editor.variable_names()
            root._editor.rename_dimension(old_full, new_full)
            if (
                had_old_var
                and old_full not in root._editor.variable_names()
                and new_full in root._editor.variable_names()
            ):
                if oldname in self.variables and newname not in self.variables:
                    cvar = self.variables.pop(oldname)
                    object.__setattr__(cvar, "name", newname)
                    self.variables[newname] = cvar
        dim = self.dimensions.pop(oldname)
        dim.name = newname
        self.dimensions[newname] = dim
        stack: list[Group] = [self]
        while stack:
            grp = stack.pop()
            for var in grp.variables.values():
                if oldname in var.dimensions:
                    object.__setattr__(
                        var,
                        "dimensions",
                        tuple(newname if d == oldname else d for d in var.dimensions),
                    )
            for child in grp.groups.values():
                if oldname not in child.dimensions:
                    stack.append(child)
        root._dirty = True

    def renameVariable(self, oldname: str, newname: str) -> None:
        root = self._require_writable_root()
        if oldname not in self.variables:
            raise KeyError(oldname)
        if newname in self.variables and newname != oldname:
            raise RuntimeError(f"NetCDF: String match to name in use: {newname!r}")
        if oldname == newname:
            return
        if root._editor is not None:
            root._editor.rename_variable(
                _qualify_path(self.path, oldname),
                _qualify_path(self.path, newname),
            )
        var = self.variables.pop(oldname)
        object.__setattr__(var, "name", newname)
        self.variables[newname] = var
        root._dirty = True

    def renameGroup(self, oldname: str, newname: str) -> None:
        root = self._require_writable_root()
        if oldname not in self.groups:
            raise KeyError(oldname)
        if newname in self.groups and newname != oldname:
            raise RuntimeError(f"NetCDF: String match to name in use: {newname!r}")
        if oldname == newname:
            return
        grp = self.groups[oldname]
        new_path = f"{self.path.rstrip('/')}/{newname}" if self.path != "/" else f"/{newname}"
        if root._editor is not None:
            root._editor.rename_group(grp.path, new_path)
        self.groups.pop(oldname)
        old_prefix = f"{grp.path.rstrip('/')}/"
        object.__setattr__(grp, "name", newname)
        object.__setattr__(grp, "path", new_path)
        stack: list[Group] = list(grp.groups.values())
        while stack:
            desc = stack.pop()
            if desc.path.startswith(old_prefix):
                rel = desc.path[len(old_prefix) :]
                object.__setattr__(desc, "path", f"{new_path}/{rel}")
            stack.extend(desc.groups.values())
        self.groups[newname] = grp
        root._dirty = True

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

    def _parse_udt_descriptor(
        self,
        udt: Mapping[str, Any],
        *,
        name: str = "",
    ) -> EnumType | CompoundType | VLType | None:
        kind = udt.get("kind")
        if kind == "enum":
            base_dt = dtype_from_tag(str(udt["base"]))
            members = {str(k): int(v) for k, v in udt["members"].items()}
            return EnumType(self, base_dt, name, members)
        if kind == "compound":
            descr = udt.get("numpy_descr")
            cmp_dt = np.dtype(descr) if descr is not None else np.dtype(object)
            return CompoundType(self, cmp_dt, name)
        if kind == "vlen":
            descr = udt.get("numpy_descr")
            base_dt = np.dtype(descr) if descr is not None else dtype_from_tag(str(udt["base"]))
            return VLType(self, base_dt, name)
        return None

    def _find_ancestor_udt(self, registry_attr: str, predicate: Any) -> Any | None:
        cur: Group | None = self
        while cur is not None:
            for item in getattr(cur, registry_attr).values():
                if predicate(item):
                    return item
            cur = cur.parent
        return None

    def _resolve_var_udt(
        self,
        vdtype_tag: str,
        udt: Mapping[str, Any],
    ) -> tuple[str, Any, Any]:
        if udt.get("kind") == "string":
            return "string", str, str
        parsed = self._parse_udt_descriptor(udt)
        if isinstance(parsed, EnumType):
            matched = self._find_ancestor_udt(
                "enumtypes",
                lambda et: et.dtype == parsed.dtype and et.enum_dict == parsed.enum_dict,
            )
            et = matched if matched is not None else parsed
            return vdtype_tag, et.dtype, et
        if isinstance(parsed, CompoundType):
            matched = self._find_ancestor_udt("cmptypes", lambda ct: ct.dtype == parsed.dtype)
            ct = matched if matched is not None else parsed
            return vdtype_tag, ct.dtype, ct
        if isinstance(parsed, VLType):
            matched = self._find_ancestor_udt("vltypes", lambda vt: vt.dtype == parsed.dtype)
            vt = matched if matched is not None else parsed
            return vdtype_tag, vt.dtype, vt
        dt = dtype_from_tag(vdtype_tag)
        return vdtype_tag, dt, dt

    def _populate_from_handle(
        self,
        handle: NcFileHandle,
        *,
        eager: bool = False,
        _has_committed_types: bool | None = None,
    ) -> None:
        use_compat = not eager and hasattr(handle, "group_metadata_compat")
        if use_compat:
            dims_list, vars_light, attrs, child_names = handle.group_metadata_compat(
                group_path=self._rel_path(),
            )
        else:
            dims_list, vars_list, attrs, child_names = handle.group_metadata(
                group_path=self._rel_path(),
                schema_version=2,
            )
        if _has_committed_types is None:
            _has_committed_types = bool(getattr(handle, "has_committed_types", False))
        self.dimensions.clear()
        for dname, dsize, is_unlim in dims_list:
            self.dimensions[dname] = Dimension(dname, dsize, is_unlimited=bool(is_unlim), owner=self)
        self._attrs.clear()
        self._attrs.update(attrs)
        if self.enumtypes:
            self.enumtypes.clear()
        if self.cmptypes:
            self.cmptypes.clear()
        if self.vltypes:
            self.vltypes.clear()
        if _has_committed_types and hasattr(handle, "group_udt_types"):
            udt_types = handle.group_udt_types(group_path=self._rel_path())
            for key, reg in (
                ("enum", self.enumtypes),
                ("compound", self.cmptypes),
                ("vlen", self.vltypes),
            ):
                for item in udt_types.get(key, ()):
                    tname = str(item["name"])
                    parsed = self._parse_udt_descriptor(item, name=tname)
                    if parsed is not None:
                        reg[tname] = parsed
        self.variables.clear()
        var_records: Any = (
            (
                (vname, vdims, vdtype_tag, vudt, None, None)
                for vname, vdims, _vshape, vdtype_tag, vudt in vars_light
            )
            if use_compat
            else (
                (
                    entry["name"],
                    tuple(entry["dims"]),
                    entry["dtype"],
                    entry.get("udt"),
                    dict(entry["attrs"]),
                    entry.get("storage"),
                )
                for entry in vars_list
            )
        )
        for vname, vdims, vdtype_tag, vudt, vattrs, vstorage in var_records:
            if vudt is None:
                resolved_tag = vdtype_tag
                resolved_dtype: Any = dtype_from_tag(vdtype_tag)
                resolved_datatype: Any = resolved_dtype
            else:
                resolved_tag, resolved_dtype, resolved_datatype = self._resolve_var_udt(vdtype_tag, vudt)
            self.variables[vname] = Variable(
                self,
                vname,
                vdims,
                resolved_tag,
                resolved_dtype,
                vattrs,
                datatype=resolved_datatype,
                udt_info=vudt,
                storage=vstorage,
                auto_mask=self._auto_mask,
                auto_scale=self._auto_scale,
                always_mask=self._always_mask,
                auto_chartostring=self._auto_chartostring,
            )
        self.groups.clear()
        for cname in child_names:
            cpath = f"{self.path.rstrip('/')}/{cname}" if self.path != "/" else f"/{cname}"
            child = Group(self, cname, cpath)
            object.__setattr__(child, "_auto_mask", self._auto_mask)
            object.__setattr__(child, "_auto_scale", self._auto_scale)
            object.__setattr__(child, "_always_mask", self._always_mask)
            object.__setattr__(child, "_auto_chartostring", self._auto_chartostring)
            child._populate_from_handle(
                handle,
                eager=eager,
                _has_committed_types=_has_committed_types,
            )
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
            vattrs = var._attr_store()
            data_payload: Any = None
            staged = var._staged_data
            if staged is not None:
                data_payload = _encode_udt_payload(
                    staged,
                    dtype_spec,
                    var.dtype,
                    fill_value=vattrs.get("_FillValue"),
                )
            spec_fill_le = None if isinstance(dtype_spec, dict) else spec.get("fill_value_le")
            vattrs_for_spec = (
                {k: v for k, v in vattrs.items() if k != "_FillValue"}
                if isinstance(dtype_spec, dict)
                else vattrs
            )
            var_attrs = _var_attr_tuples(vattrs_for_spec, dtype_spec, spec_fill_le)
            dim_paths = [_qualify_path(self._lookup_dimension(dn).group().path, dn) for dn in var.dimensions]
            vars_out.append(
                {
                    "name": _qualify_path(self.path, vname),
                    "dims": dim_paths,
                    "dtype": dtype_spec,
                    "data": data_payload,
                    "chunks": spec.get("chunks"),
                    "deflate_level": spec.get("deflate_level"),
                    "deflate_profile": spec.get("deflate_profile"),
                    "shuffle": spec.get("shuffle"),
                    "fletcher32": spec.get("fletcher32"),
                    "no_fill": spec.get("no_fill"),
                    "fill_value_le": spec_fill_le,
                    "quantize_digits": spec.get("quantize_digits"),
                    "quantize_mode": spec.get("quantize_mode"),
                    "compression": spec.get("compression"),
                    "complevel": spec.get("complevel"),
                    "blosc_shuffle": spec.get("blosc_shuffle"),
                    "blocksize": spec.get("blocksize"),
                    "endian": spec.get("endian"),
                    "attrs": var_attrs,
                }
            )
        for child in self.groups.values():
            child._collect_spec(dims_out, attrs_out, vars_out, groups_out)

    def _schema_parts(
        self,
    ) -> tuple[
        list[tuple[str, int, bool]],
        list[tuple[str, tuple[str, ...], tuple[int, ...], str]],
        list[str],
    ]:
        dims = [(name, int(dim.size), bool(dim.isunlimited())) for name, dim in self.dimensions.items()]
        variables = [
            (name, var.dimensions, var.shape, str(var.dtype)) for name, var in self.variables.items()
        ]
        return dims, variables, list(self.groups.keys())

    def __repr__(self) -> str:
        from ._repr import render_closed_text, render_schema_text

        if getattr(self._root(), "_closed", False):
            return render_closed_text("netcdfrust.compat.Group", self.path)
        dims, variables, groups = self._schema_parts()
        return render_schema_text(
            "netcdfrust.compat.Group",
            subtitle=self.path,
            dims=dims,
            variables=variables,
            groups=groups,
            attrs=self._attrs,
        )

    def _repr_html_(self) -> str:
        from ._repr import render_closed_html, render_schema_html

        if getattr(self._root(), "_closed", False):
            return render_closed_html("netcdfrust.compat.Group", self.path)
        dims, variables, groups = self._schema_parts()
        return render_schema_html(
            "netcdfrust.compat.Group",
            subtitle=self.path,
            dims=dims,
            variables=variables,
            groups=groups,
            attrs=self._attrs,
        )


def _validate_parent_dir(path_str: str, *, mkdir_parents: bool) -> None:
    if not mkdir_parents and path_str:
        parent = os.path.dirname(os.path.abspath(path_str))
        if parent and not os.path.isdir(parent):
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), path_str)


class Dataset(Group):
    """Drop-in ``netCDF4.Dataset`` backed by pure-Rust reader, writer, and in-place editor."""

    _INTERNAL_ATTRS = Group._INTERNAL_ATTRS | frozenset(
        {
            "_filename",
            "_mode",
            "_format",
            "_diskless",
            "_persist",
            "_mkdir_parents",
            "_phony_dims",
            "_filter_registry",
            "_chunk_cache_bytes",
            "_chunk_cache_slots",
            "_chunk_cache_preemption",
            "_file_locking",
            "_consistency_policy",
            "_swmr",
            "_userblock_size",
            "_lossy_metadata",
            "_security",
            "_append_history_entry",
            "_history_applied",
            "_handle",
            "_editor",
            "_closed",
            "_dirty",
            "_fill_mode",
            "_memory_bytes",
        }
    )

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
        mkdir_parents: bool = False,
        phony_dims: str | None = None,
        filter_registry: Any = None,
        chunk_cache_bytes: int = 64 * 1024 * 1024,
        chunk_cache_slots: int = 521,
        chunk_cache_preemption: float | None = None,
        file_locking: str | None = None,
        consistency_policy: str | None = None,
        swmr: bool = False,
        userblock_size: int | None = None,
        lossy_metadata: bool = False,
        security: Any = None,
        append_history: bool | str | None = None,
    ) -> None:
        super().__init__(None, "/", "/")
        _ = keepweakref
        if mode not in {"r", "w", "x", "a", "r+"}:
            raise ValueError(f"unsupported NetCDF open mode {mode!r}")
        fmt_norm = _FORMAT_ALIASES.get(format.strip().upper())
        if fmt_norm is None:
            raise ValueError(f"unsupported NetCDF format {format!r}")
        path_str = os.fspath(filename) if isinstance(filename, (str, os.PathLike)) else ""
        if not isinstance(swmr, bool):
            raise TypeError(f"swmr must be a bool, got {type(swmr).__name__}")
        eff_userblock = 0
        if userblock_size is not None:
            from .compat_h5py import _validate_userblock_size

            eff_userblock = _validate_userblock_size(userblock_size)
        if swmr and diskless and mode != "r":
            raise ValueError("SWMR write mode requires a filesystem-backed file")
        if (
            swmr
            and eff_userblock > 0
            and (mode in {"w", "x"} or (mode == "a" and not (path_str and os.path.exists(path_str))))
        ):
            raise ValueError("SWMR write mode with userblock_size > 0 is not supported at creation time")
        eff_locking = "none" if swmr else file_locking
        eff_consistency = "ignore" if swmr else consistency_policy
        append_history_entry: str | None = None
        if mode in {"w", "x"}:
            from .write import _resolve_append_history

            append_history_entry = _resolve_append_history(append_history, "netcdfrust.Dataset")
        self.__dict__.update(
            {
                "_filename": path_str,
                "_mode": mode,
                "_format": fmt_norm,
                "_diskless": bool(diskless),
                "_persist": bool(persist),
                "_mkdir_parents": bool(mkdir_parents),
                "_phony_dims": normalize_phony_dims(phony_dims),
                "_filter_registry": filter_registry,
                "_chunk_cache_bytes": chunk_cache_bytes,
                "_chunk_cache_slots": chunk_cache_slots,
                "_chunk_cache_preemption": chunk_cache_preemption,
                "_file_locking": eff_locking,
                "_consistency_policy": eff_consistency,
                "_swmr": swmr,
                "_userblock_size": eff_userblock,
                "_lossy_metadata": lossy_metadata,
                "_security": security,
                "_append_history_entry": append_history_entry,
                "_history_applied": False,
                "_handle": None,
                "_editor": None,
                "_closed": False,
                "_dirty": False,
                "_fill_mode": NC_FILL,
                "_memory_bytes": None,
                "_exclusive_pending": bool(mode == "x" or (mode == "w" and not clobber)),
            }
        )

        if mode == "r":
            src = memory if memory is not None else filename
            handle, resolved_path = open_handle(
                src,
                chunk_cache_bytes=chunk_cache_bytes,
                chunk_cache_slots=chunk_cache_slots,
                chunk_cache_preemption=chunk_cache_preemption,
                file_locking=eff_locking,
                consistency_policy=eff_consistency,
                lossy_metadata=lossy_metadata,
                phony_dims=self._phony_dims,
                filter_registry=filter_registry,
                security=security,
            )
            if resolved_path is not None:
                self.__dict__["_filename"] = resolved_path
            self.__dict__["_handle"] = handle
            self.__dict__["_format"] = data_model_from_format(handle.format)
            self.__dict__["_disk_format"] = disk_format_from_format(handle.format)
            self._populate_from_handle(handle, eager=False)
            return

        if mode in {"w", "x", "a"} and not (diskless and not persist):
            _validate_parent_dir(path_str, mkdir_parents=mkdir_parents)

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
                chunk_cache_preemption=chunk_cache_preemption,
                file_locking=eff_locking,
                consistency_policy=eff_consistency,
                lossy_metadata=lossy_metadata,
                phony_dims=self._phony_dims,
                filter_registry=filter_registry,
                security=security,
            )
            if handle.format == "HDF4":
                del handle
                raise PermissionError("HDF4-SD datasets are read-only (NC_EPERM)")
            model = data_model_from_format(handle.format)
            self.__dict__["_format"] = model
            self.__dict__["_disk_format"] = disk_format_from_format(handle.format)
            self.__dict__["_handle"] = handle
            self._populate_from_handle(handle, eager=True)
            if model in {"NETCDF4", "NETCDF4_CLASSIC"}:
                object.__setattr__(self, "_handle", None)
                del handle
                editor = Nc4Editor.open(path_str, swmr=True) if swmr else Nc4Editor.open(path_str)
                object.__setattr__(self, "_editor", editor)
            else:
                # Stage Classic variables in memory until classic in-place rewrite lands.
                self._stage_existing_variables(handle)
                object.__setattr__(self, "_handle", None)
                del handle
        elif (
            not diskless
            and path_str
            and fmt_norm in {"NETCDF4", "NETCDF4_CLASSIC"}
            and mode in {"w", "x", "a"}
        ):
            if mkdir_parents:
                parent = os.path.dirname(os.path.abspath(path_str))
                if parent:
                    os.makedirs(parent, exist_ok=True)
            eff_clobber = bool(clobber) if mode == "w" else False
            if eff_userblock > 0:
                if mode == "a":
                    object.__setattr__(self, "_dirty", True)
            else:
                editor = (
                    Nc4Editor.create(path_str, format=fmt_norm, clobber=eff_clobber, swmr=True)
                    if swmr
                    else Nc4Editor.create(path_str, format=fmt_norm, clobber=eff_clobber)
                )
                object.__setattr__(self, "_editor", editor)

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

    def _reopen_editor(self) -> Any:
        if self._swmr:
            return Nc4Editor.open(self._filename, swmr=True)
        return Nc4Editor.open(self._filename)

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
                chunk_cache_preemption=self._chunk_cache_preemption,
                file_locking=self._file_locking,
                consistency_policy=self._consistency_policy,
                lossy_metadata=self._lossy_metadata,
                phony_dims=self._phony_dims,
                filter_registry=self._filter_registry,
                security=self._security,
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
                object.__setattr__(self, "_editor", self._reopen_editor())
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

    @property
    def disk_format(self) -> str:
        if self._closed:
            raise RuntimeError("Dataset is closed")
        cached = self.__dict__.get("_disk_format")
        if isinstance(cached, str):
            return cached
        fmt = self._format
        return "NETCDF3" if fmt.startswith("NETCDF3") else "HDF5"

    def filepath(self, encoding: str = "utf-8") -> str:
        _ = encoding
        return self._filename

    def isopen(self) -> bool:
        return not self._closed

    def _dump_cdl_path(
        self,
        target_path: str,
        *,
        header_only: bool,
        coord_data_only: bool,
        outfile: str | os.PathLike[str] | None,
    ) -> str | None:
        if outfile is None:
            return dump_cdl(
                target_path,
                header_only=header_only,
                coord_data_only=coord_data_only,
                security=self._security,
            )
        dump_cdl(
            target_path,
            header_only=header_only,
            coord_data_only=coord_data_only,
            output_path=os.fspath(outfile),
            security=self._security,
        )
        return None

    def _dump_cdl_bytes(
        self,
        raw: bytes | bytearray | memoryview,
        *,
        header_only: bool,
        coord_data_only: bool,
        outfile: str | os.PathLike[str] | None,
    ) -> str | None:
        base_name = os.path.basename(self._filename) if self._filename else "memory.nc"
        if not base_name or base_name in {".", ".."}:
            base_name = "memory.nc"
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = os.path.join(tmp_dir, base_name)
            with open(tmp_path, "wb") as fh:
                fh.write(raw)
            return self._dump_cdl_path(
                tmp_path,
                header_only=header_only,
                coord_data_only=coord_data_only,
                outfile=outfile,
            )

    def tocdl(
        self,
        coordvars: bool = False,
        data: bool = False,
        outfile: str | os.PathLike[str] | None = None,
    ) -> str | None:
        if self._closed:
            raise RuntimeError("Dataset is closed")
        header_only = not data and not coordvars
        coord_data_only = not data and bool(coordvars)
        if self._mode == "r" and self._handle is not None:
            stem = os.path.splitext(os.path.basename(self._filename))[0] if self._filename else "memory"
            if not stem or stem in {".", ".."}:
                stem = "memory"
            return self._handle.dump_cdl(
                header_only=header_only,
                coord_data_only=coord_data_only,
                dataset_name=stem,
                location=self._filename or None,
                output_path=os.fspath(outfile) if outfile is not None else None,
            )
        if self._mode != "r" and self._diskless and not self._persist:
            raw = self._write_spec()
            if raw is None:
                raise RuntimeError("failed to serialize diskless Dataset for tocdl")
            return self._dump_cdl_bytes(
                raw,
                header_only=header_only,
                coord_data_only=coord_data_only,
                outfile=outfile,
            )
        if self._mode != "r":
            if self._editor is not None:
                self._apply_pending_history()
                self._editor.close()
                object.__setattr__(self, "_editor", None)
                orig_exc: BaseException | None = None
                try:
                    result = self._dump_cdl_path(
                        self._filename,
                        header_only=header_only,
                        coord_data_only=coord_data_only,
                        outfile=outfile,
                    )
                    object.__setattr__(self, "_dirty", False)
                    return result
                except BaseException as exc:
                    orig_exc = exc
                    raise
                finally:
                    try:
                        object.__setattr__(self, "_editor", self._reopen_editor())
                    except Exception:
                        object.__setattr__(self, "_closed", True)
                        if orig_exc is None:
                            raise
            if self._dirty or not (self._filename and os.path.exists(self._filename)):
                self.sync()
        if not self._filename or not os.path.exists(self._filename):
            raise RuntimeError("tocdl requires a file-backed or writable Dataset")
        return self._dump_cdl_path(
            self._filename,
            header_only=header_only,
            coord_data_only=coord_data_only,
            outfile=outfile,
        )

    @classmethod
    def fromcdl(
        cls,
        cdlfilename: str | os.PathLike[str],
        ncfilename: str | os.PathLike[str] | None = None,
        mode: str = "a",
        format: str = "NETCDF4",
    ) -> Dataset:
        if mode not in {"r", "w", "x", "a", "r+"}:
            raise ValueError(f"unsupported NetCDF open mode {mode!r}")
        cdl_path = os.fspath(cdlfilename)
        fmt_norm = _FORMAT_ALIASES.get(format.strip().upper())
        if fmt_norm is None or fmt_norm not in _CDL_COMPILE_FORMATS:
            raise ValueError(f"unsupported NetCDF format {format!r}")
        if ncfilename is None:
            base, ext = os.path.splitext(cdl_path)
            nc_path = f"{base}.nc" if ext.lower() == ".cdl" else f"{cdl_path}.nc"
        else:
            nc_path = os.fspath(ncfilename)
        if mode == "x" and os.path.exists(nc_path):
            raise FileExistsError(f"File already exists: {nc_path!r}")
        with open(cdl_path, encoding="utf-8") as fh:
            cdl_text = fh.read()
        compile_cdl(
            cdl_text,
            nc_path,
            format=_CDL_COMPILE_FORMATS[fmt_norm],
            exclusive=(mode == "x"),
        )
        reopen_mode = "a" if mode in {"w", "x"} else mode
        return cls(nc_path, mode=reopen_mode)

    def _apply_pending_history(self) -> None:
        if not self._history_applied and self._append_history_entry is not None:
            from .write import _prepend_history_attr

            _prepend_history_attr(self._attrs, self._append_history_entry)
            object.__setattr__(self, "_history_applied", True)
            if self._editor is not None:
                dt_tag, norm_val = _attr_value_and_tag(self._attrs["history"])
                self._editor.set_attribute("/", "history", norm_val, dtype_tag=dt_tag)

    def _build_write_spec(self) -> dict[str, Any]:
        self._apply_pending_history()
        dims_out: list[tuple[str, int, bool]] = []
        attrs_out: list[tuple[str, str | None, str | None, Any]] = []
        vars_out: list[dict[str, Any]] = []
        groups_out: list[str] = []
        self._collect_spec(dims_out, attrs_out, vars_out, groups_out)
        spec: dict[str, Any] = {
            "format": self._format,
            "fill_mode": "no_fill" if self._fill_mode == NC_NOFILL else "fill",
            "dims": dims_out,
            "attrs": attrs_out,
            "vars": vars_out,
            "groups": groups_out,
        }
        if self._userblock_size > 0:
            spec["userblock_size"] = self._userblock_size
        return spec

    def _write_spec(self) -> bytes | None:
        spec = self._build_write_spec()
        if self._diskless and not self._persist:
            raw = write_nc_dataset_spec(None, spec, diskless_bytes=True)
            object.__setattr__(self, "_memory_bytes", raw)
            return raw
        _validate_parent_dir(self._filename, mkdir_parents=self._mkdir_parents)
        if self.__dict__.get("_exclusive_pending"):
            spec["exclusive"] = True
        write_nc_dataset_spec(self._filename, spec, diskless_bytes=False)
        object.__setattr__(self, "_exclusive_pending", False)
        return None

    def sync(self) -> None:
        if self._closed:
            raise RuntimeError("Dataset is closed")
        if self._mode == "r":
            return
        if self._editor is not None:
            self._apply_pending_history()
            self._editor.close()
            object.__setattr__(self, "_editor", self._reopen_editor())
            object.__setattr__(self, "_dirty", False)
            return
        self._write_spec()
        object.__setattr__(self, "_dirty", False)

    def close(self) -> Any:
        if self._closed:
            return None
        mem_out: bytes | None = None
        if self._mode != "r":
            if self._editor is not None:
                self._apply_pending_history()
                self._editor.close()
                object.__setattr__(self, "_editor", None)
            elif self._dirty or self._mode in {"w", "x"}:
                mem_out = self._write_spec()
        object.__setattr__(self, "_handle", None)
        object.__setattr__(self, "_closed", True)
        object.__setattr__(self, "_dirty", False)
        return memoryview(mem_out) if mem_out is not None else None

    def __enter__(self) -> Dataset:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def __repr__(self) -> str:
        from ._repr import display_source_name, render_closed_text, render_schema_text

        label = display_source_name(self._filename)
        if self._closed:
            return render_closed_text("netcdfrust.compat.Dataset", label)
        dims, variables, groups = self._schema_parts()
        return render_schema_text(
            "netcdfrust.compat.Dataset",
            subtitle=label,
            badges=[self._format, f"mode={self._mode}"],
            dims=dims,
            variables=variables,
            groups=groups,
            attrs=self._attrs,
        )

    def _repr_html_(self) -> str:
        from ._repr import display_source_name, render_closed_html, render_schema_html

        label = display_source_name(self._filename)
        if self._closed:
            return render_closed_html("netcdfrust.compat.Dataset", label)
        dims, variables, groups = self._schema_parts()
        return render_schema_html(
            "netcdfrust.compat.Dataset",
            subtitle=label,
            badges=[self._format, f"mode={self._mode}"],
            dims=dims,
            variables=variables,
            groups=groups,
            attrs=self._attrs,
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
        master_file_idx: int = 0,
        *,
        complex_kind: str | None = None,
        decode_complex: bool = True,
    ) -> None:
        self._mf = mf
        self.name = name
        self.dimensions = dimensions
        self.shape = shape
        self._dtype_tag = dtype_tag
        self.dtype = resolve_dtype_from_tag(
            dtype_tag,
            complex_kind=complex_kind,
            decode_complex=decode_complex,
        )
        self._attrs = attrs
        self._concat_axis = concat_axis
        self._file_lengths = file_lengths
        self._master_file_idx = master_file_idx
        self._auto_mask = bool(mf._auto_mask)
        self._auto_scale = bool(mf._auto_scale)
        self._always_mask = bool(mf._always_mask)
        self._auto_chartostring = bool(mf._auto_chartostring)

    @property
    def chartostring(self) -> bool:
        return self._auto_chartostring

    def set_auto_mask(self, value: bool) -> None:
        self._auto_mask = bool(value)

    def set_auto_scale(self, value: bool) -> None:
        self._auto_scale = bool(value)

    def set_auto_maskandscale(self, value: bool) -> None:
        flag = bool(value)
        self._auto_mask = flag
        self._auto_scale = flag

    def set_always_mask(self, value: bool) -> None:
        self._always_mask = bool(value)

    def set_auto_chartostring(self, value: bool) -> None:
        self._auto_chartostring = bool(value)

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

    def __len__(self) -> int:
        if not self.shape:
            raise TypeError("len() of unsized object")
        return self.shape[0]

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
        return _coerce_variable_array(self[...], dtype=dtype, copy=copy)

    def __getitem__(self, key: Any) -> Any:
        store = self._mf._store
        if store is None:
            raise RuntimeError("MFDataset is closed")
        normalized, bool_full, _scalar = _parse_indexing_key(key, self.shape)
        decode_complex = self._mf._decode_complex
        if bool_full is not None:
            full_axes = encode_outer_axes(tuple([slice(None)] * len(self.shape)), self.shape)
            if self._concat_axis is not None:
                raw = np.asarray(
                    store.read_concat_slice(
                        self.name,
                        self._concat_axis,
                        list(self._file_lengths),
                        full_axes,
                        decode_complex=decode_complex,
                    )
                )
            else:
                raw = np.asarray(
                    store.read_file_slice(
                        self._master_file_idx,
                        self.name,
                        full_axes,
                        decode_complex=decode_complex,
                    )
                )
            raw = raw[bool_full]
        else:
            axes = encode_outer_axes(tuple(normalized), self.shape)
            if self._concat_axis is not None:
                raw = np.asarray(
                    store.read_concat_slice(
                        self.name,
                        self._concat_axis,
                        list(self._file_lengths),
                        axes,
                        decode_complex=decode_complex,
                    )
                )
            else:
                raw = np.asarray(
                    store.read_file_slice(
                        self._master_file_idx,
                        self.name,
                        axes,
                        decode_complex=decode_complex,
                    )
                )
        if self._dtype_tag == "S1":
            raw = raw.view("S1")
        result: Any = (
            _apply_mask_and_scale(
                raw,
                self._dtype_tag,
                self._attrs,
                auto_mask=self._auto_mask,
                auto_scale=self._auto_scale,
                always_mask=self._always_mask,
            )
            if (self._auto_mask or self._auto_scale)
            else raw
        )
        if self._dtype_tag == "S1" and self._auto_chartostring:
            return _maybe_decode_chartostring(
                result,
                key=key,
                cur_shape=self.shape,
                attrs=self._attrs,
                auto_chartostring=self._auto_chartostring,
            )
        return result

    def _repr_extra(self) -> list[tuple[str, Any]]:
        extra: list[tuple[str, Any]] = []
        if self._concat_axis is not None:
            extra.append(("concat_axis", self._concat_axis))
            extra.append(("files", len(self._file_lengths)))
        return extra

    def __repr__(self) -> str:
        from ._repr import render_variable_text

        return render_variable_text(
            "netcdfrust.compat._MFVariable",
            self.name,
            dims=self.dimensions,
            shape=self.shape,
            dtype=str(self.dtype),
            extra=self._repr_extra(),
            attrs=self._attrs,
        )

    def _repr_html_(self) -> str:
        from ._repr import render_variable_html

        return render_variable_html(
            "netcdfrust.compat._MFVariable",
            self.name,
            dims=self.dimensions,
            shape=self.shape,
            dtype=str(self.dtype),
            extra=self._repr_extra(),
            attrs=self._attrs,
        )


def _resolve_mf_master(
    master_file: str | os.PathLike[str] | None,
    paths: Sequence[str],
    metas: Sequence[Any],
    *,
    session: Any,
    open_kwargs: Mapping[str, Any],
) -> tuple[int, Any, bool]:
    """Return ``(master_file_idx, master_meta, in_paths)`` for ``MFDataset``."""
    if master_file is None:
        return 0, metas[0], True
    target = os.fspath(master_file)
    for idx, p in enumerate(paths):
        if p == target:
            return idx, metas[idx], True
    abs_target = os.path.abspath(target)
    for idx, p in enumerate(paths):
        if os.path.abspath(p) == abs_target:
            return idx, metas[idx], True
    extra_store = MfNcStore.open([target], session=session, **open_kwargs)
    try:
        extra_metas = extra_store.metadata()
        if not extra_metas:
            raise OSError(f"no metadata returned for master_file {target!r}")
        return 0, extra_metas[0], False
    finally:
        extra_store.close()


def _validate_mf_schema(
    master_meta: Any,
    metas: Sequence[Any],
    paths: Sequence[str],
    *,
    eff_aggdim: str | None,
    excluded: set[str],
    master_idx: int,
    master_in_paths: bool,
) -> None:
    """Validate non-aggregation dimensions and variable schemas against ``master_meta``."""
    master_dims = {dname: int(dsize) for dname, dsize, _u in master_meta[2]}
    master_vars = {
        vname: (tuple(vdims), tuple(int(s) for s in vshape), vdtype)
        for vname, vdims, vshape, vdtype, _vattrs, *_extra in master_meta[3]
        if vname not in excluded
    }
    for fidx, meta in enumerate(metas):
        if master_in_paths and fidx == master_idx:
            continue
        safe_path = paths[fidx].split("?", 1)[0].split("#", 1)[0]
        file_dims = {dname: int(dsize) for dname, dsize, _u in meta[2]}
        for dname, msize in master_dims.items():
            if dname == eff_aggdim:
                continue
            if dname not in file_dims:
                raise ValueError(f"dimension {dname!r} not found in file {safe_path!r}")
            if file_dims[dname] != msize:
                raise ValueError(
                    f"dimension {dname!r} size mismatch in file {safe_path!r}: expected {msize}, got {file_dims[dname]}"
                )
        file_vars = {
            vname: (tuple(vdims), tuple(int(s) for s in vshape), vdtype)
            for vname, vdims, vshape, vdtype, _vattrs, *_extra in meta[3]
        }
        for vname, (mvdims, mvshape, mvdtype) in master_vars.items():
            if vname not in file_vars:
                raise ValueError(f"variable {vname!r} not found in file {safe_path!r}")
            fvdims, fvshape, fvdtype = file_vars[vname]
            if fvdims != mvdims:
                raise ValueError(
                    f"variable {vname!r} dimensions mismatch in file {safe_path!r}: "
                    f"expected {mvdims!r}, got {fvdims!r}"
                )
            if fvdtype != mvdtype:
                raise ValueError(
                    f"variable {vname!r} dtype mismatch in file {safe_path!r}: expected {mvdtype!r}, got {fvdtype!r}"
                )
            if len(fvshape) != len(mvshape) or any(
                d != eff_aggdim and fs != ms for d, ms, fs in zip(mvdims, mvshape, fvshape)
            ):
                raise ValueError(
                    f"variable {vname!r} shape mismatch in file {safe_path!r}: expected {mvshape!r}, got {fvshape!r}"
                )


class MFDataset(_AttrObject):
    """``netCDF4.MFDataset`` backed by parallel Rust ``MfNcStore`` scanning."""

    _RESERVED_NAMES = frozenset({"dimensions", "variables", "data_model"})
    _INTERNAL_ATTRS = frozenset(
        {
            "_store",
            "_attrs",
            "_format",
            "_auto_mask",
            "_auto_scale",
            "_always_mask",
            "_auto_chartostring",
            "_decode_complex",
        }
    )

    def __init__(
        self,
        files: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
        check: bool = False,
        aggdim: str | None = None,
        exclude: Iterable[str] = (),
        master_file: str | os.PathLike[str] | None = None,
        *,
        decode_complex: bool = True,
        chunk_cache_bytes: int = DEFAULT_CHUNK_CACHE_BYTES,
        chunk_cache_slots: int = 521,
        lossy_metadata: bool = False,
        max_open_files: int | None = None,
        max_read_bytes: int | None = None,
        num_threads: int | None = None,
        storage_mode: str = "auto",
        chunk_cache_preemption: float | None = None,
        outer_workers: int | None = None,
        scan_io_cap: int | None = None,
        io_concurrency: int | None = None,
        io_prefetch_bytes: int | float | str | None = None,
        rlimit_nofile: int | None = None,
        policy: Any = None,
        max_chunk_bytes: int | None = None,
        max_object_header_bytes: int | None = None,
        max_metadata_cache_bytes: int | None = None,
        security: Any = None,
        config: Any = None,
        storage_options: Mapping[str, Any] | None = None,
    ) -> None:
        if isinstance(files, (str, os.PathLike)):
            from .remote import is_remote_mf_url

            pat = os.fspath(files)
            paths = (
                [pat]
                if is_remote_mf_url(pat)
                else (sorted(_glob.glob(pat)) if _glob.has_magic(pat) else [pat])
            )
            if not paths:
                raise OSError(f"no files matched pattern {pat!r}")
        else:
            paths = [os.fspath(p) for p in files]
        if not paths:
            raise OSError("no files provided to MFDataset")
        open_kwargs, active_sess, _active_budget, _eff_max_mem = _resolve_mf_open_kwargs(
            chunk_cache_bytes=chunk_cache_bytes,
            chunk_cache_slots=chunk_cache_slots,
            lossy_metadata=lossy_metadata,
            max_open_files=max_open_files,
            max_read_bytes=max_read_bytes,
            num_threads=num_threads,
            storage_mode=storage_mode,
            chunk_cache_preemption=chunk_cache_preemption,
            outer_workers=outer_workers,
            scan_io_cap=scan_io_cap,
            io_concurrency=io_concurrency,
            io_prefetch_bytes=io_prefetch_bytes,
            rlimit_nofile=rlimit_nofile,
            policy=policy,
            max_chunk_bytes=max_chunk_bytes,
            max_object_header_bytes=max_object_header_bytes,
            max_metadata_cache_bytes=max_metadata_cache_bytes,
            collect_manifests=False,
            security=security,
            config=config,
            storage_options=storage_options,
        )
        store = MfNcStore.open(
            paths,
            session=(active_sess.raw if active_sess is not None else None),
            **open_kwargs,
        )
        try:
            metas = store.metadata()
            if not metas:
                raise OSError("no metadata returned for MFDataset inputs")
            master_idx, master_meta, master_in_paths = _resolve_mf_master(
                master_file,
                paths,
                metas,
                session=(active_sess.raw if active_sess is not None else None),
                open_kwargs=open_kwargs,
            )
            excluded = set(exclude)
            eff_aggdim = aggdim
            if eff_aggdim is None:
                master_dims_seq = master_meta[2]
                unlim = [dname for dname, _sz, is_unlim in master_dims_seq if is_unlim]
                if unlim:
                    eff_aggdim = unlim[0]
                elif master_dims_seq:
                    eff_aggdim = master_dims_seq[0][0]
                else:
                    eff_aggdim = None
            if eff_aggdim is not None:
                lengths: list[int] = []
                for fidx, m in enumerate(metas):
                    found = next((int(sz) for dname, sz, _u in m[2] if dname == eff_aggdim), None)
                    if found is None:
                        safe_path = paths[fidx].split("?", 1)[0].split("#", 1)[0]
                        raise ValueError(
                            f"aggregation dimension {eff_aggdim!r} not found in file {safe_path!r}"
                        )
                    lengths.append(found)
                file_lengths = tuple(lengths)
                total_len = sum(file_lengths)
            else:
                file_lengths = ()
                total_len = 0
            if check:
                _validate_mf_schema(
                    master_meta,
                    metas,
                    paths,
                    eff_aggdim=eff_aggdim,
                    excluded=excluded,
                    master_idx=master_idx,
                    master_in_paths=master_in_paths,
                )
            object.__setattr__(self, "_store", store)
            object.__setattr__(self, "_attrs", dict(master_meta[4]))
            object.__setattr__(self, "_format", data_model_from_format(master_meta[1]))
            object.__setattr__(self, "_auto_mask", True)
            object.__setattr__(self, "_auto_scale", True)
            object.__setattr__(self, "_always_mask", False)
            object.__setattr__(self, "_auto_chartostring", True)
            object.__setattr__(self, "_decode_complex", bool(decode_complex))
            dims: dict[str, Dimension] = {}
            for dname, dsize, is_unlim in master_meta[2]:
                sz = total_len if dname == eff_aggdim else int(dsize)
                dims[dname] = Dimension(dname, sz, is_unlimited=bool(is_unlim), owner=self)
            object.__setattr__(self, "dimensions", dims)
            complex_kinds = store.complex_variable_kinds() if hasattr(store, "complex_variable_kinds") else {}
            variables: dict[str, _MFVariable] = {}
            for vname, vdims, vshape, vdtype, vattrs, *_extra in master_meta[3]:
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
                    self,
                    vname,
                    vdims_t,
                    vshape_t,
                    vdtype,
                    dict(vattrs),
                    caxis,
                    file_lengths,
                    master_file_idx=master_idx,
                    complex_kind=complex_kinds.get(vname),
                    decode_complex=self._decode_complex,
                )
            object.__setattr__(self, "variables", variables)
        except BaseException:
            store.close()
            raise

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
        store = object.__getattribute__(self, "_store")
        object.__setattr__(self, "_store", None)
        if store is not None:
            store.close()

    def set_auto_mask(self, value: bool) -> None:
        flag = bool(value)
        object.__setattr__(self, "_auto_mask", flag)
        for v in self.variables.values():
            v.set_auto_mask(flag)

    def set_auto_scale(self, value: bool) -> None:
        flag = bool(value)
        object.__setattr__(self, "_auto_scale", flag)
        for v in self.variables.values():
            v.set_auto_scale(flag)

    def set_auto_maskandscale(self, value: bool) -> None:
        self.set_auto_mask(value)
        self.set_auto_scale(value)

    def set_always_mask(self, value: bool) -> None:
        flag = bool(value)
        object.__setattr__(self, "_always_mask", flag)
        for v in self.variables.values():
            v.set_always_mask(flag)

    def set_auto_chartostring(self, value: bool) -> None:
        flag = bool(value)
        object.__setattr__(self, "_auto_chartostring", flag)
        for v in self.variables.values():
            v.set_auto_chartostring(flag)

    def get_variables_by_attributes(self, **kwargs: Any) -> list[_MFVariable]:
        if self._store is None:
            raise RuntimeError("MFDataset is closed")
        return _filter_variables_by_attributes(self.variables.values(), kwargs)

    def _resolve_var_key(self, key: object) -> str | None:
        if not isinstance(key, str):
            return None
        if key in self.variables:
            return key
        stripped = key.strip("/")
        if stripped in self.variables:
            return stripped
        return None

    def __getitem__(self, key: str) -> _MFVariable:
        if not isinstance(key, str):
            raise KeyError(key)
        resolved = self._resolve_var_key(key)
        if resolved is not None:
            return self.variables[resolved]
        raise IndexError(f"{key!r} not found in MFDataset")

    def __contains__(self, key: object) -> bool:
        return self._resolve_var_key(key) is not None

    def __enter__(self) -> MFDataset:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _mf_schema_parts(
        self,
    ) -> tuple[
        list[str],
        list[tuple[str, int, bool]],
        list[tuple[str, tuple[str, ...], tuple[int, ...], str]],
    ]:
        badges = [self._format]
        for var in self.variables.values():
            if var._file_lengths:
                badges.append(f"files={len(var._file_lengths)}")
                break
        dims = [(name, int(dim.size), bool(dim.isunlimited())) for name, dim in self.dimensions.items()]
        variables = [
            (name, var.dimensions, var.shape, str(var.dtype)) for name, var in self.variables.items()
        ]
        return badges, dims, variables

    def __repr__(self) -> str:
        from ._repr import render_closed_text, render_schema_text

        if self._store is None:
            return render_closed_text("netcdfrust.compat.MFDataset")
        badges, dims, variables = self._mf_schema_parts()
        return render_schema_text(
            "netcdfrust.compat.MFDataset",
            badges=badges,
            dims=dims,
            variables=variables,
            attrs=self._attrs,
        )

    def _repr_html_(self) -> str:
        from ._repr import render_closed_html, render_schema_html

        if self._store is None:
            return render_closed_html("netcdfrust.compat.MFDataset")
        badges, dims, variables = self._mf_schema_parts()
        return render_schema_html(
            "netcdfrust.compat.MFDataset",
            badges=badges,
            dims=dims,
            variables=variables,
            attrs=self._attrs,
        )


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
    "h5netcdf",
    "h5py",
    "num2date",
    "stringtoarr",
    "stringtochar",
]


def __getattr__(name: str) -> Any:
    if name == "h5py":
        mod = importlib.import_module(".compat_h5py", __package__)
        globals()["h5py"] = mod
        return mod
    if name == "h5netcdf":
        mod = importlib.import_module(".compat_h5netcdf", __package__)
        globals()["h5netcdf"] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
