"""High-level NetCDF writer supporting streaming, cloud-optimized paging, and incremental appends."""

from __future__ import annotations

import datetime as _dt
import importlib
import itertools
import math
import numbers
import os
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping, MutableMapping, Sequence
from typing import Any, TypeVar

_ENV_TRUTHY = frozenset({"1", "true", "yes", "on"})


def _utc_iso_timestamp() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _resolve_append_history(
    append_history: bool | str | None,
    default_label: str,
) -> str | None:
    if append_history is None:
        raw_env = os.environ.get("NETCDFRUST_APPEND_HISTORY", "").strip().lower()
        return f"{_utc_iso_timestamp()}: {default_label}" if raw_env in _ENV_TRUTHY else None
    if isinstance(append_history, bool):
        return f"{_utc_iso_timestamp()}: {default_label}" if append_history else None
    if isinstance(append_history, str):
        return append_history if append_history.strip() else None
    raise TypeError(f"append_history must be bool, str, or None, got {type(append_history).__name__}")


def _prepend_history_attr(attrs: MutableMapping[str, Any], entry: str) -> None:
    prev = attrs.get("history")
    if prev is not None and str(prev):
        attrs["history"] = f"{entry}\n{prev}"
    else:
        attrs["history"] = entry


_PACK_DTYPE_MAP: dict[str, str] = {
    "int8": "byte",
    "i1": "byte",
    "byte": "byte",
    "uint8": "ubyte",
    "u1": "ubyte",
    "ubyte": "ubyte",
    "int16": "short",
    "i2": "short",
    "short": "short",
    "uint16": "ushort",
    "u2": "ushort",
    "ushort": "ushort",
    "int32": "int",
    "i4": "int",
    "int": "int",
}


def _is_dask_array(obj: Any) -> bool:
    """Return ``True`` if ``obj`` duck-types as a Dask array without importing ``dask``."""
    return hasattr(obj, "__dask_graph__") and callable(getattr(obj, "compute", None))


def _is_chunked_array_like(obj: Any) -> bool:
    """Return ``True`` for non-Dask, non-NumPy chunked arrays supporting slicing."""
    if _is_dask_array(obj):
        return False
    chunks = getattr(obj, "chunks", None)
    shape = getattr(obj, "shape", None)
    dtype = getattr(obj, "dtype", None)
    if chunks is None or shape is None or dtype is None:
        return False
    mod_name = type(obj).__module__
    if mod_name.startswith("numpy"):
        return False
    return callable(getattr(obj, "__getitem__", None))


def _is_chunked_iterable(obj: Any) -> bool:
    """Return ``True`` for iterators/generators or non-Sequence chunked slab streams."""
    if _is_dask_array(obj) or _is_chunked_array_like(obj):
        return False
    if isinstance(obj, (str, bytes, bytearray, memoryview, Sequence, Mapping)):
        return False
    if hasattr(obj, "__array__") or hasattr(obj, "shape"):
        return False
    return isinstance(obj, (Iterator, Iterable))


def _is_streaming_data_obj(obj: Any) -> bool:
    return _is_dask_array(obj) or _is_chunked_array_like(obj) or _is_chunked_iterable(obj)


def _is_writable_stream(path: Any) -> bool:
    return not isinstance(path, (str, bytes, os.PathLike)) and callable(getattr(path, "write", None))


def _normalize_raw_dtype(raw_dtype: Any, np_mod: Any) -> str:
    if raw_dtype is None:
        return ""
    if isinstance(raw_dtype, str):
        return raw_dtype.strip().lower()
    return str(np_mod.dtype(raw_dtype)).lower()


def _is_enum_dtype_spec(dtype_spec: Any) -> bool:
    return isinstance(dtype_spec, Mapping) and dtype_spec.get("kind") == "enum"


def _extract_enum_dtype_info(
    var_name: str,
    raw_dtype: Any,
    *,
    format_name: str,
    np_mod: Any,
) -> tuple[str, str, Any, dict[str, int], dict[str, Any]] | None:
    """Extract and validate NetCDF-4 enum metadata from an encoding or array ``np.dtype``.

    Returns ``(enum_name, base_tag, base_np_dtype, members, dtype_spec)`` or ``None``
    when ``raw_dtype`` does not carry enum metadata.
    """
    if not isinstance(raw_dtype, np_mod.dtype):
        return None
    meta = raw_dtype.metadata
    if not isinstance(meta, Mapping) or ("enum" not in meta and "enum_name" not in meta):
        return None
    from .compat import _FORMAT_ALIASES, _normalize_write_dtype

    fmt_norm = _FORMAT_ALIASES.get(format_name.strip().upper(), format_name.strip().upper())
    if fmt_norm != "NETCDF4":
        raise ValueError(
            f"enum dtype for variable {var_name!r} is only supported in NETCDF4 format, got {format_name!r}"
        )
    enum_name_raw = meta.get("enum_name")
    if not isinstance(enum_name_raw, str) or not enum_name_raw.strip() or "/" in enum_name_raw:
        raise ValueError(
            f"enum dtype for variable {var_name!r} requires a non-empty 'enum_name' without '/' in dtype metadata"
        )
    raw_members = meta.get("enum")
    if not isinstance(raw_members, Mapping) or len(raw_members) == 0:
        raise ValueError(
            f"enum dtype for variable {var_name!r} requires a non-empty 'enum' mapping in dtype metadata"
        )
    base_dt = np_mod.dtype(raw_dtype.str)
    if base_dt.kind not in {"i", "u"}:
        raise ValueError(
            f"enum dtype for variable {var_name!r} requires an integer base dtype, got {base_dt!r}"
        )
    info = np_mod.iinfo(base_dt)
    members: dict[str, int] = {}
    for k, v in raw_members.items():
        if not isinstance(k, str) or not k:
            raise ValueError(f"enum member name for variable {var_name!r} must be a non-empty str, got {k!r}")
        if isinstance(v, (bool, np_mod.bool_)) or not isinstance(v, (int, np_mod.integer)):
            raise ValueError(
                f"enum member {k!r} for variable {var_name!r} must have an integer value, got {v!r}"
            )
        iv = int(v)
        if iv < int(info.min) or iv > int(info.max):
            raise ValueError(
                f"enum member {k!r}={iv} for variable {var_name!r} is out of range for {base_dt!r}"
            )
        members[k] = iv
    base_tag, base_np_dtype = _normalize_write_dtype(base_dt)
    dtype_spec: dict[str, Any] = {"kind": "enum", "base": base_tag, "members": dict(members)}
    return enum_name_raw, str(base_tag), base_np_dtype, members, dtype_spec


def _register_group_enum(
    registry: dict[str, tuple[str, dict[str, int]]],
    var_name: str,
    enum_name: str,
    base_tag: str,
    members: Mapping[str, int],
) -> bool:
    """Register ``enum_name`` in ``registry``, returning ``True`` if newly added.

    Reuses an existing entry when ``(base_tag, members)`` matches; raises
    ``ValueError`` when a conflicting definition exists under ``enum_name``.
    """
    norm_members = dict(members)
    existing = registry.get(enum_name)
    if existing is None:
        registry[enum_name] = (base_tag, norm_members)
        return True
    if existing != (base_tag, norm_members):
        raise ValueError(
            f"Cannot save variable {var_name!r} because an enum {enum_name!r} "
            "already exists in the group with a different definition. "
            "Ensure all variables sharing an enum_name use the same base dtype and members."
        )
    return False


def _collect_committed_enum_types(
    items: Sequence[Mapping[str, Any]],
    norm_group: str,
) -> list[tuple[str, Mapping[str, Any]]]:
    from .compat import _qualify_path

    registry: dict[str, tuple[str, dict[str, int]]] = {}
    committed: list[tuple[str, Mapping[str, Any]]] = []
    for item in items:
        enum_name = item.get("enum_name")
        dt_spec = item.get("dtype")
        if enum_name and isinstance(dt_spec, Mapping) and dt_spec.get("kind") == "enum":
            if _register_group_enum(
                registry,
                str(item["name"]),
                str(enum_name),
                str(dt_spec["base"]),
                dt_spec["members"],
            ):
                committed.append((_qualify_path(norm_group, str(enum_name)), dt_spec))
    return committed


def _is_floating_fill_scalar(fill_raw: Any) -> bool:
    if isinstance(fill_raw, float):
        return True
    fill_dt = getattr(fill_raw, "dtype", None)
    return fill_dt is not None and getattr(fill_dt, "kind", None) == "f"


def _f32_to_bf16_u16_bits(fill_raw: Any, np_mod: Any, var_name: str) -> Any:
    f32_arr = np_mod.asarray(fill_raw, dtype="<f4")
    if f32_arr.size != 1:
        raise ValueError(f"variable {var_name!r} _FillValue must be a scalar, got shape {f32_arr.shape}")
    u32 = int(f32_arr.reshape(()).view("<u4"))
    if (u32 & 0x7F80_0000) == 0x7F80_0000 and (u32 & 0x007F_FFFF) != 0:
        hi = (u32 >> 16) & 0xFFFF
        bf16 = (hi | 0x0040) if (hi & 0x007F) == 0 else hi
    else:
        lsb = (u32 >> 16) & 1
        bf16 = ((u32 + 0x7FFF + lsb) >> 16) & 0xFFFF
    return np_mod.asarray(bf16, dtype="<u2")


def _encode_fill_value_le(
    var_name: str,
    fill_raw: Any,
    dtype: Any,
    dtype_override: str | None,
    np_mod: Any,
) -> bytes:
    fill_dt_name = getattr(getattr(fill_raw, "dtype", None), "name", None)
    if dtype.kind == "u" and dtype.itemsize == 2:
        if fill_dt_name == "bfloat16":
            f_arr = np_mod.asarray(fill_raw)
            if f_arr.size != 1:
                raise ValueError(
                    f"variable {var_name!r} _FillValue must be a scalar, got shape {f_arr.shape}"
                )
            f_le = f_arr.astype(f_arr.dtype.newbyteorder("<"), copy=False)
            fill_arr = f_le.reshape(()).view("<u2")
        elif dtype_override == "f2" and _is_floating_fill_scalar(fill_raw):
            f_arr = np_mod.asarray(fill_raw, dtype="<f2")
            if f_arr.size != 1:
                raise ValueError(
                    f"variable {var_name!r} _FillValue must be a scalar, got shape {f_arr.shape}"
                )
            fill_arr = f_arr.reshape(()).view("<u2")
        elif dtype_override == "bfloat16" and _is_floating_fill_scalar(fill_raw):
            fill_arr = _f32_to_bf16_u16_bits(fill_raw, np_mod, var_name)
        else:
            fill_arr = np_mod.asarray(fill_raw, dtype="<u2")
    else:
        fill_arr = np_mod.asarray(fill_raw, dtype=dtype.newbyteorder("<"))
    if fill_arr.size != 1:
        raise ValueError(f"variable {var_name!r} _FillValue must be a scalar, got shape {fill_arr.shape}")
    return bytes(fill_arr.tobytes())


_H5_BOOL_COMPRESSION_KEYS: tuple[str, ...] = ("zlib", "zstd", "bzip2", "szip", "blosc")

_NUMERIC_COMPRESSION_ID_MAP: dict[int, str] = {
    1: "deflate",
    4: "szip",
    5: "nbit",
    6: "scaleoffset",
    307: "bzip2",
    32000: "lzf",
    32001: "blosc",
    32004: "lz4",
    32008: "bitshuffle",
    32011: "fcidecomp",
    32013: "zfp",
    32015: "zstd",
    32017: "sz",
    32018: "fcidecomp",
    32024: "sz3",
    32026: "blosc2",
}


def _resolve_compression_value(var_name: str, compression_raw: Any) -> Any:
    if compression_raw is None:
        return None
    if isinstance(compression_raw, bool):
        raise ValueError(f"variable {var_name!r} invalid boolean compression={compression_raw!r}")
    if isinstance(compression_raw, numbers.Integral):
        mapped = _NUMERIC_COMPRESSION_ID_MAP.get(int(compression_raw))
        if mapped is None:
            raise ValueError(
                f"variable {var_name!r} unsupported numeric HDF5 compression filter id {compression_raw}"
            )
        return mapped
    return compression_raw


def _normalize_deflate_profile_value(var_name: str, raw_val: Any) -> str | None:
    if raw_val is None:
        return None
    if hasattr(raw_val, "name") and hasattr(raw_val, "effective_level"):
        norm = str(raw_val.name).strip().lower()
    elif isinstance(raw_val, str):
        norm = raw_val.strip().lower()
    else:
        raise TypeError(
            f"variable {var_name!r} deflate_profile must be 'balanced', 'fast', 'compact', or DeflateProfile"
        )
    if norm not in {"balanced", "fast", "compact"}:
        raise ValueError(
            f"variable {var_name!r} invalid deflate_profile {raw_val!r}; "
            "expected 'balanced', 'fast', or 'compact'"
        )
    return norm


_BLOSC_CNAME_TO_CODE: dict[str, int] = {
    "": 0,
    "_lz4": 1,
    "_lz4hc": 2,
    "_zlib": 4,
    "_zstd": 5,
}
_CODE_TO_BLOSC_CNAME: dict[int, str] = {code: suffix for suffix, code in _BLOSC_CNAME_TO_CODE.items()}

_BITSHUFFLE_MODE_TO_CODE: dict[str, int] = {
    "bitshuffle": 0,
    "bitshuffle_lz4": 2,
    "bitshuffle_zstd": 3,
}
_CODE_TO_BITSHUFFLE_MODE: dict[int, str] = {code: mode for mode, code in _BITSHUFFLE_MODE_TO_CODE.items()}

_WRITABLE_NUMERIC_FILTER_IDS: frozenset[int] = frozenset(
    {1, 4, 307, 32000, 32001, 32004, 32008, 32013, 32015, 32024, 32026}
)


def _canonical_comp_family(name: str) -> str:
    low = name.strip().lower()
    if low in {"zlib", "deflate"}:
        return "deflate"
    if low in {"blosc_lz", "blosc_blosclz"}:
        return "blosc"
    if low in {"blosc2_lz", "blosc2_blosclz"}:
        return "blosc2"
    if low == "zfp" or low.startswith("zfp:"):
        return "zfp"
    if low == "sz3" or low.startswith("sz3:"):
        return "sz3"
    return low


def _default_blosc_shuffle(
    comp_name: str | None,
    blosc_shuffle: int | None,
    shuffle_opt: bool | None,
) -> int | None:
    if (
        comp_name is not None
        and comp_name.strip().lower().startswith("blosc")
        and blosc_shuffle is None
        and shuffle_opt is False
    ):
        return 0
    return blosc_shuffle


def _merge_filter_int_option(
    var_name: str,
    option_name: str,
    explicit_val: int | None,
    filter_val: int | None,
) -> int | None:
    if filter_val is None:
        return explicit_val
    if explicit_val is None:
        return filter_val
    if int(explicit_val) != int(filter_val):
        raise ValueError(
            f"variable {var_name!r} specifies conflicting {option_name}={explicit_val!r} "
            f"and netcdf_rust_filters={filter_val!r}"
        )
    return explicit_val


def _parse_u32_client_data(var_name: str, raw_cdata: Any) -> list[int]:
    if raw_cdata is None:
        return []
    if isinstance(raw_cdata, (str, bytes, bytearray)) or not isinstance(raw_cdata, Sequence):
        raise ValueError(
            f"variable {var_name!r} netcdf_rust_filters client_data must be a sequence of uint32"
        )
    out: list[int] = []
    for item in raw_cdata:
        if isinstance(item, bool) or not isinstance(item, numbers.Integral):
            raise ValueError(
                f"variable {var_name!r} netcdf_rust_filters client_data entries must be integers, got {item!r}"
            )
        val = int(item)
        if not (0 <= val <= 0xFFFF_FFFF):
            raise ValueError(
                f"variable {var_name!r} netcdf_rust_filters client_data entry out of uint32 range: {val}"
            )
        out.append(val)
    return out


def _parse_precision_digits(var_name: str, key: str, raw_val: Any) -> int:
    if isinstance(raw_val, bool) or not isinstance(raw_val, numbers.Integral):
        raise ValueError(f"variable {var_name!r} {key!r} must be an integer in 0..=255, got {raw_val!r}")
    val = int(raw_val)
    if not (0 <= val <= 255):
        raise ValueError(f"variable {var_name!r} {key!r} must be in 0..=255, got {val}")
    return val


def _parse_netcdf_rust_filters(var_name: str, raw_filters: Any) -> dict[str, Any]:
    if isinstance(raw_filters, (str, bytes, bytearray)) or not isinstance(raw_filters, Sequence):
        raise ValueError(f"variable {var_name!r} netcdf_rust_filters must be a sequence of filter dicts")
    comp: str | None = None
    complevel: int | None = None
    blosc_shuffle: int | None = None
    blocksize: int | None = None
    has_shuffle = False
    has_fletcher32 = False

    for entry in raw_filters:
        if not isinstance(entry, Mapping):
            raise ValueError(f"variable {var_name!r} netcdf_rust_filters entries must be mappings with 'id'")
        raw_id = entry.get("id")
        if isinstance(raw_id, bool) or not isinstance(raw_id, numbers.Integral):
            raise ValueError(f"variable {var_name!r} netcdf_rust_filters entry 'id' must be an integer")
        fid = int(raw_id)
        cdata = _parse_u32_client_data(var_name, entry.get("client_data"))
        if fid == 2:
            has_shuffle = True
            continue
        if fid == 3:
            has_fletcher32 = True
            continue
        if fid not in _WRITABLE_NUMERIC_FILTER_IDS:
            raise ValueError(f"variable {var_name!r} unsupported HDF5 filter id {fid} in netcdf_rust_filters")

        flt_comp = _NUMERIC_COMPRESSION_ID_MAP[fid]
        flt_level: int | None = None
        flt_bshuf: int | None = None
        flt_block: int | None = None
        if fid == 1:
            lvl_raw = entry.get("level")
            if lvl_raw is not None:
                if isinstance(lvl_raw, bool) or not isinstance(lvl_raw, numbers.Integral):
                    raise ValueError(
                        f"variable {var_name!r} deflate level in netcdf_rust_filters must be an integer"
                    )
                flt_level = int(lvl_raw)
            else:
                flt_level = cdata[0] if cdata else 4
            if not (0 <= flt_level <= 9):
                raise ValueError(
                    f"variable {var_name!r} deflate level in netcdf_rust_filters must be in 0..=9, got {flt_level}"
                )
        elif fid == 4:
            if len(cdata) >= 2:
                if cdata[1] <= 0:
                    raise ValueError(
                        f"variable {var_name!r} szip pixels_per_block must be > 0, got {cdata[1]}"
                    )
                flt_block = cdata[1]
        elif fid == 307:
            if cdata:
                if not (1 <= cdata[0] <= 9):
                    raise ValueError(
                        f"variable {var_name!r} bzip2 level in netcdf_rust_filters must be in 1..=9, got {cdata[0]}"
                    )
                flt_level = cdata[0]
        elif fid in {32001, 32026}:
            cname_code = cdata[6] if len(cdata) >= 7 else 0
            suffix = _CODE_TO_BLOSC_CNAME.get(cname_code)
            if suffix is None:
                raise ValueError(
                    f"variable {var_name!r} unsupported Blosc cname code {cname_code} in netcdf_rust_filters"
                )
            flt_comp = f"{flt_comp}{suffix}"
            if len(cdata) >= 5:
                if not (0 <= cdata[4] <= 9):
                    raise ValueError(
                        f"variable {var_name!r} blosc clevel in netcdf_rust_filters must be in 0..=9, got {cdata[4]}"
                    )
                flt_level = cdata[4]
            if len(cdata) >= 6:
                flt_bshuf = cdata[5]
        elif fid == 32004:
            if cdata and cdata[0] > 0:
                flt_block = cdata[0]
        elif fid == 32008:
            mode_code = cdata[4] if len(cdata) >= 5 else 0
            mapped_mode = _CODE_TO_BITSHUFFLE_MODE.get(mode_code)
            if mapped_mode is None:
                raise ValueError(
                    f"variable {var_name!r} unsupported Bitshuffle mode {mode_code} in netcdf_rust_filters"
                )
            flt_comp = mapped_mode
            if len(cdata) >= 4 and cdata[3] > 0:
                flt_block = cdata[3]
            if len(cdata) >= 6 and mode_code == 3 and cdata[5] > 0:
                flt_level = cdata[5]
        elif fid == 32015:
            if cdata:
                if cdata[0] < 1:
                    raise ValueError(
                        f"variable {var_name!r} zstd level in netcdf_rust_filters must be >= 1, got {cdata[0]}"
                    )
                flt_level = cdata[0]

        if comp is not None:
            raise ValueError(
                f"variable {var_name!r} specifies multiple compression filters in netcdf_rust_filters"
            )
        comp = flt_comp
        complevel = flt_level
        blosc_shuffle = flt_bshuf
        blocksize = flt_block

    return {
        "compression": comp,
        "complevel": complevel,
        "blosc_shuffle": blosc_shuffle,
        "blocksize": blocksize,
        "shuffle": has_shuffle,
        "fletcher32": has_fletcher32,
    }


def _normalize_compression_encoding(var_name: str, raw: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize h5netcdf-style and ``compression=`` encoding keys with conflict checking."""
    active_flags = [k for k in _H5_BOOL_COMPRESSION_KEYS if bool(raw.get(k, False))]
    if len(active_flags) > 1:
        raise ValueError(f"variable {var_name!r} specifies conflicting compression flags: {active_flags!r}")
    compression_raw = _resolve_compression_value(var_name, raw.get("compression"))
    comp_norm = str(compression_raw).strip().lower() if compression_raw is not None else None
    eff_comp: Any = None
    explicit_none = False
    if comp_norm in {"", "none"}:
        if active_flags:
            raise ValueError(
                f"variable {var_name!r} specifies conflicting {active_flags[0]}=True and compression={compression_raw!r}"
            )
        explicit_none = True
    elif comp_norm is not None:
        if active_flags:
            flag = active_flags[0]
            agrees = (
                (flag == "zlib" and comp_norm in {"zlib", "deflate"})
                or (flag == "blosc" and comp_norm.startswith("blosc"))
                or (flag == comp_norm)
            )
            if not agrees:
                raise ValueError(
                    f"variable {var_name!r} specifies conflicting {flag}=True and compression={compression_raw!r}"
                )
        eff_comp = compression_raw
    elif active_flags:
        eff_comp = active_flags[0]

    raw_filters = raw.get("netcdf_rust_filters")
    flt_spec = (
        _parse_netcdf_rust_filters(var_name, raw_filters)
        if raw_filters is not None and (not isinstance(raw_filters, Sequence) or len(raw_filters) > 0)
        else None
    )
    if flt_spec is not None and flt_spec["compression"] is not None:
        if explicit_none:
            raise ValueError(
                f"variable {var_name!r} specifies conflicting compression={compression_raw!r} and netcdf_rust_filters"
            )
        if eff_comp is not None:
            if _canonical_comp_family(str(eff_comp)) != _canonical_comp_family(flt_spec["compression"]):
                raise ValueError(
                    f"variable {var_name!r} specifies conflicting compression={eff_comp!r} and "
                    f"netcdf_rust_filters={flt_spec['compression']!r}"
                )
        else:
            eff_comp = flt_spec["compression"]

    eff_comp_norm = str(eff_comp).strip().lower() if eff_comp is not None else None
    complevel_raw = raw.get("complevel")
    blosc_clevel = raw.get("blosc_clevel")
    if eff_comp_norm is not None and eff_comp_norm.startswith("blosc"):
        eff_complevel_raw = blosc_clevel if blosc_clevel is not None else complevel_raw
    else:
        eff_complevel_raw = complevel_raw if complevel_raw is not None else blosc_clevel
    if flt_spec is not None and flt_spec["compression"] is not None:
        # Preserve filter client_data level over xarray_plugin's complevel=0 default sentinel.
        if eff_complevel_raw == 0 and not active_flags and compression_raw is None:
            eff_complevel_raw = None
        eff_complevel_raw = _merge_filter_int_option(
            var_name, "complevel", eff_complevel_raw, flt_spec["complevel"]
        )

    shuffle_opt = bool(raw["shuffle"]) if raw.get("shuffle") is not None else None
    blosc_shuffle = _merge_filter_int_option(
        var_name,
        "blosc_shuffle",
        int(raw["blosc_shuffle"]) if raw.get("blosc_shuffle") is not None else None,
        flt_spec["blosc_shuffle"] if flt_spec is not None else None,
    )
    blosc_shuffle = _default_blosc_shuffle(eff_comp_norm, blosc_shuffle, shuffle_opt)

    blocksize_raw = raw.get("blocksize")
    if blocksize_raw is None and eff_comp_norm == "szip":
        blocksize_raw = raw.get("szip_pixels_per_block")
    blocksize = _merge_filter_int_option(
        var_name,
        "blocksize",
        int(blocksize_raw) if blocksize_raw is not None else None,
        flt_spec["blocksize"] if flt_spec is not None else None,
    )

    eff_comp = _normalize_lossy_compression_spec(var_name, eff_comp, raw)
    eff_comp_norm = str(eff_comp).strip().lower() if eff_comp is not None else None

    zlib_out = False
    deflate_level: int | None = None
    extra_comp: Any = None
    extra_complevel: int | None = None
    if eff_comp_norm in {"zlib", "deflate"}:
        zlib_out = True
        deflate_level = int(eff_complevel_raw) if eff_complevel_raw is not None else 4
        if blosc_shuffle is not None or blocksize is not None:
            extra_comp = eff_comp_norm
            extra_complevel = deflate_level
    elif eff_comp is not None:
        extra_comp = eff_comp
        extra_complevel = int(eff_complevel_raw) if eff_complevel_raw is not None else None

    fletcher32_opt = bool(raw["fletcher32"]) if raw.get("fletcher32") is not None else None
    if flt_spec is not None and flt_spec["fletcher32"]:
        if fletcher32_opt is False:
            raise ValueError(
                f"variable {var_name!r} specifies conflicting fletcher32=False and netcdf_rust_filters"
            )
        fletcher32 = True
    else:
        fletcher32 = bool(fletcher32_opt) if fletcher32_opt is not None else False
    if flt_spec is not None and flt_spec["shuffle"] and shuffle_opt is None:
        shuffle = True
    else:
        shuffle = bool(shuffle_opt) if shuffle_opt is not None else False
    deflate_profile = _normalize_deflate_profile_value(var_name, raw.get("deflate_profile"))
    uses_h5_shuffle = (
        deflate_level is not None
        or fletcher32
        or (
            extra_comp is not None
            and not str(extra_comp).strip().lower().startswith(("blosc", "bitshuffle", "szip"))
        )
    )
    return {
        "zlib": zlib_out,
        "deflate_level": deflate_level,
        "deflate_profile": deflate_profile,
        "compression": extra_comp,
        "complevel": extra_complevel,
        "blosc_shuffle": blosc_shuffle,
        "blocksize": blocksize,
        "shuffle": shuffle,
        "shuffle_opt": shuffle_opt,
        "fletcher32": fletcher32,
        "fletcher32_opt": fletcher32_opt,
        "uses_h5_shuffle": uses_h5_shuffle,
    }


def _extract_encoding_from_raw(
    var_name: str,
    raw: Mapping[str, Any],
    dtype: Any,
    np_mod: Any,
) -> dict[str, Any]:
    chunksizes = raw.get("chunksizes")
    chunks_alias = raw.get("chunks")
    if chunksizes is not None and chunks_alias is not None:
        if tuple(int(c) for c in chunksizes) != tuple(int(c) for c in chunks_alias):
            raise ValueError(f"variable {var_name!r} specifies conflicting 'chunksizes' and 'chunks'")
    chunks = chunksizes if chunksizes is not None else chunks_alias
    chunks_list = [int(c) for c in chunks] if chunks is not None else None
    comp = _normalize_compression_encoding(var_name, raw)
    zlib = comp["zlib"]
    deflate_level = comp["deflate_level"]
    complevel = comp["complevel"]
    shuffle = comp["shuffle"]
    fletcher32 = comp["fletcher32"]
    compression = comp["compression"]
    blosc_shuffle = comp["blosc_shuffle"]
    blocksize = comp["blocksize"]

    qmode_raw = raw.get("quantize_mode")
    digit_aliases = [
        (key, _parse_precision_digits(var_name, key, val))
        for key in ("significant_digits", "quantize_digits", "least_significant_digit")
        if (val := raw.get(key)) is not None
    ]
    if len(digit_aliases) > 1 and len({val for _, val in digit_aliases}) > 1:
        keys_str = ", ".join(repr(k) for k, _ in digit_aliases)
        raise ValueError(f"variable {var_name!r} specifies conflicting precision aliases: {keys_str}")
    precision_val = digit_aliases[0][1] if digit_aliases else None
    quantize: dict[str, Any] | None = None
    if qmode_raw is not None and precision_val is None:
        raise ValueError(f"variable {var_name!r} specifies quantize_mode without significant_digits")
    if precision_val is not None:
        quantize = {
            "mode": str(qmode_raw) if qmode_raw is not None else "bitgroom",
            "precision": precision_val,
            "write_cf_metadata": bool(raw.get("quantize_cf_metadata", False)),
        }

    has_scale = "scale_factor" in raw and raw["scale_factor"] is not None
    has_offset = "add_offset" in raw and raw["add_offset"] is not None
    auto_pack = bool(raw.get("auto_pack", False))
    raw_dtype = raw.get("dtype")
    raw_dtype_key = _normalize_raw_dtype(raw_dtype, np_mod)
    packing: dict[str, Any] | None = None
    fill_disabled = raw.get("_FillValue") is False
    fill_raw = None if fill_disabled else raw.get("_FillValue")
    fill_value_le: bytes | None = None
    dtype_override: str | None = None

    if has_scale or has_offset or auto_pack:
        if (
            dtype.name == "bfloat16"
            or (dtype.kind == "f" and dtype.itemsize == 2)
            or dtype.kind == "c"
            or raw_dtype_key
            in {
                "float16",
                "f2",
                "half",
                "bfloat16",
                "bf16",
                "complex64",
                "c8",
                "complex128",
                "c16",
            }
        ):
            raise ValueError(
                f"variable {var_name!r} CF packing does not support float16/bfloat16/complex dtype {dtype}"
            )
        if dtype.kind != "f":
            raise ValueError(
                f"variable {var_name!r} CF packing requires floating-point input data, got {dtype}"
            )
        if raw_dtype is None:
            raise ValueError(f"variable {var_name!r} CF packing requires an integer 'dtype' in encoding")
        dtype_key = str(np_mod.dtype(raw_dtype)) if not isinstance(raw_dtype, str) else raw_dtype.lower()
        target_dtype = _PACK_DTYPE_MAP.get(dtype_key)
        if target_dtype is None:
            raise ValueError(
                f"variable {var_name!r} unsupported CF packing dtype {raw_dtype!r}; "
                "expected int8/uint8/int16/uint16/int32"
            )
        if auto_pack and (has_scale or has_offset):
            raise ValueError(
                f"variable {var_name!r} cannot combine auto_pack=True with explicit scale_factor/add_offset"
            )
        packing = {
            "target_dtype": target_dtype,
            "scale_factor": float(raw["scale_factor"]) if has_scale else None,
            "add_offset": float(raw["add_offset"]) if has_offset else None,
            "fill_value": int(fill_raw) if fill_raw is not None else None,
            "auto_pack": auto_pack,
            "allow_saturate": bool(raw.get("allow_saturate", False)),
        }
    else:
        if raw_dtype is not None:
            if raw_dtype_key in {"bfloat16", "bf16"}:
                if not (dtype.name == "bfloat16" or (dtype.kind == "u" and dtype.itemsize == 2)):
                    raise ValueError(
                        f"variable {var_name!r} dtype='bfloat16' requires ml_dtypes.bfloat16 or uint16 raw bit view, got {dtype}"
                    )
                dtype_override = "bfloat16"
            elif raw_dtype_key in {"float16", "f2", "half"}:
                if not (
                    (dtype.kind == "f" and dtype.itemsize == 2) or (dtype.kind == "u" and dtype.itemsize == 2)
                ):
                    raise ValueError(
                        f"variable {var_name!r} dtype='float16' requires float16 or uint16 raw bit view, got {dtype}"
                    )
                dtype_override = "f2"
        if fill_raw is not None:
            fill_value_le = _encode_fill_value_le(var_name, fill_raw, dtype, dtype_override, np_mod)

    byte_order = _normalize_byte_order_encoding(var_name, raw)

    complex_storage_raw = raw.get("complex_storage")
    complex_storage: str | None = None
    if complex_storage_raw is not None:
        cs_norm = str(complex_storage_raw).strip().lower()
        if cs_norm not in {"compound", "hdf5_complex"}:
            raise ValueError(
                f"variable {var_name!r} invalid complex_storage {complex_storage_raw!r}; "
                "expected 'compound' or 'hdf5_complex'"
            )
        complex_storage = cs_norm

    return {
        "chunksizes": chunks_list,
        "zlib": zlib,
        "deflate_level": deflate_level,
        "deflate_profile": comp["deflate_profile"],
        "complevel": complevel,
        "shuffle": shuffle,
        "shuffle_opt": comp["shuffle_opt"],
        "fletcher32": fletcher32,
        "fletcher32_opt": comp["fletcher32_opt"],
        "compression": compression,
        "blosc_shuffle": blosc_shuffle,
        "blocksize": blocksize,
        "quantize": quantize,
        "fill_value_le": fill_value_le,
        "fill_disabled": fill_disabled,
        "packing": packing,
        "byte_order": byte_order,
        "contiguous": bool(raw.get("contiguous", False)),
        "complex_storage": complex_storage,
        "dtype_override": dtype_override,
    }


def _extract_encoding(
    var_name: str,
    encoding: Mapping[str, Mapping[str, Any]] | None,
    dtype: Any,
    np_mod: Any,
) -> dict[str, Any]:
    raw = dict(encoding.get(var_name, {})) if encoding else {}
    return _extract_encoding_from_raw(var_name, raw, dtype, np_mod)


def _normalize_byte_order_value(var_name: str, key: str, raw_val: Any) -> str | None:
    norm = str(raw_val).strip().lower()
    if norm in {"little", "le", "<"}:
        return "little"
    if norm in {"big", "be", ">"}:
        return "big"
    if norm in {"native", "="}:
        return None
    raise ValueError(
        f"variable {var_name!r} invalid {key} {raw_val!r}; expected 'little', 'big', or 'native'"
    )


def _normalize_byte_order_encoding(var_name: str, raw: Mapping[str, Any]) -> str | None:
    has_bo = raw.get("byte_order") is not None
    has_en = raw.get("endian") is not None
    bo_val = _normalize_byte_order_value(var_name, "byte_order", raw["byte_order"]) if has_bo else None
    en_val = _normalize_byte_order_value(var_name, "endian", raw["endian"]) if has_en else None
    if has_bo and has_en and bo_val != en_val:
        raise ValueError(
            f"variable {var_name!r} specifies conflicting 'byte_order' ({raw['byte_order']!r}) "
            f"and 'endian' ({raw['endian']!r})"
        )
    return bo_val if has_bo else en_val


def _fmt_nonneg_float(var_name: str, key: str, value: Any) -> str:
    if isinstance(value, bool):
        raise ValueError(f"variable {var_name!r} parameter {key!r} must be a float, got bool")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"variable {var_name!r} parameter {key!r} must be finite and >= 0, got {value!r}")
    return repr(fval)


def _fmt_strict_int(var_name: str, key: str, value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"variable {var_name!r} parameter {key!r} must be an integer, got {value!r}")
    return str(value)


def _resolve_float_alias(
    var_name: str,
    key_a: str,
    key_b: str,
    raw: Mapping[str, Any],
) -> str | None:
    val_a = raw.get(key_a)
    val_b = raw.get(key_b)
    fmt_a = _fmt_nonneg_float(var_name, key_a, val_a) if val_a is not None else None
    fmt_b = _fmt_nonneg_float(var_name, key_b, val_b) if val_b is not None else None
    if fmt_a is not None and fmt_b is not None and float(fmt_a) != float(fmt_b):
        raise ValueError(f"variable {var_name!r} specifies conflicting {key_a!r} and {key_b!r}")
    return fmt_a if fmt_a is not None else fmt_b


def _normalize_zfp_spec(var_name: str, raw: Mapping[str, Any], comp_str: str) -> str:
    mode_raw = raw.get("zfp_mode")
    rate_raw = raw.get("zfp_rate")
    prec_raw = raw.get("zfp_precision")
    tol_fmt = _resolve_float_alias(var_name, "zfp_tolerance", "zfp_accuracy", raw)
    rev_raw = raw.get("zfp_reversible")
    if rev_raw is not None and not isinstance(rev_raw, bool):
        raise ValueError(f"variable {var_name!r} parameter 'zfp_reversible' must be a bool, got {rev_raw!r}")
    expert_keys = {
        "minbits": raw.get("zfp_minbits"),
        "maxbits": raw.get("zfp_maxbits"),
        "maxprec": raw.get("zfp_maxprec"),
        "minexp": raw.get("zfp_minexp"),
    }
    has_expert = any(v is not None for v in expert_keys.values())
    has_other = any(v is not None for v in (rate_raw, prec_raw, tol_fmt)) or has_expert
    has_any = mode_raw is not None or rev_raw is not None or has_other
    if not has_any:
        return comp_str
    if ":" in comp_str:
        raise ValueError(
            f"variable {var_name!r} cannot combine parameterized {comp_str!r} with zfp_* options"
        )
    mode_norm = str(mode_raw).strip().lower() if mode_raw is not None else None
    if rev_raw is True:
        if mode_norm not in (None, "reversible", "lossless") or has_other:
            raise ValueError(
                f"variable {var_name!r} cannot combine zfp_reversible=True with other zfp_* options"
            )
    elif rev_raw is False:
        if mode_norm in ("reversible", "lossless"):
            raise ValueError(
                f"variable {var_name!r} specifies conflicting zfp_reversible=False and zfp_mode={mode_raw!r}"
            )
        if mode_norm is None and not has_other:
            raise ValueError(
                f"variable {var_name!r} zfp_reversible=False requires another zfp mode parameter"
            )
    parts: list[str] = []
    if mode_norm is not None:
        parts.append(f"mode={mode_norm}")
    elif rev_raw is True:
        parts.append("mode=reversible")
    if rate_raw is not None:
        parts.append(f"rate={_fmt_nonneg_float(var_name, 'zfp_rate', rate_raw)}")
    if prec_raw is not None:
        parts.append(f"precision={_fmt_strict_int(var_name, 'zfp_precision', prec_raw)}")
    if tol_fmt is not None:
        parts.append(f"tolerance={tol_fmt}")
    for ek, ev in expert_keys.items():
        if ev is not None:
            parts.append(f"{ek}={_fmt_strict_int(var_name, f'zfp_{ek}', ev)}")
    return "zfp:" + ",".join(parts) if parts else "zfp"


def _normalize_sz3_spec(var_name: str, raw: Mapping[str, Any], comp_str: str) -> str:
    mode_a = raw.get("sz3_mode")
    mode_b = raw.get("sz3_eb_mode")
    if (
        mode_a is not None
        and mode_b is not None
        and str(mode_a).strip().lower() != str(mode_b).strip().lower()
    ):
        raise ValueError(f"variable {var_name!r} specifies conflicting 'sz3_mode' and 'sz3_eb_mode'")
    mode_raw = mode_a if mode_a is not None else mode_b
    abs_fmt = _resolve_float_alias(var_name, "sz3_abs_bound", "sz3_abs", raw)
    rel_fmt = _resolve_float_alias(var_name, "sz3_rel_bound", "sz3_rel", raw)
    bins_raw = raw.get("sz3_quant_bins")
    has_any = any(v is not None for v in (mode_raw, abs_fmt, rel_fmt, bins_raw))
    if not has_any:
        return comp_str
    if ":" in comp_str:
        raise ValueError(
            f"variable {var_name!r} cannot combine parameterized {comp_str!r} with sz3_* options"
        )
    parts: list[str] = []
    if mode_raw is not None:
        parts.append(f"mode={str(mode_raw).strip().lower()}")
    if abs_fmt is not None:
        parts.append(f"abs={abs_fmt}")
    if rel_fmt is not None:
        parts.append(f"rel={rel_fmt}")
    if bins_raw is not None:
        parts.append(f"quant_bins={_fmt_strict_int(var_name, 'sz3_quant_bins', bins_raw)}")
    return "sz3:" + ",".join(parts) if parts else "sz3"


_ZFP_PARAM_KEYS = frozenset(
    {
        "zfp_mode",
        "zfp_rate",
        "zfp_precision",
        "zfp_tolerance",
        "zfp_accuracy",
        "zfp_reversible",
        "zfp_minbits",
        "zfp_maxbits",
        "zfp_maxprec",
        "zfp_minexp",
    }
)
_SZ3_PARAM_KEYS = frozenset(
    {"sz3_mode", "sz3_eb_mode", "sz3_abs_bound", "sz3_abs", "sz3_rel_bound", "sz3_rel", "sz3_quant_bins"}
)


def _normalize_lossy_compression_spec(
    var_name: str,
    compression: Any,
    raw: Mapping[str, Any],
) -> Any:
    has_zfp_keys = any(raw.get(k) is not None for k in _ZFP_PARAM_KEYS)
    has_sz3_keys = any(raw.get(k) is not None for k in _SZ3_PARAM_KEYS)
    if compression is None:
        if has_zfp_keys or has_sz3_keys:
            raise ValueError(
                f"variable {var_name!r} specifies zfp_*/sz3_* options without compression='zfp'|'sz3'"
            )
        return None
    comp_str = str(compression).strip()
    comp_low = comp_str.lower()
    is_zfp = comp_low == "zfp" or comp_low.startswith("zfp:")
    is_sz3 = comp_low == "sz3" or comp_low.startswith("sz3:")
    if has_zfp_keys and not is_zfp:
        raise ValueError(
            f"variable {var_name!r} specifies zfp_* options with non-ZFP compression={compression!r}"
        )
    if has_sz3_keys and not is_sz3:
        raise ValueError(
            f"variable {var_name!r} specifies sz3_* options with non-SZ3 compression={compression!r}"
        )
    if is_zfp:
        return _normalize_zfp_spec(var_name, raw, comp_str)
    if is_sz3:
        return _normalize_sz3_spec(var_name, raw, comp_str)
    return compression


_STORAGE_ENC_KEYS: frozenset[str] = frozenset(
    {
        "chunks",
        "chunksizes",
        "zlib",
        "zstd",
        "bzip2",
        "szip",
        "blosc",
        "complevel",
        "blosc_clevel",
        "deflate_profile",
        "shuffle",
        "fletcher32",
        "compression",
        "blosc_shuffle",
        "blocksize",
        "szip_coding",
        "szip_pixels_per_block",
        "netcdf_rust_filters",
        "endian",
        "byte_order",
        "contiguous",
        "significant_digits",
        "least_significant_digit",
        "quantize_mode",
    }
)
_CLASSIC_32_FORMATS: frozenset[str] = frozenset(
    {"NETCDF3_CLASSIC", "CLASSIC", "NETCDF3_64BIT_OFFSET", "NETCDF3_64BIT", "OFFSET64"}
)
_CLASSIC_ALL_FORMATS: frozenset[str] = _CLASSIC_32_FORMATS | frozenset({"NETCDF3_64BIT_DATA", "CDF5"})
_SPECIAL_RAW_DTYPES: frozenset[str] = frozenset(
    {
        "bfloat16",
        "bf16",
        "float16",
        "f2",
        "half",
        "str",
        "string",
        "object",
        "s1",
        "char",
        "bool",
    }
)


def _merge_var_encoding(
    var_name: str,
    da_encoding: Mapping[str, Any] | None,
    explicit_encoding: Mapping[str, Mapping[str, Any]] | None,
) -> dict[str, Any]:
    merged: dict[str, Any] = dict(da_encoding) if da_encoding else {}
    if explicit_encoding and var_name in explicit_encoding:
        merged.update(explicit_encoding[var_name])
    return merged


def _resolve_fill_override_from_raw(
    raw_enc: Mapping[str, Any],
    vattrs: Mapping[str, Any] | None,
    np_mod: Any,
) -> Any:
    has_pack = (
        bool(raw_enc.get("auto_pack", False))
        or ("scale_factor" in raw_enc and raw_enc["scale_factor"] is not None)
        or ("add_offset" in raw_enc and raw_enc["add_offset"] is not None)
    )
    if has_pack:
        return np_mod.nan
    fv = raw_enc.get("_FillValue")
    if fv is False:
        return None
    if fv is not None:
        return fv
    if vattrs:
        afv = vattrs.get("_FillValue")
        if afv is not None and afv is not False:
            return afv
    return None


def _resolve_fill_override(
    var_name: str,
    encoding: Mapping[str, Mapping[str, Any]] | None,
    vattrs: Mapping[str, Any] | None,
    np_mod: Any,
) -> Any:
    raw_enc = encoding.get(var_name, {}) if encoding else {}
    return _resolve_fill_override_from_raw(raw_enc, vattrs, np_mod)


def _resolve_streaming_budget_bytes(max_mem_bytes: int | None) -> tuple[int, int]:
    """Return ``(target_slab_bytes, hard_cap_bytes)`` honoring ``max_mem_bytes`` and ``resource_budget``."""
    from .budget import active_max_mem

    eff = active_max_mem(max_mem_bytes)
    if eff is None:
        eff = 32 * 1024 * 1024
    hard_cap = max(1, int(eff))
    target = max(1, hard_cap // 2) if hard_cap >= 4 else hard_cap
    return target, hard_cap


def _normalize_axis_chunk_intervals(
    shape: tuple[int, ...],
    chunks_spec: Any,
) -> list[list[tuple[int, int]]]:
    intervals: list[list[tuple[int, int]]] = []
    for ax, dim_len in enumerate(shape):
        if dim_len == 0:
            intervals.append([])
            continue
        if isinstance(chunks_spec, tuple) and len(chunks_spec) == len(shape):
            c_ax = chunks_spec[ax]
            if isinstance(c_ax, (tuple, list)):
                pos = 0
                ax_iv: list[tuple[int, int]] = []
                for step in c_ax:
                    st = int(step)
                    if st > 0:
                        ax_iv.append((pos, min(dim_len, pos + st)))
                        pos += st
                if pos < dim_len:
                    ax_iv.append((pos, dim_len))
                intervals.append(ax_iv or [(0, dim_len)])
                continue
            if isinstance(c_ax, int) and c_ax > 0:
                intervals.append([(s, min(dim_len, s + c_ax)) for s in range(0, dim_len, c_ax)])
                continue
        intervals.append([(0, dim_len)])
    return intervals


def _subdivide_oversized_box(
    origin: tuple[int, ...],
    slab_shape: tuple[int, ...],
    elem_bytes: int,
    target_bytes: int,
    hard_cap_bytes: int,
) -> Iterator[tuple[tuple[int, ...], tuple[int, ...]]]:
    elems = math.prod(slab_shape)
    if elems * elem_bytes <= hard_cap_bytes or elems <= 1:
        yield origin, slab_shape
        return
    # Split along outermost axis with extent > 1.
    split_ax = next((ax for ax, s in enumerate(slab_shape) if s > 1), None)
    if split_ax is None:
        yield origin, slab_shape
        return
    sub_plane = math.prod(slab_shape[ax] for ax in range(len(slab_shape)) if ax != split_ax)
    step = max(1, target_bytes // max(1, sub_plane * elem_bytes))
    if step >= slab_shape[split_ax]:
        step = max(1, hard_cap_bytes // max(1, sub_plane * elem_bytes))
    if step >= slab_shape[split_ax]:
        step = max(1, slab_shape[split_ax] // 2)
    start = origin[split_ax]
    total = slab_shape[split_ax]
    for off in range(0, total, step):
        sub_len = min(step, total - off)
        sub_orig = (*origin[:split_ax], start + off, *origin[split_ax + 1 :])
        sub_sh = (*slab_shape[:split_ax], sub_len, *slab_shape[split_ax + 1 :])
        yield from _subdivide_oversized_box(sub_orig, sub_sh, elem_bytes, target_bytes, hard_cap_bytes)


def _iter_dask_slab_boxes(
    shape: tuple[int, ...],
    chunks_spec: Any,
    elem_bytes: int,
    max_mem_bytes: int | None,
) -> Iterator[tuple[tuple[int, ...], tuple[int, ...]]]:
    """Yield ``(origin, slab_shape)`` boxes aligned to chunks and bounded by memory budget."""
    rank = len(shape)
    if rank == 0:
        yield (), ()
        return
    if any(s == 0 for s in shape):
        return
    target_bytes, hard_cap_bytes = _resolve_streaming_budget_bytes(max_mem_bytes)
    elem_sz = max(1, int(elem_bytes))
    target_eff = max(elem_sz, target_bytes)
    hard_eff = max(elem_sz, hard_cap_bytes)

    axis_ivs = _normalize_axis_chunk_intervals(shape, chunks_spec)
    # Merge full trailing axes whenever the largest outer chunk * trailing plane fits in target.
    merge_from = rank
    for candidate in range(1, rank + 1):
        outer_max = 1
        for ax in range(candidate):
            outer_max *= max(e - s for s, e in axis_ivs[ax])
        trailing = math.prod(shape[candidate:]) if candidate < rank else 1
        if outer_max * trailing * elem_sz <= target_eff:
            merge_from = candidate
            break

    active_ivs: list[list[tuple[int, int]]] = [list(axis_ivs[ax]) for ax in range(merge_from)]
    if merge_from < rank:
        active_ivs.extend([[(0, shape[ax])] for ax in range(merge_from, rank)])

    # Coalesce consecutive intervals on the outermost active axis within target_eff.
    coalesce_ax = merge_from - 1
    inner_max_elems = 1
    for ax in range(coalesce_ax + 1, rank):
        inner_max_elems *= max(e - s for s, e in active_ivs[ax])
    if coalesce_ax > 0:
        # When outer axes exist, only coalesce coalesce_ax if outer chunks stay <= target_eff.
        outer_max_elems = 1
        for ax in range(coalesce_ax):
            outer_max_elems *= max(e - s for s, e in active_ivs[ax])
        plane_elems = outer_max_elems * inner_max_elems
    else:
        plane_elems = inner_max_elems

    merged_c_ivs: list[tuple[int, int]] = []
    cur_s: int | None = None
    cur_e: int = 0
    for s, e in active_ivs[coalesce_ax]:
        if cur_s is None:
            cur_s, cur_e = s, e
        elif (e - cur_s) * plane_elems * elem_sz <= target_eff:
            cur_e = e
        else:
            merged_c_ivs.append((cur_s, cur_e))
            cur_s, cur_e = s, e
    if cur_s is not None:
        merged_c_ivs.append((cur_s, cur_e))
    active_ivs[coalesce_ax] = merged_c_ivs

    for box in itertools.product(*active_ivs):
        origin = tuple(s for s, _e in box)
        slab_shape = tuple(e - s for s, e in box)
        yield from _subdivide_oversized_box(origin, slab_shape, elem_sz, target_eff, hard_eff)


def _iter_ndarray_subslabs(
    arr: Any,
    origin_base: tuple[int, ...],
    elem_bytes: int,
    max_mem_bytes: int | None,
) -> Iterator[tuple[tuple[int, ...], tuple[int, ...], Any]]:
    target_bytes, hard_cap_bytes = _resolve_streaming_budget_bytes(max_mem_bytes)
    elem_sz = max(1, int(elem_bytes))
    shape = tuple(int(s) for s in arr.shape)
    if not shape:
        yield origin_base, (), arr
        return
    if any(s == 0 for s in shape):
        return
    if arr.size * elem_sz <= max(elem_sz, hard_cap_bytes):
        yield origin_base, shape, arr
        return
    for sub_orig, sub_sh in _subdivide_oversized_box(
        (0,) * len(shape),
        shape,
        elem_sz,
        max(elem_sz, target_bytes),
        max(elem_sz, hard_cap_bytes),
    ):
        sel = tuple(slice(o, o + s) for o, s in zip(sub_orig, sub_sh, strict=True))
        abs_orig = tuple(ob + so for ob, so in zip(origin_base, sub_orig, strict=True))
        yield abs_orig, sub_sh, arr[sel]


def _coerce_masked_slab(obj: Any, np_mod: Any, fill_value: Any = None) -> Any:
    if np_mod.ma.isMaskedArray(obj):
        if fill_value is not None:
            mask = np_mod.ma.getmaskarray(obj)
            data = np_mod.asarray(obj.data)
            if data.ndim == 0:
                return np_mod.asarray(fill_value if bool(mask.item()) else data.item(), dtype=data.dtype)
            out = data.copy()
            if np_mod.any(mask):
                out[mask] = np_mod.asarray(fill_value, dtype=data.dtype).item()
            return out
        return np_mod.asarray(obj.filled())
    return np_mod.asarray(obj)


def _materialize_array(
    obj: Any,
    np_mod: Any,
    fill_value: Any = None,
    *,
    max_mem_bytes: int | None = None,
) -> Any:
    if _is_dask_array(obj):
        shape = tuple(int(s) for s in obj.shape)
        if not shape or math.prod(shape) == 0:
            return _coerce_masked_slab(obj.compute(), np_mod, fill_value=fill_value)
        dt = np_mod.dtype(obj.dtype)
        elem_sz = max(1, int(dt.itemsize))
        chunks = getattr(obj, "chunks", None)
        out: Any | None = None
        for origin, slab_shape in _iter_dask_slab_boxes(shape, chunks, elem_sz, max_mem_bytes):
            sel = tuple(slice(o, o + s) for o, s in zip(origin, slab_shape, strict=True))
            slab = _coerce_masked_slab(obj[sel].compute(), np_mod, fill_value=fill_value)
            if out is None:
                out = np_mod.empty(shape, dtype=slab.dtype)
            out[sel] = slab
            del slab
        if out is None:
            return np_mod.empty(shape, dtype=dt)
        return out
    if _is_chunked_iterable(obj):
        slabs = [_coerce_masked_slab(s, np_mod, fill_value=fill_value) for s in obj]
        if not slabs:
            return np_mod.empty((0,), dtype=np_mod.float64)
        return np_mod.concatenate(slabs, axis=0)
    return _coerce_masked_slab(obj, np_mod, fill_value=fill_value)


def _record_dim_sizes(
    dims_map: dict[str, int],
    vdims: tuple[str, ...],
    shape: tuple[int, ...],
    var_name: str,
) -> None:
    if len(vdims) != len(shape):
        raise ValueError(
            f"variable {var_name!r} has {len(vdims)} dim name(s) {vdims!r} "
            f"but array has ndim={len(shape)} (shape={shape!r})"
        )
    for d, s in zip(vdims, shape):
        size = int(s)
        existing = dims_map.get(d)
        if existing is not None and existing != size:
            raise ValueError(
                f"conflicting size for dimension {d!r} on variable {var_name!r}: {size} != {existing}"
            )
        dims_map[d] = size


def _build_cf_enc(var_enc: Mapping[str, Any]) -> dict[str, Any]:
    cf_enc = {
        k: v
        for k, v in var_enc.items()
        if k not in _STORAGE_ENC_KEYS and k not in {"source", "original_shape", "preferred_chunks"}
    }
    if cf_enc.get("_FillValue") is False:
        cf_enc.pop("_FillValue", None)
    return cf_enc


def _encode_cf_var_lazy(
    name: str,
    vdims: tuple[str, ...],
    values: Any,
    vattrs: Mapping[str, Any],
    var_enc: Mapping[str, Any],
    np_mod: Any,
    xr_mod: Any | None = None,
) -> tuple[tuple[str, ...], Any, dict[str, Any], dict[str, Any]]:
    if xr_mod is None:
        xr_mod = importlib.import_module("xarray")
    cf_enc = _build_cf_enc(var_enc)
    var_to_encode = xr_mod.Variable(vdims, values, dict(vattrs), cf_enc)
    try:
        encoded = xr_mod.conventions.encode_cf_variable(var_to_encode, name=name)
    except ValueError as exc:
        if (
            _is_dask_array(values)
            and "must be prescribed" in str(exc)
            and ("dtype" not in cf_enc or "units" not in cf_enc)
        ):
            first_sel = tuple(slice(0, min(2 if ax == 0 else 1, int(s))) for ax, s in enumerate(values.shape))
            sample = values[first_sel].compute()
            sample_var = xr_mod.Variable(vdims, sample, dict(vattrs), dict(cf_enc))
            sample_enc = xr_mod.conventions.encode_cf_variable(sample_var, name=name)
            cf_with_dt = dict(cf_enc)
            if "dtype" not in cf_with_dt:
                cf_with_dt["dtype"] = sample_enc.dtype
            if "units" not in cf_with_dt and "units" in sample_enc.attrs:
                cf_with_dt["units"] = sample_enc.attrs["units"]
            if "calendar" not in cf_with_dt and "calendar" in sample_enc.attrs:
                cf_with_dt["calendar"] = sample_enc.attrs["calendar"]
            encoded = xr_mod.conventions.encode_cf_variable(
                xr_mod.Variable(vdims, values, dict(vattrs), cf_with_dt), name=name
            )
            cf_enc = cf_with_dt
        else:
            raise
    out_dims = tuple(str(d) for d in encoded.dims)
    out_attrs = {str(k): v for k, v in encoded.attrs.items()}
    data_out = encoded.data if _is_dask_array(encoded.data) else np_mod.asarray(encoded.values)
    return out_dims, data_out, out_attrs, cf_enc


def _encode_cf_var_to_array(
    name: str,
    vdims: tuple[str, ...],
    values: Any,
    vattrs: Mapping[str, Any],
    var_enc: Mapping[str, Any],
    np_mod: Any,
    xr_mod: Any | None = None,
) -> tuple[tuple[str, ...], Any, dict[str, Any], dict[str, Any]]:
    out_dims, data_out, out_attrs, cf_enc = _encode_cf_var_lazy(
        name, vdims, values, vattrs, var_enc, np_mod, xr_mod
    )
    arr = _materialize_array(data_out, np_mod) if _is_dask_array(data_out) else np_mod.asarray(data_out)
    return out_dims, arr, out_attrs, cf_enc


def _encode_cf_temporal_variable(
    name: str,
    vdims: tuple[str, ...],
    values: Any,
    vattrs: dict[str, Any],
    var_enc: Mapping[str, Any],
    format_norm: str,
    np_mod: Any,
) -> tuple[tuple[str, ...], Any, dict[str, Any]]:
    out_dims, arr, out_attrs, _cf_enc = _encode_cf_var_lazy(name, vdims, values, vattrs, var_enc, np_mod)
    if (
        format_norm in (_CLASSIC_32_FORMATS | {"NETCDF4_CLASSIC"})
        and np_mod.dtype(arr.dtype) == np_mod.dtype("int64")
        and "dtype" not in var_enc
    ):
        arr = arr.astype(np_mod.float64)
        if "_FillValue" in out_attrs and out_attrs["_FillValue"] is not None:
            out_attrs["_FillValue"] = np_mod.float64(out_attrs["_FillValue"])
    return out_dims, arr, out_attrs


def _array_to_le_bytes(arr: Any, np_mod: Any) -> tuple[Any, Any]:
    le_dt = np_mod.dtype(arr.dtype).newbyteorder("<")
    arr_le = arr.astype(le_dt, copy=False) if arr.ndim == 0 else np_mod.ascontiguousarray(arr, dtype=le_dt)
    if arr_le.ndim > 0:
        try:
            return memoryview(arr_le).cast("B"), arr_le
        except (TypeError, ValueError):
            return arr_le.tobytes(), arr_le
    return arr_le.tobytes(), arr_le


def _bfloat16_to_le_bytes(arr: Any, np_mod: Any) -> tuple[Any, Any]:
    raw_order = ">u2" if arr.dtype.byteorder == ">" else "<u2"
    return _array_to_le_bytes(arr.view(raw_order), np_mod)


def _encode_scalar_fill_le(
    fill_value: Any,
    dtype_spec: Any,
    np_dtype: Any,
    np_mod: Any,
) -> bytes | None:
    if fill_value is None:
        return None
    if isinstance(dtype_spec, str):
        if dtype_spec in {"string", "S1"}:
            return None
    elif not _is_enum_dtype_spec(dtype_spec):
        return None
    fill_arr = np_mod.asarray(fill_value, dtype=np_mod.dtype(np_dtype).newbyteorder("<"))
    return fill_arr.tobytes() if fill_arr.size == 1 else None


def _resolve_streaming_editor_chunks(
    dtype_spec: Any,
    default_chunks_shape: Sequence[int],
    stream_source: Any,
    max_mem_bytes: int | None,
) -> list[int] | None:
    from .budget import active_max_mem

    eff_budget = active_max_mem(max_mem_bytes)
    if eff_budget is None:
        return None
    shape_tuple = tuple(int(s) for s in default_chunks_shape)
    if not shape_tuple or any(s <= 0 for s in shape_tuple):
        return None
    src_shape = getattr(stream_source, "shape", None)
    if not isinstance(src_shape, tuple):
        return None
    src_chunks = getattr(stream_source, "chunks", None)
    if dtype_spec == "S1" and len(src_shape) + 1 == len(shape_tuple):
        strlen = shape_tuple[-1]
        box_shape, elem_sz, suffix = shape_tuple[:-1], max(1, strlen), [strlen]
    elif len(src_shape) == len(shape_tuple):
        if dtype_spec == "string" or isinstance(dtype_spec, Mapping):
            elem_sz = 16
        else:
            elem_sz = max(1, int(getattr(getattr(stream_source, "dtype", None), "itemsize", 8)))
        box_shape, suffix = shape_tuple, []
    else:
        return None
    first_box = next(
        _iter_dask_slab_boxes(box_shape, src_chunks, elem_sz, eff_budget),
        None,
    )
    if first_box is None:
        return None
    return [max(1, int(s)) for s in first_box[1]] + suffix


def _add_nc4_editor_variable(
    editor: Any,
    name: str,
    dim_names: Sequence[str],
    dtype_spec: Any,
    storage: Mapping[str, Any],
    *,
    raw_le_bytes: Any = None,
    fill_value_le: bytes | None = None,
    attrs: Sequence[Any] | None = None,
    default_chunks_shape: Sequence[int] | None = None,
    stream_source: Any = None,
    max_mem_bytes: int | None = None,
    auto_chunk: bool = False,
    committed_datatype: str | None = None,
) -> None:
    chunks = storage.get("chunksizes") if "chunksizes" in storage else storage.get("chunks")
    explicit_contiguous = bool(storage.get("contiguous", False)) or storage.get("layout") == "contiguous"
    if (
        chunks is None
        and raw_le_bytes is None
        and default_chunks_shape
        and stream_source is not None
        and not explicit_contiguous
    ):
        chunks = _resolve_streaming_editor_chunks(
            dtype_spec,
            default_chunks_shape,
            stream_source,
            max_mem_bytes,
        )
    qcfg = storage.get("quantize")
    q_digits = qcfg["precision"] if isinstance(qcfg, Mapping) else storage.get("quantize_digits")
    q_mode = qcfg["mode"] if isinstance(qcfg, Mapping) else storage.get("quantize_mode")
    no_fill = bool(storage.get("fill_disabled", storage.get("no_fill", False)))
    endian = storage.get("byte_order") if "byte_order" in storage else storage.get("endian")
    editor.add_variable(
        name,
        list(dim_names),
        dtype_spec,
        raw_le_bytes=raw_le_bytes,
        chunks=chunks,
        deflate_level=storage.get("deflate_level"),
        shuffle=bool(storage.get("shuffle", False)),
        fletcher32=bool(storage.get("fletcher32", False)),
        no_fill=no_fill,
        fill_value_le=fill_value_le,
        quantize_digits=q_digits,
        quantize_mode=q_mode,
        attrs=list(attrs) if attrs is not None else None,
        compression=storage.get("compression"),
        complevel=storage.get("complevel"),
        blosc_shuffle=storage.get("blosc_shuffle"),
        blocksize=storage.get("blocksize"),
        endian=endian,
        deflate_profile=storage.get("deflate_profile"),
        auto_chunk=bool(auto_chunk and not explicit_contiguous),
        committed_datatype=committed_datatype,
    )


def _editor_write_slab(
    editor: Any,
    vn: str,
    orig: list[int],
    sh: list[int],
    dtag: Any,
    pl: Any,
) -> None:
    if dtag == "string":
        editor.write_vlen_region(vn, "string", orig, sh, pl)
    else:
        editor.write_region(vn, dtag, orig, sh, pl)


def _classify_object_sample(sample: Any, np_mod: Any) -> str:
    flat = np_mod.asarray(sample, dtype=object).ravel()
    for x in flat:
        if x is None:
            continue
        if isinstance(x, (_dt.date, _dt.datetime, np_mod.datetime64)) or (
            hasattr(x, "calendar") or type(x).__module__.startswith("cftime")
        ):
            return "temporal"
        if isinstance(x, (str, bytes, np_mod.bytes_)):
            return "string"
        return "other"
    return "string"


def _coerce_var_temporal_and_bool(
    vname: str,
    vdims: tuple[str, ...],
    data_obj: Any,
    vattrs: dict[str, Any],
    var_enc: Mapping[str, Any],
    fmt_norm: str,
    profile: str | None,
    *,
    is_dask: bool,
    is_chunked_arr: bool,
    is_iter: bool,
    peeked_first: tuple[tuple[int, ...], Any] | None,
    iter_obj: Iterator[Any] | None,
    fill_override: Any,
    max_mem_bytes: int | None,
    np_mod: Any,
) -> tuple[
    tuple[str, ...],
    Any,
    dict[str, Any],
    str | None,
    str | None,
    bool,
    tuple[tuple[int, ...], Any] | None,
    Iterator[Any] | None,
]:
    raw_dt_key = _normalize_raw_dtype(var_enc.get("dtype"), np_mod)
    if profile == "archival_nc4_classic" and raw_dt_key in {"str", "string"}:
        raise ValueError(
            f"variable {vname!r} dtype={var_enc.get('dtype')!r} is incompatible with profile='archival_nc4_classic'"
        )
    src_dt = np_mod.dtype(peeked_first[1].dtype if peeked_first is not None else data_obj.dtype)
    obj_kind: str | None = None
    if src_dt.kind == "O":
        if (
            isinstance(var_enc.get("units"), str) and " since " in str(var_enc["units"]).lower()
        ) or var_enc.get("calendar") is not None:
            obj_kind = "temporal"
        elif peeked_first is not None:
            obj_kind = _classify_object_sample(peeked_first[1], np_mod)
        elif is_dask or is_chunked_arr:
            shape = tuple(int(s) for s in data_obj.shape)
            if math.prod(shape) == 0:
                obj_kind = "string"
            else:
                first_sel = tuple(slice(0, min(2 if ax == 0 else 1, int(s))) for ax, s in enumerate(shape))
                sample = data_obj[first_sel].compute() if is_dask else data_obj[first_sel]
                obj_kind = _classify_object_sample(sample, np_mod)
        elif not is_iter:
            obj_kind = _classify_object_sample(data_obj, np_mod)

    if src_dt.kind in {"M", "m"} or obj_kind == "temporal":
        if is_iter:
            data_obj = _materialize_prepared_source(
                data_obj,
                is_iter=True,
                iter_obj=iter_obj,
                peeked_first=peeked_first,
                fill_override=fill_override,
                np_mod=np_mod,
                max_mem_bytes=max_mem_bytes,
            )
            is_iter = False
            peeked_first = None
            iter_obj = None
        vdims, data_obj, vattrs = _encode_cf_temporal_variable(
            vname, vdims, data_obj, vattrs, var_enc, fmt_norm, np_mod
        )
        src_dt = np_mod.dtype(data_obj.dtype)
        obj_kind = None

    bool_target: str | None = None
    if src_dt.kind == "b":
        bool_target = "u1" if raw_dt_key in {"u1", "uint8", "ubyte"} else "i1"
        if raw_dt_key in {"", "bool"}:
            vattrs.setdefault("dtype", "bool")
        if _is_dask_array(data_obj):
            data_obj = data_obj.astype(np_mod.uint8 if bool_target == "u1" else np_mod.int8)
        elif not is_iter and not _is_chunked_array_like(data_obj):
            data_obj = data_obj.astype(np_mod.uint8 if bool_target == "u1" else np_mod.int8)
    return vdims, data_obj, vattrs, bool_target, obj_kind, is_iter, peeked_first, iter_obj


def _materialize_prepared_source(
    data_obj: Any,
    *,
    is_iter: bool,
    iter_obj: Iterator[Any] | None,
    peeked_first: tuple[tuple[int, ...], Any] | None,
    fill_override: Any,
    np_mod: Any,
    max_mem_bytes: int | None = None,
) -> Any:
    if not is_iter:
        return _materialize_array(data_obj, np_mod, fill_value=fill_override, max_mem_bytes=max_mem_bytes)
    slabs: list[Any] = []
    pos0 = 0
    if peeked_first is not None:
        orig0, arr0 = peeked_first
        slabs.append(arr0)
        pos0 = (orig0[0] + int(arr0.shape[0])) if arr0.ndim > 0 else 1
    if iter_obj is not None:
        ndim = slabs[0].ndim if slabs else 1
        for raw_item in iter_obj:
            orig_i, arr_i = _unpack_iterable_item(raw_item, pos0, ndim, np_mod, fill_override)
            slabs.append(arr_i)
            pos0 = (orig_i[0] + int(arr_i.shape[0])) if arr_i.ndim > 0 else 1
    if not slabs:
        return np_mod.empty((0,), dtype=np_mod.float64)
    if slabs[0].ndim == 0:
        return slabs[0]
    return np_mod.concatenate(slabs, axis=0)


def _resolve_var_cast_and_encoding(
    vname: str,
    src_dt: Any,
    var_enc: Mapping[str, Any],
    vattrs: dict[str, Any],
    data_obj: Any,
    *,
    is_dask: bool,
    is_chunked_arr: bool,
    is_iter: bool,
    fill_override: Any,
    max_mem_bytes: int | None,
    np_mod: Any,
) -> tuple[str, str, dict[str, Any], dict[str, Any], Any | None, float | None]:
    if src_dt.name == "bfloat16" and src_dt.itemsize == 2:
        enc = _extract_encoding_from_raw(vname, var_enc, src_dt, np_mod)
        if enc["fill_disabled"]:
            vattrs = {k: v for k, v in vattrs.items() if k != "_FillValue"}
        return "bfloat16", "bfloat16", enc, vattrs, None, None

    raw_dt_key = _normalize_raw_dtype(var_enc.get("dtype"), np_mod)
    has_pack = (
        bool(var_enc.get("auto_pack", False))
        or ("scale_factor" in var_enc and var_enc["scale_factor"] is not None)
        or ("add_offset" in var_enc and var_enc["add_offset"] is not None)
    )
    le_dtype = src_dt.newbyteorder("<")
    cast_le_dtype = None
    nan_fill_for_int_cast = None
    if (
        not has_pack
        and var_enc.get("dtype") is not None
        and raw_dt_key not in _SPECIAL_RAW_DTYPES
        and src_dt.kind not in {"S", "U", "O"}
    ):
        target_dt = np_mod.dtype(var_enc["dtype"]).newbyteorder("<")
        if target_dt != le_dtype:
            cast_le_dtype = target_dt
            if (
                src_dt.kind == "f"
                and target_dt.kind in {"i", "u"}
                and "_FillValue" in var_enc
                and var_enc["_FillValue"] not in (None, False)
            ):
                nan_fill_for_int_cast = float(var_enc["_FillValue"])
            le_dtype = target_dt
    enc = _extract_encoding_from_raw(vname, var_enc, le_dtype, np_mod)
    if enc["packing"] is not None and enc["packing"]["auto_pack"]:
        if is_iter:
            raise ValueError(
                f"variable {vname!r} auto_pack=True requires a Dask or indexable array, not a single-pass iterator"
            )
        if is_dask or is_chunked_arr:
            from ._netcdfrust_rs import compute_cf_packing_params

            vmin, vmax = _compute_chunked_minmax(
                data_obj, np_mod, fill_override, max_mem_bytes, is_dask=is_dask
            )
            scale_f, offset_f, eff_fill = compute_cf_packing_params(
                vmin, vmax, enc["packing"]["target_dtype"], enc["packing"]["fill_value"]
            )
            enc["packing"] = {
                "target_dtype": enc["packing"]["target_dtype"],
                "scale_factor": scale_f,
                "add_offset": offset_f,
                "fill_value": eff_fill,
                "auto_pack": False,
                "allow_saturate": enc["packing"]["allow_saturate"],
            }
    if enc["fill_disabled"]:
        vattrs = {k: v for k, v in vattrs.items() if k != "_FillValue"}
    dtype_tag = enc["dtype_override"] or f"{le_dtype.kind}{le_dtype.itemsize}"
    if le_dtype.kind == "S" and le_dtype.itemsize == 1:
        dtype_tag = "S1"
    src_dtype_tag = (
        "S1" if (le_dtype.kind == "S" and le_dtype.itemsize == 1) else f"{le_dtype.kind}{le_dtype.itemsize}"
    )
    return dtype_tag, src_dtype_tag, enc, vattrs, cast_le_dtype, nan_fill_for_int_cast


def _flatten_string_payload(values: Any, np_mod: Any) -> list[str]:
    return [
        "" if x is None else (x.decode("utf-8") if isinstance(x, (bytes, np_mod.bytes_)) else str(x))
        for x in values.ravel()
    ]


def _allocate_char_dim(dims_map: dict[str, int], strlen: int) -> str:
    base = f"string{strlen}"
    cand = base
    suffix = 2
    while cand in dims_map and dims_map[cand] != strlen:
        cand = f"{base}_{suffix}"
        suffix += 1
    dims_map[cand] = strlen
    return cand


def _encode_strings_as_s1(
    values: Any,
    vdims: tuple[str, ...],
    dims_map: dict[str, int],
    np_mod: Any,
    *,
    is_fixed_bytes: bool,
) -> tuple[Any, tuple[str, ...]]:
    if is_fixed_bytes:
        strlen = max(1, int(values.dtype.itemsize))
        arr_s1 = np_mod.ascontiguousarray(values).view("S1").reshape(*values.shape, strlen)
    else:
        encoded_bytes = [
            b""
            if x is None
            else (bytes(x) if isinstance(x, (bytes, np_mod.bytes_)) else str(x).encode("utf-8"))
            for x in values.ravel()
        ]
        strlen = max(1, max((len(b) for b in encoded_bytes), default=1))
        packed = np_mod.array(encoded_bytes, dtype=f"S{strlen}").reshape(values.shape)
        arr_s1 = np_mod.ascontiguousarray(packed).view("S1").reshape(*values.shape, strlen)
    char_dim = _allocate_char_dim(dims_map, strlen)
    return arr_s1, (*vdims, char_dim)


def _collect_dataset_payload(
    obj: Any,
    encoding: Mapping[str, Mapping[str, Any]] | None,
    *,
    format: str = "NETCDF4",
    profile: str | None = None,
) -> tuple[list[tuple[str, int]], list[dict[str, Any]], dict[str, Any]]:
    np = importlib.import_module("numpy")

    dims_map, global_attrs, entries = _iter_dataset_sources(obj)
    raw_vars: list[tuple[str, tuple[str, ...], Any, dict[str, Any], dict[str, Any]] | None] = []
    for vname, vdims, data_obj, vattrs, da_enc in entries:
        var_enc = _merge_var_encoding(vname, da_enc, encoding)
        fill_override = _resolve_fill_override_from_raw(var_enc, vattrs, np)
        arr = _materialize_array(data_obj, np, fill_value=fill_override)
        _record_dim_sizes(dims_map, vdims, arr.shape, vname)
        raw_vars.append((vname, vdims, arr, vattrs, var_enc))

    fmt_norm = format.strip().upper()
    supports_nc_string = fmt_norm in {"NETCDF4", "NC4"}
    group_enum_registry: dict[str, tuple[str, dict[str, int]]] = {}
    vars_out: list[dict[str, Any]] = []
    for idx in range(len(raw_vars)):
        item = raw_vars[idx]
        raw_vars[idx] = None
        if item is None:
            continue
        name, vdims, values, vattrs, var_enc = item
        vdims, values, vattrs, _bt, obj_kind, _, _, _ = _coerce_var_temporal_and_bool(
            name,
            vdims,
            values,
            vattrs,
            var_enc,
            fmt_norm,
            profile,
            is_dask=False,
            is_chunked_arr=False,
            is_iter=False,
            peeked_first=None,
            iter_obj=None,
            fill_override=None,
            max_mem_bytes=None,
            np_mod=np,
        )
        raw_dt_key = _normalize_raw_dtype(var_enc.get("dtype"), np)
        is_string_var = False
        string_payload: list[str] | None = None
        if values.dtype.kind == "S" and values.dtype.itemsize > 1:
            if supports_nc_string and raw_dt_key in {"str", "string", "object"}:
                is_string_var = True
                string_payload = _flatten_string_payload(values, np)
            else:
                values, vdims = _encode_strings_as_s1(values, vdims, dims_map, np, is_fixed_bytes=True)
        elif values.dtype.kind == "U" or (values.dtype == object and obj_kind == "string"):
            if supports_nc_string and raw_dt_key not in {"s1", "char"}:
                is_string_var = True
                string_payload = _flatten_string_payload(values, np)
            else:
                values, vdims = _encode_strings_as_s1(values, vdims, dims_map, np, is_fixed_bytes=False)

        if is_string_var:
            enc_no_dtype = {k: v for k, v in var_enc.items() if k != "dtype"}
            enc = _extract_encoding_from_raw(name, enc_no_dtype, np.dtype(object), np)
            if enc["fill_disabled"]:
                vattrs = {k: v for k, v in vattrs.items() if k != "_FillValue"}
            vars_out.append(
                {
                    "name": name,
                    "dims": list(vdims),
                    "dtype": "string",
                    "shape": [int(s) for s in values.shape],
                    "data": string_payload or [],
                    "chunksizes": enc["chunksizes"],
                    "zlib": enc["zlib"],
                    "deflate_level": enc["deflate_level"],
                    "deflate_profile": enc["deflate_profile"],
                    "complevel": enc["complevel"],
                    "shuffle": enc["shuffle"],
                    "shuffle_opt": enc["shuffle_opt"],
                    "fletcher32": enc["fletcher32"],
                    "fletcher32_opt": enc["fletcher32_opt"],
                    "compression": enc["compression"],
                    "blosc_shuffle": enc["blosc_shuffle"],
                    "blocksize": enc["blocksize"],
                    "quantize": enc["quantize"],
                    "fill_value_le": None,
                    "packing": None,
                    "byte_order": enc["byte_order"],
                    "complex_storage": enc["complex_storage"],
                    "attrs": vattrs,
                }
            )
            continue

        arr = values if values.ndim == 0 else np.ascontiguousarray(values)
        del values
        enum_info = _extract_enum_dtype_info(
            name, var_enc.get("dtype"), format_name=fmt_norm, np_mod=np
        ) or _extract_enum_dtype_info(name, arr.dtype, format_name=fmt_norm, np_mod=np)
        var_enc_eff: Mapping[str, Any] = var_enc
        enum_name: str | None = None
        enum_dtype_spec: dict[str, Any] | None = None
        if enum_info is not None:
            enum_name, enum_base_tag, enum_base_np_dt, enum_members, enum_dtype_spec = enum_info
            _register_group_enum(group_enum_registry, name, enum_name, enum_base_tag, enum_members)
            var_enc_eff = {**var_enc, "dtype": enum_base_np_dt}
        dtype_tag, _src_tag, enc, vattrs, cast_le_dt, nan_fill = _resolve_var_cast_and_encoding(
            name,
            arr.dtype,
            var_enc_eff,
            vattrs,
            arr,
            is_dask=False,
            is_chunked_arr=False,
            is_iter=False,
            fill_override=None,
            max_mem_bytes=None,
            np_mod=np,
        )
        if dtype_tag == "bfloat16":
            data_payload, arr_le = _bfloat16_to_le_bytes(arr, np)
        else:
            if cast_le_dt is not None:
                if arr.dtype.kind == "f" and cast_le_dt.kind in {"i", "u"} and nan_fill is not None:
                    nan_mask = np.isnan(arr)
                    if bool(np.any(nan_mask)):
                        arr = arr.copy()
                        arr[nan_mask] = nan_fill
                arr = (
                    arr.astype(cast_le_dt, copy=False)
                    if arr.ndim == 0
                    else np.ascontiguousarray(arr, dtype=cast_le_dt)
                )
            data_payload, arr_le = _array_to_le_bytes(arr, np)
        shape_out = [int(s) for s in arr_le.shape]
        del arr
        vars_out.append(
            {
                "name": name,
                "dims": list(vdims),
                "dtype": enum_dtype_spec if enum_dtype_spec is not None else dtype_tag,
                "enum_name": enum_name,
                "shape": shape_out,
                "data": data_payload,
                "chunksizes": enc["chunksizes"],
                "zlib": enc["zlib"],
                "deflate_level": enc["deflate_level"],
                "deflate_profile": enc["deflate_profile"],
                "complevel": enc["complevel"],
                "shuffle": enc["shuffle"],
                "shuffle_opt": enc["shuffle_opt"],
                "fletcher32": enc["fletcher32"],
                "fletcher32_opt": enc["fletcher32_opt"],
                "compression": enc["compression"],
                "blosc_shuffle": enc["blosc_shuffle"],
                "blocksize": enc["blocksize"],
                "quantize": enc["quantize"],
                "fill_value_le": enc["fill_value_le"],
                "packing": enc["packing"],
                "byte_order": enc["byte_order"],
                "complex_storage": enc["complex_storage"],
                "attrs": vattrs,
            }
        )
    dims_out = [(k, int(v)) for k, v in dims_map.items()]
    return dims_out, vars_out, global_attrs


def _normalize_region(region: Mapping[str, slice] | None) -> dict[str, tuple[int, int]] | None:
    if region is None:
        return None
    out: dict[str, tuple[int, int]] = {}
    for name, sl in region.items():
        if not isinstance(sl, slice):
            raise TypeError(f"region[{name!r}] must be a slice, got {type(sl).__name__}")
        if sl.step not in (None, 1):
            raise ValueError(f"region[{name!r}] step must be None or 1, got {sl.step!r}")
        if sl.start is None or sl.stop is None:
            raise ValueError(f"region[{name!r}] must specify explicit start and stop bounds")
        start = int(sl.start)
        stop = int(sl.stop)
        if start < 0 or stop < start:
            raise ValueError(f"invalid region[{name!r}] slice({start}, {stop})")
        out[str(name)] = (start, stop)
    return out


def _detect_hdf4_magic(path_str: str) -> bool:
    if not os.path.exists(path_str):
        return False
    with open(path_str, "rb") as fh:
        return fh.read(4) == b"\x0e\x03\x13\x01"


def _detect_classic_magic(path_str: str) -> bool:
    if not os.path.exists(path_str):
        return False
    with open(path_str, "rb") as fh:
        hdr = fh.read(4)
    return hdr in {b"CDF\x01", b"CDF\x02", b"CDF\x05"}


def _detect_existing_nc4_classic(path_str: str) -> bool:
    if not os.path.exists(path_str) or _detect_classic_magic(path_str):
        return False
    from ._netcdfrust_rs import NcFileHandle
    from .dataset import data_model_from_format

    try:
        handle = NcFileHandle.open(path_str, chunk_cache_bytes=0, chunk_cache_slots=1)
    except (OSError, ValueError):
        return False
    try:
        return data_model_from_format(handle.format) == "NETCDF4_CLASSIC"
    finally:
        del handle


def _validate_existing_append_target(
    path_str: str,
    *,
    group: str | None,
    norm_group: str,
    has_nc_string: bool = False,
    has_nc_enum: bool = False,
) -> None:
    if _detect_hdf4_magic(path_str):
        raise PermissionError("HDF4-SD datasets are read-only (NC_EPERM)")
    if _detect_classic_magic(path_str):
        if norm_group != "/":
            raise ValueError(
                f"subgroups (group={group!r}) require format='NETCDF4', got NetCDF-3 Classic/CDF-5"
            )
        if has_nc_string:
            raise ValueError("variable-length string dtype requires NETCDF4, got NetCDF-3 Classic/CDF-5")
        if has_nc_enum:
            raise ValueError("enum dtype requires NETCDF4, got NetCDF-3 Classic/CDF-5")
        return
    if (norm_group != "/" or has_nc_string or has_nc_enum) and _detect_existing_nc4_classic(path_str):
        if norm_group != "/":
            raise ValueError(
                f"subgroups (group={group!r}) require format='NETCDF4', got existing NETCDF4_CLASSIC file"
            )
        if has_nc_enum:
            raise ValueError("enum dtype requires NETCDF4, got existing NETCDF4_CLASSIC file")
        raise ValueError("variable-length string dtype requires NETCDF4, got existing NETCDF4_CLASSIC file")


def _resolve_unlimited_dims(obj: Any, unlimited_dims: Sequence[str] | None) -> list[str] | None:
    if unlimited_dims is not None:
        return [str(d) for d in unlimited_dims]
    if hasattr(obj, "encoding") and isinstance(getattr(obj, "encoding", None), Mapping):
        obj_unlim = obj.encoding.get("unlimited_dims")
        if obj_unlim:
            return [str(d) for d in obj_unlim]
    return None


def _bytes_payload_to_ndarray(vs: Mapping[str, Any], np_mod: Any) -> tuple[Any, Any]:
    src_dt = np_mod.dtype("S1") if vs["dtype"] == "S1" else np_mod.dtype(vs["dtype"]).newbyteorder("<")
    arr = np_mod.frombuffer(vs["data"], dtype=src_dt).reshape(tuple(vs["shape"]))
    return src_dt, arr


def _build_compat_var_spec(
    name: str,
    dims: Sequence[str],
    dtype_spec: Any,
    data: Any,
    *,
    chunks: list[int] | None,
    deflate_level: int | None,
    shuffle: bool,
    fletcher32: bool,
    no_fill: bool,
    fill_value_le: bytes | None,
    quantize_digits: int | None,
    quantize_mode: str | None,
    compression: Any,
    complevel: int | None,
    blosc_shuffle: int | None,
    blocksize: int | None,
    endian: str | None,
    attrs: list[tuple[str, str | None, Any]],
    deflate_profile: str | None = None,
    committed_datatype: str | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "name": name,
        "dims": list(dims),
        "dtype": dtype_spec,
        "data": data,
        "chunks": chunks,
        "deflate_level": deflate_level,
        "deflate_profile": deflate_profile,
        "shuffle": shuffle,
        "fletcher32": fletcher32,
        "no_fill": no_fill,
        "fill_value_le": fill_value_le,
        "quantize_digits": quantize_digits,
        "quantize_mode": quantize_mode,
        "compression": compression,
        "complevel": complevel,
        "blosc_shuffle": blosc_shuffle,
        "blocksize": blocksize,
        "endian": endian,
        "attrs": attrs,
    }
    if committed_datatype is not None:
        out["committed_datatype"] = committed_datatype
    return out


def _emit_compat_dataset_spec(
    spec: Mapping[str, Any],
    *,
    path: Any | None = None,
    stream: Any | None = None,
) -> bytes | int | str:
    from ._netcdfrust_rs import write_nc_dataset_spec

    if path is None or stream is not None:
        raw = bytes(write_nc_dataset_spec(None, spec, diskless_bytes=True))
        if stream is not None:
            stream.write(raw)
            return len(raw)
        return raw
    path_str = os.fspath(path)
    write_nc_dataset_spec(path_str, spec, diskless_bytes=False)
    return path_str


def _pack_var_in_python(var_spec: dict[str, Any], np_mod: Any) -> dict[str, Any]:
    packing = var_spec["packing"]
    if packing is None:
        return var_spec
    target_map = {
        "byte": "i1",
        "ubyte": "u1",
        "short": "i2",
        "ushort": "u2",
        "int": "i4",
    }
    target_tag = target_map[packing["target_dtype"]]
    target_dt = np_mod.dtype(target_tag).newbyteorder("<")
    _src_dt, arr = _bytes_payload_to_ndarray(var_spec, np_mod)
    scale = packing["scale_factor"]
    offset = packing["add_offset"]
    fill_val = packing["fill_value"]
    if fill_val is None:
        from .compat import default_fillvals

        fill_val = int(default_fillvals[target_tag])
    if packing["auto_pack"] or (scale is None and offset is None):
        finite = arr[np_mod.isfinite(arr)]
        info = np_mod.iinfo(target_dt)
        vmin = float(np_mod.min(finite)) if finite.size else 0.0
        vmax = float(np_mod.max(finite)) if finite.size else 0.0
        span = vmax - vmin
        lo_i = int(info.min) + (1 if int(fill_val) == int(info.min) else 0)
        hi_i = int(info.max) - (1 if int(fill_val) == int(info.max) else 0)
        scale = span / float(hi_i - lo_i) if span > 0.0 else 1.0
        offset = vmin - float(lo_i) * scale
    scale_f = 1.0 if scale is None else float(scale)
    offset_f = 0.0 if offset is None else float(offset)
    nan_mask = ~np_mod.isfinite(arr)
    packed = np_mod.rint((arr.astype(np_mod.float64) - offset_f) / scale_f)
    if packing["allow_saturate"]:
        info = np_mod.iinfo(target_dt)
        packed = np_mod.clip(packed, info.min, info.max)
    out = packed.astype(target_dt)
    if bool(np_mod.any(nan_mask)):
        out = out.copy()
        out[nan_mask] = target_dt.type(fill_val)
    attrs = dict(var_spec["attrs"])
    attrs["scale_factor"] = scale_f
    attrs["add_offset"] = offset_f
    fill_le = np_mod.asarray(fill_val, dtype=target_dt).tobytes()
    out_spec = dict(var_spec)
    out_spec["dtype"] = target_tag
    out_spec["data"] = out.tobytes()
    out_spec["fill_value_le"] = fill_le
    out_spec["packing"] = None
    out_spec["attrs"] = attrs
    return out_spec


def _pack_and_build_compat_var_spec(
    raw_vs: dict[str, Any],
    np_mod: Any,
    *,
    no_fill: bool = False,
) -> dict[str, Any]:
    from .compat import _var_attr_tuples

    vs = _pack_var_in_python(raw_vs, np_mod)
    dtype_tag = vs["dtype"]
    data_obj: Any = vs["data"] if dtype_tag == "string" else bytes(vs["data"])
    fill_le = vs["fill_value_le"]
    attr_tuples = _var_attr_tuples(vs["attrs"], dtype_tag, fill_le)
    return _build_compat_var_spec(
        vs["name"],
        vs["dims"],
        dtype_tag,
        data_obj,
        chunks=vs["chunksizes"],
        deflate_level=vs["deflate_level"],
        shuffle=vs["shuffle"],
        fletcher32=vs["fletcher32"],
        no_fill=no_fill,
        fill_value_le=fill_le,
        quantize_digits=vs["quantize"]["precision"] if vs["quantize"] else None,
        quantize_mode=vs["quantize"]["mode"] if vs["quantize"] else None,
        compression=vs["compression"],
        complevel=vs["complevel"],
        blosc_shuffle=vs["blosc_shuffle"],
        blocksize=vs["blocksize"],
        endian=vs["byte_order"],
        attrs=attr_tuples,
        deflate_profile=vs.get("deflate_profile"),
        committed_datatype=vs.get("committed_datatype"),
    )


def _resolve_write_profile(
    profile: str | None,
    format: str | None,
    verify_on_close: bool | None,
    *,
    cloud_optimized: bool = False,
    file_space_page_size: int | None = None,
    mode: str | None = None,
) -> tuple[str | None, str, bool]:
    if profile is None:
        eff_format = "NETCDF4" if format is None else format
        eff_verify = bool(verify_on_close) if verify_on_close is not None else False
        return None, eff_format, eff_verify
    if not isinstance(profile, str):
        raise TypeError(f"profile must be str or None, got {type(profile).__name__}")
    norm_profile = profile.strip().lower()
    if norm_profile != "archival_nc4_classic":
        raise ValueError(f"unsupported write profile {profile!r}; expected 'archival_nc4_classic'")
    if mode is not None and mode.strip().lower() in {"a", "append"}:
        raise ValueError("profile='archival_nc4_classic' only supports mode='w'")
    if cloud_optimized or file_space_page_size is not None:
        raise ValueError(
            "profile='archival_nc4_classic' forbids cloud_optimized / paged file-space allocation"
        )
    if format is None:
        eff_format = "NETCDF4_CLASSIC"
    else:
        fmt_upper = format.strip().upper()
        if fmt_upper != "NETCDF4_CLASSIC":
            raise ValueError(
                f"profile='archival_nc4_classic' requires format='NETCDF4_CLASSIC', got {format!r}"
            )
        eff_format = "NETCDF4_CLASSIC"
    eff_verify = True if verify_on_close is None else bool(verify_on_close)
    return norm_profile, eff_format, eff_verify


def _normalize_target_group(group: str | None) -> str:
    if group is None:
        return "/"
    if not isinstance(group, str):
        raise TypeError(f"group must be str or None, got {type(group).__name__}")
    parts = [p for p in group.strip().split("/") if p]
    if any(p in {".", ".."} for p in parts):
        raise ValueError(f"invalid group path {group!r}")
    return "/" + "/".join(parts) if parts else "/"


def _group_ancestors_and_self(norm_group: str) -> list[str]:
    if norm_group == "/":
        return []
    parts = norm_group.strip("/").split("/")
    return ["/" + "/".join(parts[: idx + 1]) for idx in range(len(parts))]


def _validate_group_format(
    norm_group: str,
    raw_group: str | None,
    eff_format: str,
    *,
    eff_profile: str | None = None,
) -> None:
    if norm_group == "/":
        return
    from .compat import _FORMAT_ALIASES

    fmt_norm = _FORMAT_ALIASES.get(eff_format.strip().upper())
    if fmt_norm != "NETCDF4":
        if eff_profile is not None:
            raise ValueError(
                f"subgroups (group={raw_group!r}) require format='NETCDF4' and are incompatible with profile={eff_profile!r}"
            )
        raise ValueError(f"subgroups (group={raw_group!r}) require format='NETCDF4', got {eff_format!r}")


def _make_exclusive_temp_path(path_str: str) -> str:
    abs_path = os.path.abspath(path_str)
    parent = os.path.dirname(abs_path) or "."
    base = os.path.basename(abs_path)
    return os.path.join(parent, f".{base}.excl_{os.getpid()}_{uuid.uuid4().hex[:12]}.tmp")


def _publish_exclusive_atomic(tmp_path: str, dst_path: str) -> None:
    try:
        os.link(tmp_path, dst_path)
    except FileExistsError:
        raise
    except OSError:
        if os.path.exists(dst_path):
            raise FileExistsError(f"File already exists: {dst_path!r}") from None
        os.replace(tmp_path, dst_path)
        return
    finally:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


_ExclusiveT = TypeVar("_ExclusiveT")


def _write_exclusive_path(
    path_str: str,
    *,
    atomic: bool,
    write_fn: Callable[[str], _ExclusiveT],
) -> _ExclusiveT:
    if not atomic:
        raise ValueError(
            "_write_exclusive_path requires atomic=True; non-atomic exclusive writes use create_new"
        )
    if os.path.exists(path_str):
        raise FileExistsError(f"File already exists: {path_str!r}")
    parent = os.path.dirname(os.path.abspath(path_str)) or "."
    os.makedirs(parent, exist_ok=True)
    tmp_path = _make_exclusive_temp_path(path_str)
    try:
        res = write_fn(tmp_path)
        _publish_exclusive_atomic(tmp_path, path_str)
    except BaseException:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise
    return res


def _qualify_var_spec(raw_vs: dict[str, Any], norm_group: str) -> dict[str, Any]:
    if norm_group == "/":
        return raw_vs
    from .compat import _qualify_path

    out = dict(raw_vs)
    out["name"] = _qualify_path(norm_group, raw_vs["name"])
    out["dims"] = [_qualify_path(norm_group, d) for d in raw_vs["dims"]]
    return out


def _write_via_compat_spec(
    dims_out: list[tuple[str, int]],
    vars_out: list[dict[str, Any]],
    global_attrs: dict[str, Any],
    *,
    format: str,
    unlimited_dims: list[str] | None,
    group: str | None = None,
    path: Any | None = None,
    stream: Any | None = None,
    profile: str | None = None,
    verify_on_close: bool | None = None,
    atomic: bool = True,
    exclusive: bool = False,
    cloud_optimized: bool = False,
    file_space_page_size: int | None = None,
    require_nc4_for_strings: bool = False,
) -> bytes | dict[str, Any]:
    np = importlib.import_module("numpy")
    from .compat import _FORMAT_ALIASES, _attr_value_and_tag, _qualify_path

    fmt_norm = _FORMAT_ALIASES.get(format.strip().upper())
    if fmt_norm is None:
        raise ValueError(f"unsupported NetCDF format {format!r}")
    norm_group = _normalize_target_group(group)
    _validate_group_format(norm_group, group, fmt_norm, eff_profile=profile)
    if require_nc4_for_strings and fmt_norm != "NETCDF4":
        raise ValueError(f"variable-length string dtype requires NETCDF4, got {format!r}")
    unlim_set = set(unlimited_dims or ())
    spec_dims = [
        (_qualify_path(norm_group, dname), int(dsize), dname in unlim_set) for dname, dsize in dims_out
    ]
    spec_attrs = [(norm_group, ak, *_attr_value_and_tag(av)) for ak, av in global_attrs.items()]
    committed_types = _collect_committed_enum_types(vars_out, norm_group)
    spec_vars = []
    for raw_vs in vars_out:
        q_vs = _qualify_var_spec(raw_vs, norm_group)
        if raw_vs.get("enum_name") and _is_enum_dtype_spec(raw_vs.get("dtype")):
            q_vs = {**q_vs, "committed_datatype": _qualify_path(norm_group, str(raw_vs["enum_name"]))}
        spec_vars.append(_pack_and_build_compat_var_spec(q_vs, np))
    spec: dict[str, Any] = {
        "format": fmt_norm,
        "fill_mode": "fill",
        "dims": spec_dims,
        "attrs": spec_attrs,
        "vars": spec_vars,
        "groups": _group_ancestors_and_self(norm_group),
        "profile": profile,
        "verify_on_close": verify_on_close,
        "atomic": atomic,
        "exclusive": exclusive,
        "cloud_optimized": cloud_optimized,
        "file_space_page_size": file_space_page_size,
    }
    if committed_types:
        spec["committed_types"] = committed_types
    emitted = _emit_compat_dataset_spec(spec, path=path, stream=stream)
    if stream is not None:
        assert isinstance(emitted, int)
        return {"bytes_written": emitted, "format": fmt_norm}
    if path is None:
        assert isinstance(emitted, bytes)
        return emitted
    return {
        "output_path": os.fspath(path),
        "format": fmt_norm,
        "windows_written": len(spec_vars),
        "file_space_page_size": None,
        "appended_dim": None,
        "appended_count": 0,
    }


def _append_classic_dataset(
    path_str: str,
    vars_out: list[dict[str, Any]],
    *,
    append_dim: str | None,
    region: Mapping[str, slice] | None,
) -> dict[str, Any]:
    if region is not None:
        raise ValueError("region updates require NetCDF-4 format, got NetCDF-3 Classic/CDF-5")
    np = importlib.import_module("numpy")
    from .compat import Dataset as CompatDataset

    with CompatDataset(path_str, "a") as ds:
        if append_dim is not None:
            if append_dim not in ds.dimensions:
                raise ValueError(f"append_dim {append_dim!r} not found in {path_str!r}")
            if not ds.dimensions[append_dim].isunlimited():
                raise ValueError(f"append_dim {append_dim!r} is not unlimited in {path_str!r}")
            old_len = len(ds.dimensions[append_dim])
            append_count: int | None = None
            to_write: list[tuple[str, int, Any]] = []
            for vs in vars_out:
                if vs["packing"] is not None:
                    raise ValueError(
                        f"CF packing is not supported during append_dim update for {vs['name']!r}"
                    )
                if append_dim not in vs["dims"]:
                    continue
                if vs["name"] not in ds.variables:
                    raise KeyError(f"variable {vs['name']!r} not found in {path_str!r}")
                axis = vs["dims"].index(append_dim)
                count = int(vs["shape"][axis])
                if append_count is not None and count != append_count:
                    raise ValueError(
                        f"variable {vs['name']!r} append length {count} does not match {append_count}"
                    )
                append_count = count
                _src_dt, arr = _bytes_payload_to_ndarray(vs, np)
                to_write.append((vs["name"], axis, arr))
            if append_count is None:
                raise ValueError(f"no input variable spans append_dim {append_dim!r}")
            for vname, axis, arr in to_write:
                var = ds.variables[vname]
                var.set_auto_maskandscale(False)
                sel = tuple(
                    slice(old_len, old_len + append_count) if ax == axis else slice(None)
                    for ax in range(var.ndim)
                )
                var[sel] = arr
            fmt_name = ds.data_model
            return {
                "output_path": path_str,
                "format": fmt_name,
                "windows_written": len(to_write),
                "file_space_page_size": None,
                "appended_dim": append_dim,
                "appended_count": append_count,
            }
        written = 0
        for vs in vars_out:
            vs_packed = _pack_var_in_python(vs, np)
            for dname, dsize in zip(vs_packed["dims"], vs_packed["shape"], strict=True):
                if dname not in ds.dimensions:
                    ds.createDimension(dname, int(dsize))
            if vs_packed["name"] in ds.variables:
                raise ValueError(f"variable {vs_packed['name']!r} already exists in {path_str!r}")
            src_dt, arr = _bytes_payload_to_ndarray(vs_packed, np)
            fv = None
            if vs_packed["fill_value_le"] is not None:
                fv = np.frombuffer(vs_packed["fill_value_le"], dtype=src_dt).item()
            nvar = ds.createVariable(vs_packed["name"], src_dt, tuple(vs_packed["dims"]), fill_value=fv)
            for ak, av in vs_packed["attrs"].items():
                if ak != "_FillValue":
                    nvar.setncattr(ak, av)
            nvar[...] = arr
            written += 1
        return {
            "output_path": path_str,
            "format": ds.data_model,
            "windows_written": written,
            "file_space_page_size": None,
            "appended_dim": None,
            "appended_count": 0,
        }


def _is_datatree_obj(obj: Any) -> bool:
    """Return ``True`` if ``obj`` duck-types as an ``xarray.DataTree``."""
    return hasattr(obj, "children") and hasattr(obj, "subtree")


def _iter_dataset_sources(
    obj: Any,
) -> tuple[
    dict[str, int],
    dict[str, Any],
    list[tuple[str, tuple[str, ...], Any, dict[str, Any], Mapping[str, Any] | None]],
]:
    if _is_datatree_obj(obj):
        raise TypeError(
            "DataTree objects cannot be serialized as a flat Dataset; "
            "use to_netcdf() or datatree_to_netcdf() instead"
        )
    dims_map: dict[str, int] = {}
    global_attrs: dict[str, Any] = {}
    entries: list[tuple[str, tuple[str, ...], Any, dict[str, Any], Mapping[str, Any] | None]] = []

    if hasattr(obj, "data_vars") and hasattr(obj, "coords") and hasattr(obj, "sizes"):
        dims_map = {str(k): int(v) for k, v in obj.sizes.items()}
        global_attrs = {str(k): v for k, v in getattr(obj, "attrs", {}).items()}
        for name in (*obj.coords, *obj.data_vars):
            da = obj[name]
            entries.append(
                (
                    str(name),
                    tuple(str(d) for d in da.dims),
                    da.data if hasattr(da, "data") else da.values,
                    {str(k): v for k, v in getattr(da, "attrs", {}).items()},
                    getattr(da, "encoding", None),
                )
            )
    elif hasattr(obj, "dims") and (hasattr(obj, "data") or hasattr(obj, "values")) and hasattr(obj, "coords"):
        for cname in obj.coords:
            coord = obj.coords[cname]
            entries.append(
                (
                    str(cname),
                    tuple(str(d) for d in coord.dims),
                    coord.data if hasattr(coord, "data") else coord.values,
                    {str(k): v for k, v in getattr(coord, "attrs", {}).items()},
                    getattr(coord, "encoding", None),
                )
            )
        entries.append(
            (
                str(obj.name or "value"),
                tuple(str(d) for d in obj.dims),
                obj.data if hasattr(obj, "data") else obj.values,
                {str(k): v for k, v in getattr(obj, "attrs", {}).items()},
                getattr(obj, "encoding", None),
            )
        )
    elif isinstance(obj, Mapping):
        if "vars" in obj and "dims" in obj:
            dims_map = {str(k): int(v) for k, v in obj["dims"].items()}
            global_attrs = {str(k): v for k, v in obj.get("attrs", {}).items()}
            var_src = obj["vars"]
        else:
            var_src = obj
        for name, spec in var_src.items():
            if len(spec) == 2:
                spec_dims, values = spec
                vattrs_raw: Any = {}
            elif len(spec) == 3:
                spec_dims, values, vattrs_raw = spec
            else:
                raise ValueError(f"variable {name!r} entry must be (dims, data) or (dims, data, attrs)")
            entries.append(
                (
                    str(name),
                    tuple(str(d) for d in spec_dims),
                    values,
                    {str(k): v for k, v in dict(vattrs_raw).items()},
                    None,
                )
            )
    else:
        raise TypeError("obj must be an xarray Dataset/DataArray or mapping of variables")
    return dims_map, global_attrs, entries


def _has_streaming_inputs(obj: Any) -> bool:
    try:
        _dims_map, _gattrs, entries = _iter_dataset_sources(obj)
    except TypeError:
        return False
    return any(_is_streaming_data_obj(data_obj) for _n, _d, data_obj, _a, _e in entries)


def _unpack_iterable_item(
    item: Any, pos0: int, ndim: int, np_mod: Any, fill_value: Any
) -> tuple[tuple[int, ...], Any]:
    if isinstance(item, tuple) and len(item) == 2 and not isinstance(item[0], (int, float, np_mod.number)):
        loc, raw_slab = item
        arr = _coerce_masked_slab(raw_slab, np_mod, fill_value=fill_value)
        if isinstance(loc, (tuple, list)) and loc and isinstance(loc[0], slice):
            origin = tuple(0 if s.start is None else int(s.start) for s in loc)
            return origin, arr
        origin = tuple(int(o) for o in loc)
        return origin, arr
    arr = _coerce_masked_slab(item, np_mod, fill_value=fill_value)
    if ndim == 0:
        return (), arr
    return (pos0, *([0] * (ndim - 1))), arr


def _stream_indexable_slabs(
    src: Any,
    shape: tuple[int, ...],
    *,
    is_dask: bool,
    max_mem_bytes: int | None,
    np_mod: Any,
    emit_slab: Callable[[tuple[int, ...], tuple[int, ...], Any], None],
) -> None:
    elem_sz = max(1, int(np_mod.dtype(src.dtype).itemsize))
    chunks = getattr(src, "chunks", None)
    for origin, slab_shape in _iter_dask_slab_boxes(shape, chunks, elem_sz, max_mem_bytes):
        sel = tuple(slice(o, o + s) for o, s in zip(origin, slab_shape, strict=True))
        raw_slab = src[sel].compute() if is_dask else src[sel]
        emit_slab(origin, slab_shape, raw_slab)
        del raw_slab


def _compute_chunked_minmax(
    data_obj: Any,
    np_mod: Any,
    fill_override: Any,
    max_mem_bytes: int | None,
    *,
    is_dask: bool,
) -> tuple[float | None, float | None]:
    shape = tuple(int(s) for s in data_obj.shape)
    bounds: list[float | None] = [None, None]

    def _accum(_orig: tuple[int, ...], _sh: tuple[int, ...], raw_slab: Any) -> None:
        slab = _coerce_masked_slab(raw_slab, np_mod, fill_value=fill_override)
        arr = np_mod.asarray(slab, dtype=np_mod.float64)
        nan_mask = np_mod.isnan(arr)
        if not bool(np_mod.all(np_mod.isfinite(arr) | nan_mask)):
            raise ValueError("cannot auto-pack non-finite value (inf/-inf)")
        finite = arr[~nan_mask]
        if finite.size:
            smin = float(np_mod.min(finite))
            smax = float(np_mod.max(finite))
            bounds[0] = smin if bounds[0] is None else min(bounds[0], smin)
            bounds[1] = smax if bounds[1] is None else max(bounds[1], smax)
        del slab, arr, finite

    _stream_indexable_slabs(
        data_obj,
        shape,
        is_dask=is_dask,
        max_mem_bytes=max_mem_bytes,
        np_mod=np_mod,
        emit_slab=_accum,
    )
    return bounds[0], bounds[1]


def _slab_array_to_le_bytes(
    slab_raw: Any,
    np_mod: Any,
    *,
    fill_override: Any,
    bool_target: str | None,
    cast_le_dtype: Any | None,
    nan_fill_for_int_cast: float | None,
    fixed_s1_strlen: int | None,
) -> tuple[Any, str, Any]:
    arr = _coerce_masked_slab(slab_raw, np_mod, fill_value=fill_override)
    if bool_target is not None and arr.dtype.kind == "b":
        arr = arr.astype(np_mod.uint8 if bool_target == "u1" else np_mod.int8)
    if fixed_s1_strlen is not None:
        if arr.dtype.kind == "S":
            arr_s1 = np_mod.ascontiguousarray(arr).view("S1").reshape(*arr.shape, fixed_s1_strlen)
        else:
            encoded = [
                b""
                if x is None
                else (bytes(x) if isinstance(x, (bytes, np_mod.bytes_)) else str(x).encode("utf-8"))
                for x in arr.ravel()
            ]
            packed = np_mod.array(encoded, dtype=f"S{fixed_s1_strlen}").reshape(arr.shape)
            arr_s1 = np_mod.ascontiguousarray(packed).view("S1").reshape(*arr.shape, fixed_s1_strlen)
        payload, arr_ref = _array_to_le_bytes(arr_s1, np_mod)
        return payload, "S1", arr_ref

    if arr.dtype.name == "bfloat16" and arr.dtype.itemsize == 2:
        payload, arr_le = _bfloat16_to_le_bytes(arr, np_mod)
        return payload, "bfloat16", arr_le

    le_dt = arr.dtype.newbyteorder("<")
    if cast_le_dtype is not None and cast_le_dtype != le_dt:
        if arr.dtype.kind == "f" and cast_le_dtype.kind in {"i", "u"} and nan_fill_for_int_cast is not None:
            nan_mask = np_mod.isnan(arr)
            if bool(np_mod.any(nan_mask)):
                arr = arr.copy()
                arr[nan_mask] = nan_fill_for_int_cast
        arr = (
            arr.astype(cast_le_dtype, copy=False)
            if arr.ndim == 0
            else np_mod.ascontiguousarray(arr, dtype=cast_le_dtype)
        )
    payload, arr_le = _array_to_le_bytes(arr, np_mod)
    tag = (
        "S1"
        if (arr_le.dtype.kind == "S" and arr_le.dtype.itemsize == 1)
        else f"{arr_le.dtype.kind}{arr_le.dtype.itemsize}"
    )
    return payload, tag, arr_le


def _prepare_streaming_var_specs(
    obj: Any,
    encoding: Mapping[str, Mapping[str, Any]] | None,
    *,
    format: str,
    profile: str | None,
    unlimited_dims: Sequence[str] | None,
    max_mem_bytes: int | None,
    np_mod: Any,
) -> tuple[dict[str, int], dict[str, Any], list[dict[str, Any]], list[str]]:
    dims_map, global_attrs, raw_entries = _iter_dataset_sources(obj)
    fmt_norm = format.strip().upper()
    supports_nc_string = fmt_norm in {"NETCDF4", "NC4"}
    if unlimited_dims is not None:
        unlim_list = [str(d) for d in unlimited_dims]
    elif hasattr(obj, "encoding") and isinstance(getattr(obj, "encoding", None), Mapping):
        obj_unlim = obj.encoding.get("unlimited_dims")
        unlim_list = [str(d) for d in obj_unlim] if obj_unlim else []
    else:
        unlim_list = []
    unlim_set = set(unlim_list)

    group_enum_registry: dict[str, tuple[str, dict[str, int]]] = {}
    prepared: list[dict[str, Any]] = []
    for vname, vdims, data_obj, vattrs, da_enc in raw_entries:
        var_enc = _merge_var_encoding(vname, da_enc, encoding)
        fill_override = _resolve_fill_override_from_raw(var_enc, vattrs, np_mod)
        raw_dt_key = _normalize_raw_dtype(var_enc.get("dtype"), np_mod)

        is_dask = _is_dask_array(data_obj)
        is_chunked_arr = _is_chunked_array_like(data_obj)
        is_iter = _is_chunked_iterable(data_obj)
        peeked_first: tuple[tuple[int, ...], Any] | None = None
        iter_obj: Iterator[Any] | None = None
        bool_target: str | None = None
        obj_kind: str | None = None

        if is_dask or is_chunked_arr:
            shape = tuple(int(s) for s in data_obj.shape)
            _record_dim_sizes(dims_map, vdims, shape, vname)
            vdims, data_obj, vattrs, bool_target, obj_kind, is_iter, peeked_first, iter_obj = (
                _coerce_var_temporal_and_bool(
                    vname,
                    vdims,
                    data_obj,
                    vattrs,
                    var_enc,
                    fmt_norm,
                    profile,
                    is_dask=is_dask,
                    is_chunked_arr=is_chunked_arr,
                    is_iter=False,
                    peeked_first=None,
                    iter_obj=None,
                    fill_override=fill_override,
                    max_mem_bytes=max_mem_bytes,
                    np_mod=np_mod,
                )
            )
            is_dask = _is_dask_array(data_obj)
            is_chunked_arr = _is_chunked_array_like(data_obj)
            src_dt = np_mod.dtype(data_obj.dtype)
        elif is_iter:
            iter_obj = iter(data_obj)
            first_raw = next(iter_obj, None)
            if first_raw is None:
                if all(d in dims_map for d in vdims):
                    shape = tuple(dims_map[d] for d in vdims)
                elif vdims and vdims[0] in unlim_set and all(d in dims_map for d in vdims[1:]):
                    shape = (0, *(dims_map[d] for d in vdims[1:]))
                    dims_map[vdims[0]] = 0
                else:
                    raise ValueError(
                        f"empty chunked iterable for variable {vname!r} requires known dimensions"
                    )
                src_dt = np_mod.dtype(var_enc.get("dtype") or "float64")
                if profile == "archival_nc4_classic" and raw_dt_key in {"str", "string"}:
                    raise ValueError(
                        f"variable {vname!r} dtype={var_enc.get('dtype')!r} is incompatible with profile='archival_nc4_classic'"
                    )
            else:
                orig0, arr0 = _unpack_iterable_item(first_raw, 0, len(vdims), np_mod, fill_override)
                peeked_first = (orig0, arr0)
                if len(vdims) != arr0.ndim:
                    raise ValueError(
                        f"variable {vname!r} has {len(vdims)} dim name(s) {vdims!r} "
                        f"but iterable slab has ndim={arr0.ndim}"
                    )
                shape_list: list[int] = []
                for ax, dn in enumerate(vdims):
                    if dn in dims_map:
                        if ax > 0 and dims_map[dn] != int(arr0.shape[ax]):
                            raise ValueError(
                                f"conflicting size for dimension {dn!r} on variable {vname!r}: "
                                f"{arr0.shape[ax]} != {dims_map[dn]}"
                            )
                        shape_list.append(dims_map[dn])
                    elif ax == 0 and dn in unlim_set:
                        shape_list.append(0)
                        dims_map[dn] = 0
                    else:
                        sz = int(arr0.shape[ax])
                        dims_map[dn] = sz
                        shape_list.append(sz)
                shape = tuple(shape_list)
                vdims, data_obj, vattrs, bool_target, obj_kind, is_iter, peeked_first, iter_obj = (
                    _coerce_var_temporal_and_bool(
                        vname,
                        vdims,
                        data_obj,
                        vattrs,
                        var_enc,
                        fmt_norm,
                        profile,
                        is_dask=False,
                        is_chunked_arr=False,
                        is_iter=True,
                        peeked_first=peeked_first,
                        iter_obj=iter_obj,
                        fill_override=fill_override,
                        max_mem_bytes=max_mem_bytes,
                        np_mod=np_mod,
                    )
                )
                if not is_iter:
                    shape = tuple(int(s) for s in data_obj.shape)
                    for dn, s in zip(vdims, shape, strict=True):
                        dims_map[dn] = int(s)
                    src_dt = np_mod.dtype(data_obj.dtype)
                else:
                    src_dt = arr0.dtype
                    if bool_target is not None:
                        src_dt = np_mod.dtype("uint8" if bool_target == "u1" else "int8")
        else:
            arr = _materialize_array(data_obj, np_mod, fill_value=fill_override, max_mem_bytes=max_mem_bytes)
            _record_dim_sizes(dims_map, vdims, arr.shape, vname)
            vdims, data_obj, vattrs, bool_target, obj_kind, is_iter, peeked_first, iter_obj = (
                _coerce_var_temporal_and_bool(
                    vname,
                    vdims,
                    arr,
                    vattrs,
                    var_enc,
                    fmt_norm,
                    profile,
                    is_dask=False,
                    is_chunked_arr=False,
                    is_iter=False,
                    peeked_first=None,
                    iter_obj=None,
                    fill_override=fill_override,
                    max_mem_bytes=max_mem_bytes,
                    np_mod=np_mod,
                )
            )
            shape = tuple(int(s) for s in data_obj.shape)
            src_dt = np_mod.dtype(data_obj.dtype)

        is_string_var = False
        fixed_s1_strlen: int | None = None
        if src_dt.kind == "S" and src_dt.itemsize > 1:
            if supports_nc_string and raw_dt_key in {"str", "string", "object"}:
                is_string_var = True
            else:
                fixed_s1_strlen = max(1, int(src_dt.itemsize))
                char_dim = _allocate_char_dim(dims_map, fixed_s1_strlen)
                vdims = (*vdims, char_dim)
                shape = (*shape, fixed_s1_strlen)
                src_dt = np_mod.dtype("S1")
        elif src_dt.kind == "U" or (src_dt.kind == "O" and obj_kind == "string"):
            if supports_nc_string and raw_dt_key not in {"s1", "char"}:
                is_string_var = True
            else:
                if is_dask or is_chunked_arr or is_iter:
                    data_obj = _materialize_prepared_source(
                        data_obj,
                        is_iter=is_iter,
                        iter_obj=iter_obj,
                        peeked_first=peeked_first,
                        fill_override=fill_override,
                        np_mod=np_mod,
                        max_mem_bytes=max_mem_bytes,
                    )
                    is_dask = False
                    is_chunked_arr = False
                    is_iter = False
                    peeked_first = None
                    iter_obj = None
                data_obj, vdims = _encode_strings_as_s1(
                    data_obj, vdims, dims_map, np_mod, is_fixed_bytes=False
                )
                shape = tuple(int(s) for s in data_obj.shape)
                src_dt = data_obj.dtype

        if is_string_var:
            enc_no_dtype = {k: v for k, v in var_enc.items() if k != "dtype"}
            enc = _extract_encoding_from_raw(vname, enc_no_dtype, np_mod.dtype(object), np_mod)
            if enc["fill_disabled"]:
                vattrs = {k: v for k, v in vattrs.items() if k != "_FillValue"}
            prepared.append(
                {
                    "name": vname,
                    "dims": list(vdims),
                    "shape": list(shape),
                    "dtype": "string",
                    "src_dtype_tag": "string",
                    "data_obj": data_obj,
                    "is_dask": is_dask,
                    "is_chunked_arr": is_chunked_arr,
                    "is_iter": is_iter,
                    "iter_obj": iter_obj,
                    "peeked_first": peeked_first,
                    "fill_override": fill_override,
                    "bool_target": bool_target,
                    "cast_le_dtype": None,
                    "nan_fill_for_int_cast": None,
                    "fixed_s1_strlen": None,
                    "enc": enc,
                    "attrs": vattrs,
                    "var_enc": var_enc,
                }
            )
            continue

        enum_info = _extract_enum_dtype_info(
            vname, var_enc.get("dtype"), format_name=fmt_norm, np_mod=np_mod
        ) or _extract_enum_dtype_info(vname, src_dt, format_name=fmt_norm, np_mod=np_mod)
        var_enc_eff: Mapping[str, Any] = var_enc
        enum_name: str | None = None
        enum_dtype_spec: dict[str, Any] | None = None
        if enum_info is not None:
            enum_name, enum_base_tag, enum_base_np_dt, enum_members, enum_dtype_spec = enum_info
            _register_group_enum(group_enum_registry, vname, enum_name, enum_base_tag, enum_members)
            var_enc_eff = {**var_enc, "dtype": enum_base_np_dt}

        dtype_tag, src_dtype_tag, enc, vattrs, cast_le_dtype, nan_fill_for_int_cast = (
            _resolve_var_cast_and_encoding(
                vname,
                src_dt,
                var_enc_eff,
                vattrs,
                data_obj,
                is_dask=is_dask,
                is_chunked_arr=is_chunked_arr,
                is_iter=is_iter,
                fill_override=fill_override,
                max_mem_bytes=max_mem_bytes,
                np_mod=np_mod,
            )
        )
        prepared.append(
            {
                "name": vname,
                "dims": list(vdims),
                "shape": list(shape),
                "dtype": enum_dtype_spec if enum_dtype_spec is not None else dtype_tag,
                "enum_name": enum_name,
                "src_dtype_tag": src_dtype_tag,
                "data_obj": data_obj,
                "is_dask": is_dask,
                "is_chunked_arr": is_chunked_arr,
                "is_iter": is_iter,
                "iter_obj": iter_obj,
                "peeked_first": peeked_first,
                "fill_override": fill_override,
                "bool_target": bool_target,
                "cast_le_dtype": cast_le_dtype,
                "nan_fill_for_int_cast": nan_fill_for_int_cast,
                "fixed_s1_strlen": fixed_s1_strlen,
                "enc": enc,
                "attrs": vattrs,
                "var_enc": var_enc,
            }
        )
    return dims_map, global_attrs, prepared, unlim_list


def _stream_prepared_var_slabs(
    item: Mapping[str, Any],
    emit_slab: Any,
    np_mod: Any,
    max_mem_bytes: int | None,
) -> None:
    name = item["name"]
    data_obj = item["data_obj"]
    shape = tuple(int(s) for s in item["shape"])
    fill_override = item["fill_override"]
    bool_target = item["bool_target"]
    cast_le_dtype = item["cast_le_dtype"]
    nan_fill = item["nan_fill_for_int_cast"]
    fixed_s1_strlen = item["fixed_s1_strlen"]
    is_string_var = item["dtype"] == "string"
    enum_dtype_spec = item["dtype"] if _is_enum_dtype_spec(item["dtype"]) else None
    src_tag = item["src_dtype_tag"]

    def _emit_converted_slab(origin: tuple[int, ...], slab_shape: tuple[int, ...], raw_slab: Any) -> None:
        if is_string_var:
            emit_slab(
                name, list(origin), list(slab_shape), "string", _flatten_string_payload(raw_slab, np_mod)
            )
            return
        payload, out_tag, arr_ref = _slab_array_to_le_bytes(
            raw_slab,
            np_mod,
            fill_override=fill_override,
            bool_target=bool_target,
            cast_le_dtype=cast_le_dtype,
            nan_fill_for_int_cast=nan_fill,
            fixed_s1_strlen=fixed_s1_strlen,
        )
        write_orig = (*origin, 0) if fixed_s1_strlen is not None else origin
        write_sh = (*slab_shape, fixed_s1_strlen) if fixed_s1_strlen is not None else slab_shape
        emit_slab(
            name,
            list(write_orig),
            list(write_sh),
            enum_dtype_spec if enum_dtype_spec is not None else out_tag,
            payload,
        )
        del payload, arr_ref

    if item["is_dask"] or item["is_chunked_arr"]:
        orig_shape = shape[:-1] if fixed_s1_strlen is not None else shape
        _stream_indexable_slabs(
            data_obj,
            orig_shape,
            is_dask=item["is_dask"],
            max_mem_bytes=max_mem_bytes,
            np_mod=np_mod,
            emit_slab=_emit_converted_slab,
        )
        return

    if item["is_iter"]:
        peeked = item["peeked_first"]
        it = item["iter_obj"]
        ndim = len(shape) - (1 if fixed_s1_strlen is not None else 0)
        pos0 = 0
        elem_sz = (
            16 if is_string_var else max(1, int(np_mod.dtype(item["cast_le_dtype"] or src_tag).itemsize))
        )

        def _consume_slab(origin_base: tuple[int, ...], arr_slab: Any) -> int:
            for sub_orig, sub_sh, sub_arr in _iter_ndarray_subslabs(
                arr_slab, origin_base, elem_sz, max_mem_bytes
            ):
                _emit_converted_slab(sub_orig, sub_sh, sub_arr)
            return (origin_base[0] + int(arr_slab.shape[0])) if ndim > 0 else 1

        if peeked is not None:
            orig0, arr0 = peeked
            pos0 = _consume_slab(orig0, arr0)
            del arr0
        if it is not None:
            for raw_item in it:
                orig_i, arr_i = _unpack_iterable_item(raw_item, pos0, ndim, np_mod, fill_override)
                pos0 = _consume_slab(orig_i, arr_i)
                del arr_i
        return

    if is_string_var:
        emit_slab(name, [0] * len(shape), list(shape), "string", _flatten_string_payload(data_obj, np_mod))
        return
    if fixed_s1_strlen is not None and data_obj.dtype.kind == "S" and data_obj.dtype.itemsize == 1:
        payload, _ref = _array_to_le_bytes(data_obj, np_mod)
        emit_slab(name, [0] * len(shape), list(shape), "S1", payload)
        return
    payload, out_tag, arr_ref = _slab_array_to_le_bytes(
        data_obj,
        np_mod,
        fill_override=fill_override,
        bool_target=bool_target,
        cast_le_dtype=cast_le_dtype,
        nan_fill_for_int_cast=nan_fill,
        fixed_s1_strlen=None,
    )
    emit_slab(
        name,
        [0] * len(shape),
        list(shape),
        enum_dtype_spec if enum_dtype_spec is not None else out_tag,
        payload,
    )
    del payload, arr_ref


def _stream_into_nc4_editor_from_base(
    path_str: str,
    dims_map: Mapping[str, int],
    global_attrs: Mapping[str, Any],
    prepared: Sequence[Mapping[str, Any]],
    *,
    format: str,
    unlim_list: Sequence[str],
    group: str | None = None,
    atomic: bool,
    exclusive: bool = False,
    cloud_optimized: bool,
    file_space_page_size: int | None,
    profile: str | None,
    verify_on_close: bool,
    max_mem_bytes: int | None,
    np_mod: Any,
) -> dict[str, Any]:
    from ._netcdfrust_rs import Nc4Editor
    from .compat import _FORMAT_ALIASES, _attr_value_and_tag, _qualify_path, _var_attr_tuples

    fmt_norm = _FORMAT_ALIASES.get(format.strip().upper())
    if fmt_norm is None or fmt_norm not in {"NETCDF4", "NETCDF4_CLASSIC"}:
        raise ValueError(f"streaming string/mixed NetCDF write requires NETCDF4, got {format!r}")
    norm_group = _normalize_target_group(group)
    _validate_group_format(norm_group, group, fmt_norm, eff_profile=profile)

    unlim_set = set(unlim_list)
    non_stream_vars: list[dict[str, Any]] = []
    stream_vars: list[Mapping[str, Any]] = []
    for item in prepared:
        if not (item["is_dask"] or item["is_chunked_arr"] or item["is_iter"]):
            enc = item["enc"]
            arr_obj = item["data_obj"]
            if item["dtype"] == "string":
                data_obj: Any = _flatten_string_payload(np_mod.asarray(arr_obj), np_mod)
            else:
                payload, _tag, _ref = _slab_array_to_le_bytes(
                    arr_obj,
                    np_mod,
                    fill_override=item["fill_override"],
                    bool_target=item["bool_target"],
                    cast_le_dtype=item["cast_le_dtype"],
                    nan_fill_for_int_cast=item["nan_fill_for_int_cast"],
                    fixed_s1_strlen=None,
                )
                data_obj = bytes(payload)
            spec_base = {
                "name": _qualify_path(norm_group, item["name"]),
                "dims": [_qualify_path(norm_group, d) for d in item["dims"]],
                "dtype": item["dtype"],
                "shape": item["shape"],
                "data": data_obj,
                "chunksizes": enc["chunksizes"],
                "zlib": enc["zlib"],
                "deflate_level": enc["deflate_level"],
                "deflate_profile": enc["deflate_profile"],
                "complevel": enc["complevel"],
                "shuffle": enc["shuffle"],
                "fletcher32": enc["fletcher32"],
                "compression": enc["compression"],
                "blosc_shuffle": enc["blosc_shuffle"],
                "blocksize": enc["blocksize"],
                "quantize": enc["quantize"],
                "fill_value_le": enc["fill_value_le"],
                "packing": enc["packing"],
                "byte_order": enc["byte_order"],
                "attrs": dict(item["attrs"]),
                **(
                    {"committed_datatype": _qualify_path(norm_group, str(item["enum_name"]))}
                    if item.get("enum_name") and _is_enum_dtype_spec(item.get("dtype"))
                    else {}
                ),
            }
            non_stream_vars.append(
                _pack_and_build_compat_var_spec(spec_base, np_mod, no_fill=enc["fill_disabled"])
            )
        else:
            stream_vars.append(item)

    committed_types = _collect_committed_enum_types(prepared, norm_group)
    parent = os.path.dirname(os.path.abspath(path_str)) or "."
    os.makedirs(parent, exist_ok=True)
    work_path = f"{path_str}.stream_{os.getpid()}.tmp" if atomic else path_str
    created_exclusively = False
    try:
        base_spec: dict[str, Any] = {
            "format": fmt_norm,
            "fill_mode": "fill",
            "dims": [
                (_qualify_path(norm_group, dn), int(dsz), dn in unlim_set) for dn, dsz in dims_map.items()
            ],
            "attrs": [(norm_group, ak, *_attr_value_and_tag(av)) for ak, av in global_attrs.items()],
            "vars": non_stream_vars,
            "groups": _group_ancestors_and_self(norm_group),
            "profile": profile,
            "verify_on_close": verify_on_close,
            "atomic": False,
            "exclusive": bool(exclusive and not atomic),
            "cloud_optimized": cloud_optimized,
            "file_space_page_size": file_space_page_size,
        }
        if committed_types:
            base_spec["committed_types"] = committed_types
        _emit_compat_dataset_spec(base_spec, path=work_path)
        created_exclusively = bool(exclusive and not atomic)
        windows = len(non_stream_vars)
        editor = Nc4Editor.open(work_path)
        try:
            for item in stream_vars:
                enc = item["enc"]
                if enc["packing"] is not None:
                    raise ValueError(
                        f"CF packing with variable-length strings in streaming NetCDF-4 write is unsupported for {item['name']!r}"
                    )
                qname = _qualify_path(norm_group, item["name"])
                qdims = [_qualify_path(norm_group, d) for d in item["dims"]]
                attrs_t = _var_attr_tuples(item["attrs"], item["dtype"], enc["fill_value_le"])
                q_enum_path = (
                    _qualify_path(norm_group, str(item["enum_name"]))
                    if item.get("enum_name") and _is_enum_dtype_spec(item.get("dtype"))
                    else None
                )
                _add_nc4_editor_variable(
                    editor,
                    qname,
                    qdims,
                    item["dtype"],
                    enc,
                    fill_value_le=enc["fill_value_le"],
                    attrs=attrs_t,
                    default_chunks_shape=item["shape"],
                    stream_source=item["data_obj"],
                    max_mem_bytes=max_mem_bytes,
                    auto_chunk=True,
                    committed_datatype=q_enum_path,
                )

                def _emit_ed(
                    vn: str,
                    orig: list[int],
                    sh: list[int],
                    dtag: str,
                    pl: Any,
                    _qn: str = qname,
                ) -> None:
                    nonlocal windows
                    _editor_write_slab(editor, _qn, orig, sh, dtag, pl)
                    windows += 1

                _stream_prepared_var_slabs(item, _emit_ed, np_mod, max_mem_bytes)
        finally:
            editor.close()
        if atomic:
            if exclusive:
                _publish_exclusive_atomic(work_path, path_str)
            else:
                os.replace(work_path, path_str)
    except BaseException:
        if (atomic or created_exclusively) and os.path.exists(work_path):
            try:
                os.remove(work_path)
            except OSError:
                pass
        raise
    return {
        "output_path": path_str,
        "format": fmt_norm,
        "windows_written": windows,
        "file_space_page_size": file_space_page_size,
        "appended_dim": None,
        "appended_count": 0,
    }


def _execute_streaming_write(
    obj: Any,
    path_str: str,
    *,
    format: str,
    group: str | None = None,
    encoding: Mapping[str, Mapping[str, Any]] | None,
    unlimited_dims: Sequence[str] | None,
    cloud_optimized: bool,
    file_space_page_size: int | None,
    max_mem_bytes: int | None,
    atomic: bool,
    exclusive: bool = False,
    append_history: bool | str | None,
    profile: str | None,
    verify_on_close: bool,
) -> dict[str, Any]:
    from ._netcdfrust_rs import StreamingNcWriter
    from .compat import _attr_value_and_tag, _qualify_path

    norm_group = _normalize_target_group(group)
    _validate_group_format(norm_group, group, format, eff_profile=profile)

    np = importlib.import_module("numpy")
    dims_map, global_attrs, prepared, unlim_list = _prepare_streaming_var_specs(
        obj,
        encoding,
        format=format,
        profile=profile,
        unlimited_dims=unlimited_dims,
        max_mem_bytes=max_mem_bytes,
        np_mod=np,
    )
    history_entry = _resolve_append_history(append_history, "netcdfrust.to_netcdf")
    if history_entry is not None:
        _prepend_history_attr(global_attrs, history_entry)

    has_nc_string = any(item["dtype"] == "string" for item in prepared)
    has_nc_enum = any(_is_enum_dtype_spec(item["dtype"]) for item in prepared)
    has_subgroup_s1 = norm_group != "/" and any(item["dtype"] == "S1" for item in prepared)
    has_ext_only = any(
        (isinstance(item["dtype"], str) and item["dtype"] in {"f2", "bfloat16"})
        or item["enc"]["complex_storage"] == "hdf5_complex"
        for item in prepared
    )
    if has_ext_only:
        # Extended float16/bfloat16/H5T_COMPLEX uses Nc4Sink in write_netcdf_dataset.
        return _execute_write_materialized_fallback(
            dims_map,
            global_attrs,
            prepared,
            path_str=path_str,
            format=format,
            group=norm_group,
            unlim_list=unlim_list,
            cloud_optimized=cloud_optimized,
            file_space_page_size=file_space_page_size,
            max_mem_bytes=max_mem_bytes,
            atomic=atomic,
            exclusive=exclusive,
            profile=profile,
            verify_on_close=verify_on_close,
            np_mod=np,
        )
    if has_nc_string or has_nc_enum or has_subgroup_s1:
        return _stream_into_nc4_editor_from_base(
            path_str,
            dims_map,
            global_attrs,
            prepared,
            format=format,
            group=norm_group,
            unlim_list=unlim_list,
            atomic=atomic,
            exclusive=exclusive,
            cloud_optimized=cloud_optimized,
            file_space_page_size=file_space_page_size,
            profile=profile,
            verify_on_close=verify_on_close,
            max_mem_bytes=max_mem_bytes,
            np_mod=np,
        )

    unlim_set = set(unlim_list)
    schema_dims = [(_qualify_path(norm_group, dn), int(dsz), dn in unlim_set) for dn, dsz in dims_map.items()]
    schema_vars: list[dict[str, Any]] = []
    for item in prepared:
        enc = item["enc"]
        schema_vars.append(
            {
                "name": _qualify_path(norm_group, item["name"]),
                "dims": [_qualify_path(norm_group, d) for d in item["dims"]],
                "dtype": item["dtype"],
                "chunksizes": enc["chunksizes"],
                "deflate_level": enc["deflate_level"],
                "deflate_profile": enc["deflate_profile"],
                "shuffle": enc["shuffle"],
                "fletcher32": enc["fletcher32"],
                "compression": enc["compression"],
                "complevel": enc["complevel"],
                "blosc_shuffle": enc["blosc_shuffle"],
                "blocksize": enc["blocksize"],
                "quantize": enc["quantize"],
                "fill_value_le": enc["fill_value_le"],
                "no_fill": enc["fill_disabled"],
                "packing": enc["packing"],
                "byte_order": enc["byte_order"],
                "attrs": item["attrs"],
            }
        )

    groups_arg = _group_ancestors_and_self(norm_group) if norm_group != "/" else None
    attrs_arg = (
        [(norm_group, ak, *_attr_value_and_tag(av)) for ak, av in global_attrs.items()]
        if norm_group != "/" and global_attrs
        else None
    )
    global_attrs_arg = (global_attrs or None) if norm_group == "/" else None

    writer = StreamingNcWriter.create(
        path_str,
        schema_dims,
        schema_vars,
        groups=groups_arg,
        attrs=attrs_arg,
        global_attrs=global_attrs_arg,
        format=format,
        cloud_optimized=cloud_optimized,
        file_space_page_size=file_space_page_size,
        profile=profile,
        verify_on_close=verify_on_close,
        atomic=atomic,
        exclusive=exclusive,
    )
    try:
        if norm_group == "/":
            emit_fn: Any = writer.write_slab_bytes
        else:

            def _emit_grouped(vn: str, orig: list[int], sh: list[int], dtag: str, pl: Any) -> None:
                writer.write_slab_bytes(_qualify_path(norm_group, vn), orig, sh, dtag, pl)

            emit_fn = _emit_grouped
        for item in prepared:
            _stream_prepared_var_slabs(item, emit_fn, np, max_mem_bytes)
        return writer.finish()
    except BaseException:
        writer.close()
        raise


def _execute_write_materialized_fallback(
    dims_map: Mapping[str, int],
    global_attrs: Mapping[str, Any],
    prepared: Sequence[Mapping[str, Any]],
    *,
    path_str: str,
    format: str,
    group: str | None = None,
    unlim_list: Sequence[str],
    cloud_optimized: bool,
    file_space_page_size: int | None,
    max_mem_bytes: int | None,
    atomic: bool,
    exclusive: bool = False,
    profile: str | None,
    verify_on_close: bool,
    np_mod: Any,
) -> dict[str, Any]:
    from ._netcdfrust_rs import write_netcdf_dataset

    norm_group = _normalize_target_group(group)
    dims_out = [(dn, int(dsz)) for dn, dsz in dims_map.items()]
    vars_out: list[dict[str, Any]] = []
    for item in prepared:
        enc = item["enc"]
        arr_obj = _materialize_prepared_source(
            item["data_obj"],
            is_iter=item["is_iter"],
            iter_obj=item["iter_obj"],
            peeked_first=item["peeked_first"],
            fill_override=item["fill_override"],
            np_mod=np_mod,
            max_mem_bytes=max_mem_bytes,
        )
        payload, _tag, _ref = _slab_array_to_le_bytes(
            arr_obj,
            np_mod,
            fill_override=item["fill_override"],
            bool_target=item["bool_target"],
            cast_le_dtype=item["cast_le_dtype"],
            nan_fill_for_int_cast=item["nan_fill_for_int_cast"],
            fixed_s1_strlen=None,
        )
        vars_out.append(
            {
                "name": item["name"],
                "dims": item["dims"],
                "dtype": item["dtype"],
                "shape": item["shape"],
                "data": bytes(payload),
                "chunksizes": enc["chunksizes"],
                "zlib": enc["zlib"],
                "deflate_level": enc["deflate_level"],
                "deflate_profile": enc["deflate_profile"],
                "complevel": enc["complevel"],
                "shuffle": enc["shuffle"],
                "shuffle_opt": enc["shuffle_opt"],
                "fletcher32": enc["fletcher32"],
                "fletcher32_opt": enc["fletcher32_opt"],
                "compression": enc["compression"],
                "blosc_shuffle": enc["blosc_shuffle"],
                "blocksize": enc["blocksize"],
                "quantize": enc["quantize"],
                "fill_value_le": enc["fill_value_le"],
                "packing": enc["packing"],
                "byte_order": enc["byte_order"],
                "complex_storage": enc["complex_storage"],
                "attrs": item["attrs"],
            }
        )
    if profile is not None or verify_on_close or norm_group != "/":
        rep = _write_via_compat_spec(
            dims_out,
            vars_out,
            dict(global_attrs),
            format=format,
            group=norm_group,
            unlimited_dims=list(unlim_list),
            path=path_str,
            profile=profile,
            verify_on_close=verify_on_close,
            atomic=atomic,
            exclusive=exclusive,
            cloud_optimized=cloud_optimized,
            file_space_page_size=file_space_page_size,
        )
        assert isinstance(rep, dict)
        return rep
    return write_netcdf_dataset(
        path_str,
        dims_out,
        vars_out,
        mode="x" if exclusive else "w",
        format=format,
        unlimited_dims=list(unlim_list) or None,
        global_attrs=dict(global_attrs) or None,
        cloud_optimized=cloud_optimized,
        file_space_page_size=file_space_page_size,
        max_mem_bytes=max_mem_bytes,
        atomic=atomic,
    )


def _resolve_region_origin(
    var_name: str,
    var_dims: Sequence[str],
    var_shape: Sequence[int],
    region_bounds: Mapping[str, tuple[int, int]],
    norm_group: str,
) -> list[int]:
    from .compat import _qualify_path

    scopes = (*reversed(_group_ancestors_and_self(norm_group)), "/")
    base_origin: list[int] = []
    for ax, dn in enumerate(var_dims):
        bounds = region_bounds.get(dn)
        if bounds is None:
            for scope in scopes:
                cand = _qualify_path(scope, dn)
                bounds = region_bounds.get(cand)
                if bounds is None:
                    bounds = region_bounds.get(f"/{cand}")
                if bounds is not None:
                    break
        if bounds is not None:
            start, stop = bounds
            if stop - start != int(var_shape[ax]):
                raise ValueError(
                    f"region[{dn!r}] length {stop - start} != variable {var_name!r} shape {var_shape[ax]}"
                )
            base_origin.append(start)
        else:
            base_origin.append(0)
    return base_origin


def _resolve_nc4_scoped_append_dim(
    editor: Any,
    norm_group: str,
    append_dim: str,
    available_var_dims: set[str],
) -> tuple[str, str]:
    """Resolve ``append_dim`` to ``(var_dim_key, qualified_nc4_dim)`` using NetCDF-4 lexical scoping."""
    from .compat import _qualify_path

    if not isinstance(append_dim, str):
        raise TypeError(f"append_dim must be str, got {type(append_dim).__name__}")
    raw = append_dim.strip()
    parts = [p for p in raw.split("/") if p]
    if not parts or any(p in {".", ".."} for p in parts):
        raise ValueError(f"invalid append_dim {append_dim!r}")
    clean = "/".join(parts)

    if raw.startswith("/"):
        qdim = clean
    else:
        existing_dims = set(editor.dimension_names())
        qdim = _qualify_path(norm_group, clean)
        for scope in (*reversed(_group_ancestors_and_self(norm_group)), "/"):
            cand = _qualify_path(scope, clean)
            if cand in existing_dims:
                qdim = cand
                break

    if clean in available_var_dims:
        dim_key = clean
    elif qdim in available_var_dims:
        dim_key = qdim
    elif f"/{qdim}" in available_var_dims:
        dim_key = f"/{qdim}"
    else:
        dim_key = clean.rsplit("/", 1)[-1]
    return dim_key, qdim


def _validate_nc4_string_append_vars(
    editor: Any,
    norm_group: str,
    qdim: str,
    dim_key: str,
    string_items: Sequence[Mapping[str, Any]],
) -> int:
    """Validate ``NC_STRING`` variables against ``qdim`` and return the pre-append dimension length."""
    from .compat import _qualify_path

    if not string_items:
        return 0
    editor.append_along_dim(qdim, 0, [])
    base_dim_len = int(editor.dimension_size(qdim))
    for item in string_items:
        qname = _qualify_path(norm_group, item["name"])
        actual_dtype = editor.variable_dtype_spec(qname)
        if actual_dtype != "string":
            raise TypeError(f"variable {qname!r} has on-disk dtype {actual_dtype!r}, expected 'string'")
        actual_dims = editor.variable_dimensions(qname)
        actual_shape = editor.variable_shape(qname)
        ax = item["dims"].index(dim_key)
        item_shape = [int(s) for s in item["shape"]]
        if (
            len(actual_dims) != len(item_shape)
            or len(actual_shape) != len(item_shape)
            or actual_dims[ax] != qdim
        ):
            raise ValueError(f"invalid definition: variable {qname!r} does not span dimension {qdim!r}")
        for i, expected_extent in enumerate(actual_shape):
            if i != ax and item_shape[i] != int(expected_extent):
                raise ValueError(
                    f"variable {qname!r} shape {tuple(item_shape)} does not match existing non-append "
                    f"extent {int(expected_extent)} on axis {i} ({actual_dims[i]!r})"
                )
    return base_dim_len


def _apply_nc4_editor_group_and_dims(
    editor: Any,
    norm_group: str,
    dims_items: Iterable[tuple[str, int]],
    global_attrs: Mapping[str, Any],
    unlim_set: set[str],
) -> None:
    from .compat import _attr_value_and_tag, _qualify_path

    if norm_group != "/":
        editor.create_group(norm_group)
    for ak, av in global_attrs.items():
        if str(ak) == "_NCProperties":
            continue
        atag, aval = _attr_value_and_tag(av)
        editor.set_attribute(norm_group, str(ak), aval, atag)
    existing_dims = set(editor.dimension_names())
    for dn, dsz in dims_items:
        qdn = _qualify_path(norm_group, dn)
        if qdn not in existing_dims:
            editor.add_dimension(qdn, int(dsz), dn in unlim_set)
            existing_dims.add(qdn)


def _append_via_nc4_editor(
    path_str: str,
    dims_out: list[tuple[str, int]],
    vars_out: list[dict[str, Any]],
    global_attrs: Mapping[str, Any],
    *,
    group: str | None = None,
    unlimited_dims: Sequence[str] | None = None,
    append_dim: str | None = None,
    region: Mapping[str, slice] | None = None,
) -> dict[str, Any]:
    from ._netcdfrust_rs import Nc4Editor
    from .compat import _qualify_path, _var_attr_tuples

    norm_group = _normalize_target_group(group)
    has_nc_string = any(v["dtype"] == "string" for v in vars_out)
    has_nc_enum = any(_is_enum_dtype_spec(v["dtype"]) for v in vars_out)
    _validate_existing_append_target(
        path_str,
        group=group,
        norm_group=norm_group,
        has_nc_string=has_nc_string,
        has_nc_enum=has_nc_enum,
    )
    region_bounds = _normalize_region(region)
    unlim_set = set(unlimited_dims or ())
    windows = 0
    appended_count = 0
    resolved_append_dim: str | None = None
    editor = Nc4Editor.open(path_str)
    try:
        if region_bounds is not None:
            for vs in vars_out:
                if vs["packing"] is not None:
                    raise ValueError(f"CF packing is not supported during region update for {vs['name']!r}")
                qname = _qualify_path(norm_group, vs["name"])
                base_origin = _resolve_region_origin(
                    vs["name"], vs["dims"], vs["shape"], region_bounds, norm_group
                )
                dp = vs.get("deflate_profile")
                if dp is not None:
                    editor.set_variable_deflate_profile(qname, dp)
                sh = [int(s) for s in vs["shape"]]
                if vs["dtype"] == "string":
                    editor.write_vlen_region(qname, "string", base_origin, sh, vs["data"])
                else:
                    editor.write_region(qname, vs["dtype"], base_origin, sh, bytes(vs["data"]))
                windows += 1
        elif append_dim is not None:
            dim_key, qdim = _resolve_nc4_scoped_append_dim(
                editor,
                norm_group,
                append_dim,
                {d for vs in vars_out for d in vs["dims"]},
            )
            resolved_append_dim = qdim
            app_vars = [vs for vs in vars_out if dim_key in vs["dims"]]
            if not app_vars:
                raise ValueError(f"no input variable spans append_dim {append_dim!r}")
            for vs in app_vars:
                if vs["packing"] is not None:
                    raise ValueError(
                        f"CF packing is not supported during append_dim update for {vs['name']!r}"
                    )
            total_len = int(app_vars[0]["shape"][app_vars[0]["dims"].index(dim_key)])
            for vs in app_vars[1:]:
                ilen = int(vs["shape"][vs["dims"].index(dim_key)])
                if ilen != total_len:
                    raise ValueError(
                        f"variable {vs['name']!r} append length {ilen} does not match {total_len}"
                    )
            string_vars = [vs for vs in app_vars if vs["dtype"] == "string"]
            non_str_vars = [vs for vs in app_vars if vs["dtype"] != "string"]
            base_dim_len = _validate_nc4_string_append_vars(editor, norm_group, qdim, dim_key, string_vars)
            entries: list[tuple[str, str, Any]] = []
            for vs in non_str_vars:
                qname = _qualify_path(norm_group, vs["name"])
                dp = vs.get("deflate_profile")
                if dp is not None:
                    editor.set_variable_deflate_profile(qname, dp)
                entries.append((qname, vs["dtype"], bytes(vs["data"])))
            if entries:
                editor.append_along_dim(qdim, total_len, entries)
                windows += len(entries)
            for vs in string_vars:
                qname = _qualify_path(norm_group, vs["name"])
                ax = vs["dims"].index(dim_key)
                orig = [base_dim_len if i == ax else 0 for i in range(len(vs["shape"]))]
                sh = [int(s) for s in vs["shape"]]
                editor.write_vlen_region(qname, "string", orig, sh, vs["data"])
                windows += 1
            appended_count = total_len
        else:
            np = importlib.import_module("numpy")
            _apply_nc4_editor_group_and_dims(editor, norm_group, dims_out, global_attrs, unlim_set)
            for dt_path, dt_spec in _collect_committed_enum_types(vars_out, norm_group):
                editor.commit_datatype(dt_path, dt_spec)
            for raw_vs in vars_out:
                vs = _pack_var_in_python(raw_vs, np)
                qname = _qualify_path(norm_group, vs["name"])
                qdims = [_qualify_path(norm_group, d) for d in vs["dims"]]
                attrs_t = _var_attr_tuples(vs["attrs"], vs["dtype"], vs["fill_value_le"])
                q_enum_path = (
                    _qualify_path(norm_group, str(vs["enum_name"]))
                    if vs.get("enum_name") and _is_enum_dtype_spec(vs.get("dtype"))
                    else None
                )
                if vs["dtype"] == "string":
                    _add_nc4_editor_variable(
                        editor,
                        qname,
                        qdims,
                        "string",
                        vs,
                        fill_value_le=vs["fill_value_le"],
                        attrs=attrs_t,
                        default_chunks_shape=vs["shape"],
                    )
                    sh = [int(s) for s in vs["shape"]]
                    editor.write_vlen_region(qname, "string", [0] * len(sh), sh, vs["data"])
                else:
                    _add_nc4_editor_variable(
                        editor,
                        qname,
                        qdims,
                        vs["dtype"],
                        vs,
                        raw_le_bytes=bytes(vs["data"]),
                        fill_value_le=vs["fill_value_le"],
                        attrs=attrs_t,
                        default_chunks_shape=vs["shape"],
                        committed_datatype=q_enum_path,
                    )
                windows += 1
    finally:
        editor.close()
    return {
        "output_path": path_str,
        "format": "NETCDF4",
        "windows_written": windows,
        "file_space_page_size": None,
        "appended_dim": resolved_append_dim,
        "appended_count": appended_count,
    }


def _execute_streaming_append(
    obj: Any,
    path_str: str,
    *,
    format: str,
    group: str | None = None,
    encoding: Mapping[str, Mapping[str, Any]] | None,
    unlimited_dims: Sequence[str] | None,
    append_dim: str | None,
    region: Mapping[str, slice] | None,
    max_mem_bytes: int | None,
) -> dict[str, Any]:
    from ._netcdfrust_rs import Nc4Editor
    from .compat import _qualify_path, _var_attr_tuples

    norm_group = _normalize_target_group(group)
    if _detect_classic_magic(path_str):
        if norm_group != "/":
            raise ValueError(
                f"subgroups (group={group!r}) require format='NETCDF4', got NetCDF-3 Classic/CDF-5"
            )
        raise ValueError(
            "incremental mode='a' / append_dim in to_netcdf requires NetCDF-4 format, got NetCDF-3 Classic/CDF-5"
        )
    _validate_existing_append_target(path_str, group=group, norm_group=norm_group)
    np = importlib.import_module("numpy")
    dims_map, gattrs, prepared, unlim_list = _prepare_streaming_var_specs(
        obj,
        encoding,
        format=format,
        profile=None,
        unlimited_dims=unlimited_dims,
        max_mem_bytes=max_mem_bytes,
        np_mod=np,
    )
    has_nc_string = any(item["dtype"] == "string" for item in prepared)
    has_nc_enum = any(_is_enum_dtype_spec(item["dtype"]) for item in prepared)
    if has_nc_string or has_nc_enum:
        _validate_existing_append_target(
            path_str,
            group=group,
            norm_group=norm_group,
            has_nc_string=has_nc_string,
            has_nc_enum=has_nc_enum,
        )
    region_bounds = _normalize_region(region)
    windows = 0
    appended_count = 0
    resolved_append_dim: str | None = None
    editor = Nc4Editor.open(path_str)
    try:
        if region_bounds is not None:
            for item in prepared:
                if item["enc"]["packing"] is not None:
                    raise ValueError(f"CF packing is not supported during region update for {item['name']!r}")
                qname = _qualify_path(norm_group, item["name"])
                base_origin = _resolve_region_origin(
                    item["name"], item["dims"], item["shape"], region_bounds, norm_group
                )

                if item["enc"].get("deflate_profile") is not None:
                    editor.set_variable_deflate_profile(qname, item["enc"]["deflate_profile"])

                def _emit_reg(
                    vn: str,
                    orig: list[int],
                    sh: list[int],
                    dtag: str,
                    pl: Any,
                    _qn: str = qname,
                    _bo: list[int] = base_origin,
                ) -> None:
                    nonlocal windows
                    full_orig = [bo + o for bo, o in zip(_bo, orig, strict=True)]
                    _editor_write_slab(editor, _qn, full_orig, sh, dtag, pl)
                    windows += 1

                _stream_prepared_var_slabs(item, _emit_reg, np, max_mem_bytes)
        elif append_dim is not None:
            dim_key, qdim = _resolve_nc4_scoped_append_dim(
                editor,
                norm_group,
                append_dim,
                {d for item in prepared for d in item["dims"]},
            )
            resolved_append_dim = qdim
            app_items = [item for item in prepared if dim_key in item["dims"]]
            if not app_items:
                raise ValueError(f"no input variable spans append_dim {append_dim!r}")
            for item in app_items:
                if item["enc"]["packing"] is not None:
                    raise ValueError(
                        f"CF packing is not supported during append_dim update for {item['name']!r}"
                    )
                if item["is_iter"]:
                    raise ValueError("append_dim streaming requires indexable/Dask arrays")
            total_len = int(app_items[0]["shape"][app_items[0]["dims"].index(dim_key)])
            for item in app_items[1:]:
                ilen = int(item["shape"][item["dims"].index(dim_key)])
                if ilen != total_len:
                    raise ValueError(
                        f"variable {item['name']!r} append length {ilen} does not match {total_len}"
                    )
            target_bytes, hard_cap_bytes = _resolve_streaming_budget_bytes(max_mem_bytes)
            per_step_bytes = sum(
                max(1, math.prod(s for ax, s in enumerate(it["shape"]) if it["dims"][ax] != dim_key))
                * (
                    16
                    if it["src_dtype_tag"] == "string"
                    else max(1, int(np.dtype(it["src_dtype_tag"]).itemsize))
                )
                for it in app_items
            )
            step = max(1, target_bytes // max(1, per_step_bytes))
            if step * per_step_bytes > hard_cap_bytes:
                step = max(1, hard_cap_bytes // max(1, per_step_bytes))
            string_items = [it for it in app_items if it["dtype"] == "string"]
            non_str_items = [it for it in app_items if it["dtype"] != "string"]
            base_dim_len = _validate_nc4_string_append_vars(editor, norm_group, qdim, dim_key, string_items)
            for item in non_str_items:
                dp = item["enc"].get("deflate_profile")
                if dp is not None:
                    editor.set_variable_deflate_profile(_qualify_path(norm_group, item["name"]), dp)
            pos = 0
            while pos < total_len:
                cnt = min(step, total_len - pos)
                entries: list[tuple[str, Any, Any]] = []
                keep_refs: list[Any] = []
                for item in non_str_items:
                    ax = item["dims"].index(dim_key)
                    src_ndim = len(item["shape"]) - (1 if item["fixed_s1_strlen"] is not None else 0)
                    sel = tuple(slice(pos, pos + cnt) if i == ax else slice(None) for i in range(src_ndim))
                    raw_slab = item["data_obj"][sel].compute() if item["is_dask"] else item["data_obj"][sel]
                    payload, out_tag, arr_ref = _slab_array_to_le_bytes(
                        raw_slab,
                        np,
                        fill_override=item["fill_override"],
                        bool_target=item["bool_target"],
                        cast_le_dtype=item["cast_le_dtype"],
                        nan_fill_for_int_cast=item["nan_fill_for_int_cast"],
                        fixed_s1_strlen=item["fixed_s1_strlen"],
                    )
                    keep_refs.append(arr_ref)
                    dtype_spec = item["dtype"] if _is_enum_dtype_spec(item["dtype"]) else out_tag
                    entries.append((_qualify_path(norm_group, item["name"]), dtype_spec, payload))
                if entries:
                    editor.append_along_dim(qdim, cnt, entries)
                    windows += len(entries)
                del entries, keep_refs
                for item in string_items:
                    ax = item["dims"].index(dim_key)
                    sel = tuple(
                        slice(pos, pos + cnt) if i == ax else slice(None) for i in range(len(item["shape"]))
                    )
                    raw_slab = item["data_obj"][sel].compute() if item["is_dask"] else item["data_obj"][sel]
                    orig = [base_dim_len + pos if i == ax else 0 for i in range(len(item["shape"]))]
                    sh = [cnt if i == ax else int(s) for i, s in enumerate(item["shape"])]
                    editor.write_vlen_region(
                        _qualify_path(norm_group, item["name"]),
                        "string",
                        orig,
                        sh,
                        _flatten_string_payload(raw_slab, np),
                    )
                    windows += 1
                    del raw_slab
                appended_count += cnt
                pos += cnt
        else:
            _apply_nc4_editor_group_and_dims(editor, norm_group, dims_map.items(), gattrs, set(unlim_list))
            for dt_path, dt_spec in _collect_committed_enum_types(prepared, norm_group):
                editor.commit_datatype(dt_path, dt_spec)
            for item in prepared:
                enc = item["enc"]
                if enc["packing"] is not None:
                    raise ValueError(
                        f"CF packing is not supported when appending streaming variable {item['name']!r}"
                    )
                qname = _qualify_path(norm_group, item["name"])
                qdims = [_qualify_path(norm_group, d) for d in item["dims"]]
                attrs_t = _var_attr_tuples(item["attrs"], item["dtype"], enc["fill_value_le"])
                q_enum_path = (
                    _qualify_path(norm_group, str(item["enum_name"]))
                    if item.get("enum_name") and _is_enum_dtype_spec(item.get("dtype"))
                    else None
                )
                _add_nc4_editor_variable(
                    editor,
                    qname,
                    qdims,
                    item["dtype"],
                    enc,
                    fill_value_le=enc["fill_value_le"],
                    attrs=attrs_t,
                    default_chunks_shape=item["shape"],
                    stream_source=item["data_obj"],
                    max_mem_bytes=max_mem_bytes,
                    auto_chunk=True,
                    committed_datatype=q_enum_path,
                )

                def _emit_new(
                    vn: str,
                    orig: list[int],
                    sh: list[int],
                    dtag: str,
                    pl: Any,
                    _qn: str = qname,
                ) -> None:
                    nonlocal windows
                    _editor_write_slab(editor, _qn, orig, sh, dtag, pl)
                    windows += 1

                _stream_prepared_var_slabs(item, _emit_new, np, max_mem_bytes)
    finally:
        editor.close()
    return {
        "output_path": path_str,
        "format": "NETCDF4",
        "windows_written": windows,
        "file_space_page_size": None,
        "appended_dim": resolved_append_dim,
        "appended_count": appended_count,
    }


def _execute_write_to_disk(
    obj: Any,
    path_str: str,
    *,
    mode_norm: str,
    eff_format: str,
    eff_profile: str | None,
    eff_verify: bool,
    group: str | None,
    norm_group: str,
    encoding: Mapping[str, Mapping[str, Any]] | None,
    unlimited_dims: Sequence[str] | None,
    append_dim: str | None,
    region: Mapping[str, slice] | None,
    cloud_optimized: bool,
    file_space_page_size: int | None,
    max_mem_bytes: int | None,
    atomic: bool,
    append_history: bool | str | None,
) -> dict[str, Any]:
    from ._netcdfrust_rs import write_netcdf_dataset

    if mode_norm in {"a", "append"}:
        _validate_existing_append_target(path_str, group=group, norm_group=norm_group)
        if _detect_classic_magic(path_str):
            eff_format = "NETCDF3_CLASSIC"

    is_exclusive = mode_norm == "x"
    if _has_streaming_inputs(obj):
        if mode_norm in {"a", "append"}:
            if not os.path.exists(path_str) and region is None:
                if append_dim is not None:
                    unlimited_dims = sorted({*(unlimited_dims or ()), append_dim})
                    append_dim = None
                return _execute_streaming_write(
                    obj,
                    path_str,
                    format=eff_format,
                    group=norm_group,
                    encoding=encoding,
                    unlimited_dims=unlimited_dims,
                    cloud_optimized=cloud_optimized,
                    file_space_page_size=file_space_page_size,
                    max_mem_bytes=max_mem_bytes,
                    atomic=atomic,
                    append_history=append_history,
                    profile=eff_profile,
                    verify_on_close=eff_verify,
                )
            return _execute_streaming_append(
                obj,
                path_str,
                format=eff_format,
                group=norm_group,
                encoding=encoding,
                unlimited_dims=unlimited_dims,
                append_dim=append_dim,
                region=region,
                max_mem_bytes=max_mem_bytes,
            )
        return _execute_streaming_write(
            obj,
            path_str,
            format=eff_format,
            group=norm_group,
            encoding=encoding,
            unlimited_dims=unlimited_dims,
            cloud_optimized=cloud_optimized,
            file_space_page_size=file_space_page_size,
            max_mem_bytes=max_mem_bytes,
            atomic=atomic,
            exclusive=is_exclusive,
            append_history=append_history,
            profile=eff_profile,
            verify_on_close=eff_verify,
        )

    dims_out, vars_out, global_attrs = _collect_dataset_payload(
        obj, encoding, format=eff_format, profile=eff_profile
    )
    history_entry = _resolve_append_history(append_history, "netcdfrust.to_netcdf")
    if history_entry is not None:
        _prepend_history_attr(global_attrs, history_entry)
    unlim = _resolve_unlimited_dims(obj, unlimited_dims)

    has_nc_string = any(v["dtype"] == "string" for v in vars_out)
    has_nc_enum = any(_is_enum_dtype_spec(v["dtype"]) for v in vars_out)
    is_append = mode_norm in {"a", "append"}
    if is_append:
        _validate_existing_append_target(
            path_str,
            group=group,
            norm_group=norm_group,
            has_nc_string=has_nc_string,
            has_nc_enum=has_nc_enum,
        )
        if _detect_classic_magic(path_str):
            return _append_classic_dataset(path_str, vars_out, append_dim=append_dim, region=region)
        if not os.path.exists(path_str) and region is None:
            if (
                eff_format.strip().upper() in _CLASSIC_ALL_FORMATS
                or has_nc_string
                or has_nc_enum
                or norm_group != "/"
            ):
                is_append = False
                if append_dim is not None:
                    unlim = sorted({*(unlim or ()), append_dim})
                    append_dim = None

    if is_append and (has_nc_string or has_nc_enum or norm_group != "/"):
        if eff_verify:
            raise ValueError("incremental mode='a' is not supported with verify_on_close=True in to_netcdf")
        return _append_via_nc4_editor(
            path_str,
            dims_out,
            vars_out,
            global_attrs,
            group=norm_group,
            unlimited_dims=unlim,
            append_dim=append_dim,
            region=region,
        )

    use_compat_spec = (
        has_nc_string or has_nc_enum or norm_group != "/" or eff_profile is not None or eff_verify
    )
    if use_compat_spec:
        if is_append:
            raise ValueError(
                "incremental mode='a' is not supported for profiled or verify_on_close writes in to_netcdf"
            )
        rep = _write_via_compat_spec(
            dims_out,
            vars_out,
            global_attrs,
            format=eff_format,
            group=norm_group,
            unlimited_dims=unlim,
            path=path_str,
            profile=eff_profile,
            verify_on_close=eff_verify,
            atomic=atomic,
            exclusive=is_exclusive,
            cloud_optimized=cloud_optimized,
            file_space_page_size=file_space_page_size,
            require_nc4_for_strings=has_nc_string,
        )
        assert isinstance(rep, dict)
        return rep

    region_bounds = _normalize_region(region)
    return write_netcdf_dataset(
        path_str,
        dims_out,
        vars_out,
        mode="x" if is_exclusive else ("a" if is_append else "w"),
        format=eff_format,
        unlimited_dims=unlim,
        append_dim=append_dim,
        region=region_bounds,
        global_attrs=global_attrs or None,
        cloud_optimized=cloud_optimized,
        file_space_page_size=file_space_page_size,
        max_mem_bytes=max_mem_bytes,
        atomic=atomic,
    )


def _execute_write_in_memory(
    obj: Any,
    *,
    stream: Any | None,
    eff_format: str,
    eff_profile: str | None,
    eff_verify: bool,
    norm_group: str,
    encoding: Mapping[str, Mapping[str, Any]] | None,
    unlimited_dims: Sequence[str] | None,
    cloud_optimized: bool,
    file_space_page_size: int | None,
    atomic: bool = True,
    append_history: bool | str | None = None,
) -> bytes | dict[str, Any]:
    from ._netcdfrust_rs import write_netcdf_bytes

    dims_out, vars_out, global_attrs = _collect_dataset_payload(
        obj, encoding, format=eff_format, profile=eff_profile
    )
    history_entry = _resolve_append_history(append_history, "netcdfrust.to_netcdf")
    if history_entry is not None:
        _prepend_history_attr(global_attrs, history_entry)
    unlim = _resolve_unlimited_dims(obj, unlimited_dims)
    has_nc_string = any(v["dtype"] == "string" for v in vars_out)
    has_nc_enum = any(_is_enum_dtype_spec(v["dtype"]) for v in vars_out)
    use_compat_spec = (
        has_nc_string or has_nc_enum or norm_group != "/" or eff_profile is not None or eff_verify
    )
    if use_compat_spec:
        return _write_via_compat_spec(
            dims_out,
            vars_out,
            global_attrs,
            format=eff_format,
            group=norm_group,
            unlimited_dims=unlim,
            path=None,
            stream=stream,
            profile=eff_profile,
            verify_on_close=eff_verify,
            atomic=atomic,
            cloud_optimized=cloud_optimized,
            file_space_page_size=file_space_page_size,
            require_nc4_for_strings=has_nc_string,
        )
    actual_fmt, payload = write_netcdf_bytes(
        dims_out,
        vars_out,
        format=eff_format,
        unlimited_dims=unlim,
        global_attrs=global_attrs or None,
        cloud_optimized=cloud_optimized,
        file_space_page_size=file_space_page_size,
    )
    if stream is not None:
        stream.write(payload)
        return {"bytes_written": len(payload), "format": actual_fmt}
    return payload


def _execute_write(
    obj: Any,
    path: Any,
    *,
    mode: str,
    format: str | None,
    group: str | None = None,
    encoding: Mapping[str, Mapping[str, Any]] | None,
    unlimited_dims: Sequence[str] | None,
    append_dim: str | None,
    region: Mapping[str, slice] | None,
    cloud_optimized: bool,
    file_space_page_size: int | None,
    max_mem_bytes: int | None,
    atomic: bool,
    append_history: bool | str | None = None,
    profile: str | None = None,
    verify_on_close: bool | None = None,
) -> bytes | dict[str, Any]:
    norm_group = _normalize_target_group(group)
    eff_profile, eff_format, eff_verify = _resolve_write_profile(
        profile,
        format,
        verify_on_close,
        cloud_optimized=cloud_optimized,
        file_space_page_size=file_space_page_size,
        mode=mode,
    )
    _validate_group_format(norm_group, group, eff_format, eff_profile=eff_profile)

    is_bytes = path is None
    is_stream = not is_bytes and _is_writable_stream(path)
    if is_bytes or is_stream:
        return _execute_write_in_memory(
            obj,
            stream=path if is_stream else None,
            eff_format=eff_format,
            eff_profile=eff_profile,
            eff_verify=eff_verify,
            norm_group=norm_group,
            encoding=encoding,
            unlimited_dims=unlimited_dims,
            cloud_optimized=cloud_optimized,
            file_space_page_size=file_space_page_size,
            atomic=atomic,
            append_history=append_history,
        )

    path_str = os.fspath(path)
    mode_norm = mode.strip().lower()
    disk_kwargs: dict[str, Any] = {
        "eff_format": eff_format,
        "eff_profile": eff_profile,
        "eff_verify": eff_verify,
        "group": group,
        "norm_group": norm_group,
        "encoding": encoding,
        "unlimited_dims": unlimited_dims,
        "append_dim": append_dim,
        "region": region,
        "cloud_optimized": cloud_optimized,
        "file_space_page_size": file_space_page_size,
        "max_mem_bytes": max_mem_bytes,
        "append_history": append_history,
    }
    if mode_norm == "x":
        if atomic:
            rep = _write_exclusive_path(
                path_str,
                atomic=True,
                write_fn=lambda target: _execute_write_to_disk(
                    obj, target, mode_norm="w", atomic=False, **disk_kwargs
                ),
            )
            rep["output_path"] = path_str
            return rep
        return _execute_write_to_disk(obj, path_str, mode_norm="x", atomic=False, **disk_kwargs)

    return _execute_write_to_disk(obj, path_str, mode_norm=mode_norm, atomic=atomic, **disk_kwargs)


def to_bytes(
    obj: Any,
    *,
    format: str | None = None,
    group: str | None = None,
    encoding: Mapping[str, Mapping[str, Any]] | None = None,
    unlimited_dims: Sequence[str] | None = None,
    cloud_optimized: bool = False,
    file_space_page_size: int | None = None,
    profile: str | None = None,
    verify_on_close: bool | None = None,
) -> bytes:
    """Serialize a dataset directly to NetCDF bytes with zero temporary disk writes."""
    norm_group = _normalize_target_group(group)
    eff_profile, eff_format, eff_verify = _resolve_write_profile(
        profile,
        format,
        verify_on_close,
        cloud_optimized=cloud_optimized,
        file_space_page_size=file_space_page_size,
    )
    _validate_group_format(norm_group, group, eff_format, eff_profile=eff_profile)
    payload = _execute_write_in_memory(
        obj,
        stream=None,
        eff_format=eff_format,
        eff_profile=eff_profile,
        eff_verify=eff_verify,
        norm_group=norm_group,
        encoding=encoding,
        unlimited_dims=unlimited_dims,
        cloud_optimized=cloud_optimized,
        file_space_page_size=file_space_page_size,
    )
    assert isinstance(payload, bytes)
    return payload


def to_netcdf(
    obj: Any,
    path: str | os.PathLike[str] | Any | None = None,
    *,
    mode: str = "w",
    format: str | None = None,
    group: str | None = None,
    encoding: Mapping[str, Mapping[str, Any]] | None = None,
    unlimited_dims: Sequence[str] | Mapping[str, Iterable[str]] | None = None,
    append_dim: str | None = None,
    region: Mapping[str, slice] | None = None,
    cloud_optimized: bool = False,
    file_space_page_size: int | None = None,
    max_mem_bytes: int | None = None,
    atomic: bool = True,
    compute: bool = True,
    append_history: bool | str | None = None,
    profile: str | None = None,
    verify_on_close: bool | None = None,
    write_inherited_coords: bool = False,
) -> Any:
    """Write or incrementally update a NetCDF file, binary stream, or in-memory bytes via the pure-Rust engine.

    Supports hierarchical ``xarray.DataTree`` objects (delegating to
    ``datatree_to_netcdf`` with ``write_inherited_coords`` and ``compute=False``),
    exclusive creation (``mode="x"``), named NetCDF-4 subgroups
    (``group="/sub/path"``), in-memory ``bytes`` output (``path=None``),
    atomic temp-file writes (``atomic=True``), in-memory ``BytesIO`` targets
    with zero temporary disk writes, deferred ``dask.delayed.Delayed`` execution
    (``compute=False``), cloud-optimized paged layout (``cloud_optimized=True`` /
    ``file_space_page_size=...``), planner-governed streaming writes
    (``max_mem_bytes=...``), CF linear integer packing via ``encoding=``,
    DEFLATE effort profiles via per-variable ``encoding[var]["deflate_profile"]``
    (``"balanced"`` [default], ``"fast"``, or ``"compact"``; defaults ``complevel=4`` when
    unspecified while preserving user-specified HDF5 ``complevel`` metadata),
    strict archival conformance (``profile="archival_nc4_classic"``,
    ``verify_on_close=True``), and incremental ``append_dim`` / ``region`` updates
    on existing NetCDF-4 files (including variable-length ``NC_STRING`` variables
    and named subgroups).
    """
    mode_norm = mode.strip().lower()
    if mode_norm not in {"w", "write", "overwrite", "x", "a", "append"}:
        raise ValueError(f"unsupported write mode {mode!r}; expected 'w', 'x', or 'a'")
    if _is_datatree_obj(obj):
        flat_only_args: list[str] = []
        if append_dim is not None:
            flat_only_args.append("append_dim")
        if region is not None:
            flat_only_args.append("region")
        if cloud_optimized:
            flat_only_args.append("cloud_optimized")
        if file_space_page_size is not None:
            flat_only_args.append("file_space_page_size")
        if profile is not None:
            flat_only_args.append("profile")
        if verify_on_close is not None:
            flat_only_args.append("verify_on_close")
        if flat_only_args:
            joined = ", ".join(repr(arg) for arg in flat_only_args)
            raise ValueError(
                f"to_netcdf() does not support flat-only argument(s) {joined} for DataTree objects"
            )
        dt_mode = "w" if mode_norm in {"w", "write", "overwrite"} else ("x" if mode_norm == "x" else "a")
        if path is None and dt_mode == "a":
            raise ValueError("writing to in-memory bytes (path=None) requires mode='w' or 'x'")
        if path is not None and _is_writable_stream(path) and dt_mode == "a":
            raise ValueError("writing to a binary stream requires mode='w'")
        from .mfdatatree import datatree_to_netcdf

        return datatree_to_netcdf(
            obj,
            path,
            mode=dt_mode,
            format="NETCDF4" if format is None else format,
            encoding=encoding,
            unlimited_dims=unlimited_dims,
            group=group,
            max_mem_bytes=max_mem_bytes,
            atomic=atomic,
            append_history=append_history,
            write_inherited_coords=write_inherited_coords,
            compute=compute,
        )
    if write_inherited_coords:
        raise ValueError("write_inherited_coords=True is only supported for DataTree objects")
    is_write = mode_norm in {"w", "write", "overwrite", "x"}
    if append_dim is not None and region is not None:
        raise ValueError("append_dim and region are mutually exclusive")
    if is_write and (append_dim is not None or region is not None):
        raise ValueError("append_dim and region require mode='a'")
    if path is None:
        if not is_write:
            raise ValueError("writing to in-memory bytes (path=None) requires mode='w' or 'x'")
        if append_dim is not None or region is not None:
            raise ValueError("append_dim and region are not supported when path=None")
        if max_mem_bytes is not None:
            raise ValueError("max_mem_bytes is not supported when path=None")
    elif _is_writable_stream(path):
        if not is_write:
            raise ValueError("writing to a binary stream requires mode='w'")
        if append_dim is not None or region is not None:
            raise ValueError("append_dim and region are not supported for binary streams")
        if max_mem_bytes is not None:
            raise ValueError("max_mem_bytes is not supported for in-memory binary streams")

    kwargs: dict[str, Any] = {
        "mode": mode,
        "format": format,
        "group": group,
        "encoding": encoding,
        "unlimited_dims": unlimited_dims,
        "append_dim": append_dim,
        "region": region,
        "cloud_optimized": cloud_optimized,
        "file_space_page_size": file_space_page_size,
        "max_mem_bytes": max_mem_bytes,
        "atomic": atomic,
        "append_history": append_history,
        "profile": profile,
        "verify_on_close": verify_on_close,
    }
    if not compute:
        dask_mod = importlib.import_module("dask")
        return dask_mod.delayed(_execute_write)(obj, path, **kwargs)
    return _execute_write(obj, path, **kwargs)
