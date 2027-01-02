"""Pure-Rust ``h5netcdf``-compatible adapter over ``netcdf-rust``.

Provides the modern ``h5netcdf`` API (``File``, ``Group``, ``Variable``,
``Dimension``, ``Dimensions``, ``Attributes``, ``CompatibilityError``) and
``legacyapi`` backed by pure-Rust ``NcFileHandle``, ``Nc4Editor``, and
``write_nc_dataset_spec`` with zero ``libhdf5`` or C dependencies.
"""

from __future__ import annotations

import importlib as _importlib
import math
import os
import sys
import types
from collections.abc import Iterator, Mapping, MutableMapping, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np  # noqa: TID251
else:
    np = _importlib.import_module("numpy")

from . import compat as _compat
from .compat_h5py import (
    _BOOL_ENUM_SPEC,
    _detect_hdf5_userblock_size,
    _resolve_locking_mode,
    _validate_userblock_size,
    check_string_dtype,
)
from .dataset import encode_vlen_strings_as_bytes

_VALID_FILE_MODES = frozenset({"r", "r+", "w", "w-", "x", "a"})
_SUPPORTED_DRIVERS = frozenset({"sec2", "core"})
_LEVEL_CODECS = frozenset({"gzip", "zlib", "deflate", "zstd", "bzip2", "bitshuffle_zstd"})


def _compression_takes_level(name: str) -> bool:
    norm = name.strip().lower()
    return norm in _LEVEL_CODECS or norm.startswith("blosc")


_COMPAT_DATASET_KWARGS = frozenset(
    {
        "diskless",
        "persist",
        "memory",
        "mkdir_parents",
        "filter_registry",
        "chunk_cache_bytes",
        "chunk_cache_slots",
        "lossy_metadata",
        "security",
        "append_history",
    }
)
_BOOL_ENUM_MEMBERS: dict[str, int] = dict(_BOOL_ENUM_SPEC["members"])
_COMPLEX_FIELD_PAIRS: tuple[tuple[str, str], ...] = (
    ("r", "i"),
    ("real", "imag"),
    ("re", "im"),
)


class CompatibilityError(Exception):
    """Raised when a feature is not valid NetCDF-4 and ``invalid_netcdf=False``."""


def _invalid_netcdf_feature(feature: str, allow: bool) -> None:
    if not allow:
        raise CompatibilityError(
            f"{feature} are not a supported NetCDF feature, and are not allowed by "
            "h5netcdf unless invalid_netcdf=True."
        )


def _is_bool_enum_udt(udt_info: Mapping[str, Any] | None) -> bool:
    if not isinstance(udt_info, Mapping) or udt_info.get("kind") != "enum":
        return False
    members = udt_info.get("members")
    if isinstance(members, Mapping):
        return {str(k).upper(): int(v) for k, v in members.items()} == _BOOL_ENUM_MEMBERS
    return False


def _complex_dtype_from_udt(udt_info: Mapping[str, Any] | None) -> np.dtype[Any] | None:
    if not isinstance(udt_info, Mapping):
        return None
    ckind = udt_info.get("complex_kind")
    if ckind == "c64":
        return np.dtype(np.complex64)
    if ckind == "c128":
        return np.dtype(np.complex128)
    return None


def _is_vlen_string_var(var: _compat.Variable) -> bool:
    if getattr(var, "_dtype_tag", None) in {"str", "string"}:
        return True
    udt = getattr(var, "_udt_info", None)
    return isinstance(udt, Mapping) and udt.get("kind") == "string"


def _decode_bytes_to_strings(value: Any) -> Any:
    if isinstance(value, (bytes, bytearray, np.bytes_)):
        return bytes(value).decode("utf-8")
    if isinstance(value, str) or value is None:
        return value
    if isinstance(value, np.ndarray):
        if value.dtype.kind == "S":
            if value.ndim == 0:
                return bytes(value.item()).decode("utf-8")
            out_s = np.empty(value.shape, dtype=object)
            out_s.flat = [bytes(v).decode("utf-8") for v in value.flat]
            return out_s
        if value.dtype == object:
            if value.ndim == 0:
                item = value.item()
                if isinstance(item, (bytes, bytearray, np.bytes_)):
                    out0 = np.empty((), dtype=object)
                    out0[()] = bytes(item).decode("utf-8")
                    return out0
                return value
            if any(isinstance(v, (bytes, bytearray, np.bytes_)) for v in value.flat):
                out_nd = np.empty(value.shape, dtype=object)
                out_nd.flat = [
                    bytes(v).decode("utf-8") if isinstance(v, (bytes, bytearray, np.bytes_)) else v
                    for v in value.flat
                ]
                return out_nd
        return value
    if isinstance(value, (list, tuple)):
        decoded = [_decode_bytes_to_strings(v) for v in value]
        return type(value)(decoded)
    return value


def _resolve_complex_field_names(names: Sequence[str]) -> tuple[str, str]:
    lower_map = {str(n).lower(): str(n) for n in names}
    for r_key, i_key in _COMPLEX_FIELD_PAIRS:
        if r_key in lower_map and i_key in lower_map:
            return lower_map[r_key], lower_map[i_key]
    return str(names[0]), str(names[1])


def _mapping_to_complex(elem: Mapping[str, Any]) -> complex:
    r_name, i_name = _resolve_complex_field_names(tuple(str(k) for k in elem.keys()))
    return complex(elem[r_name], elem[i_name])


def _compound_to_complex(value: Any, complex_dtype: np.dtype[Any]) -> Any:
    if isinstance(value, Mapping):
        if len(value) == 2:
            return complex_dtype.type(_mapping_to_complex(value))
        return value
    arr = np.asarray(value)
    if arr.dtype == complex_dtype:
        return arr.item() if np.ndim(value) == 0 else arr
    if arr.dtype.names is not None and len(arr.dtype.names) == 2:
        r_name, i_name = _resolve_complex_field_names(arr.dtype.names)
        real = arr[r_name]
        imag = arr[i_name]
        out = (real + 1j * imag).astype(complex_dtype, copy=False)
        if np.ndim(value) == 0:
            return out.item()
        return out
    if arr.dtype == object:
        if arr.ndim == 0:
            item = arr.item()
            if isinstance(item, Mapping) and len(item) == 2:
                return complex_dtype.type(_mapping_to_complex(item))
            return value
        flat = []
        for elem in arr.flat:
            if isinstance(elem, Mapping) and len(elem) == 2:
                flat.append(_mapping_to_complex(elem))
            else:
                flat.append(elem)
        return np.asarray(flat, dtype=complex_dtype).reshape(arr.shape)
    return value


def _complex_to_structured(value: Any, comp_dtype: np.dtype[Any]) -> np.ndarray:
    arr = np.asarray(value)
    out = np.empty(arr.shape, dtype=comp_dtype)
    out["r"] = np.real(arr)
    out["i"] = np.imag(arr)
    return out


def _is_bool_attr_value(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return True
    if isinstance(value, np.ndarray):
        return value.dtype == np.dtype(np.bool_)
    if isinstance(value, (list, tuple)):
        if any(_is_bool_attr_value(v) for v in value):
            return True
    return False


def _is_complex_attr_value(value: Any) -> bool:
    if isinstance(value, (complex, np.complexfloating)):
        return True
    if isinstance(value, np.ndarray):
        return bool(np.issubdtype(value.dtype, np.complexfloating))
    if isinstance(value, (list, tuple)):
        return any(_is_complex_attr_value(v) for v in value)
    return False


class Attributes(MutableMapping[str, Any]):
    """Mutable mapping view over attributes on a ``File``, ``Group``, or ``Variable``."""

    _repr_title: str = "netcdfrust.compat_h5netcdf.Attributes"

    def __init__(self, target: _compat.Group | _compat.Variable, root: File) -> None:
        self._target = target
        self._root = root

    def _udt_fill_value(self) -> tuple[bool, Any]:
        if not isinstance(self._target, _compat.Variable):
            return False, None
        udt = getattr(self._target, "_udt_info", None)
        is_bool = _is_bool_enum_udt(udt)
        complex_dt = _complex_dtype_from_udt(udt) if self._root._should_auto_complex() else None
        if not is_bool and complex_dt is None:
            return False, None
        cached = getattr(self._target, "_h5nc_udt_fill_cache", None)
        if cached is not None:
            return cached

        raw_bytes: bytes | None = None
        bo = "<"
        spec = getattr(self._target, "_write_spec", None)
        if isinstance(spec, Mapping):
            fv_le = spec.get("fill_value_le")
            if isinstance(fv_le, (bytes, bytearray)):
                raw_bytes = bytes(fv_le)
        else:
            fname = self._root._ds.filepath()
            if fname and os.path.exists(fname):
                from ._netcdfrust_rs import extract_chunk_manifests

                vpath = self._target._full_path()
                try:
                    manifests = extract_chunk_manifests([fname], variables=[vpath], parallel=False)
                except OSError:
                    manifests = []
                if manifests:
                    mf_map = manifests[0][1]
                    entry = mf_map.get(vpath) or mf_map.get(vpath.lstrip("/"))
                    if isinstance(entry, Mapping):
                        fv = entry.get("fill_value")
                        if isinstance(fv, (bytes, bytearray)):
                            raw_bytes = bytes(fv)
                        entry_bo = entry.get("byte_order")
                        if entry_bo in {"<", ">"}:
                            bo = entry_bo

        res: tuple[bool, Any] = (False, None)
        if raw_bytes is not None:
            if is_bool and len(raw_bytes) == 1:
                res = (True, np.bool_(raw_bytes[0] != 0))
            elif complex_dt is not None and len(raw_bytes) == complex_dt.itemsize:
                f_dt = np.dtype(f"{bo}f4" if complex_dt == np.dtype(np.complex64) else f"{bo}f8")
                r_v, i_v = np.frombuffer(raw_bytes, dtype=f_dt)
                res = (True, complex_dt.type(complex(float(r_v), float(i_v))))
        object.__setattr__(self._target, "_h5nc_udt_fill_cache", res)
        return res

    def _all_keys(self) -> list[str]:
        keys = list(self._target.ncattrs())
        if "_FillValue" not in keys and self._udt_fill_value()[0]:
            keys.append("_FillValue")
        return keys

    def __getitem__(self, key: str) -> Any:
        try:
            raw = self._target.getncattr(key)
        except AttributeError as exc:
            if key == "_FillValue":
                has_fv, fv_val = self._udt_fill_value()
                if has_fv:
                    return fv_val
            raise KeyError(key) from exc
        if key == "_FillValue" and isinstance(self._target, _compat.Variable):
            udt = getattr(self._target, "_udt_info", None)
            if _is_bool_enum_udt(udt):
                return np.bool_(bool(raw))
            if self._root._should_auto_complex():
                complex_dt = _complex_dtype_from_udt(udt)
                if complex_dt is not None:
                    return _compound_to_complex(raw, complex_dt)
        return raw

    def __setitem__(self, key: str, value: Any) -> None:
        if _is_bool_attr_value(value):
            _invalid_netcdf_feature("boolean attributes", self._root.invalid_netcdf)
            if isinstance(value, (list, tuple, np.ndarray)):
                value = np.asarray(value, dtype=np.bool_).astype(np.int8)
        elif _is_complex_attr_value(value):
            _invalid_netcdf_feature("complex attributes", self._root.invalid_netcdf)
        self._target.setncattr(key, value)

    def __delitem__(self, key: str) -> None:
        if key not in self._target.ncattrs():
            raise KeyError(key)
        self._target.delncattr(key)
        if key == "_FillValue" and isinstance(self._target, _compat.Variable):
            object.__setattr__(self._target, "_h5nc_udt_fill_cache", (False, None))

    def __iter__(self) -> Iterator[str]:
        return iter(self._all_keys())

    def __len__(self) -> int:
        return len(self._all_keys())

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self._all_keys()

    def _repr_target_label(self) -> str:
        if isinstance(self._target, _compat.Variable):
            return self._target._full_path()
        return str(self._target.path)

    def _repr_parts(self) -> tuple[str, list[tuple[str, Any]]]:
        label = self._repr_target_label()
        rows = [(k, self[k]) for k in self._all_keys()]
        return label, rows

    def __repr__(self) -> str:
        from ._repr import render_closed_text, render_summary_text

        label = self._repr_target_label()
        if not self._root.isopen:
            return render_closed_text(self._repr_title, label)
        _, rows = self._repr_parts()
        return render_summary_text(
            self._repr_title,
            subtitle=label,
            badges=[f"{len(rows)} attrs"],
            table=(f"Attributes ({len(rows)})", ("attribute", "value"), rows, len(rows)),
            empty_note="(empty)",
        )

    def _repr_html_(self) -> str:
        from ._repr import render_closed_html, render_summary_html

        label = self._repr_target_label()
        if not self._root.isopen:
            return render_closed_html(self._repr_title, label)
        _, rows = self._repr_parts()
        return render_summary_html(
            self._repr_title,
            subtitle=label,
            badges=[f"{len(rows)} attrs"],
            table=(f"Attributes ({len(rows)})", ("attribute", "value"), rows, len(rows)),
            empty_note="(empty)",
        )


class Dimension:
    """``h5netcdf.Dimension`` wrapper over a pure-Rust NetCDF dimension."""

    _repr_title: str = "netcdfrust.compat_h5netcdf.Dimension"

    def __init__(self, parent: Group, dim: _compat.Dimension) -> None:
        self._parent = parent
        self._dim = dim

    @property
    def name(self) -> str:
        return self._dim.name

    @property
    def size(self) -> int:
        return int(self._dim.size)

    def isunlimited(self) -> bool:
        return bool(self._dim.isunlimited())

    def group(self) -> Group:
        return self._parent

    def __len__(self) -> int:
        return int(self._dim.size)

    def _repr_fields(self) -> tuple[list[str], list[tuple[str, Any]]]:
        is_unlim = self.isunlimited()
        badges = ["unlimited"] if is_unlim else []
        fields: list[tuple[str, Any]] = [
            ("size", self.size),
            ("unlimited", is_unlim),
            ("group", self._parent.name),
        ]
        return badges, fields

    def __repr__(self) -> str:
        from ._repr import render_closed_text, render_summary_text

        if not self._parent._root.isopen:
            return render_closed_text(self._repr_title, self.name)
        badges, fields = self._repr_fields()
        return render_summary_text(self._repr_title, subtitle=self.name, badges=badges, fields=fields)

    def _repr_html_(self) -> str:
        from ._repr import render_closed_html, render_summary_html

        if not self._parent._root.isopen:
            return render_closed_html(self._repr_title, self.name)
        badges, fields = self._repr_fields()
        return render_summary_html(self._repr_title, subtitle=self.name, badges=badges, fields=fields)


class Dimensions(MutableMapping[str, Dimension]):
    """Mutable mapping of ``Dimension`` objects belonging to a ``Group``."""

    _repr_title: str = "netcdfrust.compat_h5netcdf.Dimensions"

    def __init__(self, group: Group) -> None:
        self._group = group

    def __getitem__(self, key: str) -> Dimension:
        raw = self._group._group.dimensions[key]
        return self._group._dimension_cls(self._group, raw)

    def __setitem__(self, key: str, size: int | Dimension | None) -> None:
        if isinstance(size, Dimension):
            size_val: int | None = None if size.isunlimited() else size.size
        else:
            size_val = size
        if key in self._group._group.dimensions:
            existing = self._group._group.dimensions[key]
            if size_val is None and existing.isunlimited():
                return
            if size_val is not None and not existing.isunlimited() and existing.size == int(size_val):
                return
            raise ValueError(f"Dimension {key!r} already exists in group {self._group.name!r}")
        self._group._group._create_dimension(key, size_val, zero_is_unlimited=False)

    def add(self, dim: str, size: int | None = None) -> Dimension:
        """Create and return a new dimension on the owning group."""
        self[dim] = size
        return self[dim]

    def __delitem__(self, key: str) -> None:
        raise NotImplementedError("Deleting dimensions is not supported in h5netcdf")

    def __iter__(self) -> Iterator[str]:
        return iter(self._group._group.dimensions)

    def __len__(self) -> int:
        return len(self._group._group.dimensions)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self._group._group.dimensions

    def _repr_rows(self) -> list[tuple[str, int, str]]:
        return [
            (k, int(dim.size), "yes" if dim.isunlimited() else "no")
            for k, dim in self._group._group.dimensions.items()
        ]

    def __repr__(self) -> str:
        from ._repr import render_closed_text, render_summary_text

        if not self._group._root.isopen:
            return render_closed_text(self._repr_title, self._group.name)
        rows = self._repr_rows()
        return render_summary_text(
            self._repr_title,
            subtitle=self._group.name,
            badges=[f"{len(rows)} dims"],
            table=(f"Dimensions ({len(rows)})", ("name", "size", "unlimited"), rows, len(rows)),
            empty_note="(empty)",
        )

    def _repr_html_(self) -> str:
        from ._repr import render_closed_html, render_summary_html

        if not self._group._root.isopen:
            return render_closed_html(self._repr_title, self._group.name)
        rows = self._repr_rows()
        return render_summary_html(
            self._repr_title,
            subtitle=self._group.name,
            badges=[f"{len(rows)} dims"],
            table=(f"Dimensions ({len(rows)})", ("name", "size", "unlimited"), rows, len(rows)),
            empty_note="(empty)",
        )


class Variable:
    """``h5netcdf.Variable`` wrapper over a pure-Rust NetCDF-4 variable."""

    _repr_title: str = "netcdfrust.compat_h5netcdf.Variable"

    def __init__(self, parent: Group, var: _compat.Variable) -> None:
        self._parent = parent
        self._var = var

    @property
    def name(self) -> str:
        prefix = "" if self._parent.name == "/" else self._parent.name
        return f"{prefix}/{self._var.name}"

    @property
    def parent(self) -> Group:
        return self._parent

    @property
    def dimensions(self) -> tuple[str, ...]:
        return tuple(self._var.dimensions)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self._var.shape)

    @property
    def ndim(self) -> int:
        return int(self._var.ndim)

    @property
    def size(self) -> int:
        return int(self._var.size)

    @property
    def dtype(self) -> np.dtype[Any]:
        udt = getattr(self._var, "_udt_info", None)
        if _is_bool_enum_udt(udt):
            return np.dtype(np.bool_)
        if self._parent._root._should_auto_complex():
            complex_dt = _complex_dtype_from_udt(udt)
            if complex_dt is not None:
                return complex_dt
        return np.dtype(self._var.dtype)

    @property
    def datatype(self) -> Any:
        dt = getattr(self._var, "datatype", None)
        return dt if dt is not None else self.dtype

    @property
    def attrs(self) -> Attributes:
        return Attributes(self._var, self._parent._root)

    @property
    def chunks(self) -> tuple[int, ...] | None:
        ch = self._var.chunking()
        if isinstance(ch, str) or ch is None:
            return None
        return tuple(int(c) for c in ch)

    def filters(self) -> dict[str, Any]:
        return dict(self._var.filters() or {})

    @property
    def compression(self) -> str | None:
        flt = self.filters()
        if flt.get("zlib"):
            return "gzip"
        for name in ("zstd", "bzip2", "blosc", "szip"):
            if flt.get(name):
                return name
        storage = self._var._ensure_storage()
        if storage is not None:
            for entry in storage.get("filters") or []:
                if int(entry.get("id", 0)) == 32000:
                    return "lzf"
        elif (
            self._var._write_spec is not None
            and str(self._var._write_spec.get("compression") or "").strip().lower() == "lzf"
        ):
            return "lzf"
        return None

    @property
    def compression_opts(self) -> Any:
        flt = self.filters()
        if flt.get("zlib") or flt.get("zstd") or flt.get("bzip2"):
            return flt.get("complevel")
        return None

    @property
    def shuffle(self) -> bool:
        return bool(self.filters().get("shuffle", False))

    @property
    def fletcher32(self) -> bool:
        return bool(self.filters().get("fletcher32", False))

    def __len__(self) -> int:
        if self.ndim == 0:
            raise TypeError("len() of unsized object")
        return self.shape[0]

    def __getitem__(self, key: Any) -> Any:
        raw = self._var[key]
        udt = getattr(self._var, "_udt_info", None)
        if _is_bool_enum_udt(udt):
            arr = np.asarray(raw).astype(np.bool_, copy=False)
            return arr.item() if np.ndim(raw) == 0 else arr
        if self._parent._root._should_auto_complex():
            complex_dt = _complex_dtype_from_udt(udt)
            if complex_dt is not None:
                return _compound_to_complex(raw, complex_dt)
        if _is_vlen_string_var(self._var):
            if self.ndim == 0 and isinstance(raw, np.ndarray) and raw.ndim == 0:
                raw = raw.item()
            if not self._parent._root.decode_vlen_strings:
                return encode_vlen_strings_as_bytes(raw)
        return raw

    def __setitem__(self, key: Any, value: Any) -> None:
        udt = getattr(self._var, "_udt_info", None)
        if _is_bool_enum_udt(udt):
            self._var[key] = np.asarray(value, dtype=np.bool_).astype(np.int8)
            return
        complex_dt = _complex_dtype_from_udt(udt)
        if complex_dt is not None:
            base = "<f4" if complex_dt == np.dtype(np.complex64) else "<f8"
            comp_dt = np.dtype([("r", base), ("i", base)])
            self._var[key] = _complex_to_structured(value, comp_dt)
            return
        if _is_vlen_string_var(self._var):
            value = _decode_bytes_to_strings(value)
        self._var[key] = value

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
        arr = np.asarray(self[...], dtype=dtype)
        if copy:
            return arr.copy()
        return arr

    def __repr__(self) -> str:
        from ._repr import render_closed_text, render_variable_text

        if not self._parent._root.isopen:
            return render_closed_text(self._repr_title, self.name)
        return render_variable_text(
            self._repr_title,
            self.name,
            dims=self.dimensions,
            shape=self.shape,
            dtype=str(self.dtype),
            attrs=dict(self.attrs),
        )

    def _repr_html_(self) -> str:
        from ._repr import render_closed_html, render_variable_html

        if not self._parent._root.isopen:
            return render_closed_html(self._repr_title, self.name)
        return render_variable_html(
            self._repr_title,
            self.name,
            dims=self.dimensions,
            shape=self.shape,
            dtype=str(self.dtype),
            attrs=dict(self.attrs),
        )


def _normalize_create_var_dtype(
    group: Group,
    dtype: Any,
    data: Any,
    *,
    invalid_netcdf: bool,
) -> tuple[Any, str | None]:
    """Return ``(compat_dtype, special_kind)`` where ``special_kind`` is None, ``'bool'``, or ``'c64'/'c128'``."""
    if dtype is None:
        if data is None:
            return np.dtype(np.float64), None
        arr = np.asarray(data)
        dtype = arr.dtype
        if dtype.kind == "U":
            return str, None
        if dtype.kind == "O":
            first_non_none = next((el for el in arr.flat if el is not None), None)
            if isinstance(first_non_none, (str, bytes, bytearray, np.bytes_)):
                return str, None

    if dtype is str or dtype == "str":
        return str, None
    if isinstance(dtype, np.dtype) and check_string_dtype(dtype) is not None:
        return str, None

    if isinstance(dtype, (_compat.CompoundType, _compat.EnumType, _compat.VLType)):
        return dtype, None

    np_dt = np.dtype(dtype)
    if np_dt == np.dtype(np.bool_):
        _invalid_netcdf_feature("boolean dtypes", invalid_netcdf)
        enum_name = "__h5netcdf_bool_enum"
        enum_type = group._group.enumtypes.get(enum_name)
        if enum_type is None:
            enum_type = group._group.createEnumType(np.int8, enum_name, _BOOL_ENUM_MEMBERS)
        return enum_type, "bool"

    if np_dt in (np.dtype(np.complex64), np.dtype(np.complex128)):
        _invalid_netcdf_feature("complex dtypes", invalid_netcdf)
        kind = "c64" if np_dt == np.dtype(np.complex64) else "c128"
        base = "<f4" if kind == "c64" else "<f8"
        cmp_name = f"__h5netcdf_{kind}"
        cmp_type = group._group.cmptypes.get(cmp_name)
        if cmp_type is None:
            cmp_type = group._group.createCompoundType(np.dtype([("r", base), ("i", base)]), cmp_name)
        return cmp_type, kind

    if np_dt == np.dtype(np.float16):
        _invalid_netcdf_feature("float16 dtypes", invalid_netcdf)
        raise NotImplementedError("float16 dtypes are not supported by netcdf-rust writer")

    if np_dt.kind == "U":
        return str, None

    return np_dt, None


class Group(Mapping[str, Any]):
    """``h5netcdf.Group`` wrapper over a pure-Rust NetCDF-4 group."""

    _repr_title: str = "netcdfrust.compat_h5netcdf.Group"
    _group_cls: type[Group]
    _variable_cls: type[Variable] = Variable
    _dimension_cls: type[Dimension] = Dimension

    def __init__(self, parent: Group | None, group: _compat.Group, root: File) -> None:
        self._parent = parent
        self._group = group
        self._root = root

    @property
    def name(self) -> str:
        return str(self._group.path)

    @property
    def parent(self) -> Group | None:
        return self._parent

    @property
    def attrs(self) -> Attributes:
        return Attributes(self._group, self._root)

    @property
    def dimensions(self) -> Dimensions:
        return Dimensions(self)

    @dimensions.setter
    def dimensions(self, value: Mapping[str, int | Dimension | None]) -> None:
        dims = self.dimensions
        for k, v in value.items():
            dims[k] = v

    @property
    def dims(self) -> Dimensions:
        return self.dimensions

    @property
    def variables(self) -> Mapping[str, Variable]:
        return {name: self._variable_cls(self, var) for name, var in self._group.variables.items()}

    @property
    def groups(self) -> Mapping[str, Group]:
        return {name: self._group_cls(self, sub, self._root) for name, sub in self._group.groups.items()}

    @property
    def cmptypes(self) -> dict[str, _compat.CompoundType]:
        return dict(self._group.cmptypes)

    @property
    def enumtypes(self) -> dict[str, _compat.EnumType]:
        return dict(self._group.enumtypes)

    @property
    def vltypes(self) -> dict[str, _compat.VLType]:
        return dict(self._group.vltypes)

    def create_cmptype(self, datatype: Any, datatype_name: str) -> _compat.CompoundType:
        return self._group.createCompoundType(datatype, datatype_name)

    def create_enumtype(
        self,
        datatype: Any,
        datatype_name: str,
        enum_dict: Mapping[str, int],
    ) -> _compat.EnumType:
        return self._group.createEnumType(datatype, datatype_name, enum_dict)

    def create_vltype(self, datatype: Any, datatype_name: str) -> _compat.VLType:
        return self._group.createVLType(datatype, datatype_name)

    def _resolve_target_group(self, path: str) -> tuple[Group, str]:
        if path.startswith("/"):
            cur: Group = self._root
            rel = path.lstrip("/")
        else:
            cur = self
            rel = path
        parts = [p for p in rel.split("/") if p]
        if not parts:
            raise ValueError(f"Invalid empty object path {path!r}")
        for part in parts[:-1]:
            if part not in cur._group.groups:
                cur = cur.create_group(part)
            else:
                cur = self._group_cls(cur, cur._group.groups[part], self._root)
        return cur, parts[-1]

    def create_group(self, name: str) -> Group:
        """Create and return a subgroup (supports nested slash-separated paths)."""
        if name.startswith("/"):
            cur: Group = self._root
            rel = name.lstrip("/")
        else:
            cur = self
            rel = name
        parts = [p for p in rel.split("/") if p]
        if not parts:
            return cur
        for part in parts:
            sub_raw = cur._group.createGroup(part)
            cur = self._group_cls(cur, sub_raw, self._root)
        return cur

    def create_variable(
        self,
        name: str,
        dimensions: Sequence[str] = (),
        dtype: Any = None,
        data: Any = None,
        fillvalue: Any = None,
        chunks: tuple[int, ...] | list[int] | bool | None = None,
        chunking_heuristic: Any = None,
        *,
        compression: str | None = None,
        compression_opts: Any = None,
        shuffle: bool = False,
        fletcher32: bool = False,
        **kwargs: Any,
    ) -> Variable:
        """Create a variable on this group with ``h5netcdf`` semantics."""
        if "scaleoffset" in kwargs:
            _invalid_netcdf_feature("scale-offset filters", self._root.invalid_netcdf)
            raise NotImplementedError("scale-offset HDF5 filters are not supported by netcdf-rust writer")
        if kwargs:
            unexpected = ", ".join(repr(k) for k in sorted(kwargs))
            raise TypeError(f"create_variable() got unexpected keyword argument(s): {unexpected}")
        return self._create_variable_with_options(
            name,
            dimensions=dimensions,
            dtype=dtype,
            data=data,
            fillvalue=fillvalue,
            chunks=chunks,
            chunking_heuristic=chunking_heuristic,
            compression=compression,
            compression_opts=compression_opts,
            shuffle=shuffle,
            fletcher32=fletcher32,
        )

    def _create_variable_with_options(
        self,
        name: str,
        dimensions: Sequence[str] = (),
        dtype: Any = None,
        data: Any = None,
        fillvalue: Any = None,
        chunks: tuple[int, ...] | list[int] | bool | None = None,
        chunking_heuristic: Any = None,
        *,
        compression: str | None = None,
        compression_opts: Any = None,
        shuffle: bool = False,
        fletcher32: bool = False,
        endian: str = "native",
        least_significant_digit: int | None = None,
        significant_digits: int | None = None,
        quantize_mode: str | None = None,
    ) -> Variable:
        _ = chunking_heuristic
        if "/" in name:
            target_group, leaf = self._resolve_target_group(name)
            return target_group._create_variable_with_options(
                leaf,
                dimensions=dimensions,
                dtype=dtype,
                data=data,
                fillvalue=fillvalue,
                chunks=chunks,
                chunking_heuristic=chunking_heuristic,
                compression=compression,
                compression_opts=compression_opts,
                shuffle=shuffle,
                fletcher32=fletcher32,
                endian=endian,
                least_significant_digit=least_significant_digit,
                significant_digits=significant_digits,
                quantize_mode=quantize_mode,
            )

        dim_tuple = (dimensions,) if isinstance(dimensions, str) else tuple(dimensions)
        if data is not None:
            data_arr = np.asarray(data)
            if len(dim_tuple) != data_arr.ndim:
                raise ValueError(
                    f"Number of dimensions ({len(dim_tuple)}) does not match data ndim ({data_arr.ndim})"
                )
            for dim_name, dim_len in zip(dim_tuple, data_arr.shape, strict=True):
                try:
                    self._group._lookup_dimension(dim_name)
                except KeyError:
                    self._group._create_dimension(dim_name, int(dim_len), zero_is_unlimited=False)

        compat_dtype, special_kind = _normalize_create_var_dtype(
            self,
            dtype,
            data,
            invalid_netcdf=self._root.invalid_netcdf,
        )

        zlib = False
        complevel: int | None = None
        extra_comp: str | None = None
        if compression is not None:
            norm_comp = compression.strip().lower()
            if norm_comp in {"gzip", "zlib", "deflate"}:
                zlib = True
                complevel = int(compression_opts) if compression_opts is not None else 4
            elif norm_comp not in {"", "none"}:
                extra_comp = norm_comp
                if isinstance(compression_opts, int) and not isinstance(compression_opts, bool):
                    complevel = int(compression_opts)
                elif _compression_takes_level(norm_comp):
                    complevel = 4

        chunksizes: tuple[int, ...] | None
        contiguous = False
        if chunks is None:
            chunksizes = None
        elif chunks is False:
            chunksizes = None
            contiguous = True
        elif chunks is True:
            chunksizes = tuple(max(1, self._group._lookup_dimension(d).size) for d in dim_tuple)
        else:
            chunksizes = tuple(int(c) for c in chunks)

        create_kwargs: dict[str, Any] = {
            "zlib": zlib,
            "complevel": complevel if complevel is not None else 4,
            "shuffle": bool(shuffle),
            "fletcher32": bool(fletcher32),
            "chunksizes": chunksizes,
            "contiguous": contiguous,
            "endian": endian,
            "least_significant_digit": least_significant_digit,
            "significant_digits": significant_digits,
            "quantize_mode": quantize_mode,
        }
        if extra_comp is not None:
            create_kwargs["compression"] = extra_comp
            if complevel is None:
                create_kwargs["complevel"] = None

        if fillvalue is None:
            create_kwargs["fill_value"] = False
        elif special_kind == "bool":
            fv_int = np.int8(1 if bool(fillvalue) else 0)
            create_kwargs["fill_value"] = None
            create_kwargs["raw_fill_value_le"] = np.asarray(fv_int, dtype="<i1").tobytes()
            create_kwargs["post_fill_attr"] = ("i1", [int(fv_int)], fv_int)
        elif special_kind in {"c64", "c128"}:
            fv_c = np.complex64(fillvalue) if special_kind == "c64" else np.complex128(fillvalue)
            base = "<f4" if special_kind == "c64" else "<f8"
            comp_dt = np.dtype([("r", base), ("i", base)])
            fv_struct = np.empty((), dtype=comp_dt)
            fv_struct["r"] = fv_c.real
            fv_struct["i"] = fv_c.imag
            create_kwargs["fill_value"] = None
            create_kwargs["raw_fill_value_le"] = fv_struct.tobytes()
        elif compat_dtype is str:
            create_kwargs["fill_value"] = _decode_bytes_to_strings(fillvalue)
        elif fillvalue is False and isinstance(compat_dtype, np.dtype):
            create_kwargs["fill_value"] = compat_dtype.type(fillvalue)
        else:
            create_kwargs["fill_value"] = fillvalue

        raw_var = self._group._create_variable(name, compat_dtype, dim_tuple, **create_kwargs)
        raw_var.set_auto_maskandscale(False)
        if special_kind in {"c64", "c128"}:
            udt = dict(getattr(raw_var, "_udt_info", None) or {})
            udt["complex_kind"] = special_kind
            object.__setattr__(raw_var, "_udt_info", udt)

        wrapped = self._variable_cls(self, raw_var)
        if data is not None:
            wrapped[...] = data
        return wrapped

    def resize_dimension(self, dim: str, size: int) -> None:
        """Resize an unlimited dimension and all variables referencing it."""
        self._group._resize_dimension(dim, size)

    def flush(self) -> None:
        """Flush buffered writes to storage."""
        self._root.flush()

    def sync(self) -> None:
        """Synchronize pending writes to storage."""
        self._root.sync()

    def _lookup_path(self, key: str) -> Group | Variable:
        if key == "/":
            return self._root
        if key.startswith("/"):
            cur: Group = self._root
            rel = key.lstrip("/")
        else:
            cur = self
            rel = key
        parts = [p for p in rel.split("/") if p]
        for idx, part in enumerate(parts):
            is_last = idx == len(parts) - 1
            if part in cur._group.groups:
                cur = self._group_cls(cur, cur._group.groups[part], self._root)
                if is_last:
                    return cur
            elif is_last and part in cur._group.variables:
                return self._variable_cls(cur, cur._group.variables[part])
            else:
                raise KeyError(key)
        return cur

    def __getitem__(self, key: str) -> Group | Variable:
        return self._lookup_path(key)

    def __iter__(self) -> Iterator[str]:
        yield from self._group.groups
        yield from self._group.variables

    def __len__(self) -> int:
        return len(self._group.groups) + len(self._group.variables)

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        try:
            self._lookup_path(key)
            return True
        except KeyError:
            return False

    def _schema_parts(
        self,
    ) -> tuple[
        list[tuple[str, int, bool]],
        list[tuple[str, tuple[str, ...], tuple[int, ...], str]],
        list[str],
        dict[str, Any],
    ]:
        dims = [
            (name, int(dim.size), bool(dim.isunlimited())) for name, dim in self._group.dimensions.items()
        ]
        variables = [
            (name, var.dimensions, var.shape, str(var.dtype)) for name, var in self.variables.items()
        ]
        return dims, variables, list(self._group.groups.keys()), dict(self.attrs)

    def __repr__(self) -> str:
        from ._repr import render_closed_text, render_schema_text

        if not self._root.isopen:
            return render_closed_text(self._repr_title, self.name)
        dims, variables, groups, attrs = self._schema_parts()
        return render_schema_text(
            self._repr_title,
            subtitle=self.name,
            dims=dims,
            variables=variables,
            groups=groups,
            attrs=attrs,
        )

    def _repr_html_(self) -> str:
        from ._repr import render_closed_html, render_schema_html

        if not self._root.isopen:
            return render_closed_html(self._repr_title, self.name)
        dims, variables, groups, attrs = self._schema_parts()
        return render_schema_html(
            self._repr_title,
            subtitle=self.name,
            dims=dims,
            variables=variables,
            groups=groups,
            attrs=attrs,
        )


Group._group_cls = Group


def _validate_non_negative_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int or None, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value!r}")
    return value


def _translate_file_kwargs(kwargs: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Translate HDF5/h5netcdf keyword arguments into ``_compat.Dataset`` kwargs and hints."""
    rem = dict(kwargs)
    ds_kwargs: dict[str, Any] = {}
    for key in _COMPAT_DATASET_KWARGS:
        if key in rem:
            ds_kwargs[key] = rem.pop(key)

    rdcc_nbytes = rem.pop("rdcc_nbytes", None)
    if rdcc_nbytes is not None:
        ds_kwargs["chunk_cache_bytes"] = _validate_non_negative_int("rdcc_nbytes", rdcc_nbytes)

    rdcc_nslots = rem.pop("rdcc_nslots", None)
    if rdcc_nslots is not None:
        ds_kwargs["chunk_cache_slots"] = _validate_non_negative_int("rdcc_nslots", rdcc_nslots)

    rdcc_w0 = rem.pop("rdcc_w0", None)
    if rdcc_w0 is not None:
        if isinstance(rdcc_w0, bool) or not isinstance(rdcc_w0, (int, float)):
            raise TypeError(f"rdcc_w0 must be a float or None, got {type(rdcc_w0).__name__}")
        rdcc_w0 = float(rdcc_w0)
        if not math.isfinite(rdcc_w0) or not 0.0 <= rdcc_w0 <= 1.0:
            raise ValueError(f"rdcc_w0 must be between 0.0 and 1.0, got {rdcc_w0!r}")
        ds_kwargs["chunk_cache_preemption"] = rdcc_w0

    driver = rem.pop("driver", None)
    if driver is not None:
        if not isinstance(driver, str):
            raise TypeError(f"driver must be a str or None, got {type(driver).__name__}")
        if driver not in _SUPPORTED_DRIVERS:
            raise ValueError(
                f"Unsupported HDF5 driver {driver!r}; supported drivers are None, 'sec2', and 'core'"
            )

    backing_store = rem.pop("backing_store", None)
    if backing_store is not None and not isinstance(backing_store, bool):
        raise TypeError(f"backing_store must be a bool or None, got {type(backing_store).__name__}")

    if driver == "core":
        ds_kwargs["diskless"] = True
        if backing_store is not None:
            ds_kwargs["persist"] = backing_store

    locking = rem.pop("locking", None)
    if locking is not None:
        if not isinstance(locking, (bool, str)):
            raise TypeError(f"locking must be a bool, str, or None, got {type(locking).__name__}")
        resolved_locking = _resolve_locking_mode(locking)
        if resolved_locking is not None:
            ds_kwargs["file_locking"] = resolved_locking

    track_order = rem.pop("track_order", None)
    if track_order is not None and not isinstance(track_order, bool):
        raise TypeError(f"track_order must be a bool or None, got {type(track_order).__name__}")

    swmr = rem.pop("swmr", False)
    if not isinstance(swmr, bool):
        raise TypeError(f"swmr must be a bool, got {type(swmr).__name__}")
    if swmr:
        ds_kwargs["swmr"] = True

    libver = rem.pop("libver", None)
    if libver is not None:
        if isinstance(libver, str):
            pass
        elif isinstance(libver, tuple) and len(libver) == 2 and all(isinstance(v, str) for v in libver):
            pass
        else:
            raise TypeError(f"libver must be a str, a 2-tuple of str, or None, got {type(libver).__name__}")

    userblock_size = rem.pop("userblock_size", None)
    if userblock_size is not None:
        userblock_size = _validate_userblock_size(userblock_size)
        ds_kwargs["userblock_size"] = userblock_size

    auto_complex = rem.pop("auto_complex", None)
    if auto_complex is not None and not isinstance(auto_complex, bool):
        raise TypeError(f"auto_complex must be a bool or None, got {type(auto_complex).__name__}")

    if rem:
        unexpected = ", ".join(repr(k) for k in sorted(rem))
        raise TypeError(f"File() got unexpected keyword argument(s): {unexpected}")

    hints: dict[str, Any] = {
        "auto_complex": auto_complex,
        "driver": driver,
        "locking": locking,
        "track_order": track_order,
        "rdcc_w0": rdcc_w0,
        "swmr": swmr,
        "libver": libver,
        "userblock_size": userblock_size,
    }
    return ds_kwargs, hints


class File(Group):
    """``h5netcdf.File`` compatible container backed by pure-Rust NetCDF-4 reader/writer.

    ``rdcc_nbytes``, ``rdcc_nslots``, ``rdcc_w0``, ``locking``, ``driver``,
    ``backing_store``, ``swmr``, and ``userblock_size`` are forwarded to the
    underlying reader/writer. ``track_order`` and ``libver`` are validated as
    compatibility hints because the underlying editor does not enforce them on write.
    """

    _repr_title: str = "netcdfrust.compat_h5netcdf.File"

    def __init__(
        self,
        path: Any,
        mode: str = "r",
        format: str = "NETCDF4",
        invalid_netcdf: bool = False,
        phony_dims: str | None = None,
        decode_vlen_strings: bool = True,
        backend: Any = None,
        **kwargs: Any,
    ) -> None:
        if mode not in _VALID_FILE_MODES:
            raise ValueError(f"Invalid mode {mode!r}; must be one of {sorted(_VALID_FILE_MODES)}")
        if backend is not None and backend not in {"netcdf-rust", "netcdfrust", "h5py"}:
            raise ValueError(f"Unsupported backend {backend!r}; netcdf-rust uses its pure-Rust backend")
        if not isinstance(invalid_netcdf, bool):
            raise TypeError(f"invalid_netcdf must be a bool, got {type(invalid_netcdf).__name__}")
        if not isinstance(decode_vlen_strings, bool):
            raise TypeError(f"decode_vlen_strings must be a bool, got {type(decode_vlen_strings).__name__}")

        ds_kwargs, hints = _translate_file_kwargs(kwargs)
        req_userblock = hints["userblock_size"]
        if req_userblock is not None and (
            mode in {"r", "r+"}
            or (mode == "a" and isinstance(path, (str, os.PathLike)) and os.path.exists(os.fspath(path)))
        ):
            detect_target = ds_kwargs.get("memory", path) if mode == "r" else path
            if not (
                isinstance(detect_target, (str, os.PathLike)) and not os.path.isfile(os.fspath(detect_target))
            ):
                detected_ub = _detect_hdf5_userblock_size(detect_target)
                if detected_ub != req_userblock:
                    raise ValueError(
                        f"userblock_size {req_userblock} does not match existing file userblock_size {detected_ub}"
                    )
        compat_mode = "x" if mode == "w-" else mode
        ds = _compat.Dataset(
            path,
            mode=compat_mode,
            format=format,
            phony_dims=phony_dims,
            **ds_kwargs,
        )
        ds.set_auto_maskandscale(False)
        self._ds = ds
        self._mode = mode
        self._invalid_netcdf = invalid_netcdf
        self._decode_vlen_strings = decode_vlen_strings
        self._auto_complex: bool | None = hints["auto_complex"]
        self._driver: str | None = hints["driver"]
        self._locking: bool | str | None = hints["locking"]
        self._track_order: bool | None = hints["track_order"]
        self._rdcc_w0: float | None = hints["rdcc_w0"]
        self._swmr: bool = hints["swmr"]
        self._libver: str | tuple[str, str] | None = hints["libver"]
        self._userblock_size: int | None = hints["userblock_size"]
        super().__init__(None, ds, self)

    def _should_auto_complex(self) -> bool:
        return self._auto_complex is not False

    @property
    def auto_complex(self) -> bool | None:
        return self._auto_complex

    @property
    def filename(self) -> str:
        return str(self._ds.filepath())

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def data_model(self) -> str:
        return str(self._ds.data_model)

    @property
    def invalid_netcdf(self) -> bool:
        return self._invalid_netcdf

    @property
    def decode_vlen_strings(self) -> bool:
        return self._decode_vlen_strings

    @property
    def isopen(self) -> bool:
        return bool(self._ds.isopen())

    def flush(self) -> None:
        """Flush pending buffered writes to storage."""
        self._ds.sync()

    def sync(self) -> None:
        """Synchronize pending writes to storage."""
        self._ds.sync()

    def close(self) -> None:
        """Flush changes (if writable) and close underlying handles."""
        self._ds.close()

    def __bool__(self) -> bool:
        return self.isopen

    def __enter__(self) -> File:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def __repr__(self) -> str:
        from ._repr import display_source_name, render_closed_text, render_schema_text

        label = display_source_name(self.filename) or self.filename
        if not self.isopen:
            return render_closed_text(self._repr_title, label)
        dims, variables, groups, attrs = self._schema_parts()
        return render_schema_text(
            self._repr_title,
            subtitle=label,
            badges=[self.data_model, f"mode={self._mode}"],
            dims=dims,
            variables=variables,
            groups=groups,
            attrs=attrs,
        )

    def _repr_html_(self) -> str:
        from ._repr import display_source_name, render_closed_html, render_schema_html

        label = display_source_name(self.filename) or self.filename
        if not self.isopen:
            return render_closed_html(self._repr_title, label)
        dims, variables, groups, attrs = self._schema_parts()
        return render_schema_html(
            self._repr_title,
            subtitle=label,
            badges=[self.data_model, f"mode={self._mode}"],
            dims=dims,
            variables=variables,
            groups=groups,
            attrs=attrs,
        )


class HasAttributesMixin:
    """NetCDF4-style attribute accessors backed by ``self.attrs``."""

    if TYPE_CHECKING:

        @property
        def attrs(self) -> Attributes: ...

    def ncattrs(self) -> list[str]:
        return list(self.attrs.keys())

    def getncattr(self, name: str) -> Any:
        try:
            return self.attrs[name]
        except KeyError as exc:
            raise AttributeError(f"NetCDF: Attribute not found: {name!r}") from exc

    def setncattr(self, name: str, value: Any) -> None:
        self.attrs[name] = value

    def setncatts(self, attdict: Mapping[str, Any]) -> None:
        for k, v in attdict.items():
            self.attrs[str(k)] = v

    def delncattr(self, name: str) -> None:
        try:
            del self.attrs[name]
        except KeyError as exc:
            raise AttributeError(f"NetCDF: Attribute not found: {name!r}") from exc

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_") and name != "_FillValue":
            raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")
        try:
            attrs = object.__getattribute__(self, "attrs")
        except AttributeError:
            raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}") from None
        try:
            return attrs[name]
        except KeyError:
            raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}") from None

    def __setattr__(self, name: str, value: Any) -> None:
        if (name.startswith("_") and name != "_FillValue") or any(
            name in cls.__dict__ for cls in type(self).__mro__
        ):
            object.__setattr__(self, name, value)
            return
        self.attrs[name] = value

    def __delattr__(self, name: str) -> None:
        if (name.startswith("_") and name != "_FillValue") or any(
            name in cls.__dict__ for cls in type(self).__mro__
        ):
            object.__delattr__(self, name)
            return
        self.delncattr(name)


class _LegacyDimension(Dimension):
    """``h5netcdf.legacyapi.Dimension`` subclassing ``compat_h5netcdf.Dimension``."""

    _repr_title: str = "netcdfrust.compat_h5netcdf.legacyapi.Dimension"


class _LegacyVariable(Variable, HasAttributesMixin):
    """``h5netcdf.legacyapi.Variable`` subclassing ``compat_h5netcdf.Variable``."""

    _repr_title: str = "netcdfrust.compat_h5netcdf.legacyapi.Variable"

    def chunking(self) -> str | tuple[int, ...]:
        chunks = self.chunks
        if chunks is None:
            return "contiguous"
        return chunks

    @property
    def dtype(self) -> np.dtype[Any] | type[str]:  # type: ignore[override]
        if _is_vlen_string_var(self._var):
            return str
        return super().dtype

    def __setitem__(self, key: Any, value: Any) -> None:
        if self.ndim == 0:
            if isinstance(key, slice) and key == slice(None):
                key = ()
            elif (
                isinstance(key, tuple)
                and len(key) == 1
                and isinstance(key[0], slice)
                and key[0] == slice(None)
            ):
                key = ()
            elif key is Ellipsis or (isinstance(key, tuple) and len(key) == 1 and key[0] is Ellipsis):
                pass
            elif isinstance(key, tuple) and len(key) == 0:
                pass
            else:
                raise IndexError(f"invalid index for 0-dimensional variable: {key!r}")
        super().__setitem__(key, value)


class _LegacyGroup(Group, HasAttributesMixin):
    """``h5netcdf.legacyapi.Group`` subclassing ``compat_h5netcdf.Group``."""

    _repr_title: str = "netcdfrust.compat_h5netcdf.legacyapi.Group"
    _group_cls: type[Group]
    _variable_cls: type[Variable] = _LegacyVariable
    _dimension_cls: type[Dimension] = _LegacyDimension

    def createDimension(self, dimname: str, size: int | None = None) -> _LegacyDimension:
        raw = self._group.createDimension(dimname, size)
        return _LegacyDimension(self, raw)

    def createGroup(self, groupname: str) -> _LegacyGroup:
        grp = self.create_group(groupname)
        assert isinstance(grp, _LegacyGroup)
        return grp

    def createCompoundType(self, datatype: Any, datatype_name: str) -> _compat.CompoundType:
        return self.create_cmptype(datatype, datatype_name)

    def createEnumType(
        self,
        datatype: Any,
        datatype_name: str,
        enum_dict: Mapping[str, int],
    ) -> _compat.EnumType:
        return self.create_enumtype(datatype, datatype_name, enum_dict)

    def createVLType(self, datatype: Any, datatype_name: str) -> _compat.VLType:
        return self.create_vltype(datatype, datatype_name)

    def createVariable(
        self,
        varname: str,
        datatype: Any,
        dimensions: str | Sequence[str] = (),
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
        chunking_heuristic: Any = None,
        **kwargs: Any,
    ) -> _LegacyVariable:
        if contiguous and chunksizes is not None:
            raise ValueError("cannot specify both contiguous=True and chunksizes")
        if "scaleoffset" in kwargs:
            _invalid_netcdf_feature("scale-offset filters", self._root.invalid_netcdf)
            raise NotImplementedError("scale-offset HDF5 filters are not supported by netcdf-rust writer")
        has_compression_opts = "compression_opts" in kwargs
        explicit_compression_opts = kwargs.pop("compression_opts", None)
        if kwargs:
            unexpected = ", ".join(repr(k) for k in sorted(kwargs))
            raise TypeError(f"createVariable() got unexpected keyword argument(s): {unexpected}")
        eff_compression = compression
        eff_compression_opts: Any = None
        if eff_compression is None and zlib:
            eff_compression = "gzip"
            eff_compression_opts = explicit_compression_opts if has_compression_opts else complevel
        elif eff_compression is not None:
            norm_comp = eff_compression.strip().lower()
            if norm_comp in {"", "none"}:
                eff_compression = None
            elif has_compression_opts:
                eff_compression_opts = explicit_compression_opts
            elif _compression_takes_level(norm_comp):
                eff_compression_opts = complevel
        eff_shuffle = bool(shuffle) and eff_compression is not None
        eff_chunks: tuple[int, ...] | bool | None = (
            False if contiguous else (tuple(int(c) for c in chunksizes) if chunksizes is not None else None)
        )
        eff_fillvalue = None if fill_value is False else fill_value
        var = self._create_variable_with_options(
            varname,
            dimensions=dimensions,
            dtype=datatype,
            fillvalue=eff_fillvalue,
            chunks=eff_chunks,
            chunking_heuristic=chunking_heuristic,
            compression=eff_compression,
            compression_opts=eff_compression_opts,
            shuffle=eff_shuffle,
            fletcher32=bool(fletcher32),
            endian=endian,
            least_significant_digit=least_significant_digit,
            significant_digits=significant_digits,
            quantize_mode=quantize_mode,
        )
        assert isinstance(var, _LegacyVariable)
        return var


_LegacyGroup._group_cls = _LegacyGroup


class _LegacyDataset(File, _LegacyGroup):
    """``h5netcdf.legacyapi.Dataset`` subclassing ``compat_h5netcdf.File`` and ``legacyapi.Group``."""

    _repr_title: str = "netcdfrust.compat_h5netcdf.legacyapi.Dataset"

    def __init__(
        self,
        path: Any,
        mode: str = "r",
        clobber: bool = True,
        format: str = "NETCDF4",
        **kwargs: Any,
    ) -> None:
        if not isinstance(clobber, bool):
            raise TypeError(f"clobber must be a bool, got {type(clobber).__name__}")
        if mode == "w" and not clobber:
            mode = "w-"
        super().__init__(path, mode=mode, format=format, **kwargs)

    def filepath(self) -> str:
        return self.filename


_LegacyDimension.__name__ = "Dimension"
_LegacyDimension.__qualname__ = "Dimension"
_LegacyVariable.__name__ = "Variable"
_LegacyVariable.__qualname__ = "Variable"
_LegacyGroup.__name__ = "Group"
_LegacyGroup.__qualname__ = "Group"
_LegacyDataset.__name__ = "Dataset"
_LegacyDataset.__qualname__ = "Dataset"

legacyapi = types.ModuleType("netcdfrust.compat_h5netcdf.legacyapi")
legacyapi.__doc__ = (
    "Pure-Rust ``h5netcdf.legacyapi`` compatibility shim subclassing ``netcdfrust.compat_h5netcdf``."
)
legacyapi.Dataset = _LegacyDataset  # type: ignore[attr-defined]
legacyapi.Group = _LegacyGroup  # type: ignore[attr-defined]
legacyapi.Variable = _LegacyVariable  # type: ignore[attr-defined]
legacyapi.Dimension = _LegacyDimension  # type: ignore[attr-defined]
legacyapi.HasAttributesMixin = HasAttributesMixin  # type: ignore[attr-defined]
legacyapi.CompoundType = _compat.CompoundType  # type: ignore[attr-defined]
legacyapi.EnumType = _compat.EnumType  # type: ignore[attr-defined]
legacyapi.VLType = _compat.VLType  # type: ignore[attr-defined]
legacyapi.default_fillvals = _compat.default_fillvals  # type: ignore[attr-defined]
legacyapi.__all__ = [  # type: ignore[attr-defined]
    "CompoundType",
    "Dataset",
    "Dimension",
    "EnumType",
    "Group",
    "HasAttributesMixin",
    "VLType",
    "Variable",
    "default_fillvals",
]
sys.modules.setdefault("netcdfrust.compat_h5netcdf.legacyapi", legacyapi)


__all__ = [
    "Attributes",
    "CompatibilityError",
    "Dimension",
    "Dimensions",
    "File",
    "Group",
    "HasAttributesMixin",
    "Variable",
    "legacyapi",
]
