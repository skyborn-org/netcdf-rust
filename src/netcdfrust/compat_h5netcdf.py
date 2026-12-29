"""Pure-Rust ``h5netcdf``-compatible adapter over ``netcdf-rust``.

Provides the modern ``h5netcdf`` API (``File``, ``Group``, ``Variable``,
``Dimension``, ``Dimensions``, ``Attributes``, ``CompatibilityError``) and
``legacyapi`` backed by pure-Rust ``NcFileHandle``, ``Nc4Editor``, and
``write_nc_dataset_spec`` with zero ``libhdf5`` or C dependencies.
"""

from __future__ import annotations

import importlib as _importlib
import sys
import types
from collections.abc import Iterator, Mapping, MutableMapping, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np  # noqa: TID251
else:
    np = _importlib.import_module("numpy")

from . import compat as _compat
from .compat_h5py import check_string_dtype

_VALID_FILE_MODES = frozenset({"r", "r+", "w", "w-", "x", "a"})
_BOOL_ENUM_MEMBERS: dict[str, int] = {"FALSE": 0, "TRUE": 1}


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


def _encode_strings_to_bytes(value: Any) -> Any:
    if isinstance(value, str):
        return value.encode("utf-8")
    if isinstance(value, np.ndarray) and value.dtype == object:
        if value.ndim == 0:
            item = value.item()
            if isinstance(item, str):
                out = np.empty((), dtype=object)
                out[()] = item.encode("utf-8")
                return out
            return value
        out_nd: np.ndarray = np.empty(value.shape, dtype=object)
        out_nd.flat = [v.encode("utf-8") if isinstance(v, str) else v for v in value.flat]
        return out_nd
    return value


def _compound_to_complex(value: Any, complex_dtype: np.dtype[Any]) -> Any:
    arr = np.asarray(value)
    if arr.dtype == complex_dtype:
        return arr
    if arr.dtype.names is not None and len(arr.dtype.names) == 2:
        f0, f1 = arr.dtype.names
        real = arr[f0]
        imag = arr[f1]
        out = (real + 1j * imag).astype(complex_dtype, copy=False)
        if np.ndim(value) == 0:
            return out.item()
        return out
    if arr.dtype == object:
        if arr.ndim == 0:
            item = arr.item()
            if isinstance(item, Mapping):
                vals = list(item.values())
                if len(vals) == 2:
                    return complex_dtype.type(complex(vals[0], vals[1]))
            return value
        flat = []
        for elem in arr.flat:
            if isinstance(elem, Mapping):
                vals = list(elem.values())
                flat.append(complex(vals[0], vals[1]))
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


class Attributes(MutableMapping[str, Any]):
    """Mutable mapping view over attributes on a ``File``, ``Group``, or ``Variable``."""

    def __init__(self, target: _compat.Group | _compat.Variable) -> None:
        self._target = target

    def __getitem__(self, key: str) -> Any:
        try:
            return self._target.getncattr(key)
        except AttributeError as exc:
            raise KeyError(key) from exc

    def __setitem__(self, key: str, value: Any) -> None:
        self._target.setncattr(key, value)

    def __delitem__(self, key: str) -> None:
        if key not in self._target.ncattrs():
            raise KeyError(key)
        self._target.delncattr(key)

    def __iter__(self) -> Iterator[str]:
        return iter(self._target.ncattrs())

    def __len__(self) -> int:
        return len(self._target.ncattrs())

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self._target.ncattrs()

    def __repr__(self) -> str:
        items = ", ".join(f"{k!r}: {self[k]!r}" for k in self)
        return f"<netcdfrust.compat_h5netcdf.Attributes {{{items}}}>"


class Dimension:
    """``h5netcdf.Dimension`` wrapper over a pure-Rust NetCDF dimension."""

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

    def __repr__(self) -> str:
        unlim = " (unlimited)" if self.isunlimited() else ""
        return f"<netcdfrust.compat_h5netcdf.Dimension {self.name!r}: size {self.size}{unlim}>"


class Dimensions(MutableMapping[str, Dimension]):
    """Mutable mapping of ``Dimension`` objects belonging to a ``Group``."""

    def __init__(self, group: Group) -> None:
        self._group = group

    def __getitem__(self, key: str) -> Dimension:
        raw = self._group._group.dimensions[key]
        return Dimension(self._group, raw)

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
        self._group._group.createDimension(key, size_val)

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

    def __repr__(self) -> str:
        parts = [f"{k!r}: {self[k].size}" for k in self]
        return f"<netcdfrust.compat_h5netcdf.Dimensions {{{', '.join(parts)}}}>"


class Variable:
    """``h5netcdf.Variable`` wrapper over a pure-Rust NetCDF-4 variable."""

    def __init__(self, parent: Group, var: _compat.Variable) -> None:
        self._parent = parent
        self._var = var

    @property
    def name(self) -> str:
        prefix = "" if self._parent.name == "/" else self._parent.name
        return f"{prefix}/{self._var.name}"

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
        return Attributes(self._var)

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
        complex_dt = _complex_dtype_from_udt(udt)
        if complex_dt is not None:
            return _compound_to_complex(raw, complex_dt)
        if _is_vlen_string_var(self._var):
            if self.ndim == 0 and isinstance(raw, np.ndarray) and raw.ndim == 0:
                raw = raw.item()
            if not self._parent._root.decode_vlen_strings:
                return _encode_strings_to_bytes(raw)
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
        self._var[key] = value

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
        arr = np.asarray(self[...], dtype=dtype)
        if copy:
            return arr.copy()
        return arr

    def __repr__(self) -> str:
        return (
            f"<netcdfrust.compat_h5netcdf.Variable {self.name!r}: "
            f"dimensions {self.dimensions}, shape {self.shape}, dtype {self.dtype}>"
        )


def _resize_staged_variable_buffer(var: _compat.Variable, new_shape: tuple[int, ...]) -> None:
    staged = getattr(var, "_staged_data", None)
    if staged is None or tuple(staged.shape) == new_shape:
        return
    resized = var._init_staged_buffer(new_shape)
    overlap = tuple(slice(0, min(o, n)) for o, n in zip(staged.shape, new_shape, strict=True))
    if all(s.stop > 0 for s in overlap):
        resized[overlap] = staged[overlap]
    object.__setattr__(var, "_staged_data", resized)


def _iter_group_tree(grp: _compat.Group) -> Iterator[_compat.Group]:
    yield grp
    for sub in grp.groups.values():
        yield from _iter_group_tree(sub)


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
        if dtype.kind == "U" or (
            dtype.kind == "O" and arr.size > 0 and isinstance(arr.flat[0], (str, bytes))
        ):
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
        return Attributes(self._group)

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
        return {name: Variable(self, var) for name, var in self._group.variables.items()}

    @property
    def groups(self) -> Mapping[str, Group]:
        return {name: Group(self, sub, self._root) for name, sub in self._group.groups.items()}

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
                cur = Group(cur, cur._group.groups[part], self._root)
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
            cur = Group(cur, sub_raw, self._root)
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
        _ = chunking_heuristic
        if "scaleoffset" in kwargs:
            _invalid_netcdf_feature("scale-offset filters", self._root.invalid_netcdf)
            raise NotImplementedError("scale-offset HDF5 filters are not supported by netcdf-rust writer")
        if kwargs:
            unexpected = ", ".join(repr(k) for k in sorted(kwargs))
            raise TypeError(f"create_variable() got unexpected keyword argument(s): {unexpected}")

        if "/" in name:
            target_group, leaf = self._resolve_target_group(name)
            return target_group.create_variable(
                leaf,
                dimensions=dimensions,
                dtype=dtype,
                data=data,
                fillvalue=fillvalue,
                chunks=chunks,
                compression=compression,
                compression_opts=compression_opts,
                shuffle=shuffle,
                fletcher32=fletcher32,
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
                    self._group.createDimension(dim_name, int(dim_len))

        compat_dtype, special_kind = _normalize_create_var_dtype(
            self,
            dtype,
            data,
            invalid_netcdf=self._root.invalid_netcdf,
        )

        zlib = False
        complevel = 4
        extra_comp: str | None = None
        if compression is not None:
            norm_comp = compression.strip().lower()
            if norm_comp in {"gzip", "zlib", "deflate"}:
                zlib = True
                if compression_opts is not None:
                    complevel = int(compression_opts)
            else:
                extra_comp = norm_comp
                if isinstance(compression_opts, int):
                    complevel = int(compression_opts)

        chunksizes: tuple[int, ...] | None
        if chunks is None or chunks is False:
            chunksizes = None
        elif chunks is True:
            chunksizes = tuple(max(1, self._group._lookup_dimension(d).size) for d in dim_tuple)
        else:
            chunksizes = tuple(int(c) for c in chunks)

        create_kwargs: dict[str, Any] = {
            "zlib": zlib,
            "complevel": complevel,
            "shuffle": bool(shuffle),
            "fletcher32": bool(fletcher32),
            "chunksizes": chunksizes,
            "fill_value": fillvalue if fillvalue is not None else False,
        }
        if extra_comp is not None:
            create_kwargs["compression"] = extra_comp

        raw_var = self._group.createVariable(name, compat_dtype, dim_tuple, **create_kwargs)
        raw_var.set_auto_maskandscale(False)
        if special_kind in {"c64", "c128"}:
            udt = dict(getattr(raw_var, "_udt_info", None) or {})
            udt["complex_kind"] = special_kind
            object.__setattr__(raw_var, "_udt_info", udt)

        wrapped = Variable(self, raw_var)
        if data is not None:
            wrapped[...] = data
        return wrapped

    def resize_dimension(self, dim: str, size: int) -> None:
        """Resize an unlimited dimension and all variables referencing it."""
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ValueError(f"Dimension size must be a non-negative integer, got {size!r}")
        dim_obj = self._group._lookup_dimension(dim)
        if not dim_obj.isunlimited():
            raise ValueError(f"Dimension {dim!r} is not unlimited and thus cannot be resized.")

        root_ds = self._root._ds
        if root_ds._closed:
            raise ValueError("I/O operation on closed file")
        if root_ds._mode == "r":
            raise PermissionError("Cannot resize dimension on a read-only file")

        old_size = int(dim_obj.size)
        if size == old_size:
            return

        owner_grp = dim_obj.group() if callable(getattr(dim_obj, "group", None)) else self._group
        search_root = owner_grp if isinstance(owner_grp, _compat.Group) else self._group

        if root_ds._editor is not None:
            dim_obj.size = size
            for grp in _iter_group_tree(search_root):
                for raw_var in grp.variables.values():
                    if dim in raw_var.dimensions and grp._lookup_dimension(dim) is dim_obj:
                        prefix = "" if grp.path == "/" else grp.path
                        full_path = f"{prefix}/{raw_var.name}"
                        root_ds._editor.resize_dataset(full_path, list(raw_var.shape))
        else:
            dim_obj.size = size
            for grp in _iter_group_tree(search_root):
                for raw_var in grp.variables.values():
                    if dim in raw_var.dimensions and grp._lookup_dimension(dim) is dim_obj:
                        _resize_staged_variable_buffer(raw_var, raw_var.shape)

        object.__setattr__(root_ds, "_dirty", True)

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
                cur = Group(cur, cur._group.groups[part], self._root)
                if is_last:
                    return cur
            elif is_last and part in cur._group.variables:
                return Variable(cur, cur._group.variables[part])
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

    def __repr__(self) -> str:
        dims = ", ".join(f"{k}: {v.size}" for k, v in self.dimensions.items())
        return (
            f"<netcdfrust.compat_h5netcdf.Group {self.name!r} "
            f"({len(self.groups)} groups, {len(self.variables)} variables, dims={{{dims}}})>"
        )


class File(Group):
    """``h5netcdf.File`` compatible container backed by pure-Rust NetCDF-4 reader/writer."""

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

        compat_mode = "x" if mode == "w-" else mode
        ds = _compat.Dataset(
            path,
            mode=compat_mode,
            format=format,
            phony_dims=phony_dims,
            **kwargs,
        )
        ds.set_auto_maskandscale(False)
        self._ds = ds
        self._mode = mode
        self._invalid_netcdf = invalid_netcdf
        self._decode_vlen_strings = decode_vlen_strings
        super().__init__(None, ds, self)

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
        status = "open" if self.isopen else "closed"
        return f"<netcdfrust.compat_h5netcdf.File {self.filename!r} (mode={self._mode!r}, {status})>"


legacyapi = types.ModuleType("netcdfrust.compat_h5netcdf.legacyapi")
legacyapi.__doc__ = "Pure-Rust ``h5netcdf.legacyapi`` compatibility shim backed by ``netcdfrust.compat``."
legacyapi.Dataset = _compat.Dataset  # type: ignore[attr-defined]
legacyapi.Group = _compat.Group  # type: ignore[attr-defined]
legacyapi.Variable = _compat.Variable  # type: ignore[attr-defined]
legacyapi.Dimension = _compat.Dimension  # type: ignore[attr-defined]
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
    "Variable",
    "legacyapi",
]
