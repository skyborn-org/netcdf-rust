"""Shared slice normalization and lightweight Python Dataset wrapper."""

from __future__ import annotations

import io
import os
from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np

from ._netcdfrust_rs import NcFileHandle

_SUPPORTED_NUMPY_DTYPES = frozenset(
    {"i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", "f4", "f8", "S1", "object"}
)


def dtype_from_tag(tag: str) -> np.dtype[Any]:
    """Convert internal netcdf-rust type tag to a NumPy dtype."""
    if tag in _SUPPORTED_NUMPY_DTYPES:
        return np.dtype(tag)
    raise TypeError(f"Unsupported NetCDF variable dtype for array conversion: {tag!r}")


def open_handle(
    filename_or_obj: Any,
    *,
    chunk_cache_bytes: int = 64 * 1024 * 1024,
    chunk_cache_slots: int = 521,
    lossy_metadata: bool = False,
) -> tuple[NcFileHandle, str | None]:
    """Open a file path, bytes-like object, or BytesIO into a lock-free ``NcFileHandle``."""
    if isinstance(filename_or_obj, (str, os.PathLike)):
        path_str = os.fspath(filename_or_obj)
        handle = NcFileHandle.open(
            path_str,
            chunk_cache_bytes=chunk_cache_bytes,
            chunk_cache_slots=chunk_cache_slots,
            lossy_metadata=lossy_metadata,
        )
        return handle, path_str
    if isinstance(filename_or_obj, (bytes, bytearray, memoryview)):
        raw = bytes(filename_or_obj)
        return (
            NcFileHandle.from_bytes(
                raw,
                chunk_cache_bytes=chunk_cache_bytes,
                chunk_cache_slots=chunk_cache_slots,
                lossy_metadata=lossy_metadata,
            ),
            None,
        )
    if isinstance(filename_or_obj, io.BytesIO) or callable(getattr(filename_or_obj, "read", None)):
        pos = filename_or_obj.tell() if callable(getattr(filename_or_obj, "tell", None)) else None
        try:
            raw = filename_or_obj.read()
        finally:
            if pos is not None and callable(getattr(filename_or_obj, "seek", None)):
                filename_or_obj.seek(pos)
        return (
            NcFileHandle.from_bytes(
                bytes(raw),
                chunk_cache_bytes=chunk_cache_bytes,
                chunk_cache_slots=chunk_cache_slots,
                lossy_metadata=lossy_metadata,
            ),
            None,
        )
    raise TypeError(f"Unsupported NetCDF source type: {type(filename_or_obj)!r}")


def normalize_basic_key(
    key: Any,
    shape: tuple[int, ...],
) -> tuple[list[tuple[bool, int, int, int]], tuple[int, ...], tuple[Any, ...]]:
    """Normalize a Python/xarray basic index tuple into positive-step Rust slice specs.

    Returns ``(rust_selections, flip_axes, python_tuple)`` where ``flip_axes`` records
    output axis indices that had a negative step and require ``[::-1]`` reversal.
    """
    if not isinstance(key, tuple):
        key_tuple: tuple[Any, ...] = (key,)
    else:
        key_tuple = key

    expanded: list[Any] = []
    ellipsis_seen = False
    for item in key_tuple:
        if item is Ellipsis:
            if ellipsis_seen:
                raise IndexError("an index can only have a single ellipsis ('...')")
            ellipsis_seen = True
            non_ell = sum(1 for x in key_tuple if x is not Ellipsis)
            fill = len(shape) - non_ell
            if fill < 0:
                raise IndexError("too many indices for array")
            expanded.extend([slice(None)] * fill)
        else:
            expanded.append(item)

    if len(expanded) < len(shape):
        expanded.extend([slice(None)] * (len(shape) - len(expanded)))
    elif len(expanded) > len(shape):
        raise IndexError(
            f"too many indices for array: array is {len(shape)}-dimensional, "
            f"but {len(expanded)} were indexed"
        )

    rust_selections: list[tuple[bool, int, int, int]] = []
    flip_axes: list[int] = []
    out_axis = 0

    for dim_idx, elem in enumerate(expanded):
        dim_len = shape[dim_idx]
        if isinstance(elem, (int, np.integer)):
            idx = int(elem)
            if idx < 0:
                idx += dim_len
            if idx < 0 or idx >= dim_len:
                raise IndexError(
                    f"index {elem} is out of bounds for axis {dim_idx} with size {dim_len}"
                )
            rust_selections.append((False, idx, 0, 0))
        elif isinstance(elem, slice):
            start, stop, step = elem.indices(dim_len)
            if step > 0:
                if stop <= start:
                    rust_selections.append((True, 0, 0, 1))
                else:
                    rust_selections.append((True, start, stop, step))
            else:
                # Negative step: compute equivalent ascending slice, then flip the output axis.
                indices = range(start, stop, step)
                if len(indices) == 0:
                    rust_selections.append((True, 0, 0, 1))
                else:
                    min_idx = indices[-1]
                    max_idx = indices[0] + 1
                    rust_selections.append((True, min_idx, max_idx, -step))
                    flip_axes.append(out_axis)
            out_axis += 1
        else:
            raise IndexError(f"unsupported index element type: {type(elem)!r}")

    return rust_selections, tuple(flip_axes), tuple(expanded)


def _slice_object_list(
    raw: list[Any],
    shape: tuple[int, ...],
    rust_sel: list[tuple[bool, int, int, int]],
    py_key: tuple[Any, ...],
) -> np.ndarray:
    arr: np.ndarray[Any, Any] = np.empty(len(raw), dtype=object)
    arr[:] = raw
    sliced = arr.reshape(shape)[py_key]
    if all(not is_slice for is_slice, _, _, _ in rust_sel):
        out: np.ndarray[Any, Any] = np.empty((), dtype=object)
        out[()] = sliced
        return out
    return np.asarray(sliced, dtype=object)


def read_var_slice(
    handle: NcFileHandle,
    name: str,
    shape: tuple[int, ...],
    dtype_tag: str,
    key: Any,
    group_path: str | None = None,
) -> np.ndarray:
    """Read an arbitrary basic slice from ``NcFileHandle`` into a NumPy array."""
    rust_sel, flip_axes, py_key = normalize_basic_key(key, shape)

    if len(shape) == 0:
        raw = handle.read_variable(name, group_path=group_path)
        if isinstance(raw, list):
            scalar_out: np.ndarray[Any, Any] = np.empty((), dtype=object)
            scalar_out[()] = raw[0] if len(raw) == 1 else raw
            return scalar_out
        out = np.asarray(raw)
    elif dtype_tag == "object":
        raw = handle.read_variable(name, group_path=group_path)
        return _slice_object_list(raw, shape, rust_sel, py_key)
    else:
        raw = handle.read_slice(name, rust_sel, group_path=group_path)
        if isinstance(raw, list):
            return _slice_object_list(raw, shape, rust_sel, py_key)
        out = np.asarray(raw)

    if dtype_tag == "S1":
        out = out.view("S1")

    if flip_axes:
        slices = tuple(slice(None, None, -1) if i in flip_axes else slice(None) for i in range(out.ndim))
        out = np.ascontiguousarray(out[slices])

    return out


class NetcdfVariable:
    """Lightweight variable view on a ``NetcdfDataset``."""

    def __init__(
        self,
        handle: NcFileHandle,
        name: str,
        dimensions: tuple[str, ...],
        shape: tuple[int, ...],
        dtype_tag: str,
        attributes: dict[str, Any],
        group_path: str | None = None,
    ) -> None:
        self._handle = handle
        self.name = name
        self.dimensions = dimensions
        self.shape = shape
        self._dtype_tag = dtype_tag
        self.dtype = dtype_from_tag(dtype_tag)
        self.attrs = attributes
        self._group_path = group_path

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        total = 1
        for dim in self.shape:
            total *= dim
        return total

    def __getitem__(self, key: Any) -> np.ndarray:
        return read_var_slice(
            self._handle,
            self.name,
            self.shape,
            self._dtype_tag,
            key,
            group_path=self._group_path,
        )

    def __repr__(self) -> str:
        return f"<NetcdfVariable {self.name!r} dims={self.dimensions} shape={self.shape} dtype={self.dtype}>"


class _VariableMapping(Mapping[str, NetcdfVariable]):
    def __init__(self, vars_dict: dict[str, NetcdfVariable]) -> None:
        self._vars = vars_dict

    def __getitem__(self, key: str) -> NetcdfVariable:
        return self._vars[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._vars)

    def __len__(self) -> int:
        return len(self._vars)


class NetcdfDataset:
    """Lock-free pure-Rust NetCDF file reader with ``netCDF4``-like inspection API."""

    def __init__(
        self,
        filename_or_obj: Any,
        *,
        group: str | None = None,
        chunk_cache_bytes: int = 64 * 1024 * 1024,
        chunk_cache_slots: int = 521,
        lossy_metadata: bool = False,
    ) -> None:
        handle, source_path = open_handle(
            filename_or_obj,
            chunk_cache_bytes=chunk_cache_bytes,
            chunk_cache_slots=chunk_cache_slots,
            lossy_metadata=lossy_metadata,
        )
        self._handle: NcFileHandle | None = handle
        self._source_path = source_path
        self._group_path = group
        dims_list, vars_list, attrs, child_groups = handle.group_metadata(group_path=group)
        self.dimensions: dict[str, int | None] = {
            name: (None if is_unlim else size) for name, size, is_unlim in dims_list
        }
        self._unlimited_dims: set[str] = {name for name, _, is_unlim in dims_list if is_unlim}
        self.attrs: dict[str, Any] = attrs
        self.groups: tuple[str, ...] = tuple(child_groups)
        self._variables: dict[str, NetcdfVariable] = {
            vname: NetcdfVariable(
                handle,
                vname,
                tuple(vdims),
                tuple(vshape),
                vdtype,
                vattrs,
                group_path=group,
            )
            for vname, vdims, vshape, vdtype, vattrs in vars_list
        }
        self.variables = _VariableMapping(self._variables)

    @property
    def file_format(self) -> str:
        if self._handle is None:
            raise RuntimeError("NetcdfDataset is closed")
        return self._handle.format

    def __getitem__(self, key: str) -> NetcdfVariable:
        return self._variables[key]

    def __contains__(self, key: object) -> bool:
        return key in self._variables

    def close(self) -> None:
        self._handle = None
        self._variables.clear()

    def __enter__(self) -> NetcdfDataset:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def __repr__(self) -> str:
        fmt = self._handle.format if self._handle is not None else "CLOSED"
        return (
            f"<NetcdfDataset format={fmt!r} dims={len(self.dimensions)} "
            f"vars={len(self._variables)}>"
        )


def open(
    filename_or_obj: Any,
    *,
    group: str | None = None,
    chunk_cache_bytes: int = 64 * 1024 * 1024,
    chunk_cache_slots: int = 521,
    lossy_metadata: bool = False,
) -> NetcdfDataset:
    """Open a NetCDF-3 (CDF-1/2/5) or NetCDF-4/HDF5 file using pure Rust."""
    return NetcdfDataset(
        filename_or_obj,
        group=group,
        chunk_cache_bytes=chunk_cache_bytes,
        chunk_cache_slots=chunk_cache_slots,
        lossy_metadata=lossy_metadata,
    )


def open_dataset(filename_or_obj: Any, **kwargs: Any) -> Any:
    """Convenience wrapper calling ``xarray.open_dataset(..., engine='netcdf-rust')``."""
    import xarray as xr

    kwargs.setdefault("engine", "netcdf-rust")
    return xr.open_dataset(filename_or_obj, **kwargs)
