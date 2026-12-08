"""Lock-free xarray BackendEntrypoint backed by pure-Rust netcdf-reader / hdf5-reader."""

from __future__ import annotations

import io
import os
from collections.abc import Iterable
from typing import Any

import numpy as np
import xarray as xr
from xarray.backends.common import AbstractDataStore, BackendArray, BackendEntrypoint

from ._netcdfrust_rs import NcFileHandle
from .dataset import dtype_from_tag, open_handle, read_var_slice

_NETCDF_EXTENSIONS = frozenset({".nc", ".nc4", ".cdf"})
_CDF_MAGICS = (b"CDF\x01", b"CDF\x02", b"CDF\x05")
_HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"


def _is_netcdf_magic(head: bytes) -> bool:
    return (len(head) >= 4 and head[:4] in _CDF_MAGICS) or (
        len(head) >= 8 and head[:8] == _HDF5_MAGIC
    )


class NetcdfRustBackendArray(BackendArray):
    """Lock-free lazy xarray ``BackendArray`` delegating basic slices to ``NcFileHandle``."""

    def __init__(
        self,
        datastore: NetcdfRustDataStore,
        var_name: str,
        shape: tuple[int, ...],
        dtype_tag: str,
        group_path: str | None = None,
    ) -> None:
        self.datastore = datastore
        self.var_name = var_name
        self.shape = shape
        self.dtype_tag = dtype_tag
        self.dtype = dtype_from_tag(dtype_tag)
        self.group_path = group_path

    def __getstate__(
        self,
    ) -> tuple[str | None, int, int, bool, str, tuple[int, ...], str, str | None]:
        return (
            self.datastore._source_path,
            self.datastore._chunk_cache_bytes,
            self.datastore._chunk_cache_slots,
            self.datastore._lossy_metadata,
            self.var_name,
            self.shape,
            self.dtype_tag,
            self.group_path,
        )

    def __setstate__(
        self,
        state: tuple[str | None, int, int, bool, str, tuple[int, ...], str, str | None],
    ) -> None:
        (
            source_path,
            chunk_cache_bytes,
            chunk_cache_slots,
            lossy_metadata,
            var_name,
            shape,
            dtype_tag,
            group_path,
        ) = state
        if source_path is None:
            raise RuntimeError("Cannot unpickle NetcdfRustBackendArray opened from in-memory bytes")
        self.datastore = NetcdfRustDataStore(
            source_path,
            group=group_path,
            chunk_cache_bytes=chunk_cache_bytes,
            chunk_cache_slots=chunk_cache_slots,
            lossy_metadata=lossy_metadata,
        )
        self.var_name = var_name
        self.shape = shape
        self.dtype_tag = dtype_tag
        self.dtype = dtype_from_tag(dtype_tag)
        self.group_path = group_path

    def __getitem__(self, key: xr.core.indexing.ExplicitIndexer) -> np.ndarray:
        return xr.core.indexing.explicit_indexing_adapter(
            key,
            self.shape,
            xr.core.indexing.IndexingSupport.BASIC,
            self._getitem,
        )

    def _getitem(self, key: tuple[Any, ...]) -> np.ndarray:
        handle = self.datastore._require_handle()
        return read_var_slice(
            handle,
            self.var_name,
            self.shape,
            self.dtype_tag,
            key,
            group_path=self.group_path,
        )


class NetcdfRustDataStore(AbstractDataStore):
    """Read-only lock-free ``xr.AbstractDataStore`` backed by ``NcFileHandle``."""

    def __init__(
        self,
        filename_or_obj: Any,
        *,
        group: str | None = None,
        lock: Any = None,
        chunk_cache_bytes: int = 64 * 1024 * 1024,
        chunk_cache_slots: int = 521,
        lossy_metadata: bool = False,
    ) -> None:
        _ = lock  # Accepted for API parity with netcdf4/h5netcdf; netcdf-rust is lock-free.
        handle, source_path = open_handle(
            filename_or_obj,
            chunk_cache_bytes=chunk_cache_bytes,
            chunk_cache_slots=chunk_cache_slots,
            lossy_metadata=lossy_metadata,
        )
        self._handle: NcFileHandle | None = handle
        self._source_path = source_path
        self._group_path = group
        self._chunk_cache_bytes = chunk_cache_bytes
        self._chunk_cache_slots = chunk_cache_slots
        self._lossy_metadata = lossy_metadata

        dims_list, vars_list, attrs, _children = handle.group_metadata(group_path=group)
        self._dims = dims_list
        self._vars = vars_list
        self._attrs = attrs

    def _require_handle(self) -> NcFileHandle:
        if self._handle is None:
            if self._source_path is None:
                raise RuntimeError("NetcdfRustDataStore is closed")
            self._handle = NcFileHandle.open(
                self._source_path,
                chunk_cache_bytes=self._chunk_cache_bytes,
                chunk_cache_slots=self._chunk_cache_slots,
                lossy_metadata=self._lossy_metadata,
            )
        return self._handle

    def open_store_variable(
        self,
        name: str,
        dims: list[str],
        shape: list[int],
        dtype_tag: str,
        attrs: dict[str, Any],
    ) -> xr.Variable:
        shape_tuple = tuple(shape)
        backend_array = NetcdfRustBackendArray(
            self,
            name,
            shape_tuple,
            dtype_tag,
            group_path=self._group_path,
        )
        data: Any = xr.core.indexing.LazilyIndexedArray(backend_array)
        encoding: dict[str, Any] = {
            "original_shape": shape_tuple,
            "dtype": backend_array.dtype,
        }
        if self._source_path is not None:
            encoding["source"] = self._source_path
        return xr.Variable(dims, data, dict(attrs), encoding)

    def get_variables(self) -> xr.core.utils.Frozen[Any, xr.Variable]:
        return xr.core.utils.FrozenDict(
            (name, self.open_store_variable(name, dims, shape, dtype_tag, attrs))
            for name, dims, shape, dtype_tag, attrs in self._vars
        )

    def get_attrs(self) -> xr.core.utils.Frozen[Any, Any]:
        return xr.core.utils.Frozen(self._attrs)

    def get_dimensions(self) -> xr.core.utils.Frozen[Any, Any]:
        return xr.core.utils.Frozen({name: size for name, size, _unlim in self._dims})

    def get_encoding(self) -> dict[str, set[str]]:
        return {"unlimited_dims": {name for name, _size, is_unlim in self._dims if is_unlim}}

    def close(self) -> None:
        self._handle = None


class NetcdfRustBackendEntrypoint(BackendEntrypoint):
    """Pure-Rust NetCDF-3/CDF-5 and NetCDF-4 (HDF5) ``xarray.backends.BackendEntrypoint``."""

    description = "Open NetCDF files (.nc, .nc4, .cdf) in Xarray using netcdf-rust"
    url = "https://github.com/skyborn-org/netcdf-rust"
    open_dataset_parameters = (
        "filename_or_obj",
        "mask_and_scale",
        "decode_times",
        "concat_characters",
        "decode_coords",
        "drop_variables",
        "use_cftime",
        "decode_timedelta",
        "group",
        "lock",
        "chunk_cache_bytes",
        "chunk_cache_slots",
        "lossy_metadata",
    )

    def guess_can_open(self, filename_or_obj: Any) -> bool:
        if isinstance(filename_or_obj, (bytes, bytearray)):
            return _is_netcdf_magic(bytes(filename_or_obj[:8]))
        if isinstance(filename_or_obj, memoryview):
            with filename_or_obj[:8] as head:
                return _is_netcdf_magic(head.tobytes())
        if isinstance(filename_or_obj, io.BytesIO):
            if filename_or_obj.closed:
                return False
            pos = filename_or_obj.tell()
            with filename_or_obj.getbuffer() as view:
                return _is_netcdf_magic(view[pos : pos + 8].tobytes())
        if callable(getattr(filename_or_obj, "read", None)):
            if callable(getattr(filename_or_obj, "seek", None)) and callable(
                getattr(filename_or_obj, "tell", None)
            ):
                try:
                    pos = filename_or_obj.tell()
                    head = filename_or_obj.read(8)
                    filename_or_obj.seek(pos)
                    return _is_netcdf_magic(bytes(head))
                except Exception:
                    return False
            return False
        if not isinstance(filename_or_obj, (str, os.PathLike)):
            return False
        path_str = os.fspath(filename_or_obj)
        _, ext = os.path.splitext(path_str)
        if ext.lower() in _NETCDF_EXTENSIONS:
            return True
        try:
            with open(path_str, "rb") as f:
                return _is_netcdf_magic(f.read(8))
        except OSError:
            return False

    def open_dataset(
        self,
        filename_or_obj: Any,
        *,
        mask_and_scale: bool = True,
        decode_times: bool = True,
        concat_characters: bool = True,
        decode_coords: bool = True,
        drop_variables: Iterable[str] | None = None,
        use_cftime: bool | None = None,
        decode_timedelta: bool | None = None,
        group: str | None = None,
        lock: Any = None,
        chunk_cache_bytes: int = 64 * 1024 * 1024,
        chunk_cache_slots: int = 521,
        lossy_metadata: bool = False,
    ) -> xr.Dataset:
        store = NetcdfRustDataStore(
            filename_or_obj,
            group=group,
            lock=lock,
            chunk_cache_bytes=chunk_cache_bytes,
            chunk_cache_slots=chunk_cache_slots,
            lossy_metadata=lossy_metadata,
        )
        with xr.core.utils.close_on_error(store):
            vars_dict, attrs = store.load()
            encoding = store.get_encoding()
            vars_dict, attrs, coord_names = xr.conventions.decode_cf_variables(
                vars_dict,
                attrs,
                mask_and_scale=mask_and_scale,
                decode_times=decode_times,
                concat_characters=concat_characters,
                decode_coords=decode_coords,
                drop_variables=drop_variables,
                use_cftime=use_cftime,
                decode_timedelta=decode_timedelta,
            )
            ds = xr.Dataset(vars_dict, attrs=attrs)
            ds = ds.set_coords(coord_names.intersection(vars_dict))
            ds.set_close(store.close)
            ds.encoding = encoding
        return ds
