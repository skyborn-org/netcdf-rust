"""Lock-free xarray BackendEntrypoint backed by pure-Rust netcdf-reader / hdf5-reader."""

from __future__ import annotations

import io
import os
import threading
import weakref
from collections import OrderedDict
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


def _default_max_open_files() -> int:
    """Cap open handles well below ``RLIMIT_NOFILE`` (leaving room for Dask/Python itself)."""
    cap = 256
    try:
        import resource

        soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        if soft != resource.RLIM_INFINITY:
            cap = min(cap, int(soft) // 2)
    except (ImportError, ValueError, OSError):
        pass
    return max(1, cap)


_HandleKey = tuple[str, int, int, int, int, int, int, bool]


class FileHandlePool:
    """Thread-safe bounded LRU pool of path-backed ``NcFileHandle`` objects.

    Handles are keyed by ``(path, dev, ino, mtime_ns, size, cache params)`` so a replaced
    file is never served from a stale handle. Evicted handles are closed once no reader
    holds them and are transparently reopened on the next ``acquire``.
    """

    def __init__(self, max_open_files: int | None = None) -> None:
        self._lock = threading.Lock()
        self._handles: OrderedDict[_HandleKey, NcFileHandle] = OrderedDict()
        self._max = max_open_files if max_open_files is not None else _default_max_open_files()
        if self._max < 1:
            raise ValueError("max_open_files must be >= 1")

    @property
    def max_open_files(self) -> int:
        return self._max

    @max_open_files.setter
    def max_open_files(self, value: int) -> None:
        if value < 1:
            raise ValueError("max_open_files must be >= 1")
        with self._lock:
            self._max = value
            self._evict_locked()

    def __len__(self) -> int:
        with self._lock:
            return len(self._handles)

    def _evict_locked(self) -> None:
        while len(self._handles) > self._max:
            self._handles.popitem(last=False)

    def acquire(
        self,
        path: str,
        *,
        chunk_cache_bytes: int,
        chunk_cache_slots: int,
        lossy_metadata: bool,
    ) -> NcFileHandle:
        st = os.stat(path)
        key: _HandleKey = (
            path,
            st.st_dev,
            st.st_ino,
            st.st_mtime_ns,
            st.st_size,
            chunk_cache_bytes,
            chunk_cache_slots,
            lossy_metadata,
        )
        with self._lock:
            handle = self._handles.get(key)
            if handle is not None:
                self._handles.move_to_end(key)
                return handle
        handle = NcFileHandle.open(
            path,
            chunk_cache_bytes=chunk_cache_bytes,
            chunk_cache_slots=chunk_cache_slots,
            lossy_metadata=lossy_metadata,
        )
        with self._lock:
            existing = self._handles.get(key)
            if existing is not None:
                self._handles.move_to_end(key)
                return existing
            # Drop stale entries for the same path (file replaced on disk).
            for stale in [k for k in self._handles if k[0] == path]:
                del self._handles[stale]
            self._handles[key] = handle
            self._evict_locked()
        return handle

    def discard(self, path: str) -> None:
        with self._lock:
            for key in [k for k in self._handles if k[0] == path]:
                del self._handles[key]

    def clear(self) -> None:
        with self._lock:
            self._handles.clear()


_POOL = FileHandlePool()


def clear_file_cache() -> None:
    """Close every pooled file handle; they are reopened lazily on next access."""
    _POOL.clear()


_StoreParams = tuple[str, str | None, int, int, bool]
_LAZY_STORES: weakref.WeakValueDictionary[_StoreParams, NetcdfRustDataStore] = (
    weakref.WeakValueDictionary()
)
_LAZY_STORES_LOCK = threading.Lock()


def _lazy_store(
    source_path: str,
    group_path: str | None,
    chunk_cache_bytes: int,
    chunk_cache_slots: int,
    lossy_metadata: bool,
) -> NetcdfRustDataStore:
    """Shared metadata-free store for unpickled worker tasks (no file is opened here)."""
    params: _StoreParams = (
        source_path,
        group_path,
        chunk_cache_bytes,
        chunk_cache_slots,
        lossy_metadata,
    )
    with _LAZY_STORES_LOCK:
        store = _LAZY_STORES.get(params)
        if store is None:
            store = NetcdfRustDataStore.__new__(NetcdfRustDataStore)
            store._init_fields(
                source_path, group_path, chunk_cache_bytes, chunk_cache_slots, lossy_metadata
            )
            _LAZY_STORES[params] = store
        return store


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
        if self.datastore._source_path is None:
            raise TypeError("Cannot pickle NetcdfRustBackendArray opened from in-memory bytes")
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
        self.datastore = _lazy_store(
            source_path, group_path, chunk_cache_bytes, chunk_cache_slots, lossy_metadata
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
    """Read-only lock-free ``xr.AbstractDataStore`` backed by ``NcFileHandle``.

    Path-backed stores borrow handles from a bounded, ``RLIMIT_NOFILE``-aware LRU pool and
    are picklable; in-memory sources keep a private handle and cannot be pickled.
    """

    def __init__(
        self,
        filename_or_obj: Any,
        *,
        group: str | None = None,
        lock: Any = None,
        chunk_cache_bytes: int = 64 * 1024 * 1024,
        chunk_cache_slots: int = 521,
        lossy_metadata: bool = False,
        max_open_files: int | None = None,
    ) -> None:
        _ = lock  # Accepted for API parity with netcdf4/h5netcdf; netcdf-rust is lock-free.
        if max_open_files is not None:
            _POOL.max_open_files = max_open_files
        source_path: str | None
        if isinstance(filename_or_obj, (str, os.PathLike)):
            source_path = os.fspath(filename_or_obj)
            handle = _POOL.acquire(
                source_path,
                chunk_cache_bytes=chunk_cache_bytes,
                chunk_cache_slots=chunk_cache_slots,
                lossy_metadata=lossy_metadata,
            )
            self._mem_handle: NcFileHandle | None = None
        else:
            handle, source_path = open_handle(
                filename_or_obj,
                chunk_cache_bytes=chunk_cache_bytes,
                chunk_cache_slots=chunk_cache_slots,
                lossy_metadata=lossy_metadata,
            )
            self._mem_handle = handle
        self._init_fields(
            source_path, group, chunk_cache_bytes, chunk_cache_slots, lossy_metadata
        )
        self._load_metadata(handle)

    def _init_fields(
        self,
        source_path: str | None,
        group: str | None,
        chunk_cache_bytes: int,
        chunk_cache_slots: int,
        lossy_metadata: bool,
    ) -> None:
        if not hasattr(self, "_mem_handle"):
            self._mem_handle = None
        self._source_path = source_path
        self._group_path = group
        self._chunk_cache_bytes = chunk_cache_bytes
        self._chunk_cache_slots = chunk_cache_slots
        self._lossy_metadata = lossy_metadata
        self._dims: list[Any] | None = None
        self._vars: list[Any] | None = None
        self._attrs: dict[str, Any] | None = None
        self._closed = False

    def _load_metadata(self, handle: NcFileHandle) -> None:
        dims_list, vars_list, attrs, _children = handle.group_metadata(group_path=self._group_path)
        self._dims = dims_list
        self._vars = vars_list
        self._attrs = attrs

    def _metadata(self) -> tuple[list[Any], list[Any], dict[str, Any]]:
        if self._dims is None or self._vars is None or self._attrs is None:
            self._load_metadata(self._require_handle())
        assert self._dims is not None and self._vars is not None and self._attrs is not None
        return self._dims, self._vars, self._attrs

    def __getstate__(self) -> dict[str, Any]:
        if self._source_path is None:
            raise TypeError("Cannot pickle NetcdfRustDataStore opened from in-memory bytes")
        state = dict(self.__dict__)
        state["_mem_handle"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)

    def _require_handle(self) -> NcFileHandle:
        if self._source_path is None:
            if self._mem_handle is None:
                raise RuntimeError("NetcdfRustDataStore is closed")
            return self._mem_handle
        return _POOL.acquire(
            self._source_path,
            chunk_cache_bytes=self._chunk_cache_bytes,
            chunk_cache_slots=self._chunk_cache_slots,
            lossy_metadata=self._lossy_metadata,
        )

    def open_store_variable(
        self,
        name: str,
        dims: list[str],
        shape: list[int],
        dtype_tag: str,
        attrs: dict[str, Any],
        chunk_shape: Iterable[int] | None = None,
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
        if chunk_shape is not None:
            chunks = tuple(int(c) for c in chunk_shape)
            if len(chunks) == len(shape_tuple) and all(c > 0 for c in chunks):
                encoding["preferred_chunks"] = dict(zip(dims, chunks, strict=True))
        if self._source_path is not None:
            encoding["source"] = self._source_path
        return xr.Variable(dims, data, dict(attrs), encoding)

    def get_variables(self) -> xr.core.utils.Frozen[Any, xr.Variable]:
        _dims, vars_list, _attrs = self._metadata()
        return xr.core.utils.FrozenDict(
            (name, self.open_store_variable(name, dims, shape, dtype_tag, attrs, *extra))
            for name, dims, shape, dtype_tag, attrs, *extra in vars_list
        )

    def get_attrs(self) -> xr.core.utils.Frozen[Any, Any]:
        return xr.core.utils.Frozen(self._metadata()[2])

    def get_dimensions(self) -> xr.core.utils.Frozen[Any, Any]:
        return xr.core.utils.Frozen({name: size for name, size, _unlim in self._metadata()[0]})

    def get_encoding(self) -> dict[str, set[str]]:
        return {
            "unlimited_dims": {name for name, _size, is_unlim in self._metadata()[0] if is_unlim}
        }

    def close(self) -> None:
        self._mem_handle = None
        if self._source_path is not None:
            _POOL.discard(self._source_path)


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
        "max_open_files",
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
        max_open_files: int | None = None,
    ) -> xr.Dataset:
        store = NetcdfRustDataStore(
            filename_or_obj,
            group=group,
            lock=lock,
            chunk_cache_bytes=chunk_cache_bytes,
            chunk_cache_slots=chunk_cache_slots,
            lossy_metadata=lossy_metadata,
            max_open_files=max_open_files,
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
