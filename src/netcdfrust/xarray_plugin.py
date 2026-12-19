"""Lock-free xarray BackendEntrypoint backed by pure-Rust netcdf-reader / hdf5-reader."""

from __future__ import annotations

import errno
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
from .dataset import (
    DEFAULT_CHUNK_CACHE_BYTES,
    dtype_from_tag,
    open_handle,
    read_var_slice,
    resolve_open_options,
)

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


_FileIdentity = tuple[int, int, int, int]
_HandleKey = tuple[str, int, int, int, int, int, int, bool, int | None, int | None]


def _stat_identity(path: str) -> _FileIdentity:
    st = os.stat(path)
    return (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size)


class _PoolEntry:
    __slots__ = ("handle", "identity", "key", "owners")

    def __init__(self, key: _HandleKey, identity: _FileIdentity, handle: NcFileHandle) -> None:
        self.key = key
        self.identity = identity
        self.handle = handle
        self.owners: weakref.WeakSet[NetcdfRustDataStore] = weakref.WeakSet()


class FileHandlePool:
    """Thread-safe bounded LRU pool of path-backed ``NcFileHandle`` objects.

    Handles are pinned on active stores for zero-stat, zero-lock steady-state reads.
    When an entry is evicted or explicitly cleared, owning stores fall back to
    identity-verified reopening on the next read so replaced files never serve stale
    metadata.
    """

    def __init__(self, max_open_files: int | None = None) -> None:
        self._lock = threading.Lock()
        self._handles: OrderedDict[_HandleKey, _PoolEntry] = OrderedDict()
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
            self._evict_locked(self._max)

    def __len__(self) -> int:
        with self._lock:
            return len(self._handles)

    def _unpin_entry_locked(self, entry: _PoolEntry) -> None:
        for owner in list(entry.owners):
            if owner._handle_key == entry.key:
                owner._pinned_handle = None
                owner._handle_key = None
        entry.owners.clear()

    def _evict_locked(self, limit: int) -> None:
        while len(self._handles) > limit:
            _k, evicted = self._handles.popitem(last=False)
            self._unpin_entry_locked(evicted)

    def acquire_pinned(
        self,
        path: str,
        *,
        owner: NetcdfRustDataStore | None,
        chunk_cache_bytes: int,
        chunk_cache_slots: int,
        lossy_metadata: bool,
        max_read_bytes: int | None = None,
        num_threads: int | None = None,
        expected_identity: _FileIdentity | None = None,
    ) -> tuple[NcFileHandle, _FileIdentity, _HandleKey]:
        identity = _stat_identity(path)
        if expected_identity is not None and identity != expected_identity:
            raise OSError(errno.ESTALE, f"file changed since open: {path!r}")
        key: _HandleKey = (
            path,
            identity[0],
            identity[1],
            identity[2],
            identity[3],
            chunk_cache_bytes,
            chunk_cache_slots,
            lossy_metadata,
            max_read_bytes,
            num_threads,
        )
        with self._lock:
            entry = self._handles.get(key)
            if entry is not None:
                self._handles.move_to_end(key)
                if owner is not None:
                    entry.owners.add(owner)
                return entry.handle, entry.identity, key
            # Evict down below capacity before opening so peak open fds stay bounded.
            self._evict_locked(max(0, self._max - 1))

        handle = NcFileHandle.open(
            path,
            chunk_cache_bytes=chunk_cache_bytes,
            chunk_cache_slots=chunk_cache_slots,
            lossy_metadata=lossy_metadata,
            max_read_bytes=max_read_bytes,
            num_threads=num_threads,
        )
        with self._lock:
            existing = self._handles.get(key)
            if existing is not None:
                self._handles.move_to_end(key)
                if owner is not None:
                    existing.owners.add(owner)
                return existing.handle, existing.identity, key
            # Drop only unowned stale entries for the same path so active stores remain pinned.
            for stale_key in [
                k for k, ent in self._handles.items() if k[0] == path and not ent.owners
            ]:
                self._handles.pop(stale_key, None)
            self._evict_locked(max(0, self._max - 1))
            entry = _PoolEntry(key, identity, handle)
            if owner is not None:
                entry.owners.add(owner)
            self._handles[key] = entry
        return handle, identity, key

    def acquire(
        self,
        path: str,
        *,
        chunk_cache_bytes: int,
        chunk_cache_slots: int,
        lossy_metadata: bool,
        max_read_bytes: int | None = None,
        num_threads: int | None = None,
    ) -> NcFileHandle:
        handle, _identity, _key = self.acquire_pinned(
            path,
            owner=None,
            chunk_cache_bytes=chunk_cache_bytes,
            chunk_cache_slots=chunk_cache_slots,
            lossy_metadata=lossy_metadata,
            max_read_bytes=max_read_bytes,
            num_threads=num_threads,
        )
        return handle

    def release(self, key: _HandleKey, owner: NetcdfRustDataStore) -> None:
        with self._lock:
            entry = self._handles.get(key)
            if entry is None:
                return
            entry.owners.discard(owner)
            if not entry.owners:
                self._handles.pop(key, None)

    def discard(self, path: str) -> None:
        with self._lock:
            for key in [k for k in self._handles if k[0] == path]:
                entry = self._handles.pop(key)
                self._unpin_entry_locked(entry)

    def clear(self) -> None:
        with self._lock:
            for entry in self._handles.values():
                self._unpin_entry_locked(entry)
            self._handles.clear()


_POOL = FileHandlePool()


def clear_file_cache() -> None:
    """Close every pooled file handle; active stores reopen lazily with identity checks."""
    _POOL.clear()


_StoreParams = tuple[
    str,
    str | None,
    int,
    int,
    bool,
    int | None,
    int | None,
    _FileIdentity | None,
]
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
    max_read_bytes: int | None,
    num_threads: int | None,
    file_identity: _FileIdentity | None,
) -> NetcdfRustDataStore:
    """Shared metadata-free store for unpickled worker tasks (no file is opened here)."""
    params: _StoreParams = (
        source_path,
        group_path,
        chunk_cache_bytes,
        chunk_cache_slots,
        lossy_metadata,
        max_read_bytes,
        num_threads,
        file_identity,
    )
    with _LAZY_STORES_LOCK:
        store = _LAZY_STORES.get(params)
        if store is None:
            store = NetcdfRustDataStore.__new__(NetcdfRustDataStore)
            store._init_fields(
                source_path,
                group_path,
                chunk_cache_bytes,
                chunk_cache_slots,
                lossy_metadata,
                max_read_bytes=max_read_bytes,
                num_threads=num_threads,
                max_open_files=None,
                pool=_POOL,
                file_identity=file_identity,
                handle_key=None,
                pinned_handle=None,
            )
            _LAZY_STORES[params] = store
        return store


_BackendArrayState = tuple[
    str | None,
    int,
    int,
    bool,
    int | None,
    int | None,
    _FileIdentity | None,
    str,
    tuple[int, ...],
    str,
    str | None,
]


class NetcdfRustBackendArray(BackendArray):
    """Lock-free lazy xarray ``BackendArray`` delegating basic slices to a pinned ``NcFileHandle``."""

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

    def __getstate__(self) -> _BackendArrayState:
        if self.datastore._source_path is None:
            raise TypeError("Cannot pickle NetcdfRustBackendArray opened from in-memory bytes")
        return (
            self.datastore._source_path,
            self.datastore._chunk_cache_bytes,
            self.datastore._chunk_cache_slots,
            self.datastore._lossy_metadata,
            self.datastore._max_read_bytes,
            self.datastore._num_threads,
            self.datastore._file_identity,
            self.var_name,
            self.shape,
            self.dtype_tag,
            self.group_path,
        )

    def __setstate__(self, state: _BackendArrayState) -> None:
        (
            source_path,
            chunk_cache_bytes,
            chunk_cache_slots,
            lossy_metadata,
            max_read_bytes,
            num_threads,
            file_identity,
            var_name,
            shape,
            dtype_tag,
            group_path,
        ) = state
        if source_path is None:
            raise RuntimeError("Cannot unpickle NetcdfRustBackendArray opened from in-memory bytes")
        self.datastore = _lazy_store(
            source_path,
            group_path,
            chunk_cache_bytes,
            chunk_cache_slots,
            lossy_metadata,
            max_read_bytes,
            num_threads,
            file_identity,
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
        handle = self.datastore._pinned_handle
        if handle is None:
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

    Path-backed stores pin the opened handle and its ``(dev, ino, mtime_ns, size)``
    identity so steady-state chunk reads issue zero ``os.stat`` syscalls and take
    no global pool lock. Specifying ``max_open_files`` attaches an isolated
    ``FileHandlePool`` to this store without mutating the process-wide pool.
    """

    def __init__(
        self,
        filename_or_obj: Any,
        *,
        group: str | None = None,
        lock: Any = None,
        chunk_cache_bytes: int = DEFAULT_CHUNK_CACHE_BYTES,
        chunk_cache_slots: int = 521,
        lossy_metadata: bool = False,
        max_open_files: int | None = None,
        max_read_bytes: int | None = None,
        num_threads: int | None = None,
    ) -> None:
        _ = lock  # Accepted for API parity with netcdf4/h5netcdf; netcdf-rust is lock-free.
        eff_cache, eff_slots, eff_lossy, eff_max_read, eff_threads = resolve_open_options(
            chunk_cache_bytes=chunk_cache_bytes,
            chunk_cache_slots=chunk_cache_slots,
            lossy_metadata=lossy_metadata,
            max_read_bytes=max_read_bytes,
            num_threads=num_threads,
        )
        source_path: str | None
        pool: FileHandlePool | None
        identity: _FileIdentity | None
        handle_key: _HandleKey | None
        if isinstance(filename_or_obj, (str, os.PathLike)):
            source_path = os.fspath(filename_or_obj)
            pool = FileHandlePool(max_open_files=max_open_files) if max_open_files is not None else _POOL
            handle, identity, handle_key = pool.acquire_pinned(
                source_path,
                owner=self,
                chunk_cache_bytes=eff_cache,
                chunk_cache_slots=eff_slots,
                lossy_metadata=eff_lossy,
                max_read_bytes=eff_max_read,
                num_threads=eff_threads,
            )
        else:
            if max_open_files is not None and max_open_files < 1:
                raise ValueError("max_open_files must be >= 1")
            handle, source_path = open_handle(
                filename_or_obj,
                chunk_cache_bytes=eff_cache,
                chunk_cache_slots=eff_slots,
                lossy_metadata=eff_lossy,
                max_read_bytes=eff_max_read,
                num_threads=eff_threads,
            )
            pool = None
            identity = None
            handle_key = None
        self._init_fields(
            source_path,
            group,
            eff_cache,
            eff_slots,
            eff_lossy,
            max_read_bytes=eff_max_read,
            num_threads=eff_threads,
            max_open_files=max_open_files,
            pool=pool,
            file_identity=identity,
            handle_key=handle_key,
            pinned_handle=handle,
        )
        self._load_metadata(handle)

    def _init_fields(
        self,
        source_path: str | None,
        group: str | None,
        chunk_cache_bytes: int,
        chunk_cache_slots: int,
        lossy_metadata: bool,
        *,
        max_read_bytes: int | None,
        num_threads: int | None,
        max_open_files: int | None,
        pool: FileHandlePool | None,
        file_identity: _FileIdentity | None,
        handle_key: _HandleKey | None,
        pinned_handle: NcFileHandle | None,
    ) -> None:
        self._source_path = source_path
        self._group_path = group
        self._chunk_cache_bytes = chunk_cache_bytes
        self._chunk_cache_slots = chunk_cache_slots
        self._lossy_metadata = lossy_metadata
        self._max_read_bytes = max_read_bytes
        self._num_threads = num_threads
        self._max_open_files = max_open_files
        self._pool = pool
        self._file_identity = file_identity
        self._handle_key = handle_key
        self._pinned_handle = pinned_handle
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
        state["_pinned_handle"] = None
        state["_handle_key"] = None
        state["_pool"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        if self._source_path is not None:
            self._pool = (
                FileHandlePool(max_open_files=self._max_open_files)
                if self._max_open_files is not None
                else _POOL
            )

    def _reopen_handle(self) -> NcFileHandle:
        if self._source_path is None:
            raise RuntimeError("NetcdfRustDataStore is closed")
        pool = self._pool if self._pool is not None else _POOL
        handle, identity, handle_key = pool.acquire_pinned(
            self._source_path,
            owner=self,
            chunk_cache_bytes=self._chunk_cache_bytes,
            chunk_cache_slots=self._chunk_cache_slots,
            lossy_metadata=self._lossy_metadata,
            max_read_bytes=self._max_read_bytes,
            num_threads=self._num_threads,
            expected_identity=self._file_identity,
        )
        self._file_identity = identity
        self._handle_key = handle_key
        self._pinned_handle = handle
        return handle

    def _require_handle(self) -> NcFileHandle:
        if self._closed:
            raise RuntimeError("NetcdfRustDataStore is closed")
        handle = self._pinned_handle
        if handle is not None:
            return handle
        return self._reopen_handle()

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
        self._closed = True
        handle = self._pinned_handle
        key = self._handle_key
        pool = self._pool
        self._pinned_handle = None
        self._handle_key = None
        if self._source_path is not None and key is not None and pool is not None:
            pool.release(key, self)
        del handle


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
        "max_read_bytes",
        "num_threads",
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
        chunk_cache_bytes: int = DEFAULT_CHUNK_CACHE_BYTES,
        chunk_cache_slots: int = 521,
        lossy_metadata: bool = False,
        max_open_files: int | None = None,
        max_read_bytes: int | None = None,
        num_threads: int | None = None,
    ) -> xr.Dataset:
        store = NetcdfRustDataStore(
            filename_or_obj,
            group=group,
            lock=lock,
            chunk_cache_bytes=chunk_cache_bytes,
            chunk_cache_slots=chunk_cache_slots,
            lossy_metadata=lossy_metadata,
            max_open_files=max_open_files,
            max_read_bytes=max_read_bytes,
            num_threads=num_threads,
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
