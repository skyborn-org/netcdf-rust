"""Lock-free xarray BackendEntrypoint backed by pure-Rust netcdf-reader / hdf5-reader."""

from __future__ import annotations

import errno
import io
import os
import sys
import threading
import weakref
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import xarray as xr
from xarray.backends.common import AbstractDataStore, BackendArray, BackendEntrypoint, WritableCFDataStore

from ._formats import (
    ARCHIVE_SUFFIXES as _ARCHIVE_SUFFIXES,
    COMPRESSED_SUFFIXES as _COMPRESSED_NETCDF_SUFFIXES,
    HDF5_MAGIC as _HDF5_MAGIC,
    SUPPORTED_EXTENSIONS as _NETCDF_EXTENSIONS,
    is_supported_magic as _is_supported_magic,
)
from ._netcdfrust_rs import NcFileHandle
from .budget import coerce_planner_policy, get_active_resource_budget
from .dataset import (
    DEFAULT_CHUNK_CACHE_BYTES,
    _freeze_mapping_key,
    _normalize_storage_and_preemption,
    _open_handle_resolved,
    _require_xarray_datatree,
    _resolve_io_and_policy,
    _resolve_mf_open_kwargs,
    _resolve_open_options_with_limits,
    _validate_optional_non_negative_int,
    encode_vlen_strings_as_bytes,
    normalize_basic_key,
    normalize_phony_dims,
    read_var_slice,
    read_var_vectorized,
    resolve_dtype_from_tag,
)


def _has_hdf5_user_block_magic(total_len: int, read_at: Any) -> bool:
    """Mirror ``netcdf_reader::detect_hdf5_user_block`` across 512, 1024, 2048, ..."""
    offset = 512
    while offset + 8 <= total_len:
        if read_at(offset) == _HDF5_MAGIC:
            return True
        offset *= 2
    return False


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
_HandleKey = tuple[
    str,
    int,
    int,
    int,
    int,
    int,
    int,
    bool,
    int | None,
    int | None,
    str,
    float | None,
    int | None,
    int | None,
    int | None,
    bool,
    bool,
    bool,
    str | None,
    str | None,
    int | None,
    int | None,
    Any,
    Any,
]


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
        self._cond = threading.Condition(self._lock)
        self._opening: set[_HandleKey] = set()
        self._in_flight = 0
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
            self._cond.notify_all()

    def __len__(self) -> int:
        with self._lock:
            return len(self._handles)

    def _unpin_entry_locked(self, entry: _PoolEntry) -> None:
        for owner in list(entry.owners):
            with owner._handle_lock:
                if owner._handle_key == entry.key:
                    owner._pinned_handle = None
                    owner._handle_key = None
        entry.owners.clear()

    def _evict_locked(self, limit: int) -> None:
        while len(self._handles) > limit:
            _k, evicted = self._handles.popitem(last=False)
            self._unpin_entry_locked(evicted)

    @staticmethod
    def _bind_owner_locked(
        owner: NetcdfRustDataStore | None,
        entry: _PoolEntry,
        *,
        bind_owner: bool,
    ) -> tuple[NcFileHandle, _FileIdentity, _HandleKey]:
        if owner is None:
            return entry.handle, entry.identity, entry.key
        if not bind_owner:
            entry.owners.add(owner)
            return entry.handle, entry.identity, entry.key
        with owner._handle_lock:
            if owner._closed:
                raise RuntimeError("NetcdfRustDataStore is closed")
            existing_handle = owner._pinned_handle
            if existing_handle is not None:
                return existing_handle, owner._file_identity or entry.identity, owner._handle_key or entry.key
            owner._file_identity = entry.identity
            owner._handle_key = entry.key
            owner._pinned_handle = entry.handle
            entry.owners.add(owner)
            return entry.handle, entry.identity, entry.key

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
        storage_mode: str = "auto",
        chunk_cache_preemption: float | None = None,
        max_chunk_bytes: int | None = None,
        max_object_header_bytes: int | None = None,
        max_metadata_cache_bytes: int | None = None,
        evict_on_close: bool = False,
        allow_external_files: bool = False,
        allow_external_links: bool = False,
        external_base_dir: str | None = None,
        phony_dims: str | None = None,
        security: Any = None,
        io_concurrency: int | None = None,
        io_prefetch_bytes: int | None = None,
        policy: Any = None,
        expected_identity: _FileIdentity | None = None,
        bind_owner: bool = False,
    ) -> tuple[NcFileHandle, _FileIdentity, _HandleKey]:
        eff_phony = normalize_phony_dims(phony_dims)
        policy_dict: dict[str, Any] | None = None
        if policy is not None:
            if isinstance(policy, Mapping):
                policy_dict = dict(policy)
            else:
                coerced = coerce_planner_policy(policy)
                policy_dict = coerced.to_dict() if coerced is not None else None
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
            storage_mode,
            chunk_cache_preemption,
            max_chunk_bytes,
            max_object_header_bytes,
            max_metadata_cache_bytes,
            evict_on_close,
            allow_external_files,
            allow_external_links,
            external_base_dir,
            eff_phony,
            io_concurrency,
            io_prefetch_bytes,
            _freeze_mapping_key(policy_dict),
            _freeze_mapping_key(security),
        )
        with self._lock:
            while True:
                entry = self._handles.get(key)
                if entry is not None:
                    self._handles.move_to_end(key)
                    return self._bind_owner_locked(owner, entry, bind_owner=bind_owner)
                if key in self._opening:
                    self._cond.wait()
                    continue
                # Reserve a slot before releasing the lock so concurrent misses
                # never open more than `self._max` simultaneous handles.
                self._evict_locked(max(0, self._max - 1 - self._in_flight))
                if len(self._handles) + self._in_flight < self._max or self._in_flight == 0:
                    self._in_flight += 1
                    self._opening.add(key)
                    break
                self._cond.wait()

        try:
            handle = NcFileHandle.open(
                path,
                chunk_cache_bytes=chunk_cache_bytes,
                chunk_cache_slots=chunk_cache_slots,
                lossy_metadata=lossy_metadata,
                max_read_bytes=max_read_bytes,
                num_threads=num_threads,
                storage_mode=storage_mode,
                chunk_cache_preemption=chunk_cache_preemption,
                max_chunk_bytes=max_chunk_bytes,
                max_object_header_bytes=max_object_header_bytes,
                max_metadata_cache_bytes=max_metadata_cache_bytes,
                evict_on_close=evict_on_close,
                allow_external_files=allow_external_files,
                allow_external_links=allow_external_links,
                external_base_dir=external_base_dir,
                phony_dims=eff_phony,
                security=security,
                io_concurrency=io_concurrency,
                io_prefetch_bytes=io_prefetch_bytes,
                policy=policy_dict,
            )
        except BaseException:
            with self._lock:
                self._in_flight -= 1
                self._opening.discard(key)
                self._cond.notify_all()
            raise

        with self._lock:
            try:
                existing = self._handles.get(key)
                if existing is not None:
                    self._handles.move_to_end(key)
                    return self._bind_owner_locked(owner, existing, bind_owner=bind_owner)
                if owner is not None and bind_owner:
                    with owner._handle_lock:
                        if owner._closed:
                            raise RuntimeError("NetcdfRustDataStore is closed")
                        if owner._pinned_handle is not None:
                            return (
                                owner._pinned_handle,
                                owner._file_identity or identity,
                                owner._handle_key or key,
                            )
                # Drop only unowned stale entries for the same path so active stores remain pinned.
                for stale_key in [k for k, ent in self._handles.items() if k[0] == path and not ent.owners]:
                    self._handles.pop(stale_key, None)
                self._evict_locked(max(0, self._max - 1))
                entry = _PoolEntry(key, identity, handle)
                bound = self._bind_owner_locked(owner, entry, bind_owner=bind_owner)
                if owner is None or entry.owners:
                    self._handles[key] = entry
                return bound
            finally:
                self._in_flight -= 1
                self._opening.discard(key)
                self._cond.notify_all()

    def acquire(
        self,
        path: str,
        *,
        chunk_cache_bytes: int,
        chunk_cache_slots: int,
        lossy_metadata: bool,
        max_read_bytes: int | None = None,
        num_threads: int | None = None,
        storage_mode: str = "auto",
        chunk_cache_preemption: float | None = None,
        max_chunk_bytes: int | None = None,
        max_object_header_bytes: int | None = None,
        max_metadata_cache_bytes: int | None = None,
        evict_on_close: bool = False,
        allow_external_files: bool = False,
        allow_external_links: bool = False,
        external_base_dir: str | None = None,
        phony_dims: str | None = None,
        security: Any = None,
        io_concurrency: int | None = None,
        io_prefetch_bytes: int | None = None,
        policy: Any = None,
    ) -> NcFileHandle:
        handle, _identity, _key = self.acquire_pinned(
            path,
            owner=None,
            chunk_cache_bytes=chunk_cache_bytes,
            chunk_cache_slots=chunk_cache_slots,
            lossy_metadata=lossy_metadata,
            max_read_bytes=max_read_bytes,
            num_threads=num_threads,
            storage_mode=storage_mode,
            chunk_cache_preemption=chunk_cache_preemption,
            max_chunk_bytes=max_chunk_bytes,
            max_object_header_bytes=max_object_header_bytes,
            max_metadata_cache_bytes=max_metadata_cache_bytes,
            evict_on_close=evict_on_close,
            allow_external_files=allow_external_files,
            allow_external_links=allow_external_links,
            external_base_dir=external_base_dir,
            phony_dims=phony_dims,
            security=security,
            io_concurrency=io_concurrency,
            io_prefetch_bytes=io_prefetch_bytes,
            policy=policy,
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
        norm = os.path.normcase(os.path.normpath(path))
        with self._lock:
            for key in [
                k for k in self._handles if k[0] == path or os.path.normcase(os.path.normpath(k[0])) == norm
            ]:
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


_SourceSpec = tuple[Any, ...]


def _freeze_source_spec_key(source_spec: _SourceSpec) -> tuple[Any, ...] | None:
    """Convert a serializable source descriptor into a hashable cache key, or ``None`` if unhashable."""
    kind = source_spec[0]
    frozen: tuple[Any, ...]
    if kind in ("local", "archive"):
        frozen = source_spec
    elif kind == "remote":
        _, url, so_dict, cfg_dict, member, max_archive_bytes = source_spec
        frozen = (
            kind,
            url,
            _freeze_mapping_key(so_dict),
            _freeze_mapping_key(cfg_dict),
            member,
            max_archive_bytes,
        )
    elif kind == "nczarr":
        _, uri, so_dict, cfg_dict, max_archive_bytes = source_spec
        frozen = (
            kind,
            uri,
            _freeze_mapping_key(so_dict),
            _freeze_mapping_key(cfg_dict),
            max_archive_bytes,
        )
    elif kind == "fsspec":
        _, fs, fsspec_path, cfg_dict, member, max_archive_bytes = source_spec
        frozen = (
            kind,
            fs,
            fsspec_path,
            _freeze_mapping_key(cfg_dict),
            member,
            max_archive_bytes,
        )
    else:
        return None
    try:
        hash(frozen)
    except TypeError:
        return None
    return frozen


def _describe_unpicklable_source(filename_or_obj: Any) -> str:
    if isinstance(filename_or_obj, (bytes, bytearray, memoryview)):
        return "in-memory bytes"
    if isinstance(filename_or_obj, io.BytesIO):
        return "in-memory BytesIO"
    if callable(getattr(filename_or_obj, "read_range", None)):
        return "a non-picklable custom range reader object"
    if callable(getattr(filename_or_obj, "read", None)):
        return "a non-picklable stream object"
    return "an in-memory or non-picklable source"


_StoreParams = tuple[
    tuple[Any, ...],
    str | None,
    int,
    int,
    bool,
    int | None,
    int | None,
    str,
    float | None,
    int | None,
    int | None,
    int | None,
    bool,
    bool,
    bool,
    str | None,
    str | None,
    _FileIdentity | None,
    int | None,
    int | None,
    Any,
    Any,
    bool,
    bool | None,
    bool | None,
]
_LAZY_STORES: weakref.WeakValueDictionary[_StoreParams, NetcdfRustDataStore] = weakref.WeakValueDictionary()
_LAZY_STORES_LOCK = threading.Lock()


def _validate_h5netcdf_kwargs(
    decode_vlen_strings: bool,
    invalid_netcdf: bool | None,
    auto_complex: bool | None,
) -> tuple[bool, bool | None, bool | None]:
    if not isinstance(decode_vlen_strings, bool):
        raise TypeError(f"decode_vlen_strings must be a bool, got {type(decode_vlen_strings).__name__}")
    if invalid_netcdf is not None and not isinstance(invalid_netcdf, bool):
        raise TypeError(f"invalid_netcdf must be a bool or None, got {type(invalid_netcdf).__name__}")
    if auto_complex is not None and not isinstance(auto_complex, bool):
        raise TypeError(f"auto_complex must be a bool or None, got {type(auto_complex).__name__}")
    return decode_vlen_strings, invalid_netcdf, auto_complex


def _resolve_backend_dtype(
    dtype_tag: str,
    *,
    complex_kind: str | None = None,
    decode_complex: bool = True,
) -> np.dtype[Any]:
    return resolve_dtype_from_tag(
        dtype_tag,
        complex_kind=complex_kind,
        decode_complex=decode_complex,
    )


def _collect_ancestor_committed_enums(
    handle: NcFileHandle,
    group_path: str | None,
) -> list[tuple[str, str, dict[str, int]]]:
    """Return committed enum types ``(name, base_tag, members)`` from ``group_path`` up to root."""
    if not getattr(handle, "has_committed_types", False):
        return []
    out: list[tuple[str, str, dict[str, int]]] = []
    cur = (group_path or "").strip("/")
    while True:
        raw_types = handle.group_udt_types(group_path=(cur if cur else None))
        for entry in raw_types.get("enum", ()):
            if (
                isinstance(entry, Mapping)
                and isinstance(entry.get("name"), str)
                and isinstance(entry.get("base"), str)
                and isinstance(entry.get("members"), Mapping)
            ):
                out.append(
                    (
                        entry["name"],
                        entry["base"],
                        {str(k): int(v) for k, v in entry["members"].items()},
                    )
                )
        if not cur:
            break
        cur = cur.rsplit("/", 1)[0] if "/" in cur else ""
    return out


def _resolve_enum_udt(
    udt: Mapping[str, Any],
    committed_enums: Sequence[tuple[str, str, dict[str, int]]],
) -> tuple[str, np.dtype[Any]]:
    """Resolve a variable's enum UDT dict to ``(base_tag, encoding_dtype_with_metadata)``."""
    base_tag = str(udt["base"])
    raw_members = udt.get("members")
    members: dict[str, int] = (
        {str(k): int(v) for k, v in raw_members.items()} if isinstance(raw_members, Mapping) else {}
    )
    matched_name: str | None = None
    for cname, cbase, cmembers in committed_enums:
        if cbase == base_tag and cmembers == members:
            matched_name = cname
            break
    base_dt = resolve_dtype_from_tag(base_tag)
    meta: dict[str, Any] = {"enum": members}
    if matched_name is not None:
        meta["enum_name"] = matched_name
    return base_tag, np.dtype(base_dt, metadata=meta)


def _lazy_store(
    source_spec: _SourceSpec,
    group_path: str | None,
    chunk_cache_bytes: int,
    chunk_cache_slots: int,
    lossy_metadata: bool,
    max_read_bytes: int | None,
    num_threads: int | None,
    storage_mode: str,
    chunk_cache_preemption: float | None,
    max_chunk_bytes: int | None,
    max_object_header_bytes: int | None,
    max_metadata_cache_bytes: int | None,
    evict_on_close: bool,
    allow_external_files: bool,
    allow_external_links: bool,
    external_base_dir: str | None,
    phony_dims: str | None,
    file_identity: _FileIdentity | None,
    security: Any = None,
    io_concurrency: int | None = None,
    io_prefetch_bytes: int | None = None,
    policy: Any = None,
    decode_vlen_strings: bool = True,
    invalid_netcdf: bool | None = None,
    auto_complex: bool | None = None,
) -> NetcdfRustDataStore:
    """Shared metadata-free store for unpickled worker tasks (no file is opened here)."""
    policy_dict = dict(policy) if isinstance(policy, Mapping) else policy
    source_path = str(source_spec[1]) if source_spec[0] == "local" else None
    pool = _POOL if source_path is not None else None

    def _build_store() -> NetcdfRustDataStore:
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
            storage_mode=storage_mode,
            chunk_cache_preemption=chunk_cache_preemption,
            max_chunk_bytes=max_chunk_bytes,
            max_object_header_bytes=max_object_header_bytes,
            max_metadata_cache_bytes=max_metadata_cache_bytes,
            evict_on_close=evict_on_close,
            allow_external_files=allow_external_files,
            allow_external_links=allow_external_links,
            external_base_dir=external_base_dir,
            phony_dims=phony_dims,
            security=security,
            io_concurrency=io_concurrency,
            io_prefetch_bytes=io_prefetch_bytes,
            policy=policy_dict,
            pool=pool,
            file_identity=file_identity,
            handle_key=None,
            pinned_handle=None,
            source_spec=source_spec,
            decode_vlen_strings=decode_vlen_strings,
            invalid_netcdf=invalid_netcdf,
            auto_complex=auto_complex,
        )
        return store

    spec_key = _freeze_source_spec_key(source_spec)
    if spec_key is None:
        return _build_store()
    params: _StoreParams = (
        spec_key,
        group_path,
        chunk_cache_bytes,
        chunk_cache_slots,
        lossy_metadata,
        max_read_bytes,
        num_threads,
        storage_mode,
        chunk_cache_preemption,
        max_chunk_bytes,
        max_object_header_bytes,
        max_metadata_cache_bytes,
        evict_on_close,
        allow_external_files,
        allow_external_links,
        external_base_dir,
        phony_dims,
        file_identity,
        io_concurrency,
        io_prefetch_bytes,
        _freeze_mapping_key(policy_dict),
        _freeze_mapping_key(security),
        decode_vlen_strings,
        invalid_netcdf,
        auto_complex,
    )
    with _LAZY_STORES_LOCK:
        store = _LAZY_STORES.get(params)
        if store is None:
            store = _build_store()
            _LAZY_STORES[params] = store
        return store


_BackendArrayState = tuple[Any, ...]


def _normalize_drop_variables(drop_variables: str | Iterable[str] | None) -> set[str]:
    if drop_variables is None:
        return set()
    if isinstance(drop_variables, str):
        return {drop_variables}
    return set(drop_variables)


class NetcdfRustBackendArray(BackendArray):
    """Lock-free lazy xarray ``BackendArray`` supporting basic, outer, and vectorized Rust indexing."""

    def __init__(
        self,
        datastore: NetcdfRustDataStore,
        var_name: str,
        shape: tuple[int, ...],
        dtype_tag: str,
        group_path: str | None = None,
        *,
        is_vlen_string: bool = False,
        complex_kind: str | None = None,
        is_enum: bool = False,
    ) -> None:
        self.datastore = datastore
        self.var_name = var_name
        self.shape = shape
        self.dtype_tag = dtype_tag
        self._is_vlen_string = bool(is_vlen_string)
        self._complex_kind = complex_kind
        self._is_enum = bool(is_enum)
        self.dtype = _resolve_backend_dtype(
            dtype_tag,
            complex_kind=complex_kind,
            decode_complex=datastore._decode_complex,
        )
        self.group_path = group_path

    def __getstate__(self) -> _BackendArrayState:
        if self.datastore._source_spec is None:
            raise TypeError(self.datastore._unpicklable_error_message("NetcdfRustBackendArray"))
        return (
            self.datastore._source_spec,
            self.datastore._chunk_cache_bytes,
            self.datastore._chunk_cache_slots,
            self.datastore._lossy_metadata,
            self.datastore._max_read_bytes,
            self.datastore._num_threads,
            self.datastore._storage_mode,
            self.datastore._chunk_cache_preemption,
            self.datastore._max_chunk_bytes,
            self.datastore._max_object_header_bytes,
            self.datastore._max_metadata_cache_bytes,
            self.datastore._evict_on_close,
            self.datastore._allow_external_files,
            self.datastore._allow_external_links,
            self.datastore._external_base_dir,
            self.datastore._phony_dims,
            self.datastore._file_identity,
            self.var_name,
            self.shape,
            self.dtype_tag,
            self.group_path,
            self.datastore._security,
            self.datastore._io_concurrency,
            self.datastore._io_prefetch_bytes,
            self.datastore._policy,
            self.datastore._decode_vlen_strings,
            self.datastore._invalid_netcdf,
            self.datastore._auto_complex,
            self._is_vlen_string,
            self._complex_kind,
            self._is_enum,
        )

    def __setstate__(self, state: _BackendArrayState) -> None:
        (
            source_spec,
            chunk_cache_bytes,
            chunk_cache_slots,
            lossy_metadata,
            max_read_bytes,
            num_threads,
            storage_mode,
            chunk_cache_preemption,
            max_chunk_bytes,
            max_object_header_bytes,
            max_metadata_cache_bytes,
            evict_on_close,
            allow_external_files,
            allow_external_links,
            external_base_dir,
            phony_dims,
            file_identity,
            var_name,
            shape,
            dtype_tag,
            group_path,
            security,
            io_concurrency,
            io_prefetch_bytes,
            policy,
        ) = state[:25]
        extra = state[25:]
        decode_vlen_strings = bool(extra[0]) if len(extra) > 0 else True
        invalid_netcdf = extra[1] if len(extra) > 1 else None
        auto_complex = extra[2] if len(extra) > 2 else None
        is_vlen_string = bool(extra[3]) if len(extra) > 3 else False
        complex_kind = extra[4] if len(extra) > 4 else None
        is_enum = bool(extra[5]) if len(extra) > 5 else False
        if source_spec is None:
            raise RuntimeError("Cannot unpickle NetcdfRustBackendArray opened from in-memory bytes")
        if isinstance(source_spec, str):
            source_spec = ("local", source_spec)
        self.datastore = _lazy_store(
            source_spec,
            group_path,
            chunk_cache_bytes,
            chunk_cache_slots,
            lossy_metadata,
            max_read_bytes,
            num_threads,
            storage_mode,
            chunk_cache_preemption,
            max_chunk_bytes,
            max_object_header_bytes,
            max_metadata_cache_bytes,
            evict_on_close,
            allow_external_files,
            allow_external_links,
            external_base_dir,
            phony_dims,
            file_identity,
            security,
            io_concurrency=io_concurrency,
            io_prefetch_bytes=io_prefetch_bytes,
            policy=policy,
            decode_vlen_strings=decode_vlen_strings,
            invalid_netcdf=invalid_netcdf,
            auto_complex=auto_complex,
        )
        self.var_name = var_name
        self.shape = shape
        self.dtype_tag = dtype_tag
        self._is_vlen_string = is_vlen_string
        self._complex_kind = complex_kind
        self._is_enum = is_enum
        self.dtype = _resolve_backend_dtype(
            dtype_tag,
            complex_kind=complex_kind,
            decode_complex=self.datastore._decode_complex,
        )
        self.group_path = group_path

    def _postprocess(self, out: np.ndarray) -> np.ndarray:
        if self._is_vlen_string and not self.datastore._decode_vlen_strings:
            return encode_vlen_strings_as_bytes(out)
        return out

    def __getitem__(self, key: xr.core.indexing.ExplicitIndexer) -> np.ndarray:
        handle = self.datastore._pinned_handle
        if handle is None:
            handle = self.datastore._require_handle()
        if isinstance(key, (xr.core.indexing.BasicIndexer, xr.core.indexing.OuterIndexer)):
            return self._postprocess(
                read_var_slice(
                    handle,
                    self.var_name,
                    self.shape,
                    self.dtype_tag,
                    key.tuple,
                    group_path=self.group_path,
                    decode_complex=self.datastore._decode_complex,
                    enum_mode="int" if self._is_enum else "object",
                )
            )
        if (
            isinstance(key, xr.core.indexing.VectorizedIndexer)
            and hasattr(handle, "read_vectorized")
            and not self._is_enum
        ):
            return self._postprocess(
                read_var_vectorized(
                    handle,
                    self.var_name,
                    self.shape,
                    self.dtype_tag,
                    key.tuple,
                    group_path=self.group_path,
                    decode_complex=self.datastore._decode_complex,
                )
            )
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
        return self._postprocess(
            read_var_slice(
                handle,
                self.var_name,
                self.shape,
                self.dtype_tag,
                key,
                group_path=self.group_path,
                decode_complex=self.datastore._decode_complex,
                enum_mode="int" if self._is_enum else "object",
            )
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
        member: str | None = None,
        max_archive_bytes: int | None = None,
        storage_mode: str = "auto",
        chunk_cache_preemption: float | None = None,
        max_chunk_bytes: int | None = None,
        max_object_header_bytes: int | None = None,
        max_metadata_cache_bytes: int | None = None,
        evict_on_close: bool = False,
        allow_external_files: bool = False,
        allow_external_links: bool = False,
        external_base_dir: str | os.PathLike[str] | None = None,
        phony_dims: str | None = None,
        security: Any = None,
        io_concurrency: int | None = None,
        io_prefetch_bytes: int | float | str | None = None,
        policy: Any = None,
        storage_options: Mapping[str, Any] | None = None,
        config: Any = None,
        decode_vlen_strings: bool = True,
        invalid_netcdf: bool | None = None,
        auto_complex: bool | None = None,
    ) -> None:
        _ = lock  # Accepted for API parity with netcdf4/h5netcdf; netcdf-rust is lock-free.
        eff_decode_vlen, eff_invalid_nc, eff_auto_complex = _validate_h5netcdf_kwargs(
            decode_vlen_strings,
            invalid_netcdf,
            auto_complex,
        )
        eff_phony = normalize_phony_dims(phony_dims)
        eff_cache, eff_slots, eff_lossy, eff_max_read, eff_threads, lim_chunk, lim_hdr = (
            _resolve_open_options_with_limits(
                chunk_cache_bytes=chunk_cache_bytes,
                chunk_cache_slots=chunk_cache_slots,
                lossy_metadata=lossy_metadata,
                max_read_bytes=max_read_bytes,
                num_threads=num_threads,
            )
        )
        eff_mode, eff_w0 = _normalize_storage_and_preemption(storage_mode, chunk_cache_preemption)
        eff_max_chunk = _validate_optional_non_negative_int(max_chunk_bytes, "max_chunk_bytes")
        eff_max_hdr = _validate_optional_non_negative_int(max_object_header_bytes, "max_object_header_bytes")
        if lim_chunk is not None:
            eff_max_chunk = lim_chunk if eff_max_chunk is None else min(eff_max_chunk, lim_chunk)
        if lim_hdr is not None:
            eff_max_hdr = lim_hdr if eff_max_hdr is None else min(eff_max_hdr, lim_hdr)
        eff_max_meta = _validate_optional_non_negative_int(
            max_metadata_cache_bytes, "max_metadata_cache_bytes"
        )
        eff_ext_dir = os.fspath(external_base_dir) if external_base_dir is not None else None
        eff_io_conc, eff_io_prefetch, eff_policy = _resolve_io_and_policy(
            io_concurrency,
            io_prefetch_bytes,
            policy,
            active_budget=get_active_resource_budget(),
        )
        source_path: str | None
        source_spec: _SourceSpec | None = None
        unpicklable_reason: str | None = None
        pool: FileHandlePool | None
        identity: _FileIdentity | None
        handle_key: _HandleKey | None
        is_archive_spec = False
        is_remote = False
        is_nczarr = False
        path_cand: str | None = None
        if isinstance(filename_or_obj, (str, os.PathLike)):
            from .remote import is_nczarr_uri_or_path, is_remote_url

            path_cand = os.fspath(filename_or_obj)
            is_remote = isinstance(path_cand, str) and is_remote_url(path_cand)
            is_nczarr = not is_remote and isinstance(path_cand, str) and is_nczarr_uri_or_path(path_cand)
            lower_cand = path_cand.lower()
            is_archive_spec = not is_nczarr and (
                member is not None
                or max_archive_bytes is not None
                or lower_cand.endswith(_COMPRESSED_NETCDF_SUFFIXES)
                or lower_cand.endswith(_ARCHIVE_SUFFIXES)
                or ("::" in path_cand and "://" not in path_cand and not os.path.exists(path_cand))
            )
        if (
            isinstance(filename_or_obj, (str, os.PathLike))
            and not is_archive_spec
            and not is_remote
            and not is_nczarr
        ):
            source_path = os.fspath(filename_or_obj)
            source_spec = ("local", source_path)
            pool = FileHandlePool(max_open_files=max_open_files) if max_open_files is not None else _POOL
            handle, identity, handle_key = pool.acquire_pinned(
                source_path,
                owner=self,
                chunk_cache_bytes=eff_cache,
                chunk_cache_slots=eff_slots,
                lossy_metadata=eff_lossy,
                max_read_bytes=eff_max_read,
                num_threads=eff_threads,
                storage_mode=eff_mode,
                chunk_cache_preemption=eff_w0,
                max_chunk_bytes=eff_max_chunk,
                max_object_header_bytes=eff_max_hdr,
                max_metadata_cache_bytes=eff_max_meta,
                evict_on_close=bool(evict_on_close),
                allow_external_files=bool(allow_external_files),
                allow_external_links=bool(allow_external_links),
                external_base_dir=eff_ext_dir,
                phony_dims=eff_phony,
                security=security,
                io_concurrency=eff_io_conc,
                io_prefetch_bytes=eff_io_prefetch,
                policy=eff_policy,
            )
        else:
            if max_open_files is not None and max_open_files < 1:
                raise ValueError("max_open_files must be >= 1")
            handle, source_path = _open_handle_resolved(
                filename_or_obj,
                eff_cache=eff_cache,
                eff_slots=eff_slots,
                eff_lossy=eff_lossy,
                eff_max_read=eff_max_read,
                eff_threads=eff_threads,
                eff_mode=eff_mode,
                eff_w0=eff_w0,
                member=member,
                max_archive_bytes=max_archive_bytes,
                eff_max_chunk=eff_max_chunk,
                eff_max_hdr=eff_max_hdr,
                eff_max_meta=eff_max_meta,
                evict_on_close=bool(evict_on_close),
                allow_external_files=bool(allow_external_files),
                allow_external_links=bool(allow_external_links),
                eff_ext_dir=eff_ext_dir,
                eff_phony=eff_phony,
                security=security,
                io_concurrency=eff_io_conc,
                io_prefetch_bytes=eff_io_prefetch,
                policy=eff_policy,
                storage_options=storage_options,
                config=config,
            )
            if is_archive_spec:
                source_path = None
            if is_remote and path_cand is not None:
                from .remote import _normalize_storage_options, _serialize_remote_config

                source_spec = (
                    "remote",
                    path_cand,
                    _normalize_storage_options(storage_options),
                    _serialize_remote_config(config),
                    member,
                    max_archive_bytes,
                )
            elif is_nczarr and path_cand is not None:
                from .remote import _normalize_storage_options, _serialize_remote_config

                source_spec = (
                    "nczarr",
                    path_cand,
                    _normalize_storage_options(storage_options),
                    _serialize_remote_config(config),
                    max_archive_bytes,
                )
            elif is_archive_spec and path_cand is not None:
                source_spec = ("archive", path_cand, member, max_archive_bytes)
            else:
                from .remote import _extract_fsspec_file, _serialize_remote_config

                fsspec_file = _extract_fsspec_file(filename_or_obj)
                if fsspec_file is not None:
                    fs_obj, fsspec_path, _known_size = fsspec_file
                    source_spec = (
                        "fsspec",
                        fs_obj,
                        fsspec_path,
                        _serialize_remote_config(config),
                        member,
                        max_archive_bytes,
                    )
                else:
                    unpicklable_reason = _describe_unpicklable_source(filename_or_obj)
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
            storage_mode=eff_mode,
            chunk_cache_preemption=eff_w0,
            max_chunk_bytes=eff_max_chunk,
            max_object_header_bytes=eff_max_hdr,
            max_metadata_cache_bytes=eff_max_meta,
            evict_on_close=bool(evict_on_close),
            allow_external_files=bool(allow_external_files),
            allow_external_links=bool(allow_external_links),
            external_base_dir=eff_ext_dir,
            phony_dims=eff_phony,
            security=security,
            io_concurrency=eff_io_conc,
            io_prefetch_bytes=eff_io_prefetch,
            policy=eff_policy,
            pool=pool,
            file_identity=identity,
            handle_key=handle_key,
            pinned_handle=handle,
            source_spec=source_spec,
            unpicklable_reason=unpicklable_reason,
            decode_vlen_strings=eff_decode_vlen,
            invalid_netcdf=eff_invalid_nc,
            auto_complex=eff_auto_complex,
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
        storage_mode: str = "auto",
        chunk_cache_preemption: float | None = None,
        max_chunk_bytes: int | None = None,
        max_object_header_bytes: int | None = None,
        max_metadata_cache_bytes: int | None = None,
        evict_on_close: bool = False,
        allow_external_files: bool = False,
        allow_external_links: bool = False,
        external_base_dir: str | None = None,
        phony_dims: str | None,
        security: Any = None,
        io_concurrency: int | None = None,
        io_prefetch_bytes: int | None = None,
        policy: Any = None,
        pool: FileHandlePool | None,
        file_identity: _FileIdentity | None,
        handle_key: _HandleKey | None,
        pinned_handle: NcFileHandle | None,
        source_spec: _SourceSpec | None = None,
        unpicklable_reason: str | None = None,
        decode_vlen_strings: bool = True,
        invalid_netcdf: bool | None = None,
        auto_complex: bool | None = None,
    ) -> None:
        self._source_path = source_path
        self._source_spec: _SourceSpec | None = (
            source_spec
            if source_spec is not None
            else (("local", source_path) if source_path is not None else None)
        )
        self._unpicklable_reason = unpicklable_reason
        self._group_path = group
        self._chunk_cache_bytes = chunk_cache_bytes
        self._chunk_cache_slots = chunk_cache_slots
        self._lossy_metadata = lossy_metadata
        self._max_read_bytes = max_read_bytes
        self._num_threads = num_threads
        self._max_open_files = max_open_files
        self._storage_mode = storage_mode
        self._chunk_cache_preemption = chunk_cache_preemption
        self._max_chunk_bytes = max_chunk_bytes
        self._max_object_header_bytes = max_object_header_bytes
        self._max_metadata_cache_bytes = max_metadata_cache_bytes
        self._evict_on_close = evict_on_close
        self._allow_external_files = allow_external_files
        self._allow_external_links = allow_external_links
        self._external_base_dir = external_base_dir
        self._phony_dims = phony_dims
        self._security = security
        self._io_concurrency = io_concurrency
        self._io_prefetch_bytes = io_prefetch_bytes
        self._policy = dict(policy) if isinstance(policy, Mapping) else policy
        self._pool = pool
        self._file_identity = file_identity
        self._handle_key = handle_key
        self._handle_lock = threading.Lock()
        self._pinned_handle = pinned_handle
        self._dims: list[Any] | None = None
        self._vars: list[Any] | None = None
        self._attrs: dict[str, Any] | None = None
        self._is_classic: bool = False
        self._closed = False
        self._decode_vlen_strings: bool = bool(decode_vlen_strings)
        self._invalid_netcdf: bool | None = invalid_netcdf
        self._auto_complex: bool | None = auto_complex
        self._committed_enums: list[tuple[str, str, dict[str, int]]] | None = None

    def _committed_enums_for_group(self) -> list[tuple[str, str, dict[str, int]]]:
        if self._committed_enums is None:
            self._committed_enums = _collect_ancestor_committed_enums(
                self._require_handle(),
                self._group_path,
            )
        return self._committed_enums

    @property
    def _decode_complex(self) -> bool:
        return True if self._auto_complex is None else self._auto_complex

    def _load_metadata(self, handle: NcFileHandle) -> None:
        dims_list, vars_list, attrs, _children = handle.group_metadata(
            group_path=self._group_path,
            schema_version=2,
        )
        self._dims = dims_list
        self._vars = vars_list
        self._attrs = attrs
        self._is_classic = handle.format in {"CLASSIC", "OFFSET64", "CDF5"}

    def _metadata(self) -> tuple[list[Any], list[Any], dict[str, Any]]:
        if self._dims is None or self._vars is None or self._attrs is None:
            self._load_metadata(self._require_handle())
        assert self._dims is not None and self._vars is not None and self._attrs is not None
        return self._dims, self._vars, self._attrs

    def _unpicklable_error_message(self, cls_name: str) -> str:
        reason = self._unpicklable_reason or "in-memory bytes"
        return (
            f"Cannot pickle {cls_name} opened from {reason}; open from a file path, "
            "remote URL, NCZarr URI, archive, or picklable fsspec file instead"
        )

    def __getstate__(self) -> dict[str, Any]:
        if self._source_spec is None:
            raise TypeError(self._unpicklable_error_message("NetcdfRustDataStore"))
        state = dict(self.__dict__)
        state["_pinned_handle"] = None
        state["_handle_key"] = None
        state["_handle_lock"] = None
        state["_pool"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        if not hasattr(self, "_source_spec"):
            self._source_spec = ("local", self._source_path) if self._source_path is not None else None
        if not hasattr(self, "_unpicklable_reason"):
            self._unpicklable_reason = None
        if not hasattr(self, "_decode_vlen_strings"):
            self._decode_vlen_strings = True
        if not hasattr(self, "_invalid_netcdf"):
            self._invalid_netcdf = None
        if not hasattr(self, "_auto_complex"):
            self._auto_complex = None
        if not hasattr(self, "_committed_enums"):
            self._committed_enums = None
        self._handle_lock = threading.Lock()
        if self._source_path is not None:
            self._pool = (
                FileHandlePool(max_open_files=self._max_open_files)
                if self._max_open_files is not None
                else _POOL
            )

    def _reopen_non_local_handle(self, source_spec: _SourceSpec) -> NcFileHandle:
        kind = source_spec[0]
        if kind in ("remote", "nczarr", "archive"):
            if kind == "remote":
                _, target, so_dict, cfg_dict, member, max_archive_bytes = source_spec
            elif kind == "nczarr":
                _, target, so_dict, cfg_dict, max_archive_bytes = source_spec
                member = None
            else:
                _, target, member, max_archive_bytes = source_spec
                so_dict, cfg_dict = None, None
            handle, _ = _open_handle_resolved(
                target,
                eff_cache=self._chunk_cache_bytes,
                eff_slots=self._chunk_cache_slots,
                eff_lossy=self._lossy_metadata,
                eff_max_read=self._max_read_bytes,
                eff_threads=self._num_threads,
                eff_mode=self._storage_mode,
                eff_w0=self._chunk_cache_preemption,
                member=member,
                max_archive_bytes=max_archive_bytes,
                eff_max_chunk=self._max_chunk_bytes,
                eff_max_hdr=self._max_object_header_bytes,
                eff_max_meta=self._max_metadata_cache_bytes,
                evict_on_close=self._evict_on_close,
                allow_external_files=self._allow_external_files,
                allow_external_links=self._allow_external_links,
                eff_ext_dir=self._external_base_dir,
                eff_phony=self._phony_dims,
                security=self._security,
                io_concurrency=self._io_concurrency,
                io_prefetch_bytes=self._io_prefetch_bytes,
                policy=self._policy,
                storage_options=so_dict,
                config=cfg_dict,
            )
            return handle
        if kind == "fsspec":
            from .remote import open_remote

            _, fs_obj, fsspec_path, cfg_dict, member, max_archive_bytes = source_spec
            return open_remote(
                fs_obj,
                path=fsspec_path,
                config=cfg_dict,
                chunk_cache_bytes=self._chunk_cache_bytes,
                chunk_cache_slots=self._chunk_cache_slots,
                lossy_metadata=self._lossy_metadata,
                max_read_bytes=self._max_read_bytes,
                num_threads=self._num_threads,
                chunk_cache_preemption=self._chunk_cache_preemption,
                member=member,
                max_archive_bytes=max_archive_bytes,
                max_chunk_bytes=self._max_chunk_bytes,
                max_object_header_bytes=self._max_object_header_bytes,
                max_metadata_cache_bytes=self._max_metadata_cache_bytes,
                evict_on_close=self._evict_on_close,
                allow_external_files=self._allow_external_files,
                allow_external_links=self._allow_external_links,
                external_base_dir=self._external_base_dir,
                phony_dims=self._phony_dims,
                security=self._security,
            )
        raise RuntimeError(f"Unsupported NetcdfRustDataStore source descriptor kind: {kind!r}")

    def _reopen_handle(self) -> NcFileHandle:
        source_spec = self._source_spec
        if source_spec is None:
            raise RuntimeError("NetcdfRustDataStore is closed")
        with self._handle_lock:
            if self._closed:
                raise RuntimeError("NetcdfRustDataStore is closed")
            existing = self._pinned_handle
            if existing is not None:
                return existing
            pool = self._pool if self._pool is not None else _POOL
        if source_spec[0] == "local" and self._source_path is not None:
            handle, _identity, _handle_key = pool.acquire_pinned(
                self._source_path,
                owner=self,
                chunk_cache_bytes=self._chunk_cache_bytes,
                chunk_cache_slots=self._chunk_cache_slots,
                lossy_metadata=self._lossy_metadata,
                max_read_bytes=self._max_read_bytes,
                num_threads=self._num_threads,
                storage_mode=self._storage_mode,
                chunk_cache_preemption=self._chunk_cache_preemption,
                max_chunk_bytes=self._max_chunk_bytes,
                max_object_header_bytes=self._max_object_header_bytes,
                max_metadata_cache_bytes=self._max_metadata_cache_bytes,
                evict_on_close=self._evict_on_close,
                allow_external_files=self._allow_external_files,
                allow_external_links=self._allow_external_links,
                external_base_dir=self._external_base_dir,
                phony_dims=self._phony_dims,
                security=self._security,
                io_concurrency=self._io_concurrency,
                io_prefetch_bytes=self._io_prefetch_bytes,
                policy=self._policy,
                expected_identity=self._file_identity,
                bind_owner=True,
            )
            with self._handle_lock:
                if self._closed:
                    raise RuntimeError("NetcdfRustDataStore is closed")
            return handle
        handle = self._reopen_non_local_handle(source_spec)
        with self._handle_lock:
            if self._closed:
                del handle
                raise RuntimeError("NetcdfRustDataStore is closed")
            if self._pinned_handle is None:
                self._pinned_handle = handle
            return self._pinned_handle

    def _require_handle(self) -> NcFileHandle:
        with self._handle_lock:
            if self._closed:
                raise RuntimeError("NetcdfRustDataStore is closed")
            handle = self._pinned_handle
        if handle is not None:
            return handle
        return self._reopen_handle()

    def read_many(
        self,
        requests: list[tuple[str, Any]] | list[str],
        *,
        on_error: str = "raise",
        max_gap_bytes: int = 65536,
        max_coalesced_bytes: int | None = None,
        max_memory_bytes: int | None = None,
        use_parallel_decode: bool = True,
    ) -> list[Any]:
        """Batch multiple variable/hyperslab reads on this store's open handle."""
        handle = self._require_handle()
        _dims, vars_list, _attrs = self._metadata()
        shapes = {
            (entry["name"] if isinstance(entry, Mapping) else entry[0]): tuple(
                int(s) for s in (entry["shape"] if isinstance(entry, Mapping) else entry[2])
            )
            for entry in vars_list
        }
        normalized: list[
            tuple[
                str,
                list[tuple[bool, int, int, int]] | None,
                list[int],
                list[tuple[list[tuple[bool, int, int, int]], list[int]]] | None,
            ]
        ] = []
        for req in requests:
            if isinstance(req, str):
                normalized.append((req, None, [], None))
                continue
            name, key = req
            if name not in shapes or key is None:
                normalized.append((name, None, [], None))
            elif isinstance(key, list):
                subs = [
                    (sels, list(flips))
                    for sels, flips, _ in (normalize_basic_key(sk, shapes[name]) for sk in key)
                ]
                normalized.append((name, None, [], subs))
            else:
                sels, flips, _ = normalize_basic_key(key, shapes[name])
                normalized.append((name, sels, list(flips), None))
        return handle.read_many(
            normalized,
            group_path=self._group_path,
            on_error=on_error,
            max_gap_bytes=max_gap_bytes,
            max_coalesced_bytes=max_coalesced_bytes,
            max_memory_bytes=max_memory_bytes,
            use_parallel_decode=use_parallel_decode,
        )

    @staticmethod
    def _apply_storage_encoding(
        encoding: dict[str, Any],
        dims: list[str],
        shape_tuple: tuple[int, ...],
        attrs: dict[str, Any],
        storage: Mapping[str, Any],
        *,
        is_classic: bool = False,
    ) -> None:
        if is_classic:
            return
        layout = storage.get("layout")
        raw_chunks = storage.get("chunks")
        if layout == "chunked" and raw_chunks is not None:
            chunks = tuple(int(c) for c in raw_chunks)
            encoding["contiguous"] = False
            encoding["chunksizes"] = chunks
            if len(chunks) == len(shape_tuple) and all(c > 0 for c in chunks):
                encoding["preferred_chunks"] = dict(zip(dims, chunks, strict=True))
        else:
            encoding["contiguous"] = True
            encoding["chunksizes"] = None
        byte_order = storage.get("byte_order")
        if byte_order in {"little", "big"} and byte_order != sys.byteorder:
            encoding["endian"] = byte_order
        filters = storage.get("filters") or []
        unknown_filters: list[dict[str, Any]] = []
        encoding["zlib"] = False
        encoding["szip"] = False
        encoding["zstd"] = False
        encoding["bzip2"] = False
        encoding["blosc"] = False
        encoding["shuffle"] = False
        encoding["fletcher32"] = False
        encoding["complevel"] = 0
        for flt in filters:
            fid = int(flt.get("id", 0))
            cdata = [int(x) for x in (flt.get("client_data") or ())]
            if fid == 1:
                encoding["zlib"] = True
                encoding["complevel"] = int(flt.get("level", cdata[0] if cdata else 4))
            elif fid == 2:
                encoding["shuffle"] = True
            elif fid == 3:
                encoding["fletcher32"] = True
            elif fid == 4:
                encoding["szip"] = True
                if len(cdata) >= 2:
                    encoding["szip_coding"] = cdata[0]
                    encoding["szip_pixels_per_block"] = cdata[1]
            elif fid == 307:
                encoding["bzip2"] = True
                if cdata:
                    encoding["complevel"] = cdata[0]
            elif fid == 32015:
                encoding["zstd"] = True
                if cdata:
                    encoding["complevel"] = cdata[0]
            elif fid in {32001, 32026}:
                encoding["blosc"] = True
                if len(cdata) >= 6:
                    encoding["blosc_clevel"] = cdata[4]
                    encoding["blosc_shuffle"] = cdata[5]
            else:
                unknown_filters.append(dict(flt))
        if unknown_filters:
            encoding["netcdf_rust_filters"] = unknown_filters
        for attr_key, mode_name in (
            ("_QuantizeBitGroomNumberOfSignificantDigits", "bitgroom"),
            ("_QuantizeGranularBitRoundNumberOfSignificantDigits", "granular_bitround"),
            ("_QuantizeBitRoundNumberOfSignificantBits", "bitround"),
        ):
            if attr_key in attrs:
                try:
                    sig_digits = int(np.asarray(attrs[attr_key]).item())
                except (TypeError, ValueError):
                    continue
                encoding["quantize_mode"] = mode_name
                encoding["significant_digits"] = sig_digits
                break

    def open_store_variable(
        self,
        name: str,
        dims: list[str],
        shape: list[int],
        dtype_tag: str,
        attrs: dict[str, Any],
        chunk_shape: Iterable[int] | None = None,
        *,
        storage: Mapping[str, Any] | None = None,
        udt: Mapping[str, Any] | None = None,
    ) -> xr.Variable:
        shape_tuple = tuple(shape)
        is_vlen_string = isinstance(udt, Mapping) and udt.get("kind") == "string" and dtype_tag == "object"
        complex_kind_raw = udt.get("complex_kind") if isinstance(udt, Mapping) else None
        complex_kind = complex_kind_raw if isinstance(complex_kind_raw, str) else None
        is_enum = isinstance(udt, Mapping) and udt.get("kind") == "enum"
        effective_dtype_tag = dtype_tag
        encoding_dtype: np.dtype[Any] | None = None
        if is_enum and isinstance(udt, Mapping):
            effective_dtype_tag, encoding_dtype = _resolve_enum_udt(
                udt,
                self._committed_enums_for_group(),
            )
        backend_array = NetcdfRustBackendArray(
            self,
            name,
            shape_tuple,
            effective_dtype_tag,
            group_path=self._group_path,
            is_vlen_string=is_vlen_string,
            complex_kind=complex_kind,
            is_enum=is_enum,
        )
        data: Any = xr.core.indexing.LazilyIndexedArray(backend_array)
        encoding: dict[str, Any] = {
            "original_shape": shape_tuple,
            "dtype": encoding_dtype if encoding_dtype is not None else backend_array.dtype,
        }
        if storage is not None:
            self._apply_storage_encoding(
                encoding,
                dims,
                shape_tuple,
                attrs,
                storage,
                is_classic=self._is_classic,
            )
        elif chunk_shape is not None:
            chunks = tuple(int(c) for c in chunk_shape)
            if len(chunks) == len(shape_tuple) and all(c > 0 for c in chunks):
                encoding["preferred_chunks"] = dict(zip(dims, chunks, strict=True))
                encoding["chunksizes"] = chunks
                encoding["contiguous"] = False
        if self._source_path is not None:
            encoding["source"] = self._source_path
        return xr.Variable(dims, data, dict(attrs), encoding)

    @classmethod
    def from_handle(
        cls,
        handle: NcFileHandle,
        *,
        source_path: str | None,
        group: str | None,
        chunk_cache_bytes: int,
        chunk_cache_slots: int,
        lossy_metadata: bool,
        max_read_bytes: int | None,
        num_threads: int | None,
        max_open_files: int | None,
        storage_mode: str = "auto",
        chunk_cache_preemption: float | None = None,
        max_chunk_bytes: int | None = None,
        max_object_header_bytes: int | None = None,
        max_metadata_cache_bytes: int | None = None,
        evict_on_close: bool = False,
        allow_external_files: bool = False,
        allow_external_links: bool = False,
        external_base_dir: str | None = None,
        phony_dims: str | None = None,
        security: Any = None,
        io_concurrency: int | None = None,
        io_prefetch_bytes: int | None = None,
        policy: Any = None,
        file_identity: _FileIdentity | None,
        dims: list[Any],
        vars_list: list[Any],
        attrs: dict[str, Any],
        source_spec: _SourceSpec | None = None,
        unpicklable_reason: str | None = None,
        decode_vlen_strings: bool = True,
        invalid_netcdf: bool | None = None,
        auto_complex: bool | None = None,
    ) -> NetcdfRustDataStore:
        """Build a subgroup store reusing an already-opened ``NcFileHandle`` and scanned metadata."""
        store = cls.__new__(cls)
        store._init_fields(
            source_path,
            group,
            chunk_cache_bytes,
            chunk_cache_slots,
            lossy_metadata,
            max_read_bytes=max_read_bytes,
            num_threads=num_threads,
            max_open_files=max_open_files,
            storage_mode=storage_mode,
            chunk_cache_preemption=chunk_cache_preemption,
            max_chunk_bytes=max_chunk_bytes,
            max_object_header_bytes=max_object_header_bytes,
            max_metadata_cache_bytes=max_metadata_cache_bytes,
            evict_on_close=evict_on_close,
            allow_external_files=allow_external_files,
            allow_external_links=allow_external_links,
            external_base_dir=external_base_dir,
            phony_dims=phony_dims,
            security=security,
            io_concurrency=io_concurrency,
            io_prefetch_bytes=io_prefetch_bytes,
            policy=policy,
            pool=None,
            file_identity=file_identity,
            handle_key=None,
            pinned_handle=handle,
            source_spec=source_spec,
            unpicklable_reason=unpicklable_reason,
            decode_vlen_strings=decode_vlen_strings,
            invalid_netcdf=invalid_netcdf,
            auto_complex=auto_complex,
        )
        store._dims = dims
        store._vars = vars_list
        store._attrs = attrs
        store._is_classic = handle.format in {"CLASSIC", "OFFSET64", "CDF5"}
        return store

    def get_variables(
        self,
        drop_variables: str | Iterable[str] | None = None,
    ) -> xr.core.utils.Frozen[Any, xr.Variable]:
        _dims, vars_list, _attrs = self._metadata()
        dropped = _normalize_drop_variables(drop_variables)
        result: list[tuple[Any, xr.Variable]] = []
        for entry in vars_list:
            if isinstance(entry, Mapping):
                name = entry["name"]
                if name in dropped:
                    continue
                result.append(
                    (
                        name,
                        self.open_store_variable(
                            name,
                            entry["dims"],
                            entry["shape"],
                            entry["dtype"],
                            entry["attrs"],
                            storage=entry.get("storage"),
                            udt=entry.get("udt"),
                        ),
                    )
                )
            else:
                name, dims, shape, dtype_tag, attrs, *extra = entry
                if name in dropped:
                    continue
                result.append((name, self.open_store_variable(name, dims, shape, dtype_tag, attrs, *extra)))
        return xr.core.utils.FrozenDict(result)

    def load_filtered(
        self,
        drop_variables: str | Iterable[str] | None = None,
    ) -> tuple[dict[Any, xr.Variable], dict[Any, Any]]:
        """Load variable wrappers and attributes while skipping dropped variables."""
        return dict(self.get_variables(drop_variables=drop_variables)), dict(self.get_attrs())

    def get_attrs(self) -> xr.core.utils.Frozen[Any, Any]:
        return xr.core.utils.Frozen(self._metadata()[2])

    def get_dimensions(self) -> xr.core.utils.Frozen[Any, Any]:
        return xr.core.utils.Frozen({name: size for name, size, _unlim in self._metadata()[0]})

    def get_encoding(self) -> dict[str, Any]:
        encoding: dict[str, Any] = {
            "unlimited_dims": {name for name, _size, is_unlim in self._metadata()[0] if is_unlim}
        }
        if self._source_path is not None:
            encoding["source"] = self._source_path
        return encoding

    def close(self) -> None:
        with self._handle_lock:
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
    """Pure-Rust NetCDF-3/CDF-5, NetCDF-4 (HDF5), and HDF4-SD ``xarray.backends.BackendEntrypoint``."""

    description = (
        "Open NetCDF/HDF5/HDF4 files (.nc, .nc4, .cdf, .h5, .hdf5, .he5, .hdf, .hdf4) "
        "in Xarray using netcdf-rust"
    )
    url = "https://github.com/skyborn-org/netcdf-rust"
    supports_groups = True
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
        "member",
        "max_archive_bytes",
        "storage_mode",
        "chunk_cache_preemption",
        "max_chunk_bytes",
        "max_object_header_bytes",
        "max_metadata_cache_bytes",
        "evict_on_close",
        "allow_external_files",
        "allow_external_links",
        "external_base_dir",
        "phony_dims",
        "security",
        "io_concurrency",
        "io_prefetch_bytes",
        "policy",
        "storage_options",
        "config",
        "decode_vlen_strings",
        "invalid_netcdf",
        "auto_complex",
    )

    def guess_can_open(self, filename_or_obj: Any) -> bool:
        if isinstance(filename_or_obj, (bytes, bytearray)):
            if _is_supported_magic(bytes(filename_or_obj[:264])):
                return True
            return _has_hdf5_user_block_magic(
                len(filename_or_obj), lambda off: bytes(filename_or_obj[off : off + 8])
            )
        if isinstance(filename_or_obj, memoryview):
            with filename_or_obj[:264] as head:
                if _is_supported_magic(head.tobytes()):
                    return True
            return _has_hdf5_user_block_magic(
                filename_or_obj.nbytes, lambda off: filename_or_obj[off : off + 8].tobytes()
            )
        from .remote import _extract_fsspec_file, _fsspec_sync_size

        fsspec_file = _extract_fsspec_file(filename_or_obj)
        if fsspec_file is not None:
            fs_obj, fsspec_path, known_size = fsspec_file
            try:
                total_len = known_size if known_size is not None else _fsspec_sync_size(fs_obj, fsspec_path)
                if total_len <= 0:
                    return False
                fsspec_head = bytes(fs_obj.cat_file(fsspec_path, start=0, end=min(264, total_len)))
                if _is_supported_magic(fsspec_head):
                    return True

                def _read_fsspec_at(off: int) -> bytes:
                    return bytes(fs_obj.cat_file(fsspec_path, start=off, end=off + 8))

                return _has_hdf5_user_block_magic(total_len, _read_fsspec_at)
            except Exception:
                return False
        if isinstance(filename_or_obj, io.BytesIO):
            if filename_or_obj.closed:
                return False
            pos = filename_or_obj.tell()
            with filename_or_obj.getbuffer() as view:
                if _is_supported_magic(view[pos : pos + 264].tobytes()):
                    return True
                return _has_hdf5_user_block_magic(
                    len(view) - pos, lambda off: view[pos + off : pos + off + 8].tobytes()
                )
        if callable(getattr(filename_or_obj, "read_range", None)):
            return any(hasattr(filename_or_obj, attr) for attr in ("total_len", "size", "length", "__len__"))
        if callable(getattr(filename_or_obj, "read", None)):
            if callable(getattr(filename_or_obj, "seek", None)) and callable(
                getattr(filename_or_obj, "tell", None)
            ):
                pos_saved: int | None = None
                try:
                    pos_saved = filename_or_obj.tell()
                    head = filename_or_obj.read(264)
                    if not isinstance(head, (bytes, bytearray, memoryview)):
                        return False
                    if _is_supported_magic(bytes(head)):
                        return True
                    filename_or_obj.seek(0, io.SEEK_END)
                    total_len = filename_or_obj.tell() - pos_saved

                    def _read_stream_at(off: int) -> bytes:
                        assert pos_saved is not None
                        filename_or_obj.seek(pos_saved + off)
                        return bytes(filename_or_obj.read(8))

                    return _has_hdf5_user_block_magic(total_len, _read_stream_at)
                except Exception:
                    return False
                finally:
                    if pos_saved is not None:
                        try:
                            filename_or_obj.seek(pos_saved)
                        except Exception:
                            pass
            return False
        if not isinstance(filename_or_obj, (str, os.PathLike)):
            return False
        path_str = os.fspath(filename_or_obj)
        from .remote import is_dap_url, is_nczarr_mode_uri, is_nczarr_uri_or_path, is_remote_url

        if isinstance(path_str, str) and is_remote_url(path_str):
            if is_dap_url(path_str) or is_nczarr_mode_uri(path_str):
                return True
            base_url = path_str.split("?", 1)[0].split("#", 1)[0].lower()
            _, url_ext = os.path.splitext(base_url)
            return (
                url_ext in _NETCDF_EXTENSIONS
                or base_url.endswith(_COMPRESSED_NETCDF_SUFFIXES)
                or base_url.endswith(_ARCHIVE_SUFFIXES)
            )
        if "::" in path_str and "://" not in path_str and not os.path.exists(path_str):
            outer_path, _member = path_str.split("::", 1)
            path_str = outer_path
        lower = path_str.lower()
        _, ext = os.path.splitext(lower)
        if ext in _NETCDF_EXTENSIONS or lower.endswith(_COMPRESSED_NETCDF_SUFFIXES):
            return True
        if lower.endswith(_ARCHIVE_SUFFIXES):
            try:
                from ._netcdfrust_rs import list_archive_members

                if list_archive_members(path_str):
                    return True
            except Exception:
                pass
            if lower.endswith(".zip"):
                try:
                    return is_nczarr_uri_or_path(path_str)
                except Exception:
                    return False
            return False
        if is_nczarr_uri_or_path(path_str):
            return True
        try:
            with open(path_str, "rb") as f:
                if _is_supported_magic(f.read(264)):
                    return True
                f.seek(0, io.SEEK_END)
                total_len = f.tell()

                def _read_file_at(off: int) -> bytes:
                    f.seek(off)
                    return f.read(8)

                return _has_hdf5_user_block_magic(total_len, _read_file_at)
        except OSError:
            return False

    def _decode_store(
        self,
        store: NetcdfRustDataStore,
        *,
        mask_and_scale: bool,
        decode_times: bool,
        concat_characters: bool,
        decode_coords: bool,
        drop_variables: str | Iterable[str] | None,
        use_cftime: bool | None,
        decode_timedelta: bool | None,
    ) -> xr.Dataset:
        return _decode_store_to_dataset(
            store,
            mask_and_scale=mask_and_scale,
            decode_times=decode_times,
            concat_characters=concat_characters,
            decode_coords=decode_coords,
            drop_variables=drop_variables,
            use_cftime=use_cftime,
            decode_timedelta=decode_timedelta,
        )

    def open_dataset(
        self,
        filename_or_obj: Any,
        *,
        mask_and_scale: bool = True,
        decode_times: bool = True,
        concat_characters: bool = True,
        decode_coords: bool = True,
        drop_variables: str | Iterable[str] | None = None,
        use_cftime: bool | None = None,
        decode_timedelta: bool | None = None,
        **store_kwargs: Any,
    ) -> xr.Dataset:
        store = NetcdfRustDataStore(filename_or_obj, **store_kwargs)
        return self._decode_store(
            store,
            mask_and_scale=mask_and_scale,
            decode_times=decode_times,
            concat_characters=concat_characters,
            decode_coords=decode_coords,
            drop_variables=drop_variables,
            use_cftime=use_cftime,
            decode_timedelta=decode_timedelta,
        )

    def open_groups_as_dict(
        self,
        filename_or_obj: Any,
        *,
        mask_and_scale: bool = True,
        decode_times: bool = True,
        concat_characters: bool = True,
        decode_coords: bool = True,
        drop_variables: str | Iterable[str] | None = None,
        use_cftime: bool | None = None,
        decode_timedelta: bool | None = None,
        decode_cf: bool | None = None,
        cache: bool | None = None,
        group: str | None = None,
        **store_kwargs: Any,
    ) -> dict[str, xr.Dataset]:
        _require_xarray_datatree(
            "NetcdfRustBackendEntrypoint.open_groups_as_dict",
            require_node_path=True,
        )
        from xarray.core.treenode import NodePath

        (
            eff_mask_and_scale,
            eff_decode_times,
            eff_concat_characters,
            eff_decode_coords,
            eff_decode_timedelta,
        ) = _resolve_cf_decode_flags(
            decode_cf=decode_cf,
            mask_and_scale=mask_and_scale,
            decode_times=decode_times,
            concat_characters=concat_characters,
            decode_coords=decode_coords,
            decode_timedelta=decode_timedelta,
        )
        parent = NodePath("/") / NodePath(group) if group else NodePath("/")
        root_store = NetcdfRustDataStore(filename_or_obj, group=group, **store_kwargs)
        groups_dict: dict[str, xr.Dataset] = {}
        try:
            handle = root_store._require_handle()
            tree_entries = handle.walk_groups_metadata(group_path=group, schema_version=2)
            for full_path, dims_list, vars_list, attrs, _children in tree_entries:
                rel_group = None if full_path == "/" else full_path.lstrip("/")
                group_store = NetcdfRustDataStore.from_handle(
                    handle,
                    source_path=root_store._source_path,
                    group=rel_group,
                    chunk_cache_bytes=root_store._chunk_cache_bytes,
                    chunk_cache_slots=root_store._chunk_cache_slots,
                    lossy_metadata=root_store._lossy_metadata,
                    max_read_bytes=root_store._max_read_bytes,
                    num_threads=root_store._num_threads,
                    max_open_files=root_store._max_open_files,
                    storage_mode=root_store._storage_mode,
                    chunk_cache_preemption=root_store._chunk_cache_preemption,
                    max_chunk_bytes=root_store._max_chunk_bytes,
                    max_object_header_bytes=root_store._max_object_header_bytes,
                    max_metadata_cache_bytes=root_store._max_metadata_cache_bytes,
                    evict_on_close=root_store._evict_on_close,
                    allow_external_files=root_store._allow_external_files,
                    allow_external_links=root_store._allow_external_links,
                    external_base_dir=root_store._external_base_dir,
                    phony_dims=root_store._phony_dims,
                    security=root_store._security,
                    io_concurrency=root_store._io_concurrency,
                    io_prefetch_bytes=root_store._io_prefetch_bytes,
                    policy=root_store._policy,
                    file_identity=root_store._file_identity,
                    dims=dims_list,
                    vars_list=vars_list,
                    attrs=attrs,
                    source_spec=root_store._source_spec,
                    unpicklable_reason=root_store._unpicklable_reason,
                    decode_vlen_strings=root_store._decode_vlen_strings,
                    invalid_netcdf=root_store._invalid_netcdf,
                    auto_complex=root_store._auto_complex,
                )
                ds = self._decode_store(
                    group_store,
                    mask_and_scale=eff_mask_and_scale,
                    decode_times=eff_decode_times,
                    concat_characters=eff_concat_characters,
                    decode_coords=eff_decode_coords,
                    drop_variables=drop_variables,
                    use_cftime=use_cftime,
                    decode_timedelta=eff_decode_timedelta,
                )
                if cache is True:
                    _apply_memory_cache(ds)
                key = str(NodePath(full_path).relative_to(parent)) if group else str(NodePath(full_path))
                groups_dict[key] = ds
        except BaseException:
            for ds in groups_dict.values():
                ds.close()
            raise
        finally:
            root_store.close()
        return groups_dict

    def open_datatree(
        self,
        filename_or_obj: Any,
        **kwargs: Any,
    ) -> Any:
        _require_xarray_datatree(
            "NetcdfRustBackendEntrypoint.open_datatree",
            require_datatree=True,
            require_node_path=True,
            require_from_dict_cleanup=True,
        )
        from xarray.backends.common import datatree_from_dict_with_io_cleanup

        groups_dict = self.open_groups_as_dict(filename_or_obj, **kwargs)
        return datatree_from_dict_with_io_cleanup(groups_dict)

    @classmethod
    def open_writable_store(
        cls,
        filename_or_obj: Any,
        *,
        mode: str = "w",
        format: str | None = None,
        group: str | None = None,
        lock: Any = None,
        autoclose: bool = False,
    ) -> NetcdfRustWritableDataStore:
        """Open a writable xarray CF data store backed by pure-Rust NetCDF-4."""
        return NetcdfRustWritableDataStore.open(
            filename_or_obj,
            mode=mode,
            format=format,
            group=group,
            lock=lock,
            autoclose=autoclose,
        )


class _WritableStoreState:
    __slots__ = (
        "attrs_by_group",
        "autoclose",
        "closed",
        "dims_by_group",
        "editor",
        "enumtypes_by_group",
        "filename",
        "format",
        "lock",
        "mode",
        "vars_by_group",
        "vars_meta",
    )

    def __init__(
        self,
        filename: str,
        editor: Any,
        *,
        mode: str,
        format: str,
        autoclose: bool,
        lock: Any,
    ) -> None:
        self.filename = filename
        self.editor = editor
        self.mode = mode
        self.format = format
        self.autoclose = autoclose
        self.lock = lock if lock is not None else threading.RLock()
        self.closed = False
        self.dims_by_group: dict[str, dict[str, int]] = {"/": {}}
        self.attrs_by_group: dict[str, dict[str, Any]] = {"/": {}}
        self.vars_by_group: dict[str, dict[str, xr.Variable]] = {"/": {}}
        self.enumtypes_by_group: dict[str, dict[str, tuple[str, dict[str, int]]]] = {"/": {}}
        self.vars_meta: dict[str, tuple[tuple[int, ...], Any, np.dtype[Any]]] = {}


class _NetcdfRustWritableReadArray(BackendArray):
    """Lazy read-only array view for existing variables in an append/r+ writable store."""

    def __init__(
        self,
        state: _WritableStoreState,
        var_name: str,
        shape: tuple[int, ...],
        dtype_tag: str,
        group_path: str | None,
        *,
        complex_kind: str | None = None,
        is_enum: bool = False,
    ) -> None:
        self._state = state
        self._var_name = var_name
        self.shape = shape
        self._dtype_tag = dtype_tag
        self._group_path = group_path
        self._is_enum = bool(is_enum)
        self.dtype = _resolve_backend_dtype(
            dtype_tag,
            complex_kind=complex_kind,
            decode_complex=True,
        )

    def __getitem__(self, key: xr.core.indexing.ExplicitIndexer) -> np.ndarray:
        return xr.core.indexing.explicit_indexing_adapter(
            key,
            self.shape,
            xr.core.indexing.IndexingSupport.BASIC,
            self._getitem,
        )

    def _getitem(self, key: tuple[Any, ...]) -> np.ndarray:
        from ._netcdfrust_rs import Nc4Editor

        with self._state.lock:
            reopen_editor = False
            if not self._state.closed and self._state.editor is not None:
                self._state.editor.close()
                self._state.editor = None
                reopen_editor = True
            fh: NcFileHandle | None = None
            orig_exc: BaseException | None = None
            try:
                fh = NcFileHandle.open(self._state.filename)
                return read_var_slice(
                    fh,
                    self._var_name,
                    self.shape,
                    self._dtype_tag,
                    key,
                    group_path=self._group_path,
                    decode_complex=True,
                    enum_mode="int" if self._is_enum else "object",
                )
            except BaseException as exc:
                orig_exc = exc
                raise
            finally:
                del fh
                if reopen_editor:
                    try:
                        self._state.editor = Nc4Editor.open(self._state.filename)
                    except Exception:
                        self._state.closed = True
                        if orig_exc is None:
                            raise


class _NetcdfRustWritableArray:
    """Writable array target forwarding xarray/Dask ``__setitem__`` slabs to ``Nc4Editor``."""

    def __init__(
        self,
        state: _WritableStoreState,
        qual_name: str,
        dtype_spec: Any,
        np_dtype: np.dtype[Any],
        shape: tuple[int, ...],
        *,
        fixed_s1_strlen: int | None = None,
    ) -> None:
        self._state = state
        self._qual_name = qual_name
        self._dtype_spec = dtype_spec
        self._np_dtype = np_dtype
        self.shape = shape
        self.dtype = np_dtype
        self._fixed_s1_strlen = fixed_s1_strlen

    def _normalize_key(
        self, key: Any, cur_shape: tuple[int, ...]
    ) -> tuple[list[int], list[int], tuple[int, ...]]:
        if not isinstance(key, tuple):
            key = (key,)
        expanded: list[Any] = []
        ellipsis_seen = False
        for elem in key:
            if elem is Ellipsis:
                if ellipsis_seen:
                    raise IndexError("an index can only have a single ellipsis ('...')")
                ellipsis_seen = True
                fill = len(cur_shape) - (len(key) - 1)
                expanded.extend([slice(None)] * max(0, fill))
            else:
                expanded.append(elem)
        while len(expanded) < len(cur_shape):
            expanded.append(slice(None))
        if len(expanded) != len(cur_shape):
            raise IndexError(f"too many indices for array of shape {cur_shape}")

        origin: list[int] = []
        slab_shape: list[int] = []
        bcast_dims: list[int] = []
        for ax, (elem, dim_len) in enumerate(zip(expanded, cur_shape, strict=True)):
            if isinstance(elem, (int, np.integer)):
                idx = int(elem)
                if idx < 0:
                    idx += dim_len
                if idx < 0 or idx >= dim_len:
                    raise IndexError(f"index {elem} out of bounds for axis {ax} with size {dim_len}")
                origin.append(idx)
                slab_shape.append(1)
            elif isinstance(elem, slice):
                start, stop, step = elem.indices(dim_len)
                if step != 1:
                    raise IndexError("NetcdfRustWritableDataStore requires contiguous unit-step slices")
                origin.append(start)
                length = max(0, stop - start)
                slab_shape.append(length)
                bcast_dims.append(length)
            else:
                raise IndexError(f"unsupported index element {elem!r}")
        return origin, slab_shape, tuple(bcast_dims)

    def __setitem__(self, key: Any, value: Any) -> None:
        from .write import _array_to_le_bytes, _flatten_string_payload, _slab_array_to_le_bytes

        with self._state.lock:
            if self._state.closed or self._state.editor is None:
                raise RuntimeError("NetcdfRustWritableDataStore is closed")
            cur_shape = self.shape
            origin, slab_shape, bcast_shape = self._normalize_key(key, cur_shape)
            if any(s == 0 for s in slab_shape):
                return
            if self._dtype_spec == "string":
                arr_obj = np.broadcast_to(np.asarray(value, dtype=object), bcast_shape).reshape(slab_shape)
                flat = _flatten_string_payload(arr_obj, np)
                self._state.editor.write_vlen_region(self._qual_name, "string", origin, slab_shape, flat)
                return
            if self._fixed_s1_strlen is not None:
                arr_str = np.broadcast_to(np.asarray(value), bcast_shape).reshape(slab_shape)
                payload, _tag, _ref = _slab_array_to_le_bytes(
                    arr_str,
                    np,
                    fill_override=None,
                    bool_target=None,
                    cast_le_dtype=None,
                    nan_fill_for_int_cast=None,
                    fixed_s1_strlen=self._fixed_s1_strlen,
                )
                self._state.editor.write_region(
                    self._qual_name,
                    "S1",
                    [*origin, 0],
                    [*slab_shape, self._fixed_s1_strlen],
                    payload,
                )
                return
            arr = np.broadcast_to(np.asarray(value, dtype=self._np_dtype), bcast_shape).reshape(slab_shape)
            payload, _ref = _array_to_le_bytes(arr, np)
            self._state.editor.write_region(self._qual_name, self._dtype_spec, origin, slab_shape, payload)


class NetcdfRustWritableDataStore(WritableCFDataStore):
    """Writable ``xarray`` CF datastore adapter backed by pure-Rust ``Nc4Editor``.

    Supports ``xarray.backends.writers.dump_to_store`` and chunk-by-chunk
    ``dask.array.store`` streaming writes (including nested groups via
    ``get_child_store``) in ``NETCDF4`` / ``NETCDF4_CLASSIC`` formats.
    """

    def __init__(self, state: _WritableStoreState, *, group: str = "/") -> None:
        self._state = state
        self._group = "/" if not group or group == "/" else "/" + group.strip("/")

    @classmethod
    def open(
        cls,
        filename_or_obj: str | os.PathLike[str],
        mode: str = "w",
        format: str | None = None,
        group: str | None = None,
        lock: Any = None,
        autoclose: bool = False,
    ) -> NetcdfRustWritableDataStore:
        from ._netcdfrust_rs import Nc4Editor, write_nc_dataset_spec

        path_str = os.fspath(filename_or_obj)
        eff_mode = mode.strip().lower()
        if eff_mode not in {"w", "x", "a", "r+"}:
            raise ValueError(f"unsupported write mode {mode!r}; expected 'w', 'x', 'a', or 'r+'")
        eff_fmt = "NETCDF4" if format is None else format.strip().upper()
        if eff_fmt not in {"NETCDF4", "NETCDF4_CLASSIC"}:
            raise ValueError(f"NetcdfRustWritableDataStore supports NETCDF4/NETCDF4_CLASSIC, got {format!r}")
        if eff_mode == "x" and os.path.exists(path_str):
            raise FileExistsError(f"File already exists: {path_str!r}")
        if eff_mode == "r+" and not os.path.exists(path_str):
            raise FileNotFoundError(f"No such file: {path_str!r}")

        created_exclusively = False
        if eff_mode in {"w", "x"} or (eff_mode == "a" and not os.path.exists(path_str)):
            parent = os.path.dirname(os.path.abspath(path_str)) or "."
            os.makedirs(parent, exist_ok=True)
            write_nc_dataset_spec(
                path_str,
                {
                    "format": eff_fmt,
                    "fill_mode": "fill",
                    "dims": [],
                    "attrs": [],
                    "vars": [],
                    "groups": [],
                    "atomic": False,
                    "exclusive": eff_mode == "x",
                },
                diskless_bytes=False,
            )
            created_exclusively = eff_mode == "x"

        initial_dims: dict[str, dict[str, int]] = {"/": {}}
        initial_attrs: dict[str, dict[str, Any]] = {"/": {}}
        initial_vars_raw: dict[str, list[Any]] = {"/": []}
        initial_enumtypes: dict[str, dict[str, tuple[str, dict[str, int]]]] = {"/": {}}
        try:
            if eff_mode in {"a", "r+"} and os.path.exists(path_str):
                fh = NcFileHandle.open(path_str)
                try:
                    has_committed = bool(getattr(fh, "has_committed_types", False))
                    for gpath, gdims, gvars, gattrs, _sub in fh.walk_groups_metadata(schema_version=2):
                        norm_g = "/" if not gpath or gpath == "/" else "/" + gpath.strip("/")
                        initial_dims[norm_g] = {str(dn): int(dsz) for dn, dsz, _u in gdims}
                        initial_attrs[norm_g] = dict(gattrs)
                        initial_vars_raw[norm_g] = list(gvars)
                        grp_enums: dict[str, tuple[str, dict[str, int]]] = {}
                        if has_committed:
                            rel_g = None if norm_g == "/" else norm_g.lstrip("/")
                            raw_udt = fh.group_udt_types(group_path=rel_g)
                            for entry in raw_udt.get("enum", ()):
                                if (
                                    isinstance(entry, Mapping)
                                    and isinstance(entry.get("name"), str)
                                    and isinstance(entry.get("base"), str)
                                    and isinstance(entry.get("members"), Mapping)
                                ):
                                    grp_enums[entry["name"]] = (
                                        entry["base"],
                                        {str(k): int(v) for k, v in entry["members"].items()},
                                    )
                        initial_enumtypes[norm_g] = grp_enums
                finally:
                    del fh

            editor = Nc4Editor.open(path_str)
        except BaseException:
            if created_exclusively and os.path.exists(path_str):
                try:
                    os.unlink(path_str)
                except OSError:
                    pass
            raise
        state = _WritableStoreState(
            path_str, editor, mode=eff_mode, format=eff_fmt, autoclose=autoclose, lock=lock
        )
        state.dims_by_group = initial_dims
        state.attrs_by_group = initial_attrs
        state.enumtypes_by_group = initial_enumtypes
        for norm_g, raw_vars in initial_vars_raw.items():
            grp_vars: dict[str, xr.Variable] = {}
            rel_group = None if norm_g == "/" else norm_g.lstrip("/")
            ancestor_enums: list[tuple[str, str, dict[str, int]]] = []
            cur_g = norm_g
            while True:
                for ename, (ebase, emembers) in initial_enumtypes.get(cur_g, {}).items():
                    ancestor_enums.append((ename, ebase, emembers))
                if cur_g == "/":
                    break
                cur_g = cur_g.rsplit("/", 1)[0] or "/"
            for entry in raw_vars:
                if isinstance(entry, Mapping):
                    vname = str(entry["name"])
                    vdims = tuple(str(d) for d in entry["dims"])
                    vshape = tuple(int(s) for s in entry["shape"])
                    vdtype_tag = str(entry["dtype"])
                    vattrs = dict(entry["attrs"])
                    udt = entry.get("udt")
                else:
                    vname = str(entry[0])
                    vdims = tuple(str(d) for d in entry[1])
                    vshape = tuple(int(s) for s in entry[2])
                    vdtype_tag = str(entry[3])
                    vattrs = dict(entry[4])
                    udt = None
                complex_kind_raw = udt.get("complex_kind") if isinstance(udt, Mapping) else None
                complex_kind = complex_kind_raw if isinstance(complex_kind_raw, str) else None
                is_enum = isinstance(udt, Mapping) and udt.get("kind") == "enum"
                eff_tag = vdtype_tag
                enc_dtype: np.dtype[Any] | None = None
                if is_enum and isinstance(udt, Mapping):
                    eff_tag, enc_dtype = _resolve_enum_udt(udt, ancestor_enums)
                read_arr = _NetcdfRustWritableReadArray(
                    state,
                    vname,
                    vshape,
                    eff_tag,
                    rel_group,
                    complex_kind=complex_kind,
                    is_enum=is_enum,
                )
                vencoding: dict[str, Any] = {
                    "original_shape": vshape,
                    "dtype": enc_dtype if enc_dtype is not None else read_arr.dtype,
                    "source": path_str,
                }
                grp_vars[vname] = xr.Variable(
                    vdims,
                    xr.core.indexing.LazilyIndexedArray(read_arr),
                    vattrs,
                    vencoding,
                )
            state.vars_by_group[norm_g] = grp_vars
        root = cls(state, group="/")
        if group and group.strip("/"):
            return root.get_child_store(group)
        return root

    def _qualify(self, name: str) -> str:
        leaf = name.strip("/")
        if self._group == "/":
            return leaf
        return f"{self._group.strip('/')}/{leaf}"

    def get_child_store(self, group: str) -> NetcdfRustWritableDataStore:
        rel = group.strip("/")
        if not rel:
            return self
        target = f"{self._group.rstrip('/')}/{rel}" if not group.startswith("/") else "/" + rel
        with self._state.lock:
            if target not in self._state.dims_by_group:
                self._state.editor.create_group(target.lstrip("/"))
                self._state.dims_by_group[target] = {}
                self._state.attrs_by_group.setdefault(target, {})
                self._state.vars_by_group.setdefault(target, {})
                self._state.enumtypes_by_group.setdefault(target, {})
        return NetcdfRustWritableDataStore(self._state, group=target)

    def set_dimension(self, dim: str, length: int | None, is_unlimited: bool = False) -> None:
        if "/" in dim:
            raise ValueError(f"dimension name {dim!r} cannot contain '/'")
        qdim = self._qualify(dim)
        sz = 0 if length is None else int(length)
        with self._state.lock:
            self._state.editor.add_dimension(qdim, sz, bool(is_unlimited))
            self._state.dims_by_group.setdefault(self._group, {})[dim] = sz

    def set_attribute(self, key: str, value: Any) -> None:
        from .compat import _attr_value_and_tag

        dt_tag, norm_val = _attr_value_and_tag(value)
        with self._state.lock:
            self._state.editor.set_attribute(self._group, str(key), norm_val, dtype_tag=dt_tag)
            self._state.attrs_by_group.setdefault(self._group, {})[str(key)] = value

    def encode_variable(self, variable: xr.Variable, name: Any = None) -> xr.Variable:
        data = variable.data
        if np.dtype(variable.dtype).kind == "b":
            data = data.astype(np.int8)
            attrs = dict(variable.attrs)
            attrs.setdefault("dtype", "bool")
            return xr.Variable(variable.dims, data, attrs, variable.encoding)
        return variable

    def prepare_variable(
        self,
        name: str,
        variable: xr.Variable,
        check_encoding: bool = False,
        unlimited_dims: Iterable[str] | None = None,
    ) -> tuple[_NetcdfRustWritableArray, Any]:
        from .compat import _normalize_write_dtype, _var_attr_tuples
        from .mfdatatree import _extract_storage_spec
        from .write import (
            _STORAGE_ENC_KEYS,
            _SZ3_PARAM_KEYS,
            _ZFP_PARAM_KEYS,
            _add_nc4_editor_variable,
            _allocate_char_dim,
            _encode_scalar_fill_le,
            _extract_enum_dtype_info,
            _materialize_array,
            _normalize_raw_dtype,
            _register_group_enum,
        )

        if unlimited_dims is None:
            unlim_set: set[str] = set()
        elif isinstance(unlimited_dims, str):
            unlim_set = {unlimited_dims}
        else:
            unlim_set = {str(d) for d in unlimited_dims}

        qname = self._qualify(name)
        enc_dict = dict(variable.encoding)
        safe_drop_keys = frozenset({"source", "original_shape", "preferred_chunks"})
        valid_enc_keys = (
            _STORAGE_ENC_KEYS
            | _ZFP_PARAM_KEYS
            | _SZ3_PARAM_KEYS
            | frozenset({"dtype", "_FillValue", "compression_opts"})
        )
        if check_encoding:
            invalid = sorted(k for k in enc_dict if k not in valid_enc_keys and k not in safe_drop_keys)
            if invalid:
                raise ValueError(
                    f"unexpected encoding parameters for 'netcdf-rust' backend: {invalid!r}. "
                    f"Valid encodings are: {sorted(valid_enc_keys)!r}"
                )
        var_has_unlim_dim = any(str(d) in unlim_set for d in variable.dims)
        if var_has_unlim_dim and bool(enc_dict.get("contiguous", False)):
            if check_encoding:
                raise ValueError(f"variable {name!r} with unlimited dimension cannot use contiguous=True")
            enc_dict.pop("contiguous", None)

        with self._state.lock:
            for d_raw, d_size in zip(variable.dims, variable.shape, strict=True):
                dim_name = str(d_raw)
                sz = int(d_size)
                local_dims = self._state.dims_by_group.get(self._group, {})
                if dim_name in local_dims:
                    continue
                matched_ancestor = False
                cur = self._group
                while cur != "/":
                    cur = cur.rsplit("/", 1)[0] or "/"
                    anc_sz = self._state.dims_by_group.get(cur, {}).get(dim_name)
                    if anc_sz is not None and anc_sz == sz:
                        matched_ancestor = True
                        break
                if not matched_ancestor:
                    self.set_dimension(dim_name, sz, is_unlimited=(dim_name in unlim_set))

        storage = _extract_storage_spec(name, enc_dict)
        vdims = [self._qualify_dim(str(d)) for d in variable.dims]
        dt = np.dtype(variable.dtype)
        raw_dt_key = _normalize_raw_dtype(enc_dict.get("dtype"), np)
        supports_nc_string = self._state.format == "NETCDF4"
        if not supports_nc_string and raw_dt_key in {"str", "string", "object"}:
            raise ValueError(
                f"variable {name!r} dtype={enc_dict.get('dtype')!r} is incompatible with format={self._state.format!r}"
            )

        fixed_s1_strlen: int | None = None
        source_shape = tuple(int(s) for s in variable.shape)
        enum_info = _extract_enum_dtype_info(
            str(name),
            enc_dict.get("dtype"),
            format_name=self._state.format,
            np_mod=np,
        )
        if enum_info is None:
            enum_info = _extract_enum_dtype_info(
                str(name),
                dt,
                format_name=self._state.format,
                np_mod=np,
            )
        committed_datatype: str | None = None
        dtype_spec: Any
        if enum_info is not None:
            enum_name, enum_base_tag, np_dtype, enum_members, dtype_spec = enum_info
            committed_datatype = self._qualify(enum_name)
        elif dt.kind == "S" and dt.itemsize > 1:
            if supports_nc_string and raw_dt_key in {"str", "string", "object"}:
                dtype_spec = "string"
                np_dtype = np.dtype(object)
            else:
                fixed_s1_strlen = max(1, int(dt.itemsize))
                dtype_spec = "S1"
                np_dtype = np.dtype("S1")
        elif dt.kind == "U" or dt.kind == "O":
            if supports_nc_string and raw_dt_key not in {"s1", "char"}:
                dtype_spec = "string"
                np_dtype = np.dtype(object)
            else:
                arr_mat = _materialize_array(variable.data, np)
                encoded_lens = [
                    len(x.encode("utf-8")) if isinstance(x, str) else len(bytes(x))
                    for x in arr_mat.ravel()
                    if x is not None
                ]
                fixed_s1_strlen = max(1, max(encoded_lens, default=1))
                dtype_spec = "S1"
                np_dtype = np.dtype("S1")
        else:
            dtype_spec, np_dtype = _normalize_write_dtype(dt)

        attrs = dict(variable.attrs)
        fill_le = _encode_scalar_fill_le(attrs.get("_FillValue"), dtype_spec, np_dtype, np)

        chunks = storage["chunks"]
        if (
            chunks is None
            and not bool(enc_dict.get("contiguous", False))
            and variable.ndim > 0
            and hasattr(variable._data, "chunks")
        ):
            dchunks = variable._data.chunks
            if isinstance(dchunks, tuple) and len(dchunks) == variable.ndim:
                chunks = [
                    max(1, max(int(x) for x in c)) if isinstance(c, (tuple, list)) else max(1, int(c))
                    for c in dchunks
                ]
        if fixed_s1_strlen is not None:
            grp_dims = dict(self._state.dims_by_group.get(self._group, {}))
            char_dim = _allocate_char_dim(grp_dims, fixed_s1_strlen)
            if self._qualify(char_dim) not in set(self._state.editor.dimension_names()):
                self.set_dimension(char_dim, fixed_s1_strlen, is_unlimited=False)
            vdims = [*vdims, self._qualify_dim(char_dim)]
            if chunks is not None:
                chunks = [*chunks, fixed_s1_strlen]
        storage_for_editor = dict(storage)
        storage_for_editor["chunks"] = chunks

        attr_tuples = _var_attr_tuples(attrs, dtype_spec, fill_le)
        with self._state.lock:
            if enum_info is not None and committed_datatype is not None:
                enum_name, enum_base_tag, _enum_np, enum_members, _enum_spec = enum_info
                grp_enums = self._state.enumtypes_by_group.setdefault(self._group, {})
                if _register_group_enum(grp_enums, str(name), enum_name, enum_base_tag, enum_members):
                    self._state.editor.commit_datatype(committed_datatype, dtype_spec)
            existing = set(self._state.editor.variable_names())
            if qname not in existing:
                _add_nc4_editor_variable(
                    self._state.editor,
                    qname,
                    vdims,
                    dtype_spec,
                    storage_for_editor,
                    fill_value_le=fill_le,
                    attrs=attr_tuples,
                    committed_datatype=committed_datatype,
                )
            cached_encoding = dict(variable.encoding)
            if enum_info is not None:
                enum_name, enum_base_tag, _enum_np, enum_members, _enum_spec = enum_info
                rel_group = None if self._group == "/" else self._group.lstrip("/")
                read_arr = _NetcdfRustWritableReadArray(
                    self._state,
                    str(name),
                    source_shape,
                    enum_base_tag,
                    rel_group,
                    is_enum=True,
                )
                cached_data: Any = xr.core.indexing.LazilyIndexedArray(read_arr)
                cached_encoding["dtype"] = np.dtype(
                    np_dtype,
                    metadata={"enum": dict(enum_members), "enum_name": enum_name},
                )
            elif fixed_s1_strlen is None and isinstance(dtype_spec, str):
                rel_group = None if self._group == "/" else self._group.lstrip("/")
                read_dtype_tag = "object" if dtype_spec == "string" else dtype_spec
                read_arr = _NetcdfRustWritableReadArray(
                    self._state,
                    str(name),
                    source_shape,
                    read_dtype_tag,
                    rel_group,
                )
                cached_data = xr.core.indexing.LazilyIndexedArray(read_arr)
            else:
                cached_data = variable.data
            self._state.vars_by_group.setdefault(self._group, {})[str(name)] = xr.Variable(
                variable.dims,
                cached_data,
                dict(variable.attrs),
                cached_encoding,
            )
        target = _NetcdfRustWritableArray(
            self._state,
            qname,
            dtype_spec,
            np_dtype,
            source_shape,
            fixed_s1_strlen=fixed_s1_strlen,
        )
        return target, variable.data

    def _qualify_dim(self, dim: str) -> str:
        cur = self._group
        while True:
            if dim in self._state.dims_by_group.get(cur, {}):
                return dim if cur == "/" else f"{cur.strip('/')}/{dim}"
            if cur == "/":
                break
            cur = cur.rsplit("/", 1)[0] or "/"
        return self._qualify(dim)

    def get_dimensions(self) -> xr.core.utils.Frozen[Any, Any]:
        with self._state.lock:
            return xr.core.utils.Frozen(dict(self._state.dims_by_group.get(self._group, {})))

    def get_parent_dimensions(self) -> xr.core.utils.Frozen[Any, Any]:
        with self._state.lock:
            merged: dict[str, int] = {}
            cur = self._group
            while cur != "/":
                cur = cur.rsplit("/", 1)[0] or "/"
                for k, v in self._state.dims_by_group.get(cur, {}).items():
                    merged.setdefault(k, v)
            return xr.core.utils.Frozen(merged)

    def get_attrs(self) -> xr.core.utils.Frozen[Any, Any]:
        with self._state.lock:
            return xr.core.utils.Frozen(dict(self._state.attrs_by_group.get(self._group, {})))

    def get_variables(self) -> xr.core.utils.Frozen[Any, Any]:
        with self._state.lock:
            return xr.core.utils.Frozen(dict(self._state.vars_by_group.get(self._group, {})))

    def sync(self) -> None:
        pass

    def close(self) -> None:
        with self._state.lock:
            if not self._state.closed and self._state.editor is not None:
                self._state.editor.close()
                self._state.editor = None
                self._state.closed = True


def open_writable_store(
    filename_or_obj: str | os.PathLike[str],
    *,
    mode: str = "w",
    format: str | None = None,
    group: str | None = None,
    lock: Any = None,
    autoclose: bool = False,
) -> NetcdfRustWritableDataStore:
    """Open a writable ``xarray`` CF datastore backed by pure-Rust NetCDF-4."""
    return NetcdfRustWritableDataStore.open(
        filename_or_obj,
        mode=mode,
        format=format,
        group=group,
        lock=lock,
        autoclose=autoclose,
    )


def _resolve_mf_paths(
    paths: str | os.PathLike[str] | Iterable[str | os.PathLike[str]],
) -> list[str]:
    import glob as _glob

    from .remote import is_remote_mf_url

    if isinstance(paths, (str, os.PathLike)):
        pattern = os.fspath(paths)
        if is_remote_mf_url(pattern):
            return [pattern]
        if _glob.has_magic(pattern):
            matched = sorted(_glob.glob(pattern, recursive=True))
            if not matched:
                raise FileNotFoundError(f"no files matched pattern {pattern!r}")
            return matched
        return [pattern]
    result = [os.fspath(p) for p in paths]
    if not result:
        raise ValueError("paths must be non-empty")
    return result


class MfNcBackendArray(BackendArray):
    """Single virtual ``BackendArray`` dispatching cross-file slices directly in Rust."""

    def __init__(
        self,
        store: Any,
        var_name: str,
        concat_axis: int,
        file_lengths: tuple[int, ...],
        shape: tuple[int, ...],
        dtype_tag: str,
        *,
        complex_kind: str | None = None,
        decode_complex: bool = True,
        open_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self._store = store
        self.var_name = var_name
        self.concat_axis = concat_axis
        self.file_lengths = file_lengths
        self.shape = shape
        self.dtype_tag = dtype_tag
        self._complex_kind = complex_kind
        self._decode_complex = bool(decode_complex)
        self.dtype = resolve_dtype_from_tag(
            dtype_tag,
            complex_kind=complex_kind,
            decode_complex=self._decode_complex,
        )
        self._open_kwargs = dict(open_kwargs) if open_kwargs is not None else {}

    def __getstate__(self) -> dict[str, Any]:
        return {
            "paths": self._store.paths,
            "group_path": self._store.group_path,
            "open_kwargs": self._open_kwargs,
            "var_name": self.var_name,
            "concat_axis": self.concat_axis,
            "file_lengths": self.file_lengths,
            "shape": self.shape,
            "dtype_tag": self.dtype_tag,
            "complex_kind": self._complex_kind,
            "decode_complex": self._decode_complex,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        from ._netcdfrust_rs import MfNcStore

        self._open_kwargs = state["open_kwargs"]
        self._store = MfNcStore.open(
            state["paths"],
            group_path=state["group_path"],
            **self._open_kwargs,
        )
        self.var_name = state["var_name"]
        self.concat_axis = state["concat_axis"]
        self.file_lengths = state["file_lengths"]
        self.shape = state["shape"]
        self.dtype_tag = state["dtype_tag"]
        self._complex_kind = state.get("complex_kind")
        self._decode_complex = bool(state.get("decode_complex", True))
        self.dtype = resolve_dtype_from_tag(
            state["dtype_tag"],
            complex_kind=self._complex_kind,
            decode_complex=self._decode_complex,
        )

    def __getitem__(self, key: xr.core.indexing.ExplicitIndexer) -> np.ndarray:
        if isinstance(key, (xr.core.indexing.BasicIndexer, xr.core.indexing.OuterIndexer)):
            return self._read_outer(key.tuple)
        return xr.core.indexing.explicit_indexing_adapter(
            key,
            self.shape,
            xr.core.indexing.IndexingSupport.OUTER,
            self._read_outer,
        )

    def _read_outer(self, key: tuple[Any, ...]) -> np.ndarray:
        from .dataset import encode_outer_axes

        axes = encode_outer_axes(key, self.shape)
        out = np.asarray(
            self._store.read_concat_slice(
                self.var_name,
                self.concat_axis,
                list(self.file_lengths),
                axes,
                decode_complex=self._decode_complex,
            )
        )
        if self.dtype_tag == "S1":
            out = out.view("S1")
        return out


def _detect_concat_dim(
    metas: list[Any],
    store: Any,
    concat_dim: str | None,
    combine: str,
    *,
    group_path: str | None = None,
    file_indices: Sequence[int] | None = None,
) -> str:
    if concat_dim is not None:
        return concat_dim
    if combine == "nested":
        raise ValueError("concat_dim must be specified when combine='nested'")
    if combine != "by_coords":
        raise ValueError(f"unsupported combine mode {combine!r}; expected 'by_coords' or 'nested'")

    dim_sizes_by_name: dict[str, set[int]] = {}
    for _path, _fmt, dims, _vars, _attrs, _children in metas:
        for dname, dsize, _is_unlim in dims:
            dim_sizes_by_name.setdefault(dname, set()).add(int(dsize))

    varying = [d for d, sizes in dim_sizes_by_name.items() if len(sizes) > 1]
    if len(varying) == 1:
        return varying[0]

    rel_group = group_path.strip("/") if group_path is not None else ""
    if not rel_group:
        time_coords = store.cf_time_coordinates()
        if time_coords and time_coords[0]:
            time_dims = {entry["dimension"] for entry in time_coords[0]}
            if len(time_dims) == 1:
                return next(iter(time_dims))
    else:
        sub_time_dims: set[str] = set()
        for vname, vdims, _vshape, _vdtype, vattrs, *_extra in metas[0][3]:
            if len(vdims) != 1 or vdims[0] != vname:
                continue
            units = vattrs.get("units")
            cal = str(vattrs.get("calendar", "standard"))
            if isinstance(units, str) and " since " in units.lower() and cal.lower() != "none":
                sub_time_dims.add(vdims[0])
        if len(sub_time_dims) == 1:
            return next(iter(sub_time_dims))

    if len(metas) > 1:
        f_indices = list(file_indices) if file_indices is not None else list(range(len(metas)))
        vars_by_file = [{v[0]: v for v in m[3]} for m in metas]
        varying_coords: list[str] = []
        for vname, vdims, vshape, vdtype, _vattrs, *_extra in metas[0][3]:
            if len(vdims) != 1 or vdims[0] != vname or len(vshape) != 1:
                continue
            coord_len = int(vshape[0])
            if coord_len == 0:
                continue
            if not all(
                vname in vmap
                and list(vmap[vname][1]) == [vname]
                and [int(s) for s in vmap[vname][2]] == [coord_len]
                and vmap[vname][3] == vdtype
                for vmap in vars_by_file[1:]
            ):
                continue
            axes_spec = [("s", 0, coord_len, 1)]
            if rel_group:
                ref_vals = np.asarray(store.read_group_file_slice(f_indices[0], rel_group, vname, axes_spec))
            else:
                ref_vals = np.asarray(store.read_file_slice(f_indices[0], vname, axes_spec))
            differs = False
            for fidx in f_indices[1:]:
                if rel_group:
                    cur_vals = np.asarray(store.read_group_file_slice(fidx, rel_group, vname, axes_spec))
                else:
                    cur_vals = np.asarray(store.read_file_slice(fidx, vname, axes_spec))
                if not np.array_equal(cur_vals, ref_vals, equal_nan=(ref_vals.dtype.kind == "f")):
                    differs = True
                    break
            if differs:
                varying_coords.append(vname)
                if len(varying_coords) > 1:
                    break
        if len(varying_coords) == 1:
            return varying_coords[0]
        if len(varying_coords) > 1:
            raise ValueError("could not infer a unique concat_dim across files; pass concat_dim explicitly")

    unlim = [dname for dname, _dsize, is_unlim in metas[0][2] if is_unlim]
    if len(unlim) == 1:
        return unlim[0]

    raise ValueError("could not infer a unique concat_dim across files; pass concat_dim explicitly")


class MfNcFileBackendArray(BackendArray):
    """Virtual ``BackendArray`` reading a single-file variable via ``MfNcStore``'s
    bounded LRU handle pool (avoiding duplicate store opens and extra ``os.stat``)."""

    def __init__(
        self,
        store: Any,
        file_idx: int,
        var_name: str,
        shape: tuple[int, ...],
        dtype_tag: str,
        *,
        complex_kind: str | None = None,
        decode_complex: bool = True,
        open_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self._store = store
        self.file_idx = file_idx
        self.var_name = var_name
        self.shape = shape
        self.dtype_tag = dtype_tag
        self._complex_kind = complex_kind
        self._decode_complex = bool(decode_complex)
        self.dtype = resolve_dtype_from_tag(
            dtype_tag,
            complex_kind=complex_kind,
            decode_complex=self._decode_complex,
        )
        self._open_kwargs = dict(open_kwargs) if open_kwargs is not None else {}

    def __getstate__(self) -> dict[str, Any]:
        return {
            "paths": self._store.paths,
            "group_path": self._store.group_path,
            "open_kwargs": self._open_kwargs,
            "file_idx": self.file_idx,
            "var_name": self.var_name,
            "shape": self.shape,
            "dtype_tag": self.dtype_tag,
            "complex_kind": self._complex_kind,
            "decode_complex": self._decode_complex,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        from ._netcdfrust_rs import MfNcStore

        self._open_kwargs = state["open_kwargs"]
        self._store = MfNcStore.open(
            state["paths"],
            group_path=state["group_path"],
            **self._open_kwargs,
        )
        self.file_idx = state["file_idx"]
        self.var_name = state["var_name"]
        self.shape = state["shape"]
        self.dtype_tag = state["dtype_tag"]
        self._complex_kind = state.get("complex_kind")
        self._decode_complex = bool(state.get("decode_complex", True))
        self.dtype = resolve_dtype_from_tag(
            state["dtype_tag"],
            complex_kind=self._complex_kind,
            decode_complex=self._decode_complex,
        )

    def __getitem__(self, key: xr.core.indexing.ExplicitIndexer) -> np.ndarray:
        if isinstance(key, (xr.core.indexing.BasicIndexer, xr.core.indexing.OuterIndexer)):
            return self._read_outer(key.tuple)
        return xr.core.indexing.explicit_indexing_adapter(
            key,
            self.shape,
            xr.core.indexing.IndexingSupport.OUTER,
            self._read_outer,
        )

    def _read_outer(self, key: tuple[Any, ...]) -> np.ndarray:
        from .dataset import encode_outer_axes

        axes = encode_outer_axes(key, self.shape)
        out = np.asarray(
            self._store.read_file_slice(
                self.file_idx,
                self.var_name,
                axes,
                decode_complex=self._decode_complex,
            )
        )
        if self.dtype_tag == "S1":
            out = out.view("S1")
        return out


def _sort_files_by_coord(
    paths: list[str],
    metas: list[Any],
    store: Any,
    concat_dim: str,
) -> list[int] | None:
    from ._netcdfrust_rs import decode_cf_times

    if len(paths) <= 1:
        return None

    file_lengths: list[int] = []
    for meta in metas:
        dims_map = {name: int(size) for name, size, _unlim in meta[2]}
        if concat_dim not in dims_map or dims_map[concat_dim] == 0:
            return None
        file_lengths.append(dims_map[concat_dim])

    keys: list[tuple[int, Any, int]] = []
    offset = 0
    for idx, meta in enumerate(metas):
        vars_map = {v[0]: v for v in meta[3]}
        if concat_dim not in vars_map:
            return None
        vname, vdims, vshape, _vdtype, vattrs, *_extra = vars_map[concat_dim]
        if list(vdims) != [concat_dim] or len(vshape) != 1 or int(vshape[0]) == 0:
            return None
        raw_arr = np.asarray(store.read_concat_slice(vname, 0, file_lengths, [("i", offset)]))
        if str(vattrs.get("_Unsigned", "")).strip().lower() == "true" and raw_arr.dtype.kind == "i":
            raw_arr = raw_arr.view(np.dtype(f"u{raw_arr.dtype.itemsize}"))
        coord_val = float(raw_arr.item())
        if "scale_factor" in vattrs:
            coord_val *= float(np.asarray(vattrs["scale_factor"]).item())
        if "add_offset" in vattrs:
            coord_val += float(np.asarray(vattrs["add_offset"]).item())
        offset += file_lengths[idx]
        units = vattrs.get("units")
        cal = str(vattrs.get("calendar", "standard"))
        if isinstance(units, str) and " since " in units.lower() and cal.lower() != "none":
            ts = decode_cf_times([coord_val], units, cal)[0]
            keys.append((0, ts, idx))
        else:
            keys.append((1, coord_val, idx))

    if len({k[0] for k in keys}) != 1:
        return None
    order = [idx for _kind, _val, idx in sorted(keys, key=lambda item: item[1])]
    if order == list(range(len(paths))):
        return None
    return order


def _validate_and_collect_lengths(
    metas: list[Any],
    concat_dim: str,
) -> list[int]:
    file_lengths: list[int] = []
    ref_vars: dict[str, tuple[list[str], list[int], str]] = {}
    for file_idx, meta in enumerate(metas):
        dims_map = {name: int(size) for name, size, _unlim in meta[2]}
        if concat_dim not in dims_map:
            raise ValueError(f"concat_dim {concat_dim!r} missing from file {meta[0]!r}")
        file_lengths.append(dims_map[concat_dim])
        vars_by_name = {v[0]: v for v in meta[3]}
        if file_idx == 0:
            for vname, vdims, vshape, vdtype, _vattrs, *_extra in meta[3]:
                ref_vars[vname] = (list(vdims), [int(s) for s in vshape], vdtype)
            continue
        for vname, (rdims, rshape, rdtype) in ref_vars.items():
            if vname not in vars_by_name:
                raise ValueError(f"variable {vname!r} missing from file {meta[0]!r}")
            _, vdims, vshape, vdtype, _vattrs, *_extra = vars_by_name[vname]
            if list(vdims) != rdims or vdtype != rdtype:
                raise ValueError(f"incompatible schema for variable {vname!r} in {meta[0]!r}")
            for ax_i, (dname, dlen) in enumerate(zip(rdims, vshape, strict=True)):
                if dname != concat_dim and int(dlen) != rshape[ax_i]:
                    raise ValueError(f"incompatible length for dimension {dname!r} in {meta[0]!r}")
    return file_lengths


def _resolve_cf_decode_flags(
    *,
    decode_cf: bool | None = None,
    mask_and_scale: bool = True,
    decode_times: bool = True,
    concat_characters: bool = True,
    decode_coords: bool = True,
    decode_timedelta: bool | None = None,
) -> tuple[bool, bool, bool, bool, bool | None]:
    """Resolve effective CF decode flags, disabling all five when ``decode_cf is False``."""
    if decode_cf is False:
        return False, False, False, False, False
    return mask_and_scale, decode_times, concat_characters, decode_coords, decode_timedelta


def _apply_memory_cache(ds: xr.Dataset) -> None:
    """Wrap unchunked lazy variables in ``MemoryCachedArray`` in place."""
    for var in ds.variables.values():
        if isinstance(var._data, xr.core.indexing.ExplicitlyIndexedNDArrayMixin) and not isinstance(
            var._data,
            (
                xr.core.indexing.MemoryCachedArray,
                xr.core.indexing.NumpyIndexingAdapter,
                xr.core.indexing.PandasIndexingAdapter,
            ),
        ):
            var.data = xr.core.indexing.MemoryCachedArray(var._data)


def _decode_cf_dataset(
    vars_dict: Mapping[Any, xr.Variable],
    attrs: Mapping[Any, Any],
    *,
    mask_and_scale: bool = True,
    decode_times: bool = True,
    concat_characters: bool = True,
    decode_coords: bool = True,
    drop_variables: str | Iterable[str] | None = None,
    use_cftime: bool | None = None,
    decode_timedelta: bool | None = None,
    decode_cf: bool | None = None,
    cache: bool | None = None,
    chunks: Any = None,
    post_decode_vars: Callable[[dict[Any, xr.Variable]], None] | None = None,
) -> xr.Dataset:
    """Decode CF variables into an ``xr.Dataset`` and apply ``cache`` on unchunked lazy arrays."""
    (
        eff_mask_and_scale,
        eff_decode_times,
        eff_concat_characters,
        eff_decode_coords,
        eff_decode_timedelta,
    ) = _resolve_cf_decode_flags(
        decode_cf=decode_cf,
        mask_and_scale=mask_and_scale,
        decode_times=decode_times,
        concat_characters=concat_characters,
        decode_coords=decode_coords,
        decode_timedelta=decode_timedelta,
    )
    decoded_vars_map, decoded_attrs, coord_names = xr.conventions.decode_cf_variables(
        vars_dict,
        dict(attrs),
        mask_and_scale=eff_mask_and_scale,
        decode_times=eff_decode_times,
        concat_characters=eff_concat_characters,
        decode_coords=eff_decode_coords,
        drop_variables=drop_variables,
        use_cftime=use_cftime,
        decode_timedelta=eff_decode_timedelta,
    )
    decoded_vars = dict(decoded_vars_map)
    if post_decode_vars is not None:
        post_decode_vars(decoded_vars)
    ds = xr.Dataset(decoded_vars, attrs=decoded_attrs)
    ds = ds.set_coords(coord_names.intersection(decoded_vars))
    if cache is True and chunks is None:
        _apply_memory_cache(ds)
    return ds


def _decode_store_to_dataset(
    store: NetcdfRustDataStore,
    *,
    mask_and_scale: bool = True,
    decode_times: bool = True,
    concat_characters: bool = True,
    decode_coords: bool = True,
    drop_variables: str | Iterable[str] | None = None,
    use_cftime: bool | None = None,
    decode_timedelta: bool | None = None,
    decode_cf: bool | None = None,
    cache: bool | None = None,
) -> xr.Dataset:
    with xr.core.utils.close_on_error(store):
        vars_dict, attrs = store.load_filtered(drop_variables=drop_variables)
        encoding = store.get_encoding()
        ds = _decode_cf_dataset(
            vars_dict,
            attrs,
            mask_and_scale=mask_and_scale,
            decode_times=decode_times,
            concat_characters=concat_characters,
            decode_coords=decode_coords,
            drop_variables=drop_variables,
            use_cftime=use_cftime,
            decode_timedelta=decode_timedelta,
            decode_cf=decode_cf,
            cache=cache,
        )
        ds.set_close(store.close)
        ds.encoding = encoding
    return ds


def open_mfdataset(
    paths: str | os.PathLike[str] | Iterable[Any],
    *,
    concat_dim: str | Sequence[str | None] | None = None,
    combine: str = "by_coords",
    compat: str = "no_conflicts",
    preprocess: Callable[[xr.Dataset], xr.Dataset] | None = None,
    data_vars: str | Iterable[str] | None = "all",
    coords: str | Iterable[str] = "different",
    join: str = "outer",
    attrs_file: str | os.PathLike[str] | None = None,
    combine_attrs: str | Callable[..., Mapping[Any, Any]] = "override",
    group: str | None = None,
    mask_and_scale: bool = True,
    decode_times: bool = True,
    concat_characters: bool = True,
    decode_coords: bool = True,
    drop_variables: str | Iterable[str] | None = None,
    use_cftime: bool | None = None,
    decode_timedelta: bool | None = None,
    decode_cf: bool | None = None,
    cache: bool | None = None,
    chunks: int | str | dict[str, Any] | None = None,
    parallel: bool = True,
    max_open_files: int | None = None,
    chunk_cache_bytes: int = DEFAULT_CHUNK_CACHE_BYTES,
    chunk_cache_slots: int = 521,
    lossy_metadata: bool = False,
    max_read_bytes: int | None = None,
    num_threads: int | None = None,
    storage_mode: str = "auto",
    chunk_cache_preemption: float | None = None,
    session: Any = None,
    outer_workers: int | None = None,
    scan_io_cap: int | None = None,
    io_concurrency: int | None = None,
    io_prefetch_bytes: int | float | str | None = None,
    rlimit_nofile: int | None = None,
    policy: Any = None,
    max_chunk_bytes: int | None = None,
    max_object_header_bytes: int | None = None,
    max_metadata_cache_bytes: int | None = None,
    consolidate_chunks: bool | None = None,
    target_chunk_bytes: int | float | str | None = None,
    collect_manifests: bool = True,
    security: Any = None,
    config: Any = None,
    storage_options: Mapping[str, Any] | None = None,
    auto_complex: bool | None = None,
) -> xr.Dataset:
    """Open multiple local or remote NetCDF files via single-pass Rust scanning and ``PlannedSession``."""
    _validate_h5netcdf_kwargs(True, None, auto_complex)
    eff_decode_complex = True if auto_complex is None else auto_complex
    from ._mf_combine import (
        apply_fast_path_attrs,
        apply_mf_chunks,
        combine_via_xarray_fallback,
        non_concat_coords_match,
        resolve_mf_paths_nested,
    )
    from ._netcdfrust_rs import MfNcStore
    from .session import PlannedSession

    if combine not in ("by_coords", "nested"):
        raise ValueError(f"unsupported combine mode {combine!r}; expected 'by_coords' or 'nested'")

    path_list, nested_index_tree = resolve_mf_paths_nested(paths, combine)
    open_kwargs, active_sess, active_budget, eff_max_mem = _resolve_mf_open_kwargs(
        chunk_cache_bytes=chunk_cache_bytes,
        chunk_cache_slots=chunk_cache_slots,
        lossy_metadata=lossy_metadata,
        max_open_files=max_open_files,
        max_read_bytes=max_read_bytes,
        num_threads=(1 if not parallel else num_threads),
        storage_mode=storage_mode,
        chunk_cache_preemption=chunk_cache_preemption,
        session=session,
        outer_workers=outer_workers,
        scan_io_cap=scan_io_cap,
        io_concurrency=io_concurrency,
        io_prefetch_bytes=io_prefetch_bytes,
        rlimit_nofile=rlimit_nofile,
        policy=policy,
        max_chunk_bytes=max_chunk_bytes,
        max_object_header_bytes=max_object_header_bytes,
        max_metadata_cache_bytes=max_metadata_cache_bytes,
        collect_manifests=collect_manifests,
        security=security,
        config=config,
        storage_options=storage_options,
    )
    eff_threads = open_kwargs["num_threads"]
    store = MfNcStore.open(
        path_list,
        group_path=group,
        session=(active_sess.raw if active_sess is not None else None),
        **open_kwargs,
    )
    try:
        metas = store.metadata()
        complex_kinds = store.complex_variable_kinds() if hasattr(store, "complex_variable_kinds") else {}

        # Determine whether the single-axis Rust MfNcBackendArray fast path applies.
        single_concat_dim: str | None = None
        can_try_fast = (
            preprocess is None
            and nested_index_tree is None
            and data_vars in ("all", "minimal", None)
            and coords in ("minimal", "different")
            and compat in ("no_conflicts", "override")
            and not (coords == "different" and compat == "override")
            and join in ("outer", "override", "exact")
        )
        if can_try_fast:
            if concat_dim is None or isinstance(concat_dim, str):
                single_concat_dim = concat_dim
            elif (
                combine == "nested"
                and isinstance(concat_dim, Sequence)
                and len(concat_dim) == 1
                and isinstance(concat_dim[0], str)
            ):
                single_concat_dim = concat_dim[0]
            else:
                can_try_fast = False

        _, _, _, eff_decode_coords, _ = _resolve_cf_decode_flags(
            decode_cf=decode_cf,
            decode_coords=decode_coords,
        )
        resolved_dim: str | None = None
        file_lengths: list[int] | None = None
        if can_try_fast:
            try:
                candidate_dim = _detect_concat_dim(
                    metas,
                    store,
                    single_concat_dim,
                    combine,
                    group_path=group,
                )
                candidate_lengths = _validate_and_collect_lengths(metas, candidate_dim)
                if non_concat_coords_match(
                    metas,
                    store,
                    candidate_dim,
                    group_path=group,
                    data_vars=data_vars,
                    compat=compat,
                    decode_coords=eff_decode_coords,
                    drop_variables=drop_variables,
                ):
                    resolved_dim = candidate_dim
                    file_lengths = candidate_lengths
            except ValueError:
                resolved_dim = None

        if resolved_dim is None or file_lengths is None:
            return combine_via_xarray_fallback(
                store,
                path_list,
                metas,
                combine=combine,
                concat_dim=concat_dim,
                nested_index_tree=nested_index_tree,
                group=group,
                open_kwargs=open_kwargs,
                mask_and_scale=mask_and_scale,
                decode_times=decode_times,
                concat_characters=concat_characters,
                decode_coords=decode_coords,
                drop_variables=drop_variables,
                use_cftime=use_cftime,
                decode_timedelta=decode_timedelta,
                decode_cf=decode_cf,
                cache=cache,
                chunks=chunks,
                preprocess=preprocess,
                data_vars=data_vars,
                coords=coords,
                compat=compat,
                join=join,
                combine_attrs=combine_attrs,
                attrs_file=attrs_file,
                complex_kinds=complex_kinds,
                decode_complex=eff_decode_complex,
            )

        if combine == "by_coords":
            order = _sort_files_by_coord(path_list, metas, store, resolved_dim)
            if order is not None:
                # Permute in memory without re-opening or re-statting any file.
                store.reorder(order)
                path_list = [path_list[i] for i in order]
                metas = [metas[i] for i in order]
                file_lengths = [file_lengths[i] for i in order]

        total_concat = sum(file_lengths)
        dropped = _normalize_drop_variables(drop_variables)

        should_consolidate = (consolidate_chunks is True) or (
            consolidate_chunks is not False
            and (
                target_chunk_bytes is not None
                or chunks == "auto"
                or active_sess is not None
                or active_budget is not None
            )
        )
        chunk_planner: PlannedSession | None = None
        if should_consolidate:
            chunk_planner = (
                active_sess
                if active_sess is not None
                else PlannedSession(
                    active_budget,
                    max_mem=eff_max_mem,
                    num_threads=eff_threads,
                )
            )

        vars_dict: dict[Any, xr.Variable] = {}
        raw_attrs = dict(metas[0][4])
        uniform_file_len = file_lengths[0] if len(set(file_lengths)) == 1 and file_lengths[0] > 0 else 1
        for vname, vdims, vshape, vdtype, vattrs, *vextra in metas[0][3]:
            if vname in dropped:
                continue
            raw_chunks = vextra[0] if vextra else None
            if resolved_dim in vdims:
                concat_axis = list(vdims).index(resolved_dim)
                virtual_shape = tuple(
                    total_concat if i == concat_axis else int(s) for i, s in enumerate(vshape)
                )
                backend_arr = MfNcBackendArray(
                    store,
                    vname,
                    concat_axis,
                    tuple(file_lengths),
                    virtual_shape,
                    vdtype,
                    complex_kind=complex_kinds.get(vname),
                    decode_complex=eff_decode_complex,
                    open_kwargs=open_kwargs,
                )
                data: Any = xr.core.indexing.LazilyIndexedArray(backend_arr)
                encoding: dict[str, Any] = {
                    "original_shape": virtual_shape,
                    "dtype": backend_arr.dtype,
                }
                if raw_chunks is not None and len(raw_chunks) == len(virtual_shape):
                    chunks_t = tuple(int(c) for c in raw_chunks)
                    if all(c > 0 for c in chunks_t):
                        if chunk_planner is not None:
                            planned_chunks = chunk_planner.plan_mf_chunks(
                                virtual_shape,
                                chunks_t,
                                max(1, backend_arr.dtype.itemsize),
                                concat_axis,
                                max_chunk_bytes=target_chunk_bytes,
                            )
                            encoding["preferred_chunks"] = dict(zip(vdims, planned_chunks, strict=True))
                        else:
                            encoding["preferred_chunks"] = dict(zip(vdims, chunks_t, strict=True))
                elif chunk_planner is not None and all(d > 0 for d in virtual_shape):
                    base_c = tuple(
                        uniform_file_len if i == concat_axis else int(s) for i, s in enumerate(vshape)
                    )
                    planned_chunks = chunk_planner.plan_mf_chunks(
                        virtual_shape,
                        base_c,
                        max(1, backend_arr.dtype.itemsize),
                        concat_axis,
                        max_chunk_bytes=target_chunk_bytes,
                    )
                    encoding["preferred_chunks"] = dict(zip(vdims, planned_chunks, strict=True))
                vars_dict[vname] = xr.Variable(vdims, data, dict(vattrs), encoding)
            else:
                shape_t = tuple(int(s) for s in vshape)
                file_arr = MfNcFileBackendArray(
                    store,
                    0,
                    vname,
                    shape_t,
                    vdtype,
                    complex_kind=complex_kinds.get(vname),
                    decode_complex=eff_decode_complex,
                    open_kwargs=open_kwargs,
                )
                inv_data: Any = xr.core.indexing.LazilyIndexedArray(file_arr)
                inv_encoding: dict[str, Any] = {
                    "original_shape": shape_t,
                    "dtype": file_arr.dtype,
                }
                if raw_chunks is not None and len(raw_chunks) == len(shape_t):
                    inv_chunks = tuple(int(c) for c in raw_chunks)
                    if all(c > 0 for c in inv_chunks):
                        inv_encoding["preferred_chunks"] = dict(zip(vdims, inv_chunks, strict=True))
                vars_dict[vname] = xr.Variable(vdims, inv_data, dict(vattrs), inv_encoding)

        ds = _decode_cf_dataset(
            vars_dict,
            raw_attrs,
            mask_and_scale=mask_and_scale,
            decode_times=decode_times,
            concat_characters=concat_characters,
            decode_coords=decode_coords,
            drop_variables=drop_variables,
            use_cftime=use_cftime,
            decode_timedelta=decode_timedelta,
            decode_cf=decode_cf,
            cache=cache,
            chunks=chunks,
        )
        apply_fast_path_attrs(
            ds,
            metas,
            path_list,
            combine_attrs=combine_attrs,
            attrs_file=attrs_file,
            group=group,
            open_kwargs=open_kwargs,
        )
        ds = apply_mf_chunks(ds, chunks)
        ds.set_close(store.close)
        return ds
    except BaseException:
        store.close()
        raise
