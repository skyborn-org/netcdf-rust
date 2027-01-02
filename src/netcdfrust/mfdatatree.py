"""Multi-file hierarchical ``DataTree`` opener and coalesced Dask HLG read layer.

Heavy dependencies (``numpy``, ``xarray``, ``dask``) are imported lazily inside
functions so ``import netcdfrust`` stays lightweight.
"""

from __future__ import annotations

import importlib
import itertools
import math
import os
import threading
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from .budget import active_max_mem
from .write import _STORAGE_ENC_KEYS


def _execute_fused_chunks(
    paths: tuple[str, ...],
    file_idx: int,
    group_path: str | None,
    open_kwargs: dict[str, Any],
    requests: tuple[tuple[str, list[tuple[bool, int, int, int]], list[int]], ...],
) -> tuple[Any, ...]:
    """Top-level picklable worker executing one GIL-free Rust ``read_batch_chunks`` call."""
    store = _get_worker_store(paths, open_kwargs)
    py_reqs = [(var_name, sel_tuples, flip_axes, None) for var_name, sel_tuples, flip_axes in requests]
    results = store.read_batch_chunks(file_idx, py_reqs, group_path=group_path)
    return tuple(results)


_WORKER_STORES_LOCK = threading.Lock()
_WORKER_STORES: dict[tuple[Any, ...], Any] = {}


def _get_worker_store(paths: tuple[str, ...], open_kwargs: dict[str, Any]) -> Any:
    from ._netcdfrust_rs import MfNcStore
    from .dataset import _freeze_mapping_key

    key = (paths, tuple((k, _freeze_mapping_key(v)) for k, v in sorted(open_kwargs.items())))
    with _WORKER_STORES_LOCK:
        cached = _WORKER_STORES.get(key)
        if cached is not None:
            return cached
        store = MfNcStore.open(list(paths), group_path=None, **open_kwargs)
        if len(_WORKER_STORES) >= 16:
            _WORKER_STORES.clear()
        _WORKER_STORES[key] = store
        return store


def _select_fused_chunk(batch_result: tuple[Any, ...], slot_idx: int) -> Any:
    """Top-level picklable projection selecting one chunk out of a fused read result."""
    return batch_result[slot_idx]


def _slice_to_tuple(sl: slice, dim_size: int) -> tuple[tuple[bool, int, int, int], bool]:
    start, stop, step = sl.indices(dim_size)
    if step > 0:
        return ((True, start, stop, step), False)
    if start < stop:
        return ((True, 0, 0, 1), False)
    rev_start = stop + 1
    rev_stop = start + 1
    return ((True, rev_start, rev_stop, -step), True)


def _normalize_chunks_tuple(
    shape: tuple[int, ...], chunks: tuple[int | None, ...] | int | None
) -> tuple[int, ...]:
    if chunks is None:
        return tuple(max(1, d) for d in shape)
    if isinstance(chunks, bool):
        raise ValueError(f"chunk size must be >= 1 or -1, got {chunks!r}")
    if isinstance(chunks, int):
        if chunks == -1:
            return tuple(max(1, d) for d in shape)
        if chunks <= 0:
            raise ValueError(f"chunk size must be >= 1 or -1, got {chunks}")
        return tuple(min(chunks, max(1, d)) for d in shape)
    if len(chunks) != len(shape):
        raise ValueError(f"chunks rank {len(chunks)} does not match shape rank {len(shape)}")
    out: list[int] = []
    for c, d in zip(chunks, shape, strict=True):
        if c is None:
            out.append(max(1, d))
            continue
        if isinstance(c, bool):
            raise ValueError(f"chunk size must be >= 1, -1, or None, got {c!r}")
        ci = int(c)
        if ci == -1:
            out.append(max(1, d))
        elif ci <= 0:
            raise ValueError(f"chunk size must be >= 1, -1, or None, got {c}")
        else:
            out.append(min(ci, max(1, d)))
    return tuple(out)


def _resolve_fusion_chunks(
    vdims: tuple[Any, ...],
    shape: tuple[int, ...],
    chunks: Any,
    *,
    dtype_tag: str | None = None,
    concat_characters: bool = True,
) -> tuple[int, ...]:
    preserve_char_axis = concat_characters and dtype_tag == "S1" and len(shape) >= 1
    if isinstance(chunks, bool):
        raise ValueError(f"unsupported chunks specification for dask_fusion: {chunks!r}")
    if isinstance(chunks, int):
        out = _normalize_chunks_tuple(shape, chunks)
        if preserve_char_axis and chunks > 0:
            return (*out[:-1], max(1, shape[-1]))
        return out
    if isinstance(chunks, dict):
        raw_tuple: list[int | None] = []
        for ax, (d, size) in enumerate(zip(vdims, shape, strict=True)):
            val = chunks.get(d, -1)
            if val == "auto":
                if preserve_char_axis and ax == len(shape) - 1:
                    raw_tuple.append(-1)
                else:
                    raw_tuple.append(max(1, size // 2))
            else:
                raw_tuple.append(val)
        return _normalize_chunks_tuple(shape, tuple(raw_tuple))
    if isinstance(chunks, (tuple, list)):
        return _normalize_chunks_tuple(shape, tuple(chunks))
    if chunks == "auto":
        if not shape:
            return ()
        out = _normalize_chunks_tuple(shape, max(1, shape[0] // 2))
        if preserve_char_axis:
            return (*out[:-1], max(1, shape[-1]))
        return out
    raise ValueError(f"unsupported chunks specification for dask_fusion: {chunks!r}")


def _chunk_slices_per_axis(shape: tuple[int, ...], chunks: tuple[int, ...]) -> list[list[slice]]:
    axes: list[list[slice]] = []
    for size, csize in zip(shape, chunks, strict=True):
        if size == 0:
            axes.append([slice(0, 0)])
        else:
            axes.append([slice(s, min(s + csize, size)) for s in range(0, size, csize)])
    return axes


def _effective_fusion_max_bytes(fusion_max_bytes: int | None) -> int:
    if fusion_max_bytes is not None:
        if fusion_max_bytes < 1:
            raise ValueError(f"fusion_max_bytes must be >= 1, got {fusion_max_bytes}")
        return fusion_max_bytes
    budget_mem = active_max_mem()
    if budget_mem is not None and budget_mem > 0:
        return max(1024 * 1024, budget_mem // 4)
    return 64 * 1024 * 1024


def make_coalesced_dask_layer_class() -> type[Any]:
    """Lazily construct ``NetcdfRustDaskLayer`` inheriting from ``dask.highlevelgraph.Layer``."""
    from dask.highlevelgraph import Layer  # noqa: TID251

    class NetcdfRustDaskLayer(Layer):
        """Pure-data, picklable Dask HLG layer coalescing adjacent chunk reads."""

        def __init__(
            self,
            name: str,
            paths: tuple[str, ...],
            group_path: str | None,
            var_name: str,
            shape: tuple[int, ...],
            chunks: tuple[int, ...],
            dtype_str: str,
            itemsize: int,
            file_idx: int,
            open_kwargs: dict[str, Any],
            *,
            fusion_group_size: int = 4,
            fusion_max_bytes: int | None = None,
        ) -> None:
            super().__init__()
            self.name = name
            self.paths = tuple(paths)
            self.group_path = group_path
            self.var_name = var_name
            self.shape = tuple(int(d) for d in shape)
            self.chunks = _normalize_chunks_tuple(self.shape, chunks)
            self.dtype_str = str(dtype_str)
            self.itemsize = max(1, int(itemsize))
            self.file_idx = int(file_idx)
            self.open_kwargs = dict(open_kwargs)
            self.fusion_group_size = max(1, int(fusion_group_size))
            self.fusion_max_bytes = _effective_fusion_max_bytes(fusion_max_bytes)

            axis_slices = _chunk_slices_per_axis(self.shape, self.chunks)
            chunk_grid = tuple(len(ax) for ax in axis_slices)
            all_coords = list(itertools.product(*(range(n) for n in chunk_grid)))
            self._num_chunks = len(all_coords)

            max_elems = max(1, math.prod(self.chunks))
            max_by_mem = max(1, self.fusion_max_bytes // max(1, max_elems * self.itemsize))
            eff_group = max(1, min(self.fusion_group_size, max_by_mem))

            self._graph: dict[Any, Any] = {}
            self._output_keys: set[Any] = set()
            self._coalesced_reads = 0

            for g_idx in range(0, len(all_coords), eff_group):
                group_coords = all_coords[g_idx : g_idx + eff_group]
                reqs: list[tuple[str, list[tuple[bool, int, int, int]], list[int]]] = []
                for coord in group_coords:
                    sels: list[tuple[bool, int, int, int]] = []
                    flips: list[int] = []
                    for ax_i, ci in enumerate(coord):
                        sl = axis_slices[ax_i][ci]
                        tup, rev = _slice_to_tuple(sl, self.shape[ax_i])
                        sels.append(tup)
                        if rev:
                            flips.append(ax_i)
                    reqs.append((self.var_name, sels, flips))

                fused_key = (f"{self.name}-fused", g_idx // eff_group)
                self._graph[fused_key] = (
                    _execute_fused_chunks,
                    self.paths,
                    self.file_idx,
                    self.group_path,
                    self.open_kwargs,
                    tuple(reqs),
                )
                self._coalesced_reads += 1
                for slot_i, coord in enumerate(group_coords):
                    out_key = (self.name, *coord)
                    self._graph[out_key] = (_select_fused_chunk, fused_key, slot_i)
                    self._output_keys.add(out_key)

        @property
        def num_chunks(self) -> int:
            return self._num_chunks

        @property
        def coalesced_reads(self) -> int:
            return self._coalesced_reads

        @property
        def num_tasks(self) -> int:
            return self._coalesced_reads

        def stats(self) -> dict[str, int]:
            return {
                "num_chunks": self._num_chunks,
                "coalesced_reads": self._coalesced_reads,
                "num_tasks": len(self._graph),
            }

        def get_output_keys(self) -> set[Any]:
            return set(self._output_keys)

        def get_dependencies(self, key: Any, all_hlg_keys: Iterable[Any]) -> set[Any]:
            _ = all_hlg_keys
            task = self._graph.get(key)
            if (
                isinstance(task, tuple)
                and len(task) == 3
                and task[0] is _select_fused_chunk
                and task[1] in self._graph
            ):
                return {task[1]}
            return set()

        def cull(self, keys: set[Any], all_hlg_keys: Iterable[Any]) -> tuple[Any, dict[Any, set[Any]]]:
            from dask.highlevelgraph import MaterializedLayer  # noqa: TID251

            _ = all_hlg_keys
            kept_graph: dict[Any, Any] = {}
            ret_deps: dict[Any, set[Any]] = {}
            for key in keys:
                if key not in self._graph:
                    continue
                task = self._graph[key]
                kept_graph[key] = task
                deps = self.get_dependencies(key, all_hlg_keys)
                ret_deps[key] = deps
                for dep in deps:
                    if dep in self._graph and dep not in kept_graph:
                        kept_graph[dep] = self._graph[dep]
                        ret_deps[dep] = set()
            return MaterializedLayer(kept_graph), ret_deps

        def is_materialized(self) -> bool:
            return True

        def __getitem__(self, key: Any) -> Any:
            return self._graph[key]

        def __iter__(self) -> Any:
            return iter(self._graph)

        def __len__(self) -> int:
            return len(self._graph)

        def __reduce__(self) -> Any:
            return (
                _rebuild_dask_layer,
                (
                    self.name,
                    self.paths,
                    self.group_path,
                    self.var_name,
                    self.shape,
                    self.chunks,
                    self.dtype_str,
                    self.itemsize,
                    self.file_idx,
                    self.open_kwargs,
                    self.fusion_group_size,
                    self.fusion_max_bytes,
                ),
            )

    return NetcdfRustDaskLayer


def _rebuild_dask_layer(
    name: str,
    paths: tuple[str, ...],
    group_path: str | None,
    var_name: str,
    shape: tuple[int, ...],
    chunks: tuple[int, ...],
    dtype_str: str,
    itemsize: int,
    file_idx: int,
    open_kwargs: dict[str, Any],
    fusion_group_size: int,
    fusion_max_bytes: int,
) -> Any:
    cls = make_coalesced_dask_layer_class()
    return cls(
        name,
        paths,
        group_path,
        var_name,
        shape,
        chunks,
        dtype_str,
        itemsize,
        file_idx,
        open_kwargs,
        fusion_group_size=fusion_group_size,
        fusion_max_bytes=fusion_max_bytes,
    )


def _group_slug(group_path: str | None) -> str:
    stripped = (group_path or "").strip("/")
    return "root" if not stripped else stripped.replace("/", "__")


def build_coalesced_dask_array(
    paths: Sequence[str | os.PathLike[str]],
    group_path: str | None,
    var_name: str,
    shape: tuple[int, ...],
    dtype_tag: str,
    chunks: tuple[int, ...] | int,
    *,
    file_idx: int = 0,
    open_kwargs: dict[str, Any] | None = None,
    fusion_group_size: int = 4,
    fusion_max_bytes: int | None = None,
    name: str | None = None,
    complex_kind: str | None = None,
    decode_complex: bool = True,
) -> tuple[Any, Any]:
    """Create a ``dask.array.Array`` backed by a picklable ``NetcdfRustDaskLayer``.

    Returns ``(dask_array, layer)`` so callers can inspect ``layer.stats()``.
    """
    import dask.array as da  # noqa: TID251
    from dask.highlevelgraph import HighLevelGraph  # noqa: TID251
    import numpy as np  # noqa: TID251

    from .dataset import resolve_dtype_from_tag

    dt = np.dtype(
        resolve_dtype_from_tag(
            dtype_tag,
            complex_kind=complex_kind,
            decode_complex=decode_complex,
        )
    )
    norm_chunks = _normalize_chunks_tuple(shape, chunks)
    layer_name = name or f"ncrust-{_group_slug(group_path)}-{var_name}-{file_idx}"
    cls = make_coalesced_dask_layer_class()
    layer = cls(
        layer_name,
        tuple(os.fspath(p) for p in paths),
        group_path,
        var_name,
        shape,
        norm_chunks,
        str(dt),
        dt.itemsize,
        file_idx,
        dict(open_kwargs or {}),
        fusion_group_size=fusion_group_size,
        fusion_max_bytes=fusion_max_bytes,
    )
    hlg = HighLevelGraph.from_collections(layer_name, layer, dependencies=())
    dask_chunks = tuple(
        tuple(min(c, size - s) for s in range(0, size, c)) if size > 0 else (0,)
        for size, c in zip(shape, norm_chunks, strict=True)
    )
    arr = da.Array(hlg, layer_name, dask_chunks, dtype=dt)
    return arr, layer


def _build_group_backend_array_class() -> type[Any]:
    from xarray.backends import BackendArray  # noqa: TID251

    class MfGroupBackendArray(BackendArray):
        """Picklable multi-file group ``BackendArray`` sharing one bounded ``MfNcStore``."""

        def __init__(
            self,
            store: Any,
            group_path: str,
            var_name: str,
            file_indices: tuple[int, ...],
            concat_axis: int | None,
            file_lengths: tuple[int, ...],
            shape: tuple[int, ...],
            dtype_tag: str,
            *,
            complex_kind: str | None = None,
            decode_complex: bool = True,
            open_kwargs: dict[str, Any] | None = None,
        ) -> None:
            from .dataset import resolve_dtype_from_tag

            self._store = store
            self.group_path = group_path
            self.var_name = var_name
            self.file_indices = tuple(int(i) for i in file_indices)
            self.concat_axis = concat_axis
            self.file_lengths = tuple(int(n) for n in file_lengths)
            self.shape = tuple(int(s) for s in shape)
            self.dtype_tag = dtype_tag
            self._complex_kind = complex_kind
            self._decode_complex = bool(decode_complex)
            self.dtype = resolve_dtype_from_tag(
                dtype_tag,
                complex_kind=complex_kind,
                decode_complex=self._decode_complex,
            )
            self._open_kwargs = dict(open_kwargs) if open_kwargs is not None else {}

        def __reduce__(self) -> Any:
            return (_rebuild_group_backend_array, (self.__getstate__(),))

        def __getstate__(self) -> dict[str, Any]:
            return {
                "paths": self._store.paths,
                "open_kwargs": self._open_kwargs,
                "group_path": self.group_path,
                "var_name": self.var_name,
                "file_indices": self.file_indices,
                "concat_axis": self.concat_axis,
                "file_lengths": self.file_lengths,
                "shape": self.shape,
                "dtype_tag": self.dtype_tag,
                "complex_kind": self._complex_kind,
                "decode_complex": self._decode_complex,
            }

        def __setstate__(self, state: dict[str, Any]) -> None:
            from ._netcdfrust_rs import MfNcStore
            from .dataset import resolve_dtype_from_tag

            self._open_kwargs = state["open_kwargs"]
            self._store = MfNcStore.open(
                state["paths"],
                group_path=None,
                **self._open_kwargs,
            )
            self.group_path = state["group_path"]
            self.var_name = state["var_name"]
            self.file_indices = state["file_indices"]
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

        def __getitem__(self, key: Any) -> Any:
            import xarray as xr  # noqa: TID251

            if isinstance(key, (xr.core.indexing.BasicIndexer, xr.core.indexing.OuterIndexer)):
                return self._read_outer(key.tuple)
            return xr.core.indexing.explicit_indexing_adapter(
                key,
                self.shape,
                xr.core.indexing.IndexingSupport.OUTER,
                self._read_outer,
            )

        def _read_outer(self, key: tuple[Any, ...]) -> Any:
            import numpy as np  # noqa: TID251

            from .dataset import encode_outer_axes

            axes = encode_outer_axes(key, self.shape)
            grp = None if self.group_path == "/" else self.group_path.lstrip("/")
            if self.concat_axis is None:
                out = np.asarray(
                    self._store.read_group_file_slice(
                        self.file_indices[0],
                        grp,
                        self.var_name,
                        axes,
                        decode_complex=self._decode_complex,
                    )
                )
            else:
                out = np.asarray(
                    self._store.read_group_concat_slice(
                        grp,
                        self.var_name,
                        list(self.file_indices),
                        self.concat_axis,
                        list(self.file_lengths),
                        axes,
                        decode_complex=self._decode_complex,
                    )
                )
            if self.dtype_tag == "S1":
                out = out.view("S1")
            return out

    return MfGroupBackendArray


def _rebuild_group_backend_array(state: dict[str, Any]) -> Any:
    cls = _build_group_backend_array_class()
    obj = object.__new__(cls)
    obj.__setstate__(state)
    return obj


def open_mfdatatree(
    paths: str | os.PathLike[str] | Iterable[str | os.PathLike[str]],
    *,
    concat_dim: str | None = None,
    combine: str = "by_coords",
    group_filter: Sequence[str] | None = None,
    group_policy: str = "strict",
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
    dask_fusion: bool = False,
    fusion_group_size: int = 4,
    fusion_max_bytes: int | None = None,
    parallel: bool = True,
    max_open_files: int | None = None,
    chunk_cache_bytes: int = 4 * 1024 * 1024,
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
    security: Any = None,
    config: Any = None,
    storage_options: Mapping[str, Any] | None = None,
    auto_complex: bool | None = None,
) -> Any:
    """Open multiple local or remote nested NetCDF-4 files into one ``xarray.DataTree``.

    Discovers all subgroups in a single parallel scan bounded by
    ``max_open_files`` and backs every group leaf with lazy arrays sharing a
    single bounded ``MfNcStore`` handle pool.
    """
    import xarray as xr  # noqa: TID251

    from ._netcdfrust_rs import MfNcStore
    from .dataset import _require_xarray_datatree, _resolve_mf_open_kwargs
    from .xarray_plugin import (
        _decode_cf_dataset,
        _detect_concat_dim,
        _normalize_drop_variables,
        _resolve_cf_decode_flags,
        _resolve_mf_paths,
        _validate_and_collect_lengths,
    )

    _require_xarray_datatree("netcdfrust.open_mfdatatree", require_datatree=True)
    if combine not in ("by_coords", "nested"):
        raise ValueError(f"unsupported combine mode {combine!r}; expected 'by_coords' or 'nested'")
    path_list = _resolve_mf_paths(paths)
    open_kwargs, active_sess, _active_budget, _eff_max_mem = _resolve_mf_open_kwargs(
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
        collect_manifests=False,
        security=security,
        config=config,
        storage_options=storage_options,
    )
    store = MfNcStore.open(
        path_list,
        group_path=None,
        session=(active_sess.raw if active_sess is not None else None),
        **open_kwargs,
    )
    try:
        tree = store.discover_tree_metadata(
            group_filter=list(group_filter) if group_filter is not None else None,
            policy=group_policy,
        )
        dropped = _normalize_drop_variables(drop_variables)
        _, _, eff_concat_characters, _, _ = _resolve_cf_decode_flags(
            decode_cf=decode_cf,
            concat_characters=concat_characters,
        )
        arr_cls = _build_group_backend_array_class()
        groups_dict: dict[str, xr.Dataset] = {}

        for gpath in tree["group_paths"]:
            metas = tree["groups"][gpath]
            file_indices = tuple(int(i) for i in tree["presence"][gpath])
            if not metas:
                continue
            raw_attrs = dict(metas[0][4])
            # Determine concat_dim for this group if variables exist.
            group_vars = metas[0][3]
            resolved_dim: str | None = None
            if len(metas) > 1 and group_vars:
                if concat_dim is not None:
                    resolved_dim = concat_dim
                else:
                    try:
                        grp_arg_det = None if gpath == "/" else gpath.lstrip("/")
                        resolved_dim = _detect_concat_dim(
                            metas,
                            store,
                            None,
                            combine,
                            group_path=grp_arg_det,
                            file_indices=file_indices,
                        )
                    except ValueError:
                        resolved_dim = None
            elif concat_dim is not None and any(dname == concat_dim for dname, _, _ in metas[0][2]):
                resolved_dim = concat_dim

            file_lengths: list[int] = []
            if resolved_dim is not None:
                file_lengths = _validate_and_collect_lengths(metas, resolved_dim)

            total_concat = sum(file_lengths) if file_lengths else 0
            eff_decode_complex = True if auto_complex is None else bool(auto_complex)
            group_complex = tree.get("complex_kinds", {}).get(gpath, {})
            vars_dict: dict[Any, xr.Variable] = {}
            for vname, vdims, vshape, vdtype, vattrs, *_extra in group_vars:
                if vname in dropped:
                    continue
                v_complex_kind = group_complex.get(vname)
                s_tuple = tuple(int(s) for s in vshape)
                if (
                    dask_fusion
                    and vdtype != "object"
                    and chunks is not None
                    and len(file_indices) == 1
                    and vdims
                ):
                    grp_arg = None if gpath == "/" else gpath.lstrip("/")
                    c_tuple = _resolve_fusion_chunks(
                        vdims,
                        s_tuple,
                        chunks,
                        dtype_tag=vdtype,
                        concat_characters=eff_concat_characters,
                    )
                    dask_arr, _layer = build_coalesced_dask_array(
                        path_list,
                        grp_arg,
                        vname,
                        s_tuple,
                        vdtype,
                        c_tuple,
                        file_idx=file_indices[0],
                        open_kwargs=open_kwargs,
                        fusion_group_size=fusion_group_size,
                        fusion_max_bytes=fusion_max_bytes,
                        name=f"ncrust-{_group_slug(gpath)}-{vname}-{file_indices[0]}",
                        complex_kind=v_complex_kind,
                        decode_complex=eff_decode_complex,
                    )
                    vars_dict[vname] = xr.Variable(vdims, dask_arr, dict(vattrs))
                elif resolved_dim is not None and resolved_dim in vdims:
                    c_axis = list(vdims).index(resolved_dim)
                    v_shape = tuple(total_concat if i == c_axis else int(s) for i, s in enumerate(vshape))
                    backend_arr = arr_cls(
                        store,
                        gpath,
                        vname,
                        file_indices,
                        c_axis,
                        tuple(file_lengths),
                        v_shape,
                        vdtype,
                        complex_kind=v_complex_kind,
                        decode_complex=eff_decode_complex,
                        open_kwargs=open_kwargs,
                    )
                    data: Any = xr.core.indexing.LazilyIndexedArray(backend_arr)
                    enc: dict[str, Any] = {"original_shape": v_shape, "dtype": backend_arr.dtype}
                    vars_dict[vname] = xr.Variable(vdims, data, dict(vattrs), enc)
                else:
                    inv_arr = arr_cls(
                        store,
                        gpath,
                        vname,
                        (file_indices[0],),
                        None,
                        (),
                        s_tuple,
                        vdtype,
                        complex_kind=v_complex_kind,
                        decode_complex=eff_decode_complex,
                        open_kwargs=open_kwargs,
                    )
                    vars_dict[vname] = xr.Variable(
                        vdims,
                        xr.core.indexing.LazilyIndexedArray(inv_arr),
                        dict(vattrs),
                        {"original_shape": s_tuple, "dtype": inv_arr.dtype},
                    )

            def _chunk_fusion_vars(decoded_vars: dict[Any, xr.Variable]) -> None:
                for vname, var in list(decoded_vars.items()):
                    if var.chunks is None:
                        c_tuple = () if var.ndim == 0 else _resolve_fusion_chunks(var.dims, var.shape, chunks)
                        decoded_vars[vname] = var.chunk(c_tuple)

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
                post_decode_vars=(
                    _chunk_fusion_vars
                    if (chunks is not None and dask_fusion and len(file_indices) == 1)
                    else None
                ),
            )
            if chunks is not None and not (dask_fusion and len(file_indices) == 1):
                ds = ds.chunk(chunks)
            ds.set_close(store.close)
            groups_dict[gpath] = ds

        dt = xr.DataTree.from_dict(groups_dict)
        dt.set_close(store.close)
        if tree["missing_groups"]:
            dt.encoding["missing_groups"] = {k: list(v) for k, v in tree["missing_groups"].items()}
        return dt
    except BaseException:
        store.close()
        raise


def _normalize_group_key(path: str | None) -> str:
    stripped = (path or "").strip("/")
    return "/" if not stripped else f"/{stripped}"


def _ancestor_group_keys(gpath: str) -> list[str]:
    norm = _normalize_group_key(gpath)
    if norm == "/":
        return []
    parts = norm.strip("/").split("/")
    out: list[str] = []
    for i in range(len(parts) - 1, 0, -1):
        out.append("/" + "/".join(parts[:i]))
    out.append("/")
    return out


_ROOT_FLAT_ENC_KEYS = _STORAGE_ENC_KEYS | {
    "dtype",
    "_FillValue",
    "scale_factor",
    "add_offset",
    "units",
    "calendar",
    "_Unsigned",
    "missing_value",
}


def _resolve_node_var_encoding(
    node_path: str,
    full_gpath: str,
    var_name: str,
    var_encoding: dict[str, Any],
    user_encoding: Mapping[str, Any] | None,
) -> dict[str, Any]:
    merged = dict(var_encoding)
    if not user_encoding:
        return merged
    norm_keys = {_normalize_group_key(k): v for k, v in user_encoding.items() if isinstance(v, dict)}
    for candidate in (node_path, full_gpath):
        grp_enc = norm_keys.get(_normalize_group_key(candidate))
        if grp_enc is not None and isinstance(grp_enc.get(var_name), dict):
            merged.update(grp_enc[var_name])
            return merged
    # Also accept flat {var_name: {...}} for root nodes.
    if _normalize_group_key(node_path) == "/" and isinstance(user_encoding.get(var_name), dict):
        if not any(k in _ROOT_FLAT_ENC_KEYS for k in user_encoding[var_name]):
            return merged
        merged.update(user_encoding[var_name])
    return merged


def _extract_storage_spec(var_name: str, merged_enc: dict[str, Any]) -> dict[str, Any]:
    from .write import _normalize_byte_order_encoding, _normalize_compression_encoding

    contiguous = bool(merged_enc.get("contiguous", False))
    chunks_raw = merged_enc.get("chunksizes")
    if chunks_raw is None:
        chunks_raw = merged_enc.get("chunks")
    chunks = None if (contiguous or chunks_raw is None) else [int(c) for c in chunks_raw]
    comp = _normalize_compression_encoding(var_name, merged_enc)
    shuffle = comp["shuffle_opt"] if comp["shuffle_opt"] is not None else comp["uses_h5_shuffle"]
    digits = merged_enc.get("significant_digits")
    if digits is None:
        digits = merged_enc.get("least_significant_digit")
    endian = _normalize_byte_order_encoding(var_name, merged_enc)
    return {
        "chunks": chunks,
        "contiguous": contiguous,
        "deflate_level": comp["deflate_level"],
        "deflate_profile": comp["deflate_profile"],
        "shuffle": shuffle,
        "fletcher32": comp["fletcher32"],
        "compression": comp["compression"],
        "complevel": comp["complevel"],
        "blosc_shuffle": comp["blosc_shuffle"],
        "blocksize": comp["blocksize"],
        "endian": endian,
        "quantize_digits": int(digits) if digits is not None else None,
        "quantize_mode": merged_enc.get("quantize_mode"),
        "no_fill": merged_enc.get("_FillValue") is False,
    }


def _dt_has_streaming_inputs(dt: Any, *, write_inherited_coords: bool = False) -> bool:
    from .write import _is_streaming_data_obj

    for node in dt.subtree:
        ds = node.to_dataset(inherit=write_inherited_coords) if hasattr(node, "to_dataset") else node.ds
        for vname in (*ds.coords, *ds.data_vars):
            var = ds[vname].variable
            if _is_streaming_data_obj(var.data):
                return True
    return False


def _encode_dt_variable_lazy(
    name: str,
    var: Any,
    merged_enc: dict[str, Any],
    np_mod: Any,
    xr_mod: Any,
    *,
    allow_streaming: bool = True,
    supports_nc_string: bool = True,
) -> tuple[
    tuple[str, ...],
    str | dict[str, Any],
    Any,
    dict[str, Any],
    bytes | None,
    list[tuple[str, str | None, Any]],
    Any,
    dict[str, Any],
    bool,
]:
    from .compat import _encode_udt_payload, _normalize_write_dtype, _var_attr_tuples
    from .write import (
        _encode_cf_var_lazy,
        _encode_scalar_fill_le,
        _flatten_string_payload,
        _is_dask_array,
        _is_streaming_data_obj,
        _materialize_array,
    )

    storage = _extract_storage_spec(name, merged_enc)
    out_dims, data_out, out_attrs, _cf_enc = _encode_cf_var_lazy(
        name, tuple(str(d) for d in var.dims), var.data, var.attrs, merged_enc, np_mod, xr_mod
    )
    if allow_streaming and _is_streaming_data_obj(data_out):
        dt = np_mod.dtype(data_out.dtype)
        if dt.kind == "b":
            if _is_dask_array(data_out):
                data_out = data_out.astype(np_mod.int8)
            dt = np_mod.dtype("int8")
        if dt.kind in {"U", "O"} or (dt.kind == "S" and dt.itemsize > 1):
            if supports_nc_string:
                dtype_spec: str | dict[str, Any] = "string"
                var_attr_tuples = _var_attr_tuples(out_attrs, dtype_spec, None)
                return (
                    out_dims,
                    dtype_spec,
                    data_out,
                    storage,
                    None,
                    var_attr_tuples,
                    data_out,
                    out_attrs,
                    True,
                )
            arr = _materialize_array(data_out, np_mod)
        else:
            dtype_spec, np_dtype = _normalize_write_dtype(dt)
            fill_le = _encode_scalar_fill_le(out_attrs.get("_FillValue"), dtype_spec, np_dtype, np_mod)
            var_attr_tuples = _var_attr_tuples(out_attrs, dtype_spec, fill_le)
            return (
                out_dims,
                dtype_spec,
                data_out,
                storage,
                fill_le,
                var_attr_tuples,
                data_out,
                out_attrs,
                True,
            )
    elif _is_streaming_data_obj(data_out):
        arr = _materialize_array(data_out, np_mod)
    else:
        arr = np_mod.asarray(data_out)

    if arr.dtype.kind == "b":
        arr = arr.astype(np_mod.int8)
    if (
        arr.dtype.kind == "U"
        or (arr.dtype.kind == "S" and arr.dtype.itemsize > 1)
        or (
            arr.dtype == object
            and (arr.size == 0 or all(x is None or isinstance(x, str) for x in arr.ravel()))
        )
    ):
        dtype_spec = "string"
        np_dtype = np_mod.dtype(object)
        payload: Any = _flatten_string_payload(arr, np_mod)
    else:
        dtype_spec, np_dtype = _normalize_write_dtype(arr.dtype)
        payload = _encode_udt_payload(
            arr,
            dtype_spec,
            np_dtype,
            fill_value=out_attrs.get("_FillValue"),
        )
    fill_le = _encode_scalar_fill_le(out_attrs.get("_FillValue"), dtype_spec, np_dtype, np_mod)
    var_attr_tuples = _var_attr_tuples(out_attrs, dtype_spec, fill_le)
    return out_dims, dtype_spec, payload, storage, fill_le, var_attr_tuples, arr, out_attrs, False


def _encode_dt_variable(
    name: str,
    var: Any,
    merged_enc: dict[str, Any],
    np_mod: Any,
    xr_mod: Any,
) -> tuple[
    tuple[str, ...],
    str | dict[str, Any],
    Any,
    dict[str, Any],
    bytes | None,
    list[tuple[str, str | None, Any]],
    Any,
    dict[str, Any],
]:
    out_dims, dtype_spec, payload, storage, fill_le, var_attr_tuples, arr, out_attrs, _is_stream = (
        _encode_dt_variable_lazy(name, var, merged_enc, np_mod, xr_mod, allow_streaming=False)
    )
    return out_dims, dtype_spec, payload, storage, fill_le, var_attr_tuples, arr, out_attrs


def _write_datatree_append_mode(
    dt: Any,
    path_str: str,
    *,
    group: str | None,
    encoding: Mapping[str, Any] | None,
    unlimited_dims: Iterable[str] | Mapping[str, Iterable[str]] | None,
    max_mem_bytes: int | None,
    history_entry: str | None = None,
    write_inherited_coords: bool = False,
    np_mod: Any,
    xr_mod: Any,
) -> None:
    from .compat import Dataset as CompatDataset
    from .write import (
        _flatten_string_payload,
        _is_dask_array,
        _prepend_history_attr,
        _stream_indexable_slabs,
    )

    with CompatDataset(path_str, "a") as nc:
        for node in dt.subtree:
            rel_gpath = _normalize_group_key(node.path)
            full_gpath = _normalize_group_key(
                f"{group.strip('/')}/{rel_gpath.strip('/')}" if group else rel_gpath
            )
            grp = nc if full_gpath == "/" else nc.createGroup(full_gpath)
            ds = node.to_dataset(inherit=write_inherited_coords) if hasattr(node, "to_dataset") else node.ds
            if isinstance(unlimited_dims, Mapping):
                raw_unlim = (
                    unlimited_dims[rel_gpath]
                    if rel_gpath in unlimited_dims
                    else unlimited_dims.get(full_gpath)
                )
                node_unlim = (
                    ({raw_unlim} if raw_unlim else set())
                    if isinstance(raw_unlim, str)
                    else set(raw_unlim or ())
                )
            elif isinstance(unlimited_dims, str):
                node_unlim = {unlimited_dims}
            else:
                node_unlim = set(unlimited_dims or ())
            node_unlim.update(ds.encoding.get("unlimited_dims", ()))
            node_attrs: dict[str, Any] = {
                str(ak): av for ak, av in ds.attrs.items() if str(ak) != "_NCProperties"
            }
            if history_entry is not None and rel_gpath == "/":
                if "history" not in node_attrs and "history" in grp.ncattrs():
                    node_attrs["history"] = grp.getncattr("history")
                _prepend_history_attr(node_attrs, history_entry)
            for ak, av in node_attrs.items():
                grp.setncattr(ak, av)
            for dname, dsize in ds.sizes.items():
                dn = str(dname)
                if dn in grp.dimensions:
                    continue
                has_ancestor = False
                cur = grp.parent
                while cur is not None:
                    if dn in cur.dimensions and len(cur.dimensions[dn]) == int(dsize) and dn not in ds.coords:
                        has_ancestor = True
                        break
                    cur = cur.parent
                if not has_ancestor:
                    grp.createDimension(dn, None if dn in node_unlim else int(dsize))
            for vname in (*ds.coords, *ds.data_vars):
                vn = str(vname)
                merged_enc = _resolve_node_var_encoding(
                    rel_gpath, full_gpath, vn, dict(ds[vn].encoding), encoding
                )
                (
                    out_dims,
                    dtype_spec,
                    payload,
                    storage,
                    fill_le,
                    _attr_tuples,
                    raw_arr,
                    out_attrs,
                    is_stream,
                ) = _encode_dt_variable_lazy(
                    vn, ds[vn].variable, merged_enc, np_mod, xr_mod, allow_streaming=True
                )
                if vn in grp.variables:
                    continue
                for ax, dn in enumerate(out_dims):
                    try:
                        _ = grp._lookup_dimension(dn)
                    except KeyError:
                        grp.createDimension(dn, int(raw_arr.shape[ax]))
                fv_arg: Any = False if storage["no_fill"] else None
                raw_dt = np_mod.dtype(raw_arr.dtype)
                if fill_le is not None:
                    fv_arg = np_mod.frombuffer(fill_le, dtype=raw_dt.newbyteorder("<")).item()
                kw: dict[str, Any] = {
                    "zlib": storage["deflate_level"] is not None,
                    "complevel": storage["deflate_level"]
                    if storage["deflate_level"] is not None
                    else (storage["complevel"] if storage["complevel"] is not None else 4),
                    "shuffle": storage["shuffle"],
                    "fletcher32": storage["fletcher32"],
                    "chunksizes": storage["chunks"],
                    "endian": storage["endian"] or "native",
                    "significant_digits": storage["quantize_digits"],
                    "quantize_mode": storage["quantize_mode"],
                    "fill_value": fv_arg,
                    "compression": storage["compression"],
                }
                if storage["blosc_shuffle"] is not None:
                    kw["blosc_shuffle"] = storage["blosc_shuffle"]
                if storage["blocksize"] is not None:
                    kw["blocksize"] = storage["blocksize"]
                if storage["deflate_profile"] is not None:
                    kw["deflate_profile"] = storage["deflate_profile"]
                create_dtype: Any = str if dtype_spec == "string" else raw_dt
                nvar = grp.createVariable(vn, create_dtype, out_dims, **kw)
                # Variables returned by _encode_dt_variable_lazy are already CF-encoded/packed.
                nvar.set_auto_maskandscale(False)
                for ak, av in out_attrs.items():
                    if ak == "_FillValue":
                        continue
                    nvar.setncattr(ak, av)
                if is_stream:
                    vshape = tuple(int(s) for s in raw_arr.shape)

                    def _write_compat_slab(
                        orig: tuple[int, ...], slab_sh: tuple[int, ...], raw_slab: Any
                    ) -> None:
                        sel = tuple(slice(o, o + s) for o, s in zip(orig, slab_sh, strict=True))
                        if dtype_spec == "string":
                            nvar[sel] = np_mod.asarray(
                                _flatten_string_payload(raw_slab, np_mod), dtype=object
                            ).reshape(slab_sh)
                        else:
                            nvar[sel] = raw_slab

                    _stream_indexable_slabs(
                        payload,
                        vshape,
                        is_dask=_is_dask_array(payload),
                        max_mem_bytes=max_mem_bytes,
                        np_mod=np_mod,
                        emit_slab=_write_compat_slab,
                    )
                elif dtype_spec == "string":
                    nvar[...] = np_mod.asarray(payload, dtype=object).reshape(raw_arr.shape)
                else:
                    nvar[...] = raw_arr


def _emit_dt_var_slabs(
    v: Mapping[str, Any],
    emit_slab: Any,
    max_mem_bytes: int | None,
    np_mod: Any,
) -> None:
    from .write import (
        _array_to_le_bytes,
        _flatten_string_payload,
        _is_dask_array,
        _stream_indexable_slabs,
    )

    qpath = v["qpath"]
    dtag = v["dtype_spec"]
    shape = v["shape"]
    if not v["is_stream"]:
        if dtag == "string" or not shape or math.prod(shape) > 0:
            emit_slab(qpath, [0] * len(shape), list(shape), dtag, v["payload"])
        return

    src = v["payload"]

    def _on_slab(orig: tuple[int, ...], slab_sh: tuple[int, ...], raw_slab: Any) -> None:
        if dtag == "string":
            emit_slab(qpath, list(orig), list(slab_sh), "string", _flatten_string_payload(raw_slab, np_mod))
            return
        pl, arr_ref = _array_to_le_bytes(raw_slab, np_mod)
        emit_slab(qpath, list(orig), list(slab_sh), dtag, pl)
        del pl, arr_ref

    _stream_indexable_slabs(
        src,
        shape,
        is_dask=_is_dask_array(src),
        max_mem_bytes=max_mem_bytes,
        np_mod=np_mod,
        emit_slab=_on_slab,
    )


def _stream_datatree_to_netcdf(
    path_str: str,
    format: str,
    dims_out: list[tuple[str, int, bool]],
    attrs_out: list[tuple[str, str, str | None, Any]],
    groups_out: list[str],
    dt_vars: list[dict[str, Any]],
    max_mem_bytes: int | None,
    np_mod: Any,
    *,
    mode: str = "w",
    atomic: bool = True,
) -> str:
    from ._netcdfrust_rs import Nc4Editor, StreamingNcWriter
    from .write import (
        _add_nc4_editor_variable,
        _build_compat_var_spec,
        _editor_write_slab,
        _emit_compat_dataset_spec,
        _make_exclusive_temp_path,
    )

    needs_nc4_editor = any(
        v["dtype_spec"] == "string"
        or isinstance(v["dtype_spec"], dict)
        or (v["dtype_spec"] == "S1" and "/" in v["qpath"].strip("/"))
        for v in dt_vars
    )
    if not needs_nc4_editor:
        schema_vars: list[dict[str, Any]] = []
        for v in dt_vars:
            st = v["storage"]
            qcfg = None
            if st["quantize_digits"] is not None:
                qcfg = {
                    "mode": st["quantize_mode"] or "bitgroom",
                    "precision": int(st["quantize_digits"]),
                    "write_cf_metadata": False,
                }
            schema_vars.append(
                {
                    "name": v["qpath"],
                    "dims": v["resolved_dim_paths"],
                    "dtype": v["dtype_spec"],
                    "chunksizes": st["chunks"],
                    "deflate_level": st["deflate_level"],
                    "deflate_profile": st["deflate_profile"],
                    "shuffle": st["shuffle"],
                    "fletcher32": st["fletcher32"],
                    "compression": st["compression"],
                    "complevel": st["complevel"],
                    "blosc_shuffle": st["blosc_shuffle"],
                    "blocksize": st["blocksize"],
                    "quantize": qcfg,
                    "fill_value_le": v["fill_le"],
                    "no_fill": st["no_fill"],
                    "byte_order": st["endian"],
                    "attrs": v["attr_tuples"],
                }
            )

        def _run_streaming_writer(target_path: str, *, use_atomic: bool, exclusive: bool = False) -> None:
            writer = StreamingNcWriter.create(
                target_path,
                dims_out,
                schema_vars,
                groups=groups_out,
                attrs=attrs_out,
                format=format,
                atomic=use_atomic,
                exclusive=exclusive,
            )
            try:
                for v in dt_vars:
                    _emit_dt_var_slabs(v, writer.write_slab_bytes, max_mem_bytes, np_mod)
                writer.finish()
            except BaseException:
                writer.close()
                raise

        if mode == "x" and atomic:
            from .write import _write_exclusive_path

            _write_exclusive_path(
                path_str,
                atomic=True,
                write_fn=lambda target: _run_streaming_writer(target, use_atomic=False),
            )
            return path_str
        _run_streaming_writer(path_str, use_atomic=atomic, exclusive=(mode == "x" and not atomic))
        return path_str

    # Mixed DataTree with NC_STRING / UDT / subgroup S1: write base spec + stream Dask via Nc4Editor.
    non_stream_specs: list[dict[str, Any]] = []
    stream_items: list[dict[str, Any]] = []
    for v in dt_vars:
        if v["is_stream"]:
            stream_items.append(v)
        else:
            st = v["storage"]
            non_stream_specs.append(
                _build_compat_var_spec(
                    v["qpath"],
                    v["resolved_dim_paths"],
                    v["dtype_spec"],
                    v["payload"],
                    chunks=st["chunks"],
                    deflate_level=st["deflate_level"],
                    shuffle=st["shuffle"],
                    fletcher32=st["fletcher32"],
                    no_fill=st["no_fill"],
                    fill_value_le=v["fill_le"],
                    quantize_digits=st["quantize_digits"],
                    quantize_mode=st["quantize_mode"],
                    compression=st["compression"],
                    complevel=st["complevel"],
                    blosc_shuffle=st["blosc_shuffle"],
                    blocksize=st["blocksize"],
                    endian=st["endian"],
                    attrs=v["attr_tuples"],
                    deflate_profile=st["deflate_profile"],
                )
            )

    def _run_nc4_editor(target_path: str, *, exclusive: bool = False) -> None:
        base_spec = {
            "format": format,
            "fill_mode": "fill",
            "dims": dims_out,
            "attrs": attrs_out,
            "vars": non_stream_specs,
            "groups": groups_out,
            "atomic": False,
            "exclusive": exclusive,
        }
        created_exclusively = False
        try:
            _emit_compat_dataset_spec(base_spec, path=target_path)
            created_exclusively = exclusive
            editor = Nc4Editor.open(target_path)
            try:
                for v in stream_items:
                    _add_nc4_editor_variable(
                        editor,
                        v["qpath"],
                        v["resolved_dim_paths"],
                        v["dtype_spec"],
                        v["storage"],
                        fill_value_le=v["fill_le"],
                        attrs=v["attr_tuples"],
                        default_chunks_shape=v["shape"],
                        stream_source=v["payload"],
                        max_mem_bytes=max_mem_bytes,
                        auto_chunk=True,
                    )
                    _emit_dt_var_slabs(
                        v,
                        lambda vn, orig, sh, dt, pl: _editor_write_slab(editor, vn, orig, sh, dt, pl),
                        max_mem_bytes,
                        np_mod,
                    )
            finally:
                editor.close()
        except BaseException:
            if created_exclusively and os.path.exists(target_path):
                try:
                    os.unlink(target_path)
                except OSError:
                    pass
            raise

    if mode == "x" and atomic:
        from .write import _write_exclusive_path

        _write_exclusive_path(path_str, atomic=True, write_fn=_run_nc4_editor)
        return path_str

    parent = os.path.dirname(os.path.abspath(path_str)) or "."
    os.makedirs(parent, exist_ok=True)
    if not atomic:
        _run_nc4_editor(path_str, exclusive=(mode == "x"))
        return path_str

    work_path = _make_exclusive_temp_path(path_str)
    try:
        _run_nc4_editor(work_path)
        os.replace(work_path, path_str)
    except BaseException:
        if os.path.exists(work_path):
            try:
                os.unlink(work_path)
            except OSError:
                pass
        raise
    return path_str


def _execute_datatree_to_netcdf(
    dt: Any,
    path: str | os.PathLike[str] | Any | None = None,
    *,
    mode: str = "w",
    format: str = "NETCDF4",
    encoding: Mapping[str, Any] | None = None,
    unlimited_dims: Iterable[str] | Mapping[str, Iterable[str]] | None = None,
    group: str | None = None,
    max_mem_bytes: int | None = None,
    atomic: bool = True,
    append_history: bool | str | None = None,
    write_inherited_coords: bool = False,
) -> str | bytes | None:
    import numpy as np  # noqa: TID251
    import xarray as xr  # noqa: TID251

    from .compat import _attr_value_and_tag, _qualify_path
    from .write import (
        _build_compat_var_spec,
        _emit_compat_dataset_spec,
        _prepend_history_attr,
        _resolve_append_history,
    )

    history_entry = _resolve_append_history(append_history, "netcdfrust.datatree_to_netcdf")
    is_stream = (
        path is not None
        and not isinstance(path, (str, bytes, os.PathLike))
        and callable(getattr(path, "write", None))
    )
    path_str = os.fspath(path) if isinstance(path, (str, os.PathLike)) else None
    if mode == "x" and path_str is not None and os.path.exists(path_str):
        raise FileExistsError(f"File already exists: {path_str!r}")
    if mode == "a" and path_str is not None and os.path.exists(path_str):
        _write_datatree_append_mode(
            dt,
            path_str,
            group=group,
            encoding=encoding,
            unlimited_dims=unlimited_dims,
            max_mem_bytes=max_mem_bytes,
            history_entry=history_entry,
            write_inherited_coords=write_inherited_coords,
            np_mod=np,
            xr_mod=xr,
        )
        return path_str

    use_streaming = path_str is not None and _dt_has_streaming_inputs(
        dt, write_inherited_coords=write_inherited_coords
    )

    dims_out: list[tuple[str, int, bool]] = []
    attrs_out: list[tuple[str, str, str | None, Any]] = []
    vars_out: list[dict[str, Any]] = []
    dt_stream_vars: list[dict[str, Any]] = []
    groups_out: list[str] = []
    defined_dims: dict[str, dict[str, tuple[int, bool]]] = {}

    for node in dt.subtree:
        rel_gpath = _normalize_group_key(node.path)
        full_gpath = _normalize_group_key(
            f"{group.strip('/')}/{rel_gpath.strip('/')}" if group else rel_gpath
        )
        if full_gpath != "/":
            groups_out.append(full_gpath)
        local_dims = defined_dims.setdefault(full_gpath, {})
        ds = node.to_dataset(inherit=write_inherited_coords) if hasattr(node, "to_dataset") else node.ds
        if isinstance(unlimited_dims, Mapping):
            raw_unlim = (
                unlimited_dims[rel_gpath] if rel_gpath in unlimited_dims else unlimited_dims.get(full_gpath)
            )
            node_unlim = (
                ({raw_unlim} if raw_unlim else set()) if isinstance(raw_unlim, str) else set(raw_unlim or ())
            )
        elif isinstance(unlimited_dims, str):
            node_unlim = {unlimited_dims}
        else:
            node_unlim = set(unlimited_dims or ())
        node_unlim.update(ds.encoding.get("unlimited_dims", ()))

        # Resolve dimensions (reuse matching ancestor dimensions unless shadowed).
        dim_map: dict[str, str] = {}
        for dname, dsize in ds.sizes.items():
            dn = str(dname)
            sz = int(dsize)
            reused: str | None = None
            if dn not in ds.coords:
                for anc in _ancestor_group_keys(full_gpath):
                    anc_info = defined_dims.get(anc, {}).get(dn)
                    if anc_info is not None and anc_info[0] == sz:
                        reused = _qualify_path(anc, dn)
                        break
            if reused is not None:
                dim_map[dn] = reused
            else:
                is_unlim = dn in node_unlim
                local_dims[dn] = (sz, is_unlim)
                qname = _qualify_path(full_gpath, dn)
                dims_out.append((qname, sz, is_unlim))
                dim_map[dn] = qname

        node_attrs: dict[str, Any] = {
            str(ak): av for ak, av in ds.attrs.items() if str(ak) != "_NCProperties"
        }
        if history_entry is not None and rel_gpath == "/":
            _prepend_history_attr(node_attrs, history_entry)
        for ak, av in node_attrs.items():
            at, aval = _attr_value_and_tag(av)
            attrs_out.append((full_gpath, ak, at, aval))

        for vname in (*ds.coords, *ds.data_vars):
            vn = str(vname)
            merged_enc = _resolve_node_var_encoding(
                rel_gpath, full_gpath, vn, dict(ds[vn].encoding), encoding
            )
            if use_streaming:
                (
                    out_dims,
                    dtype_spec,
                    payload,
                    storage,
                    fill_le,
                    attr_tuples,
                    raw_arr,
                    _out_attrs,
                    is_stream_var,
                ) = _encode_dt_variable_lazy(
                    vn,
                    ds[vn].variable,
                    merged_enc,
                    np,
                    xr,
                    allow_streaming=True,
                    supports_nc_string=format.strip().upper() in {"NETCDF4", "NC4"},
                )
            else:
                out_dims, dtype_spec, payload, storage, fill_le, attr_tuples, raw_arr, _out_attrs = (
                    _encode_dt_variable(vn, ds[vn].variable, merged_enc, np, xr)
                )
                is_stream_var = False
            resolved_dim_paths: list[str] = []
            for ax, dn in enumerate(out_dims):
                if dn not in dim_map:
                    found: str | None = None
                    for anc in _ancestor_group_keys(full_gpath):
                        if dn in defined_dims.get(anc, {}):
                            found = _qualify_path(anc, dn)
                            break
                    if found is None:
                        sz = int(raw_arr.shape[ax])
                        local_dims[dn] = (sz, False)
                        qname = _qualify_path(full_gpath, dn)
                        dims_out.append((qname, sz, False))
                        found = qname
                    dim_map[dn] = found
                resolved_dim_paths.append(dim_map[dn])
            qpath = _qualify_path(full_gpath, vn)
            if use_streaming:
                dt_stream_vars.append(
                    {
                        "qpath": qpath,
                        "resolved_dim_paths": resolved_dim_paths,
                        "dtype_spec": dtype_spec,
                        "payload": payload,
                        "shape": tuple(int(s) for s in raw_arr.shape),
                        "storage": storage,
                        "fill_le": fill_le,
                        "attr_tuples": attr_tuples,
                        "is_stream": is_stream_var,
                    }
                )
            else:
                vars_out.append(
                    _build_compat_var_spec(
                        qpath,
                        resolved_dim_paths,
                        dtype_spec,
                        payload,
                        chunks=storage["chunks"],
                        deflate_level=storage["deflate_level"],
                        shuffle=storage["shuffle"],
                        fletcher32=storage["fletcher32"],
                        no_fill=storage["no_fill"],
                        fill_value_le=fill_le,
                        quantize_digits=storage["quantize_digits"],
                        quantize_mode=storage["quantize_mode"],
                        compression=storage["compression"],
                        complevel=storage["complevel"],
                        blosc_shuffle=storage["blosc_shuffle"],
                        blocksize=storage["blocksize"],
                        endian=storage["endian"],
                        attrs=attr_tuples,
                        deflate_profile=storage["deflate_profile"],
                    )
                )

    if use_streaming:
        assert path_str is not None
        return _stream_datatree_to_netcdf(
            path_str,
            format,
            dims_out,
            attrs_out,
            groups_out,
            dt_stream_vars,
            max_mem_bytes,
            np,
            mode=mode,
            atomic=atomic,
        )

    spec = {
        "format": format,
        "fill_mode": "fill",
        "dims": dims_out,
        "attrs": attrs_out,
        "vars": vars_out,
        "groups": groups_out,
        "atomic": atomic,
    }
    if path is None:
        out = _emit_compat_dataset_spec(spec)
        assert isinstance(out, bytes)
        return out
    if is_stream:
        _emit_compat_dataset_spec(spec, stream=path)
        return None
    assert path_str is not None
    if mode == "x" and atomic:
        from .write import _write_exclusive_path

        excl_spec = dict(spec, atomic=False)
        _write_exclusive_path(
            path_str,
            atomic=True,
            write_fn=lambda target: _emit_compat_dataset_spec(excl_spec, path=target),
        )
        return path_str
    if mode == "x":
        excl_spec = dict(spec, atomic=False, exclusive=True)
        _emit_compat_dataset_spec(excl_spec, path=path_str)
        return path_str
    out = _emit_compat_dataset_spec(spec, path=path_str)
    assert isinstance(out, str)
    return out


def datatree_to_netcdf(
    dt: Any,
    path: str | os.PathLike[str] | Any | None = None,
    *,
    mode: str = "w",
    format: str = "NETCDF4",
    encoding: Mapping[str, Any] | None = None,
    unlimited_dims: Iterable[str] | Mapping[str, Iterable[str]] | None = None,
    group: str | None = None,
    max_mem_bytes: int | None = None,
    atomic: bool = True,
    append_history: bool | str | None = None,
    write_inherited_coords: bool = False,
    compute: bool = True,
) -> Any:
    """Write a hierarchical ``xarray.DataTree`` to a single multi-group NetCDF-4 file.

    Preserves nested groups (including empty groups), ancestor-inherited shared
    dimensions, group/variable attributes, CF time/mask/scale encoding, custom
    compression filters, byte order, quantization, and ``_NCProperties``.
    Supports filesystem paths, writable binary streams, ``path=None``
    (returning serialized ``bytes``), atomic temp-file publication
    (``atomic=True``), CF ``history`` provenance (``append_history``), optional
    replication of inherited coordinates (``write_inherited_coords=True``), and
    deferred ``dask.delayed.Delayed`` execution (``compute=False``).
    Bounded-memory slab streaming is used automatically for Dask-backed
    variables via ``max_mem_bytes`` or ``resource_budget``.
    """
    from .dataset import _require_xarray_datatree

    _require_xarray_datatree("netcdfrust.datatree_to_netcdf", require_datatree=True)
    if mode not in {"w", "x", "a"}:
        raise ValueError(f"unsupported write mode {mode!r}; expected 'w', 'x', or 'a'")
    if not compute:
        dask_mod = importlib.import_module("dask")
        return dask_mod.delayed(_execute_datatree_to_netcdf)(
            dt,
            path,
            mode=mode,
            format=format,
            encoding=encoding,
            unlimited_dims=unlimited_dims,
            group=group,
            max_mem_bytes=max_mem_bytes,
            atomic=atomic,
            append_history=append_history,
            write_inherited_coords=write_inherited_coords,
        )
    return _execute_datatree_to_netcdf(
        dt,
        path,
        mode=mode,
        format=format,
        encoding=encoding,
        unlimited_dims=unlimited_dims,
        group=group,
        max_mem_bytes=max_mem_bytes,
        atomic=atomic,
        append_history=append_history,
        write_inherited_coords=write_inherited_coords,
    )


__all__ = [
    "build_coalesced_dask_array",
    "datatree_to_netcdf",
    "make_coalesced_dask_layer_class",
    "open_mfdatatree",
]
