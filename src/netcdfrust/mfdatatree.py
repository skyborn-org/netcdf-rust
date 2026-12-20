"""Multi-file hierarchical ``DataTree`` opener and coalesced Dask HLG read layer.

Heavy dependencies (``numpy``, ``xarray``, ``dask``) are imported lazily inside
functions so ``import netcdfrust`` stays lightweight.
"""

from __future__ import annotations

import itertools
import math
import os
import threading
from collections.abc import Iterable, Sequence
from typing import Any

from .budget import active_max_mem


def _execute_fused_chunks(
    paths: tuple[str, ...],
    file_idx: int,
    group_path: str | None,
    open_kwargs: dict[str, Any],
    requests: tuple[tuple[str, list[tuple[bool, int, int, int]], list[int]], ...],
) -> tuple[Any, ...]:
    """Top-level picklable worker executing one GIL-free Rust ``read_batch_chunks`` call."""
    store = _get_worker_store(paths, open_kwargs)
    py_reqs = [
        (var_name, sel_tuples, flip_axes, None)
        for var_name, sel_tuples, flip_axes in requests
    ]
    results = store.read_batch_chunks(file_idx, py_reqs, group_path=group_path)
    return tuple(results)


_WORKER_STORES_LOCK = threading.Lock()
_WORKER_STORES: dict[tuple[Any, ...], Any] = {}


def _get_worker_store(paths: tuple[str, ...], open_kwargs: dict[str, Any]) -> Any:
    from ._netcdfrust_rs import MfNcStore

    key = (paths, tuple(sorted(open_kwargs.items())))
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


def _normalize_chunks_tuple(shape: tuple[int, ...], chunks: tuple[int, ...] | int) -> tuple[int, ...]:
    if isinstance(chunks, int):
        if chunks < 1:
            raise ValueError(f"chunk size must be >= 1, got {chunks}")
        return tuple(min(chunks, max(1, d)) for d in shape)
    if len(chunks) != len(shape):
        raise ValueError(f"chunks rank {len(chunks)} does not match shape rank {len(shape)}")
    return tuple(max(1, min(int(c), max(1, d))) for c, d in zip(chunks, shape, strict=True))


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
) -> tuple[Any, Any]:
    """Create a ``dask.array.Array`` backed by a picklable ``NetcdfRustDaskLayer``.

    Returns ``(dask_array, layer)`` so callers can inspect ``layer.stats()``.
    """
    import dask.array as da  # noqa: TID251
    from dask.highlevelgraph import HighLevelGraph  # noqa: TID251
    import numpy as np  # noqa: TID251

    from .dataset import dtype_from_tag

    dt = np.dtype(dtype_from_tag(dtype_tag))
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
            open_kwargs: dict[str, Any] | None = None,
        ) -> None:
            from .dataset import dtype_from_tag

            self._store = store
            self.group_path = group_path
            self.var_name = var_name
            self.file_indices = tuple(int(i) for i in file_indices)
            self.concat_axis = concat_axis
            self.file_lengths = tuple(int(n) for n in file_lengths)
            self.shape = tuple(int(s) for s in shape)
            self.dtype_tag = dtype_tag
            self.dtype = dtype_from_tag(dtype_tag)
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
            }

        def __setstate__(self, state: dict[str, Any]) -> None:
            from ._netcdfrust_rs import MfNcStore
            from .dataset import dtype_from_tag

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
            self.dtype = dtype_from_tag(state["dtype_tag"])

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
                        self.file_indices[0], grp, self.var_name, axes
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
) -> Any:
    """Open multiple nested NetCDF-4 files into one ``xarray.DataTree``.

    Discovers all subgroups in a single parallel scan bounded by
    ``max_open_files`` and backs every group leaf with lazy arrays sharing a
    single bounded ``MfNcStore`` handle pool.
    """
    import xarray as xr  # noqa: TID251

    from ._netcdfrust_rs import MfNcStore
    from .dataset import _normalize_storage_and_preemption, resolve_open_options
    from .session import get_active_session
    from .xarray_plugin import (
        _detect_concat_dim,
        _normalize_drop_variables,
        _resolve_mf_paths,
        _validate_and_collect_lengths,
    )

    if combine not in ("by_coords", "nested"):
        raise ValueError(f"unsupported combine mode {combine!r}; expected 'by_coords' or 'nested'")
    path_list = _resolve_mf_paths(paths)
    active_sess = get_active_session()
    eff_cache, eff_slots, eff_lossy, eff_max_read, eff_threads = resolve_open_options(
        chunk_cache_bytes=chunk_cache_bytes,
        chunk_cache_slots=chunk_cache_slots,
        lossy_metadata=lossy_metadata,
        max_read_bytes=max_read_bytes,
        num_threads=(1 if not parallel else num_threads),
        session=active_sess,
    )
    eff_mode, eff_w0 = _normalize_storage_and_preemption(storage_mode, chunk_cache_preemption)
    open_kwargs: dict[str, Any] = {
        "chunk_cache_bytes": eff_cache,
        "chunk_cache_slots": eff_slots,
        "lossy_metadata": eff_lossy,
        "max_open_files": max_open_files,
        "max_read_bytes": eff_max_read,
        "num_threads": eff_threads,
        "storage_mode": eff_mode,
        "chunk_cache_preemption": eff_w0,
        "collect_manifests": False,
    }
    store = MfNcStore.open(
        path_list,
        group_path=None,
        session=(active_sess.raw if active_sess is not None else None),
        **open_kwargs,
    )
    tree = store.discover_tree_metadata(
        group_filter=list(group_filter) if group_filter is not None else None,
        policy=group_policy,
    )
    dropped = _normalize_drop_variables(drop_variables)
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
                    )
                except ValueError:
                    resolved_dim = None
        elif concat_dim is not None and any(dname == concat_dim for dname, _, _ in metas[0][2]):
            resolved_dim = concat_dim

        file_lengths: list[int] = []
        if resolved_dim is not None:
            file_lengths = _validate_and_collect_lengths(metas, resolved_dim)

        total_concat = sum(file_lengths) if file_lengths else 0
        vars_dict: dict[Any, xr.Variable] = {}
        for vname, vdims, vshape, vdtype, vattrs, *_extra in group_vars:
            if vname in dropped:
                continue
            if resolved_dim is not None and resolved_dim in vdims:
                c_axis = list(vdims).index(resolved_dim)
                v_shape = tuple(
                    total_concat if i == c_axis else int(s) for i, s in enumerate(vshape)
                )
                backend_arr = arr_cls(
                    store,
                    gpath,
                    vname,
                    file_indices,
                    c_axis,
                    tuple(file_lengths),
                    v_shape,
                    vdtype,
                    open_kwargs=open_kwargs,
                )
                data: Any = xr.core.indexing.LazilyIndexedArray(backend_arr)
                enc: dict[str, Any] = {"original_shape": v_shape, "dtype": backend_arr.dtype}
                vars_dict[vname] = xr.Variable(vdims, data, dict(vattrs), enc)
            else:
                s_tuple = tuple(int(s) for s in vshape)
                if dask_fusion and chunks is not None and len(file_indices) == 1 and vdims:
                    grp_arg = None if gpath == "/" else gpath.lstrip("/")
                    c_tuple: tuple[int, ...] | int
                    if isinstance(chunks, int):
                        c_tuple = chunks
                    elif isinstance(chunks, dict):
                        c_tuple = tuple(int(chunks.get(d, s_tuple[i])) for i, d in enumerate(vdims))
                    elif isinstance(chunks, (tuple, list)):
                        c_tuple = tuple(int(c) for c in chunks)
                    elif chunks == "auto":
                        c_tuple = max(1, s_tuple[0] // 2)
                    else:
                        raise ValueError(f"unsupported chunks specification for dask_fusion: {chunks!r}")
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
                    )
                    vars_dict[vname] = xr.Variable(vdims, dask_arr, dict(vattrs))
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
                        open_kwargs=open_kwargs,
                    )
                    vars_dict[vname] = xr.Variable(
                        vdims,
                        xr.core.indexing.LazilyIndexedArray(inv_arr),
                        dict(vattrs),
                        {"original_shape": s_tuple, "dtype": inv_arr.dtype},
                    )

        decoded_vars, decoded_attrs, coord_names = xr.conventions.decode_cf_variables(
            vars_dict,
            raw_attrs,
            mask_and_scale=mask_and_scale,
            decode_times=decode_times,
            concat_characters=concat_characters,
            decode_coords=decode_coords,
            drop_variables=drop_variables,
            use_cftime=use_cftime,
            decode_timedelta=decode_timedelta,
        )
        ds = xr.Dataset(decoded_vars, attrs=decoded_attrs)
        ds = ds.set_coords(coord_names.intersection(decoded_vars))
        if chunks is not None and not (dask_fusion and len(file_indices) == 1):
            ds = ds.chunk(chunks)
        groups_dict[gpath] = ds

    dt = xr.DataTree.from_dict(groups_dict)
    if tree["missing_groups"]:
        dt.encoding["missing_groups"] = {
            k: list(v) for k, v in tree["missing_groups"].items()
        }
    return dt


__all__ = [
    "build_coalesced_dask_array",
    "make_coalesced_dask_layer_class",
    "open_mfdatatree",
]
