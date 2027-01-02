"""Hybrid multi-file combine helpers backed by ``MfNcStore``."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import numpy as np  # noqa: TID251
import xarray as xr  # noqa: TID251


def resolve_mf_paths_nested(
    paths: str | os.PathLike[str] | Iterable[Any],
    combine: str,
) -> tuple[list[str], list[Any] | None]:
    """Resolve flat or nested multi-file path inputs.

    Returns ``(flat_paths, index_tree)`` where ``index_tree`` is ``None`` for
    flat path inputs and a nested list of integer file indices mirroring
    ``paths`` for multi-axis ``combine="nested"`` inputs.
    """
    from .xarray_plugin import _resolve_mf_paths

    if isinstance(paths, (str, os.PathLike)):
        return _resolve_mf_paths(paths), None

    items = list(paths)
    if not items:
        raise ValueError("paths must be non-empty")

    def _is_nested_seq(obj: Any) -> bool:
        return isinstance(obj, (list, tuple))

    has_nested = any(_is_nested_seq(item) for item in items)
    if not has_nested:
        return _resolve_mf_paths(items), None

    if combine != "nested":
        raise ValueError("nested path lists are only supported when combine='nested'")

    flat: list[str] = []

    def _walk(node: Any) -> Any:
        if _is_nested_seq(node):
            if not node:
                raise ValueError("paths must not contain empty nested sequences")
            return [_walk(child) for child in node]
        idx = len(flat)
        flat.append(os.fspath(node))
        return idx

    index_tree = _walk(items)
    if not flat:
        raise ValueError("paths must be non-empty")
    return flat, index_tree


def _attr_values_equal(a: Any, b: Any) -> bool:
    if a is b:
        return True
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        arr_a = np.asarray(a)
        arr_b = np.asarray(b)
        if arr_a.shape != arr_b.shape:
            return False
        if arr_a.dtype.kind == "f" and arr_b.dtype.kind == "f":
            return bool(np.array_equal(arr_a, arr_b, equal_nan=True))
        return bool(np.array_equal(arr_a, arr_b))
    if isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
        return True
    return bool(a == b)


def merge_attrs_list(
    attrs_list: Sequence[Mapping[Any, Any]],
    combine_attrs: str | Callable[..., Mapping[Any, Any]],
) -> dict[Any, Any]:
    """Merge a sequence of attribute dicts according to xarray's ``combine_attrs`` rules."""
    if not attrs_list:
        return {}
    if callable(combine_attrs):
        return dict(combine_attrs([dict(a) for a in attrs_list], None))
    if combine_attrs == "override":
        return dict(attrs_list[0])
    if combine_attrs == "drop":
        return {}
    if combine_attrs == "identical":
        ref = dict(attrs_list[0])
        ref_keys = set(ref)
        for cur in attrs_list[1:]:
            if set(cur) != ref_keys or any(not _attr_values_equal(ref[k], cur[k]) for k in ref):
                raise xr.MergeError(
                    "combine_attrs='identical' failed: attributes are not identical across files"
                )
        return ref
    if combine_attrs == "no_conflicts":
        merged: dict[Any, Any] = {}
        for cur in attrs_list:
            for k, v in cur.items():
                if k not in merged:
                    merged[k] = v
                elif not _attr_values_equal(merged[k], v):
                    raise xr.MergeError(
                        f"combine_attrs='no_conflicts' failed: conflicting values for attribute {k!r}"
                    )
        return merged
    if combine_attrs == "drop_conflicts":
        merged_dc: dict[Any, Any] = {}
        conflicts: set[Any] = set()
        for cur in attrs_list:
            for k, v in cur.items():
                if k in conflicts:
                    continue
                if k not in merged_dc:
                    merged_dc[k] = v
                elif not _attr_values_equal(merged_dc[k], v):
                    del merged_dc[k]
                    conflicts.add(k)
        return merged_dc
    raise ValueError(
        f"unsupported combine_attrs={combine_attrs!r}; expected 'override', 'drop', "
        "'identical', 'no_conflicts', 'drop_conflicts', or a callable"
    )


def resolve_attrs_file(
    attrs_file: str | os.PathLike[str],
    path_list: Sequence[str],
    metas: Sequence[Any],
    *,
    group: str | None,
    open_kwargs: Mapping[str, Any],
) -> dict[Any, Any]:
    """Return global attributes from ``attrs_file`` without re-opening already-scanned files."""
    target = os.fspath(attrs_file)
    for idx, p in enumerate(path_list):
        if p == target:
            return dict(metas[idx][4])
    abs_target = os.path.abspath(target)
    for idx, p in enumerate(path_list):
        if os.path.abspath(p) == abs_target:
            return dict(metas[idx][4])
    from ._netcdfrust_rs import MfNcStore

    extra_store = MfNcStore.open([target], group_path=group, **open_kwargs)
    try:
        extra_metas = extra_store.metadata()
        return dict(extra_metas[0][4])
    finally:
        extra_store.close()


def apply_fast_path_attrs(
    ds: xr.Dataset,
    metas: Sequence[Any],
    path_list: Sequence[str],
    *,
    combine_attrs: str | Callable[..., Mapping[Any, Any]],
    attrs_file: str | os.PathLike[str] | None,
    group: str | None,
    open_kwargs: Mapping[str, Any],
) -> None:
    """Apply ``combine_attrs`` and ``attrs_file`` across all scanned ``metas`` on the fast path."""
    if combine_attrs != "override":
        ds.attrs = merge_attrs_list([m[4] for m in metas], combine_attrs)
        vars_by_file = [{v[0]: v[4] for v in m[3]} for m in metas]
        ref_raw_vars = vars_by_file[0]
        for vname, var in ds.variables.items():
            if combine_attrs == "drop":
                var.attrs = {}
                continue
            raw0 = ref_raw_vars.get(vname)
            if raw0 is None:
                continue
            consumed_keys = set(raw0) - set(var.attrs)
            per_file_attrs = [
                {k: v for k, v in vmap.get(vname, {}).items() if k not in consumed_keys}
                for vmap in vars_by_file
            ]
            var.attrs = merge_attrs_list(per_file_attrs, combine_attrs)

    if attrs_file is not None:
        ds.attrs = resolve_attrs_file(
            attrs_file,
            path_list,
            metas,
            group=group,
            open_kwargs=open_kwargs,
        )


def _read_store_full_var(
    store: Any,
    file_idx: int,
    rel_group: str,
    vname: str,
    shape: Sequence[int],
) -> np.ndarray:
    axes_spec = [("s", 0, int(s), 1) for s in shape]
    if rel_group:
        return np.asarray(store.read_group_file_slice(file_idx, rel_group, vname, axes_spec))
    return np.asarray(store.read_file_slice(file_idx, vname, axes_spec))


def _all_files_var_equal(
    store: Any,
    num_files: int,
    rel_group: str,
    vname: str,
    shape: Sequence[int],
) -> bool:
    if any(int(s) == 0 for s in shape):
        return True
    ref_vals = _read_store_full_var(store, 0, rel_group, vname, shape)
    equal_nan = ref_vals.dtype.kind in {"f", "c"}
    for fidx in range(1, num_files):
        cur_vals = _read_store_full_var(store, fidx, rel_group, vname, shape)
        if cur_vals.dtype != ref_vals.dtype or not np.array_equal(cur_vals, ref_vals, equal_nan=equal_nan):
            return False
    return True


def non_concat_coords_match(
    metas: Sequence[Any],
    store: Any,
    resolved_dim: str,
    group_path: str | None = None,
    *,
    data_vars: str | Iterable[str] | None = "all",
    compat: str = "no_conflicts",
    decode_coords: bool = True,
    drop_variables: str | Iterable[str] | None = None,
) -> bool:
    """Return True iff non-concat coordinates and invariant variables are safe for the fast path."""
    if len(metas) <= 1:
        return True
    from .xarray_plugin import _normalize_drop_variables

    dropped = _normalize_drop_variables(drop_variables)
    rel_group = group_path.strip("/") if group_path is not None else ""
    aux_coord_names: set[str] = set()
    if decode_coords:
        raw_global_coords = metas[0][4].get("coordinates")
        if isinstance(raw_global_coords, str):
            aux_coord_names.update(raw_global_coords.split())
        for vname, _vdims, _vshape, _vdtype, vattrs, *_extra in metas[0][3]:
            if vname in dropped:
                continue
            raw_coords = vattrs.get("coordinates")
            if isinstance(raw_coords, str):
                aux_coord_names.update(raw_coords.split())

    for vname, vdims, vshape, _vdtype, _vattrs, *_extra in metas[0][3]:
        if vname in dropped or resolved_dim in vdims:
            continue
        is_dim_coord = len(vdims) == 1 and vdims[0] == vname and len(vshape) == 1
        if is_dim_coord:
            if not _all_files_var_equal(store, len(metas), rel_group, vname, vshape):
                return False
            continue
        # Non-1D, scalar, or auxiliary coordinates delegate to xarray combine parity.
        if vname in aux_coord_names or len(vdims) == 0:
            return False
        # Invariant data variables are concatenated by xarray when data_vars="all".
        if data_vars in ("all", None):
            return False
        if compat != "override":
            if not _all_files_var_equal(store, len(metas), rel_group, vname, vshape):
                return False
    return True


def apply_mf_chunks(ds: xr.Dataset, chunks: int | str | dict[str, Any] | None) -> xr.Dataset:
    """Apply ``chunks`` to a multi-file or per-file dataset, honoring ``preferred_chunks``."""
    if chunks == "auto" or (isinstance(chunks, dict) and not chunks):
        applied_any = False
        for var_name in list(ds.data_vars):
            pref = ds[var_name].encoding.get("preferred_chunks")
            if isinstance(pref, dict) and pref:
                ds[var_name] = ds[var_name].chunk(pref)
                applied_any = True
        if not applied_any:
            ds = ds.chunk({})
        return ds
    if chunks is not None:
        return ds.chunk(chunks)
    return ds


def _fill_nested_tree(index_tree: Any, datasets: Sequence[xr.Dataset]) -> Any:
    if isinstance(index_tree, list):
        return [_fill_nested_tree(child, datasets) for child in index_tree]
    return datasets[int(index_tree)]


def combine_via_xarray_fallback(
    store: Any,
    path_list: Sequence[str],
    metas: Sequence[Any],
    *,
    combine: str,
    concat_dim: str | Sequence[str | None] | None,
    nested_index_tree: list[Any] | None,
    group: str | None,
    open_kwargs: dict[str, Any],
    mask_and_scale: bool,
    decode_times: bool,
    concat_characters: bool,
    decode_coords: bool,
    drop_variables: str | Iterable[str] | None,
    use_cftime: bool | None,
    decode_timedelta: bool | None,
    chunks: int | str | dict[str, Any] | None,
    preprocess: Callable[[xr.Dataset], xr.Dataset] | None,
    data_vars: str | Iterable[str] | None,
    coords: str | Iterable[str],
    compat: str,
    join: str,
    combine_attrs: str | Callable[..., Mapping[Any, Any]],
    attrs_file: str | os.PathLike[str] | None,
    complex_kinds: Mapping[str, str] | None = None,
    decode_complex: bool = True,
) -> xr.Dataset:
    """Build lazy per-file ``MfNcStore``-backed datasets and combine via xarray."""
    from .xarray_plugin import MfNcFileBackendArray, _normalize_drop_variables

    dropped = _normalize_drop_variables(drop_variables)
    datasets: list[xr.Dataset] = []
    for file_idx, (path, meta) in enumerate(zip(path_list, metas, strict=True)):
        vars_dict: dict[Any, xr.Variable] = {}
        for vname, vdims, vshape, vdtype, vattrs, *vextra in meta[3]:
            if vname in dropped:
                continue
            shape_t = tuple(int(s) for s in vshape)
            file_arr = MfNcFileBackendArray(
                store,
                file_idx,
                vname,
                shape_t,
                vdtype,
                complex_kind=(complex_kinds.get(vname) if complex_kinds else None),
                decode_complex=decode_complex,
                open_kwargs=open_kwargs,
            )
            data: Any = xr.core.indexing.LazilyIndexedArray(file_arr)
            encoding: dict[str, Any] = {
                "original_shape": shape_t,
                "dtype": file_arr.dtype,
                "source": path,
            }
            raw_chunks = vextra[0] if vextra else None
            if raw_chunks is not None and len(raw_chunks) == len(shape_t):
                chunks_t = tuple(int(c) for c in raw_chunks)
                if all(c > 0 for c in chunks_t):
                    encoding["preferred_chunks"] = dict(zip(vdims, chunks_t, strict=True))
            vars_dict[vname] = xr.Variable(vdims, data, dict(vattrs), encoding)

        decoded_vars, decoded_attrs, coord_names = xr.conventions.decode_cf_variables(
            vars_dict,
            dict(meta[4]),
            mask_and_scale=mask_and_scale,
            decode_times=decode_times,
            concat_characters=concat_characters,
            decode_coords=decode_coords,
            drop_variables=drop_variables,
            use_cftime=use_cftime,
            decode_timedelta=decode_timedelta,
        )
        per_ds = xr.Dataset(decoded_vars, attrs=decoded_attrs)
        per_ds = per_ds.set_coords(coord_names.intersection(decoded_vars))
        per_ds.encoding["source"] = path
        if chunks is not None:
            per_ds = apply_mf_chunks(per_ds, chunks)
        if preprocess is not None:
            per_ds = preprocess(per_ds)
        datasets.append(per_ds)

    combine_kwargs: dict[str, Any] = {
        "compat": compat,
        "data_vars": data_vars,
        "coords": coords,
        "join": join,
        "combine_attrs": combine_attrs,
    }
    if combine == "by_coords":
        combined_obj = xr.combine_by_coords(datasets, **combine_kwargs)
    else:
        nested_ds = (
            _fill_nested_tree(nested_index_tree, datasets) if nested_index_tree is not None else datasets
        )
        eff_concat_dim: Any = concat_dim
        if nested_index_tree is None and (isinstance(concat_dim, str) or concat_dim is None):
            eff_concat_dim = [concat_dim]
        combined_obj = xr.combine_nested(
            nested_ds,
            concat_dim=eff_concat_dim,
            **combine_kwargs,
        )

    combined = combined_obj if isinstance(combined_obj, xr.Dataset) else combined_obj.to_dataset()
    if attrs_file is not None:
        combined.attrs = resolve_attrs_file(
            attrs_file,
            path_list,
            metas,
            group=group,
            open_kwargs=open_kwargs,
        )
    combined.set_close(store.close)
    return combined
