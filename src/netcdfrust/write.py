"""High-level NetCDF writer supporting streaming, cloud-optimized paging, and incremental appends."""

from __future__ import annotations

import importlib
import os
from collections.abc import Mapping, Sequence
from typing import Any


def _extract_encoding(
    var_name: str,
    encoding: Mapping[str, Mapping[str, Any]] | None,
    dtype: Any,
    np_mod: Any,
) -> dict[str, Any]:
    raw = dict(encoding.get(var_name, {})) if encoding else {}
    chunksizes = raw.get("chunksizes")
    chunks_alias = raw.get("chunks")
    if chunksizes is not None and chunks_alias is not None:
        if tuple(int(c) for c in chunksizes) != tuple(int(c) for c in chunks_alias):
            raise ValueError(
                f"variable {var_name!r} specifies conflicting 'chunksizes' and 'chunks'"
            )
    chunks = chunksizes if chunksizes is not None else chunks_alias
    chunks_list = [int(c) for c in chunks] if chunks is not None else None
    zlib = bool(raw.get("zlib", False))
    complevel = raw.get("complevel")
    deflate_level: int | None = int(complevel) if complevel is not None else (4 if zlib else None)
    if not zlib and complevel is None:
        deflate_level = None
    shuffle = bool(raw.get("shuffle", False))
    fletcher32 = bool(raw.get("fletcher32", False))
    compression = raw.get("compression")
    blosc_shuffle = int(raw["blosc_shuffle"]) if raw.get("blosc_shuffle") is not None else None
    blocksize = int(raw["blocksize"]) if raw.get("blocksize") is not None else None
    fill_raw = raw.get("_FillValue")
    fill_value_le: bytes | None = None
    if fill_raw is not None:
        fill_arr = np_mod.asarray(fill_raw, dtype=dtype.newbyteorder("<"))
        if fill_arr.size != 1:
            raise ValueError(
                f"variable {var_name!r} _FillValue must be a scalar, got shape {fill_arr.shape}"
            )
        fill_value_le = fill_arr.tobytes()
    return {
        "chunksizes": chunks_list,
        "zlib": zlib,
        "deflate_level": deflate_level,
        "complevel": int(complevel) if complevel is not None else None,
        "shuffle": shuffle,
        "shuffle_opt": bool(raw["shuffle"]) if raw.get("shuffle") is not None else None,
        "fletcher32": fletcher32,
        "fletcher32_opt": bool(raw["fletcher32"]) if raw.get("fletcher32") is not None else None,
        "compression": compression,
        "blosc_shuffle": blosc_shuffle,
        "blocksize": blocksize,
        "fill_value_le": fill_value_le,
    }


def _record_dim_sizes(
    dims_map: dict[str, int],
    vdims: tuple[str, ...],
    shape: tuple[int, ...],
    var_name: str,
) -> None:
    if len(vdims) != len(shape):
        raise ValueError(
            f"variable {var_name!r} has {len(vdims)} dim name(s) {vdims!r} "
            f"but array has ndim={len(shape)} (shape={shape!r})"
        )
    for d, s in zip(vdims, shape):
        size = int(s)
        existing = dims_map.get(d)
        if existing is not None and existing != size:
            raise ValueError(
                f"conflicting size for dimension {d!r} on variable {var_name!r}: "
                f"{size} != {existing}"
            )
        dims_map[d] = size


def _collect_dataset_payload(
    obj: Any,
    encoding: Mapping[str, Mapping[str, Any]] | None,
) -> tuple[list[tuple[str, int]], list[dict[str, Any]], dict[str, Any]]:
    np = importlib.import_module("numpy")

    dims_map: dict[str, int] = {}
    global_attrs: dict[str, Any] = {}
    raw_vars: list[tuple[str, tuple[str, ...], Any, dict[str, Any]]] = []

    if hasattr(obj, "data_vars") and hasattr(obj, "coords") and hasattr(obj, "sizes"):
        dims_map = {str(k): int(v) for k, v in obj.sizes.items()}
        global_attrs = {str(k): v for k, v in getattr(obj, "attrs", {}).items()}
        for name in (*obj.coords, *obj.data_vars):
            da = obj[name]
            vdims = tuple(str(d) for d in da.dims)
            arr = np.asarray(da.values)
            _record_dim_sizes(dims_map, vdims, arr.shape, str(name))
            vattrs = {str(k): v for k, v in getattr(da, "attrs", {}).items()}
            raw_vars.append((str(name), vdims, arr, vattrs))
    elif hasattr(obj, "dims") and hasattr(obj, "values") and hasattr(obj, "coords"):
        vname = str(obj.name or "value")
        vdims = tuple(str(d) for d in obj.dims)
        arr = np.asarray(obj.values)
        _record_dim_sizes(dims_map, vdims, arr.shape, vname)
        for cname in obj.coords:
            coord = obj.coords[cname]
            cdims = tuple(str(d) for d in coord.dims)
            carr = np.asarray(coord.values)
            _record_dim_sizes(dims_map, cdims, carr.shape, str(cname))
            cattrs = {str(k): v for k, v in getattr(coord, "attrs", {}).items()}
            raw_vars.append((str(cname), cdims, carr, cattrs))
        vattrs = {str(k): v for k, v in getattr(obj, "attrs", {}).items()}
        raw_vars.append((vname, vdims, arr, vattrs))
    elif isinstance(obj, Mapping):
        if "vars" in obj and "dims" in obj:
            dims_map = {str(k): int(v) for k, v in obj["dims"].items()}
            global_attrs = {str(k): v for k, v in obj.get("attrs", {}).items()}
            var_src = obj["vars"]
        else:
            var_src = obj
        for name, spec in var_src.items():
            if len(spec) == 2:
                spec_dims, values = spec
                vattrs = {}
            elif len(spec) == 3:
                spec_dims, values, vattrs = spec
            else:
                raise ValueError(
                    f"variable {name!r} entry must be (dims, data) or (dims, data, attrs)"
                )
            vdims = tuple(str(d) for d in spec_dims)
            arr = np.asarray(values)
            _record_dim_sizes(dims_map, vdims, arr.shape, str(name))
            raw_vars.append((str(name), vdims, arr, {str(k): v for k, v in dict(vattrs).items()}))
    else:
        raise TypeError("obj must be an xarray Dataset/DataArray or mapping of variables")

    vars_out: list[dict[str, Any]] = []
    for name, vdims, values, vattrs in raw_vars:
        arr = np.ascontiguousarray(values)
        le_dtype = arr.dtype.newbyteorder("<")
        arr_le = np.ascontiguousarray(arr, dtype=le_dtype)
        enc = _extract_encoding(name, encoding, arr_le.dtype, np)
        dtype_tag = f"{arr_le.dtype.kind}{arr_le.dtype.itemsize}"
        if arr_le.dtype.kind == "S" and arr_le.dtype.itemsize == 1:
            dtype_tag = "S1"
        vars_out.append(
            {
                "name": name,
                "dims": list(vdims),
                "dtype": dtype_tag,
                "shape": [int(s) for s in arr_le.shape],
                "data": arr_le.tobytes(),
                "chunksizes": enc["chunksizes"],
                "zlib": enc["zlib"],
                "deflate_level": enc["deflate_level"],
                "complevel": enc["complevel"],
                "shuffle": enc["shuffle"],
                "shuffle_opt": enc["shuffle_opt"],
                "fletcher32": enc["fletcher32"],
                "fletcher32_opt": enc["fletcher32_opt"],
                "compression": enc["compression"],
                "blosc_shuffle": enc["blosc_shuffle"],
                "blocksize": enc["blocksize"],
                "fill_value_le": enc["fill_value_le"],
                "attrs": vattrs,
            }
        )
    dims_out = [(k, int(v)) for k, v in dims_map.items()]
    return dims_out, vars_out, global_attrs


def _normalize_region(region: Mapping[str, slice] | None) -> dict[str, tuple[int, int]] | None:
    if region is None:
        return None
    out: dict[str, tuple[int, int]] = {}
    for name, sl in region.items():
        if not isinstance(sl, slice):
            raise TypeError(f"region[{name!r}] must be a slice, got {type(sl).__name__}")
        if sl.step not in (None, 1):
            raise ValueError(f"region[{name!r}] step must be None or 1, got {sl.step!r}")
        if sl.start is None or sl.stop is None:
            raise ValueError(f"region[{name!r}] must specify explicit start and stop bounds")
        start = int(sl.start)
        stop = int(sl.stop)
        if start < 0 or stop < start:
            raise ValueError(f"invalid region[{name!r}] slice({start}, {stop})")
        out[str(name)] = (start, stop)
    return out


def to_netcdf(
    obj: Any,
    path: str | os.PathLike[str],
    *,
    mode: str = "w",
    format: str = "NETCDF4",
    encoding: Mapping[str, Mapping[str, Any]] | None = None,
    unlimited_dims: Sequence[str] | None = None,
    append_dim: str | None = None,
    region: Mapping[str, slice] | None = None,
    cloud_optimized: bool = False,
    file_space_page_size: int | None = None,
    max_mem_bytes: int | None = None,
) -> dict[str, Any]:
    """Write or incrementally update a NetCDF file via the pure-Rust writer engine.

    Supports cloud-optimized paged layout (``cloud_optimized=True`` /
    ``file_space_page_size=...``), planner-governed streaming writes
    (``max_mem_bytes=...``), and incremental ``append_dim`` / ``region`` updates
    on existing NetCDF-4 files.
    """
    from ._netcdfrust_rs import write_netcdf_dataset

    mode_norm = mode.strip().lower()
    if mode_norm not in {"w", "write", "overwrite", "a", "append"}:
        raise ValueError(f"unsupported write mode {mode!r}; expected 'w' or 'a'")
    is_write = mode_norm in {"w", "write", "overwrite"}
    if append_dim is not None and region is not None:
        raise ValueError("append_dim and region are mutually exclusive")
    if is_write and (append_dim is not None or region is not None):
        raise ValueError("append_dim and region require mode='a'")

    dims_out, vars_out, global_attrs = _collect_dataset_payload(obj, encoding)
    region_bounds = _normalize_region(region)
    has_custom_filter = any(
        v["compression"] is not None or v["blosc_shuffle"] is not None or v["blocksize"] is not None
        for v in vars_out
    )
    if has_custom_filter:
        if (
            not is_write
            or cloud_optimized
            or file_space_page_size is not None
            or max_mem_bytes is not None
        ):
            raise ValueError(
                "custom compression filters are supported only with mode='w' and without "
                "cloud_optimized, file_space_page_size, or max_mem_bytes"
            )
        if any(v["fill_value_le"] is not None for v in vars_out):
            raise ValueError(
                "custom compression filters cannot yet be combined with _FillValue in to_netcdf"
            )
        from ._netcdfrust_rs import write_netcdf_with_encoding

        unlim_set = {str(d) for d in unlimited_dims} if unlimited_dims is not None else set()
        filter_dims = [(k, v, k in unlim_set) for k, v in dims_out]
        filter_vars: list[dict[str, Any]] = []
        for v in vars_out:
            comp = v["compression"]
            if v["zlib"] and comp is not None and str(comp).strip().lower() not in {"zlib", "deflate"}:
                raise ValueError(
                    f"variable {v['name']!r} specifies conflicting zlib=True and compression={comp!r}"
                )
            if comp is None and v["deflate_level"] is not None:
                comp = "zlib"
            lvl = v["complevel"]
            if lvl is None and comp == "zlib":
                lvl = v["deflate_level"]
            filter_vars.append(
                {
                    "name": v["name"],
                    "dims": v["dims"],
                    "dtype": v["dtype"],
                    "data": v["data"],
                    "chunks": v["chunksizes"],
                    "compression": comp,
                    "complevel": lvl,
                    "shuffle": v["shuffle_opt"],
                    "blosc_shuffle": v["blosc_shuffle"],
                    "blocksize": v["blocksize"],
                    "fletcher32": v["fletcher32_opt"],
                    "attrs": v["attrs"],
                }
            )
        write_netcdf_with_encoding(
            os.fspath(path),
            filter_dims,
            filter_vars,
            global_attrs=global_attrs or None,
            format=format,
        )
        return {
            "output_path": os.fspath(path),
            "format": format,
            "windows_written": len(filter_vars),
            "file_space_page_size": None,
            "appended_dim": None,
            "appended_count": 0,
        }
    return write_netcdf_dataset(
        os.fspath(path),
        dims_out,
        vars_out,
        mode=mode,
        format=format,
        unlimited_dims=[str(d) for d in unlimited_dims] if unlimited_dims is not None else None,
        append_dim=append_dim,
        region=region_bounds,
        global_attrs=global_attrs or None,
        cloud_optimized=cloud_optimized,
        file_space_page_size=file_space_page_size,
        max_mem_bytes=max_mem_bytes,
    )
