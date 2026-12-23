"""Zero-data-read chunk manifests, Kerchunk v1 refs, and VirtualiZarr parser."""

from __future__ import annotations

import base64
import json
import os
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from ._netcdfrust_rs import extract_chunk_manifests


def _to_structured_chunks(entry: dict[str, Any]) -> dict[str, Any]:
    """Attach a NumPy structured ``chunks`` array with ``(path, offset, length)``."""
    offsets = np.asarray(entry["offsets"], dtype="<u8")
    lengths = np.asarray(entry["lengths"], dtype="<u8")
    path_val = str(entry.get("path", ""))
    path_dtype = f"U{max(1, len(path_val))}"
    structured = np.empty(
        len(offsets),
        dtype=[("path", path_dtype), ("offset", "<u8"), ("length", "<u8")],
    )
    if len(offsets) > 0:
        structured["path"] = path_val
        structured["offset"] = offsets
        structured["length"] = lengths
    out = dict(entry)
    out["chunks"] = structured
    out["filter_masks"] = np.asarray(entry["filter_masks"], dtype="<u4")
    return out


def chunk_manifest(
    path_or_paths: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    variables: Iterable[str] | None = None,
    *,
    parallel: bool = True,
    max_open_files: int | None = None,
    num_threads: int | None = None,
    virtual_chunk_bytes: int | None = None,
    max_entries: int | None = None,
) -> dict[str, dict[str, Any]] | dict[str, dict[str, dict[str, Any]]]:
    """Extract metadata-only chunk manifests without reading payload bytes.

    When given a single path, returns ``{var_name: manifest_dict}``.
    When given a sequence of paths, returns ``{path: {var_name: manifest_dict}}``.
    Each manifest dictionary includes a structured NumPy array ``chunks`` with
    fields ``("path", "offset", "length")`` plus ``filter_masks``, ``chunk_shape``,
    ``chunk_grid_shape``, ``dtype``, ``byte_order``, ``fill_value``, ``filters``,
    ``zarr_codecs``, ``layout``, and optional ``inline_data`` / ``record_stride``.
    """
    if max_open_files is not None and max_open_files < 1:
        raise ValueError(f"max_open_files must be >= 1, got {max_open_files}")
    if num_threads is not None and num_threads < 1:
        raise ValueError(f"num_threads must be >= 1, got {num_threads}")
    var_list = list(variables) if variables is not None else None
    is_single = isinstance(path_or_paths, (str, os.PathLike))
    if isinstance(path_or_paths, (str, os.PathLike)):
        paths = [os.fspath(path_or_paths)]
    else:
        paths = [os.fspath(p) for p in path_or_paths]
    raw = extract_chunk_manifests(
        paths,
        variables=var_list,
        parallel=parallel,
        max_open_files=max_open_files,
        num_threads=num_threads,
        virtual_chunk_bytes=virtual_chunk_bytes,
        max_entries=max_entries,
    )
    result: dict[str, dict[str, dict[str, Any]]] = {}
    for file_path, per_var in raw:
        result[file_path] = {
            name: _to_structured_chunks(manifest) for name, manifest in per_var.items()
        }
    if is_single:
        return result[paths[0]] if paths else {}
    return result


_PRIMITIVE_ZARR_DTYPES = frozenset(
    {"i1", "u1", "S1", "i2", "u2", "i4", "u4", "i8", "u8", "f4", "f8", "string"}
)


def _zarr_dtype_string(dtype_tag: str, byte_order: str | None) -> str:
    if dtype_tag.startswith("|V") and dtype_tag[2:].isdigit():
        return dtype_tag
    if dtype_tag not in _PRIMITIVE_ZARR_DTYPES:
        raise ValueError(f"Unsupported Zarr v2 dtype for Kerchunk export: {dtype_tag!r}")
    if dtype_tag in ("i1", "u1", "S1"):
        return f"|{dtype_tag}"
    if dtype_tag == "string":
        return "|O"
    prefix = byte_order if byte_order in ("<", ">") else "<"
    return f"{prefix}{dtype_tag}"


def _json_safe_attr_value(value: Any) -> Any:
    if isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if np.isnan(value):
            return "NaN"
        if np.isposinf(value):
            return "Infinity"
        if np.isneginf(value):
            return "-Infinity"
        return value
    if isinstance(value, np.generic):
        return _json_safe_attr_value(value.item())
    if isinstance(value, np.ndarray):
        items = [_json_safe_attr_value(x) for x in value.tolist()]
        return [x for x in items if x is not None]
    if isinstance(value, (list, tuple)):
        items = [_json_safe_attr_value(x) for x in value]
        return [x for x in items if x is not None]
    return None


def _extract_all_attrs_from_handle(
    handle: Any,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Extract JSON-safe per-group and variable attribute dicts from an open ``NcFileHandle``."""
    group_attrs: dict[str, dict[str, Any]] = {}
    var_attrs: dict[str, dict[str, Any]] = {}

    def _walk(group_path: str | None) -> None:
        _dims, vars_meta, raw_group, children = handle.group_metadata(group_path=group_path)
        norm_group = "" if not group_path else group_path.strip("/")
        prefix = "" if not norm_group else f"{norm_group}/"
        group_attrs[norm_group] = {
            str(k): val
            for k, raw in raw_group.items()
            if (val := _json_safe_attr_value(raw)) is not None
        }
        for entry in vars_meta:
            vname = f"{prefix}{entry[0]}"
            vraw = entry[4]
            var_attrs[vname] = {
                str(k): val
                for k, raw in vraw.items()
                if (val := _json_safe_attr_value(raw)) is not None
            }
        for child_name in children or ():
            child_path = f"{prefix}{str(child_name).strip('/')}"
            _walk(child_path)

    _walk(None)
    return group_attrs, var_attrs


def _extract_attrs_from_handle(handle: Any) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Extract JSON-safe global and variable attribute dicts from an open ``NcFileHandle``."""
    group_attrs, var_attrs = _extract_all_attrs_from_handle(handle)
    return group_attrs.get("", {}), var_attrs


def _read_all_metadata_attrs(
    file_path: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    from ._netcdfrust_rs import NcFileHandle

    handle = NcFileHandle.open(file_path)
    return _extract_all_attrs_from_handle(handle)


def _read_metadata_attrs(file_path: str) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    group_attrs, var_attrs = _read_all_metadata_attrs(file_path)
    return group_attrs.get("", {}), var_attrs


def _decode_fill_value_raw(
    raw: bytes | None,
    dtype_tag: str,
    byte_order: str | None,
    *,
    strict_v2: bool,
) -> Any:
    if raw is None:
        return None
    if strict_v2:
        dt = np.dtype(_zarr_dtype_string(dtype_tag, byte_order))
    elif dtype_tag in ("i1", "u1", "S1"):
        dt = np.dtype(f"|{dtype_tag}")
    elif dtype_tag in _PRIMITIVE_ZARR_DTYPES and dtype_tag != "string":
        prefix = byte_order if byte_order in ("<", ">") else "<"
        dt = np.dtype(f"{prefix}{dtype_tag}")
    else:
        return base64.b64encode(raw).decode("ascii")
    if not strict_v2 and dtype_tag == "S1":
        return bytes(raw[:1]) if raw else b"\x00"
    if len(raw) == dt.itemsize and dt.kind in ("i", "u", "f"):
        val = np.frombuffer(raw, dtype=dt)[0].item()
        if isinstance(val, float):
            if np.isnan(val):
                return "NaN"
            if np.isposinf(val):
                return "Infinity"
            if np.isneginf(val):
                return "-Infinity"
        return val
    return base64.b64encode(raw).decode("ascii")


def _fill_value_for_json(manifest: dict[str, Any]) -> Any:
    return _decode_fill_value_raw(
        manifest.get("fill_value"),
        str(manifest["dtype"]),
        manifest.get("byte_order"),
        strict_v2=True,
    )


def to_kerchunk_refs(
    path_or_paths: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    variables: Iterable[str] | None = None,
    *,
    parallel: bool = True,
    max_open_files: int | None = None,
    url: str | None = None,
    include_attrs: bool = False,
) -> dict[str, Any]:
    """Build a Kerchunk v1 reference dictionary without reading payload bytes.

    Supports HDF5 chunked, contiguous, and compact layouts as well as Classic
    CDF-1/2/5 fixed contiguous and interleaved record variables.
    """
    is_single = isinstance(path_or_paths, (str, os.PathLike))
    if url is not None and not is_single:
        raise ValueError("url override is only supported when exporting a single file")
    manifests_raw = chunk_manifest(
        path_or_paths,
        variables=variables,
        parallel=parallel,
        max_open_files=max_open_files,
    )
    per_file: dict[str, dict[str, dict[str, Any]]]
    if isinstance(path_or_paths, (str, os.PathLike)):
        per_file = {os.fspath(path_or_paths): manifests_raw}
    else:
        assert not is_single
        per_file = manifests_raw

    refs: dict[str, Any] = {".zgroup": json.dumps({"zarr_format": 2})}
    multiple_files = len(per_file) > 1
    for file_idx, (file_path, var_map) in enumerate(per_file.items()):
        file_prefix = f"file_{file_idx}/" if multiple_files else ""
        ref_target = url if (url is not None and is_single) else file_path
        if multiple_files:
            refs[f"{file_prefix}.zgroup"] = json.dumps({"zarr_format": 2})
        global_attrs: dict[str, Any] = {}
        var_attrs_map: dict[str, dict[str, Any]] = {}
        if include_attrs:
            global_attrs, var_attrs_map = _read_metadata_attrs(file_path)
            refs[f"{file_prefix}.zattrs"] = json.dumps(global_attrs)
        for var_name, m in var_map.items():
            codecs_err = m.get("zarr_codecs_error")
            if codecs_err is not None:
                raise ValueError(
                    f"Cannot map filter pipeline for variable {var_name!r} to Zarr/numcodecs: {codecs_err}"
                )
            zarr_codecs = m.get("zarr_codecs") or {"filters": [], "compressor": None}
            shape = [int(d) for d in m["dataset_shape"]]
            chunks = [int(c) for c in m["chunk_shape"]]
            if not shape:
                chunks = []
            zarray = {
                "zarr_format": 2,
                "shape": shape,
                "chunks": chunks,
                "dtype": _zarr_dtype_string(str(m["dtype"]), m.get("byte_order")),
                "compressor": zarr_codecs["compressor"],
                "fill_value": _fill_value_for_json(m),
                "order": "C",
                "filters": zarr_codecs["filters"] or None,
            }
            var_key = f"{file_prefix}{var_name}"
            refs[f"{var_key}/.zarray"] = json.dumps(zarray)
            dim_names = [str(d) for d in m.get("dimensions", ())]
            zattrs_obj = dict(var_attrs_map.get(var_name, {})) if include_attrs else {}
            zattrs_obj["_ARRAY_DIMENSIONS"] = dim_names
            refs[f"{var_key}/.zattrs"] = json.dumps(zattrs_obj)

            inline_data = m.get("inline_data")
            if inline_data is not None:
                coord_key = "0" if not shape else ".".join("0" for _ in shape)
                refs[f"{var_key}/{coord_key}"] = (
                    "base64:" + base64.b64encode(inline_data).decode("ascii")
                )
                continue

            coords = m["chunk_coords"]
            offsets = m["offsets"]
            lengths = m["lengths"]
            for i in range(int(m["chunk_count"])):
                coord = coords[i]
                key_suffix = ".".join(str(int(c)) for c in coord) if coord else "0"
                refs[f"{var_key}/{key_suffix}"] = [ref_target, int(offsets[i]), int(lengths[i])]

    return {"version": 1, "refs": refs}


class NetcdfRustParser:
    """VirtualiZarr-compatible metadata-only parser backed by ``netcdf-rust``.

    Works without ``h5py`` or ``libnetcdf``. Returns a Kerchunk v1 reference
    dict from :meth:`to_refs` and implements ``__call__(url, registry=None)``
    returning a VirtualiZarr ``ManifestStore`` when ``virtualizarr`` is installed
    (falling back to the Kerchunk v1 reference dict otherwise).
    """

    def __init__(
        self,
        *,
        variables: Iterable[str] | None = None,
        max_open_files: int | None = None,
    ) -> None:
        self._variables = list(variables) if variables is not None else None
        self._max_open_files = max_open_files

    def to_refs(self, url: str | os.PathLike[str]) -> dict[str, Any]:
        """Parse ``url`` into a Kerchunk v1 reference dictionary."""
        return to_kerchunk_refs(
            url,
            variables=self._variables,
            parallel=False,
            max_open_files=self._max_open_files,
        )

    def __call__(self, url: str | os.PathLike[str], registry: Any = None) -> Any:
        _ = registry
        refs = self.to_refs(url)
        try:
            from virtualizarr.parsers.kerchunk import KerchunkJSONParser
        except (ImportError, ModuleNotFoundError):
            return refs
        return KerchunkJSONParser()(refs)


def to_zarr_manifest_store(
    source: Any,
    *,
    variables: Iterable[str] | None = None,
    path: str | None = None,
    group_layout: str = "auto",
    include_attrs: bool = True,
    parallel: bool = True,
    max_open_files: int | None = None,
    num_threads: int | None = None,
    virtual_chunk_bytes: int | None = None,
    max_entries: int | None = None,
    config: Any = None,
    storage_options: Any = None,
    as_virtualizarr: bool = False,
    registry: Any = None,
) -> Any:
    """Build a Zarr v3 virtual ``ManifestStore`` (or VirtualiZarr store) with zero payload copy."""
    from .virtualizarr_plugin import to_zarr_manifest_store as _impl

    return _impl(
        source,
        variables=variables,
        path=path,
        group_layout=group_layout,
        include_attrs=include_attrs,
        parallel=parallel,
        max_open_files=max_open_files,
        num_threads=num_threads,
        virtual_chunk_bytes=virtual_chunk_bytes,
        max_entries=max_entries,
        config=config,
        storage_options=storage_options,
        as_virtualizarr=as_virtualizarr,
        registry=registry,
    )


def commit_to_icechunk(
    source: Any,
    repo_or_session: Any,
    *,
    branch: str = "main",
    message: str = "ingest via netcdf-rust",
    group: str | None = None,
    variables: Iterable[str] | None = None,
    path: str | None = None,
    include_attrs: bool = True,
    virtual_chunk_bytes: int | None = None,
    max_entries: int | None = None,
    config: Any = None,
    storage_options: Any = None,
    virtual_chunk_containers: Any = None,
) -> Any:
    """Validate Zarr v3 codecs and commit virtual chunk references into an Icechunk repository."""
    from .virtualizarr_plugin import commit_to_icechunk as _impl

    return _impl(
        source,
        repo_or_session,
        branch=branch,
        message=message,
        group=group,
        variables=variables,
        path=path,
        include_attrs=include_attrs,
        virtual_chunk_bytes=virtual_chunk_bytes,
        max_entries=max_entries,
        config=config,
        storage_options=storage_options,
        virtual_chunk_containers=virtual_chunk_containers,
    )


__all__ = [
    "NetcdfRustParser",
    "chunk_manifest",
    "commit_to_icechunk",
    "to_kerchunk_refs",
    "to_zarr_manifest_store",
]
