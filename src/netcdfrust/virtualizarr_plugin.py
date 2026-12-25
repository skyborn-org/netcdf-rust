"""Native VirtualiZarr v2 ``ManifestStore`` parser plugin and Icechunk writer.

Optional dependencies (``virtualizarr``, ``zarr``, ``icechunk``, ``obstore``)
are imported lazily so ``import netcdfrust`` remains lightweight.
"""

from __future__ import annotations

import asyncio
import base64
import bz2
import glob as _glob
import gzip
import json
import os
import struct
import threading
import urllib.parse
import urllib.request
import zlib
from collections.abc import AsyncIterator, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from ._netcdfrust_rs import extract_chunk_manifests

_ZARR_V3_DTYPES: dict[str, str] = {
    "i1": "int8",
    "u1": "uint8",
    "i2": "int16",
    "u2": "uint16",
    "i4": "int32",
    "u4": "uint32",
    "i8": "int64",
    "u8": "uint64",
    "f4": "float32",
    "f8": "float64",
    "S1": "S1",
}

_DTYPE_ITEMSIZE: dict[str, int] = {
    "i1": 1,
    "u1": 1,
    "S1": 1,
    "i2": 2,
    "u2": 2,
    "i4": 4,
    "u4": 4,
    "i8": 8,
    "u8": 8,
    "f4": 4,
    "f8": 8,
}

_MULTI_BYTE_DTYPES = frozenset({"i2", "u2", "i4", "u4", "i8", "u8", "f4", "f8"})
_GROUP_LAYOUT_MODES = frozenset({"auto", "per_file"})
_REMOTE_URI_PREFIXES = (
    "file://",
    "http://",
    "https://",
    "s3://",
    "gs://",
    "gcs://",
    "az://",
    "abfs://",
    "abfss://",
)

_SUPPORTED_ICECHUNK_CODECS = frozenset(
    {
        "bytes",
        "transpose",
        "zstd",
        "blosc",
        "gzip",
        "crc32c",
        "numcodecs.zlib",
        "numcodecs.shuffle",
        "numcodecs.fletcher32",
        "numcodecs.lz4",
        "numcodecs.bz2",
    }
)


def _codec_to_zarr_v3(codec: dict[str, Any]) -> dict[str, Any]:
    cid = str(codec["id"])
    if cid == "shuffle":
        return {
            "name": "numcodecs.shuffle",
            "configuration": {"elementsize": int(codec["elementsize"])},
        }
    if cid == "fletcher32":
        return {"name": "numcodecs.fletcher32", "configuration": {}}
    if cid == "zlib":
        return {"name": "numcodecs.zlib", "configuration": {"level": int(codec.get("level", 6))}}
    if cid == "lz4":
        return {
            "name": "numcodecs.lz4",
            "configuration": {"acceleration": int(codec.get("acceleration", 1))},
        }
    if cid == "zstd":
        return {"name": "zstd", "configuration": {"level": int(codec.get("level", 3))}}
    if cid == "bz2":
        return {"name": "numcodecs.bz2", "configuration": {"level": int(codec.get("level", 5))}}
    if cid == "blosc":
        shuffle_code = int(codec.get("shuffle", 1))
        shuffle_name = {0: "noshuffle", 1: "shuffle", 2: "bitshuffle"}.get(shuffle_code, "shuffle")
        return {
            "name": "blosc",
            "configuration": {
                "cname": str(codec.get("cname", "blosclz")),
                "clevel": int(codec.get("clevel", 5)),
                "shuffle": shuffle_name,
                "blocksize": int(codec.get("blocksize", 0)),
            },
        }
    raise ValueError(f"Unsupported Zarr v3 codec mapping for numcodecs id {cid!r}")


def build_zarr_v3_codecs(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Translate a unified ``chunk_manifest`` dict into an ordered Zarr v3 codec pipeline.

    Places the ``bytes`` serializer codec (preserving ``endian="big"`` for Classic
    CDF-1/2/5 and ``"little"``/``"big"`` for HDF5) ahead of any array-to-bytes or
    bytes-to-bytes filters/compressors.
    """
    codecs_err = manifest.get("zarr_codecs_error")
    if codecs_err is not None:
        raise ValueError(
            f"Cannot map HDF5 filter pipeline for {manifest.get('variable_name')!r}: {codecs_err}"
        )
    dtype_tag = str(manifest["dtype"])
    byte_order = manifest.get("byte_order")
    codecs: list[dict[str, Any]] = []
    if dtype_tag in _MULTI_BYTE_DTYPES:
        endian = "big" if byte_order == ">" else "little"
        codecs.append({"name": "bytes", "configuration": {"endian": endian}})
    else:
        codecs.append({"name": "bytes", "configuration": {}})

    zarr_codecs = manifest.get("zarr_codecs") or {"filters": [], "compressor": None}
    for filt in zarr_codecs.get("filters") or ():
        codecs.append(_codec_to_zarr_v3(filt))
    compressor = zarr_codecs.get("compressor")
    if compressor is not None:
        codecs.append(_codec_to_zarr_v3(compressor))
    return codecs


def _decode_fill_value_v3(manifest: dict[str, Any]) -> Any:
    from .manifest import _decode_fill_value_raw

    dtype_tag = str(manifest["dtype"])
    val = _decode_fill_value_raw(
        manifest.get("fill_value"),
        dtype_tag,
        manifest.get("byte_order"),
        strict_v2=False,
    )
    if val is None:
        if dtype_tag.startswith("f"):
            return "NaN"
        if dtype_tag == "S1":
            return b"\x00"
        return 0
    return val


def scan_manifests_parallel(
    paths: Sequence[str | os.PathLike[str]],
    *,
    variables: Iterable[str] | None = None,
    num_threads: int | None = None,
    max_open_files: int | None = None,
    virtual_chunk_bytes: int | None = None,
    max_entries: int | None = None,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Scan chunk manifests across many NetCDF-3/CDF-5 and NetCDF-4 files in parallel.

    Releases the GIL in Rust and performs zero payload reads.
    """
    path_list = [os.fspath(p) for p in paths]
    if not path_list:
        return {}
    if max_open_files is not None and max_open_files < 1:
        raise ValueError(f"max_open_files must be >= 1, got {max_open_files}")
    if num_threads is not None and num_threads < 1:
        raise ValueError(f"num_threads must be >= 1, got {num_threads}")
    var_list = list(variables) if variables is not None else None
    raw = extract_chunk_manifests(
        path_list,
        variables=var_list,
        parallel=True,
        max_open_files=max_open_files,
        num_threads=num_threads,
        virtual_chunk_bytes=virtual_chunk_bytes,
        max_entries=max_entries,
    )
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for file_path, var_map in raw:
        out[file_path] = dict(var_map)
    return out


def _file_uri_to_local_path(uri: str) -> str:
    parsed = urllib.parse.urlsplit(uri)
    return urllib.request.url2pathname(parsed.path)


def _to_file_or_remote_uri(path_or_uri: str) -> str:
    if path_or_uri.startswith(_REMOTE_URI_PREFIXES):
        return path_or_uri
    return Path(path_or_uri).resolve().as_uri()


def _is_remote_or_store_source(source: Any) -> bool:
    from .remote import _is_fsspec_fs, _is_obstore_sync, is_range_reader_obj, is_remote_url

    if isinstance(source, str):
        return is_remote_url(source)
    return _is_obstore_sync(source) or _is_fsspec_fs(source) or is_range_reader_obj(source)


def _expand_local_or_remote_sources(
    source: Any,
    *,
    path: str | Sequence[str] | None = None,
) -> list[tuple[Any, str | None, str]]:
    """Normalize ``source`` into ``[(raw_source, obj_path, canonical_uri_or_path), ...]``."""
    from .remote import _is_fsspec_fs, _is_obstore_sync, is_range_reader_obj, is_remote_url

    if _is_obstore_sync(source) or _is_fsspec_fs(source):
        if path is None:
            raise ValueError("path is required when passing an obstore store or fsspec filesystem")
        if isinstance(path, str):
            return [(source, path, path)]
        obj_paths = [str(p) for p in path]
        if not obj_paths:
            raise ValueError("path sequence must not be empty")
        return [(source, p, p) for p in obj_paths]

    if is_range_reader_obj(source):
        label = str(path) if isinstance(path, str) else f"range://{id(source)}"
        return [(source, None, label)]

    if isinstance(source, (str, os.PathLike)):
        raw = os.fspath(source)
        if not raw:
            raise ValueError("source must not be empty")
        if is_remote_url(raw):
            return [(raw, None, raw)]
        local = _file_uri_to_local_path(raw) if raw.startswith("file://") else raw
        if _glob.has_magic(local):
            matched = sorted(_glob.glob(local, recursive=True))
            if not matched:
                raise FileNotFoundError(f"no files matched pattern {raw!r}")
            return [(m, None, m) for m in matched]
        return [(local, None, local)]

    if isinstance(source, Iterable):
        items = list(source)
        if not items:
            raise ValueError("source sequence must not be empty")
        out: list[tuple[Any, str | None, str]] = []
        for item in items:
            out.extend(_expand_local_or_remote_sources(item, path=path))
        return out

    raise TypeError(f"Unsupported manifest source type: {type(source)!r}")


def _manifest_entry_to_v3_array(
    var_name: str,
    m: Mapping[str, Any],
    *,
    source_path: str,
    attributes: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    dtype_tag = str(m["dtype"])
    if dtype_tag not in _ZARR_V3_DTYPES:
        raise ValueError(
            f"Unsupported dtype {dtype_tag!r} for Zarr v3 manifest on variable {var_name!r}"
        )
    shape = [int(d) for d in m["dataset_shape"]]
    chunk_shape = [int(c) for c in m["chunk_shape"]]
    if not shape:
        chunk_shape = []
    grid_shape = [int(g) for g in m["chunk_grid_shape"]]
    codecs = build_zarr_v3_codecs(dict(m))
    entries: dict[tuple[int, ...], dict[str, Any]] = {}
    coords = m["chunk_coords"]
    offsets = m["offsets"]
    lengths = m["lengths"]
    filter_masks_raw = m.get("filter_masks")
    filter_masks: list[int] = (
        [int(x) for x in filter_masks_raw]
        if filter_masks_raw is not None
        else [0] * int(m["chunk_count"])
    )
    for i in range(int(m["chunk_count"])):
        key = tuple(int(c) for c in coords[i])
        fmask = filter_masks[i] if i < len(filter_masks) else 0
        entries[key] = {
            "path": source_path,
            "offset": int(offsets[i]),
            "length": int(lengths[i]),
            "filter_mask": fmask,
        }
    return {
        "shape": shape,
        "chunk_shape": chunk_shape,
        "chunk_grid_shape": grid_shape,
        "data_type": _ZARR_V3_DTYPES[dtype_tag],
        "dtype_tag": dtype_tag,
        "element_size": int(m.get("element_size") or _DTYPE_ITEMSIZE.get(dtype_tag, 1)),
        "fill_value": _decode_fill_value_v3(dict(m)),
        "codecs": codecs,
        "filters": [dict(f) for f in (m.get("filters") or ())],
        "filter_masks": filter_masks,
        "dimension_names": [str(d) for d in m.get("dimensions", ())],
        "entries": entries,
        "inline_data": m.get("inline_data"),
        "layout": m.get("layout"),
        "byte_order": m.get("byte_order"),
        "record_stride": m.get("record_stride"),
        "attributes": dict(attributes) if attributes is not None else {},
    }


def _extract_remote_manifests(
    raw_source: Any,
    *,
    obj_path: str | None,
    variables: list[str] | None,
    include_attrs: bool,
    config: Any,
    storage_options: Mapping[str, Any] | None,
    max_entries: int | None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    from .manifest import _extract_all_attrs_from_handle
    from .remote import open_remote

    handle = open_remote(
        raw_source,
        path=obj_path,
        config=config,
        storage_options=storage_options,
    )
    all_vars = handle.all_variable_manifests()
    if variables is not None:
        wanted = set(variables)
        all_vars = {k: v for k, v in all_vars.items() if k in wanted}
    if max_entries is not None:
        for vname, m in all_vars.items():
            total_cells = 1
            for g in m.get("chunk_grid_shape", ()):
                total_cells *= int(g)
            if total_cells > max_entries:
                raise ValueError(
                    f"chunk grid for {vname!r} has {total_cells} entries, exceeding limit {max_entries}"
                )
    group_attrs: dict[str, dict[str, Any]] = {}
    var_attrs: dict[str, dict[str, Any]] = {}
    if include_attrs:
        group_attrs, var_attrs = _extract_all_attrs_from_handle(handle)
    return all_vars, group_attrs, var_attrs


def build_zarr_v3_manifest_spec(
    source: Any,
    *,
    variables: Iterable[str] | None = None,
    path: str | Sequence[str] | None = None,
    group_layout: str = "auto",
    include_attrs: bool = True,
    parallel: bool = True,
    max_open_files: int | None = None,
    num_threads: int | None = None,
    virtual_chunk_bytes: int | None = None,
    max_entries: int | None = None,
    config: Any = None,
    storage_options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a pure-Python Zarr v3 virtual manifest spec across local, HTTP, and object stores."""
    if group_layout not in _GROUP_LAYOUT_MODES:
        raise ValueError(
            f"unsupported group_layout {group_layout!r}; expected one of {sorted(_GROUP_LAYOUT_MODES)}"
        )
    if max_open_files is not None and max_open_files < 1:
        raise ValueError(f"max_open_files must be >= 1, got {max_open_files}")
    if num_threads is not None and num_threads < 1:
        raise ValueError(f"num_threads must be >= 1, got {num_threads}")

    var_list = list(variables) if variables is not None else None
    resolved = _expand_local_or_remote_sources(source, path=path)
    multiple = len(resolved) > 1 or group_layout == "per_file"

    local_indices = [
        idx
        for idx, (raw_src, _obj_p, _label) in enumerate(resolved)
        if not _is_remote_or_store_source(raw_src)
    ]
    local_manifests: dict[str, dict[str, dict[str, Any]]] = {}
    if local_indices:
        local_paths = [str(resolved[idx][0]) for idx in local_indices]
        raw = extract_chunk_manifests(
            local_paths,
            variables=var_list,
            parallel=parallel,
            max_open_files=max_open_files,
            num_threads=num_threads,
            virtual_chunk_bytes=virtual_chunk_bytes,
            max_entries=max_entries,
        )
        for fp, vm in raw:
            local_manifests[fp] = dict(vm)

    from .manifest import _read_all_metadata_attrs

    arrays: dict[str, dict[str, Any]] = {}
    group_attrs: dict[str, dict[str, Any]] = {"": {}}
    source_records: list[dict[str, Any]] = []

    for idx, (raw_src, obj_path, label) in enumerate(resolved):
        prefix = f"file_{idx}/" if multiple else ""
        if prefix:
            group_attrs.setdefault(prefix.rstrip("/"), {})
        is_remote = _is_remote_or_store_source(raw_src)
        if is_remote:
            per_var, src_group_attrs, v_attrs = _extract_remote_manifests(
                raw_src,
                obj_path=obj_path,
                variables=var_list,
                include_attrs=include_attrs,
                config=config,
                storage_options=storage_options,
                max_entries=max_entries,
            )
        else:
            local_path = str(raw_src)
            per_var = local_manifests.get(local_path, {})
            src_group_attrs, v_attrs = (
                _read_all_metadata_attrs(local_path) if include_attrs else ({}, {})
            )

        target_group_key = prefix.rstrip("/")
        if include_attrs and src_group_attrs:
            for gname, gdict in src_group_attrs.items():
                full_g = (
                    f"{prefix}{gname}".strip("/")
                    if gname
                    else target_group_key
                )
                if gdict:
                    group_attrs[full_g] = gdict
        source_records.append(
            {
                "prefix": target_group_key,
                "source": raw_src,
                "obj_path": obj_path,
                "label": label,
                "uri": _to_file_or_remote_uri(label) if isinstance(raw_src, str) else label,
                "is_remote": is_remote,
            }
        )

        for var_name, m in per_var.items():
            full_var = f"{prefix}{var_name.lstrip('/')}"
            arrays[full_var] = _manifest_entry_to_v3_array(
                full_var,
                m,
                source_path=label,
                attributes=v_attrs.get(var_name, {}),
            )

    return {
        "zarr_format": 3,
        "sources": source_records,
        "group_attributes": group_attrs,
        "arrays": arrays,
    }


class NetcdfRustVirtualiZarrParser:
    """VirtualiZarr v2 parser returning a Zarr-v3-backed ``ManifestStore``.

    Transparently supports both Classic CDF-1/2/5 (including interleaved record
    variables with ``endian="big"`` and optional outer-dimension virtual chunk
    slicing) and NetCDF-4 / HDF5 via magic-byte sniffing without reading payload
    bytes.
    """

    def __init__(
        self,
        *,
        variables: Iterable[str] | None = None,
        max_open_files: int | None = None,
        virtual_chunk_bytes: int | None = None,
        max_entries: int | None = None,
        include_attrs: bool = False,
        config: Any = None,
        storage_options: Mapping[str, Any] | None = None,
    ) -> None:
        self._variables = list(variables) if variables is not None else None
        self._max_open_files = max_open_files
        self._virtual_chunk_bytes = virtual_chunk_bytes
        self._max_entries = max_entries
        self._include_attrs = include_attrs
        self._config = config
        self._storage_options = storage_options

    def extract_manifest_spec(self, url: str | os.PathLike[str]) -> dict[str, Any]:
        """Build a pure-Python Zarr v3 manifest specification dict (zero payload reads)."""
        spec = build_zarr_v3_manifest_spec(
            url,
            variables=self._variables,
            group_layout="auto",
            include_attrs=self._include_attrs,
            parallel=True,
            max_open_files=self._max_open_files,
            virtual_chunk_bytes=self._virtual_chunk_bytes,
            max_entries=self._max_entries,
            config=self._config,
            storage_options=self._storage_options,
        )
        return {
            "path": os.fspath(url),
            "arrays": spec["arrays"],
            "group_attributes": spec["group_attributes"],
        }

    def __call__(self, url: str | os.PathLike[str], registry: Any = None) -> Any:
        try:
            from virtualizarr.manifests import (
                ChunkManifest,
                ManifestArray,
                ManifestGroup,
                ManifestStore,
            )
            from virtualizarr.manifests.utils import create_v3_array_metadata
        except ImportError as exc:
            raise ImportError(
                "virtualizarr>=2.0 is required to build a ManifestStore; "
                "install with `pip install virtualizarr` or call `to_zarr_manifest_store()` / "
                "`extract_manifest_spec()` / `to_kerchunk_refs()`"
            ) from exc

        import numpy as np  # noqa: TID251

        spec = self.extract_manifest_spec(url)
        uri = _to_file_or_remote_uri(spec["path"])
        manifest_arrays: dict[str, Any] = {}
        readers: dict[str, _SyncRangeReader] = {}
        try:
            for var_name, arr in spec["arrays"].items():
                shape_list = [int(d) for d in arr["shape"]]
                raw_grid = [int(g) for g in arr.get("chunk_grid_shape") or ()]
                if not shape_list:
                    grid_shape: tuple[int, ...] = ()
                elif raw_grid:
                    grid_shape = tuple(raw_grid)
                else:
                    grid_shape = (1,) * len(shape_list)
                entries_map: dict[str, dict[str, Any]] = {}
                inline_data = arr.get("inline_data")
                if inline_data is not None and not arr["entries"]:
                    if 0 not in shape_list:
                        raw_inline = bytes(inline_data)
                        str_key = ".".join("0" for _ in grid_shape) if grid_shape else "0"
                        entries_map[str_key] = {
                            "path": _inline_data_uri(raw_inline),
                            "offset": 0,
                            "length": len(raw_inline),
                        }
                else:
                    elem_size = int(
                        arr.get("element_size")
                        or _DTYPE_ITEMSIZE.get(str(arr.get("dtype_tag", "")), 1)
                    )
                    for coord_key, span in arr["entries"].items():
                        str_key = ".".join(str(c) for c in coord_key) if coord_key else "0"
                        fmask = int(span.get("filter_mask", 0))
                        if fmask != 0:
                            src_path = str(span.get("path") or spec["path"])
                            normalized = _read_and_normalize_filtered_chunk(
                                readers,
                                src_path,
                                source=src_path,
                                obj_path=None,
                                offset=int(span["offset"]),
                                length=int(span["length"]),
                                filter_mask=fmask,
                                filters=arr.get("filters") or (),
                                codecs=arr["codecs"],
                                element_size=elem_size,
                                config=self._config,
                                storage_options=self._storage_options,
                            )
                            entries_map[str_key] = {
                                "path": _inline_data_uri(normalized),
                                "offset": 0,
                                "length": len(normalized),
                            }
                        else:
                            entries_map[str_key] = {
                                "path": uri,
                                "offset": span["offset"],
                                "length": span["length"],
                            }
                cm = ChunkManifest(entries=entries_map, shape=grid_shape)
                vz_fill = arr["fill_value"]
                if arr["data_type"] == "S1" and isinstance(vz_fill, str):
                    try:
                        vz_fill = base64.b64decode(vz_fill, validate=True)[:1] or b"\x00"
                    except Exception:
                        vz_fill = vz_fill.encode("latin-1", errors="replace")[:1] or b"\x00"
                raw_chunk_shape = arr.get("chunk_shape") or shape_list
                vz_chunk_shape = (
                    tuple(max(1, int(c)) for c in raw_chunk_shape) if shape_list else ()
                )
                meta = create_v3_array_metadata(
                    shape=tuple(shape_list),
                    data_type=np.dtype(arr["data_type"]),
                    chunk_shape=vz_chunk_shape,
                    fill_value=vz_fill,
                    codecs=arr["codecs"],
                    dimension_names=tuple(arr["dimension_names"]),
                )
                manifest_arrays[var_name] = ManifestArray(metadata=meta, chunkmanifest=cm)
        finally:
            for reader in readers.values():
                reader.close()
        group = ManifestGroup(arrays=manifest_arrays)
        if registry is not None:
            return ManifestStore(group=group, registry=registry)
        return ManifestStore(group=group)


def _zarr_v3_dtype_and_fill(arr: Mapping[str, Any]) -> tuple[Any, Any]:
    dtype_str = str(arr["data_type"])
    fill_val = arr["fill_value"]
    if dtype_str == "S1":
        if isinstance(fill_val, (bytes, bytearray)):
            encoded = base64.b64encode(bytes(fill_val)).decode("ascii")
        elif isinstance(fill_val, str):
            encoded = fill_val
        else:
            encoded = base64.b64encode(b"\x00").decode("ascii")
        return {"name": "null_terminated_bytes", "configuration": {"length_bytes": 1}}, encoded
    return dtype_str, fill_val


def _fletcher32_checksum(data: bytes) -> int:
    """Compute HDF5 Fletcher-32 checksum over big-endian 16-bit halfwords."""
    padded = data if len(data) % 2 == 0 else data + b"\x00"
    n_words = len(padded) // 2
    sum1 = 0
    sum2 = 0
    for off in range(0, n_words, 360):
        chunk = padded[off * 2 : min(n_words, off + 360) * 2]
        words = struct.unpack(f">{len(chunk) // 2}H", chunk)
        for w in words:
            sum1 += w
            sum2 += sum1
        sum1 = (sum1 & 0xFFFF) + (sum1 >> 16)
        sum2 = (sum2 & 0xFFFF) + (sum2 >> 16)
    sum1 = (sum1 & 0xFFFF) + (sum1 >> 16)
    sum2 = (sum2 & 0xFFFF) + (sum2 >> 16)
    return ((sum2 & 0xFFFF) << 16) | (sum1 & 0xFFFF)


def _shuffle_bytes(data: bytes, elementsize: int) -> bytes:
    if elementsize <= 1 or len(data) < elementsize:
        return data
    count = len(data) // elementsize
    body_len = count * elementsize
    out = bytearray(body_len)
    for i in range(elementsize):
        out[i * count : (i + 1) * count] = data[i:body_len:elementsize]
    if body_len < len(data):
        out.extend(data[body_len:])
    return bytes(out)


def _unshuffle_bytes(data: bytes, elementsize: int) -> bytes:
    if elementsize <= 1 or len(data) < elementsize:
        return data
    count = len(data) // elementsize
    body_len = count * elementsize
    out = bytearray(body_len)
    for i in range(elementsize):
        out[i::elementsize] = data[i * count : (i + 1) * count]
    if body_len < len(data):
        out.extend(data[body_len:])
    return bytes(out)


def _filters_from_zarr_v3_codecs(
    codecs: Sequence[Mapping[str, Any]],
    element_size: int,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for codec in codecs:
        name = str(codec.get("name", ""))
        cfg = codec.get("configuration") or {}
        if name == "bytes":
            continue
        if name == "numcodecs.shuffle":
            out.append({"id": 2, "name": "shuffle", "client_data": [int(cfg.get("elementsize", element_size))]})
        elif name == "numcodecs.zlib":
            out.append({"id": 1, "name": "deflate", "client_data": [int(cfg.get("level", 6))]})
        elif name == "gzip":
            out.append({"id": 0, "name": "gzip", "client_data": [int(cfg.get("level", 5))]})
        elif name == "numcodecs.fletcher32":
            out.append({"id": 3, "name": "fletcher32", "client_data": []})
        elif name == "numcodecs.bz2":
            out.append({"id": 307, "name": "bz2", "client_data": [int(cfg.get("level", 5))]})
        elif name == "zstd":
            out.append({"id": 32015, "name": "zstd", "client_data": [int(cfg.get("level", 3))]})
        elif name == "numcodecs.lz4":
            out.append({"id": 32004, "name": "lz4", "client_data": [int(cfg.get("acceleration", 1))]})
        elif name == "blosc":
            out.append({"id": 32001, "name": "blosc", "client_data": []})
        else:
            out.append({"id": 0, "name": name, "client_data": []})
    return out


def _apply_hdf5_filter_decode(
    data: bytes,
    filt: Mapping[str, Any],
    element_size: int,
) -> bytes:
    fid = int(filt.get("id", 0))
    name = str(filt.get("name") or "").strip().lower()
    cd = [int(x) for x in (filt.get("client_data") or ())]
    if fid == 1 or name in ("deflate", "zlib"):
        return zlib.decompress(data)
    if name == "gzip":
        return gzip.decompress(data)
    if fid == 2 or name == "shuffle":
        elem = cd[0] if cd and cd[0] > 0 else max(1, element_size)
        return _unshuffle_bytes(data, elem)
    if fid == 3 or name == "fletcher32":
        if len(data) < 4:
            raise ValueError("chunk payload too short for Fletcher-32 checksum")
        payload = data[:-4]
        stored = int.from_bytes(data[-4:], "little")
        computed = _fletcher32_checksum(payload)
        legacy = ((computed & 0x00FF00FF) << 8) | ((computed & 0xFF00FF00) >> 8)
        if stored != computed and stored != legacy:
            raise ValueError(
                f"Fletcher-32 checksum mismatch on filtered chunk: stored=0x{stored:08x}, computed=0x{computed:08x}"
            )
        return payload
    if fid == 307 or name == "bz2":
        return bz2.decompress(data)
    if fid == 32015 or name == "zstd":
        import numcodecs  # type: ignore[import-not-found,unused-ignore]

        return bytes(numcodecs.Zstd().decode(data))
    if fid == 32004 or name == "lz4":
        return _decode_hdf5_lz4(data)
    if fid == 32001 or name == "blosc":
        import numcodecs  # type: ignore[import-not-found,unused-ignore]

        return bytes(numcodecs.Blosc().decode(data))
    raise ValueError(f"Unsupported HDF5 filter id={fid} ({name!r}) during filter_mask normalization")


def _decode_hdf5_lz4(data: bytes) -> bytes:
    """Decode HDF5 ``H5Z-lz4`` (filter ID 32004) big-endian framed block stream."""
    if len(data) < 8:
        raise ValueError("HDF5 LZ4 payload too short for 8-byte header")
    orig_size = int.from_bytes(data[:8], "big")
    max_expansion = max(len(data) * 256, 64 * 1024)
    if orig_size > max_expansion:
        raise ValueError(
            f"HDF5 LZ4 declared output size {orig_size} exceeds safe bound {max_expansion}"
        )
    out = bytearray()
    pos = 8
    lz4_codec: Any = None
    while pos < len(data) and len(out) < orig_size:
        if pos + 8 > len(data):
            raise ValueError("HDF5 LZ4 truncated block header")
        orig_block_size = int.from_bytes(data[pos : pos + 4], "big")
        comp_size = int.from_bytes(data[pos + 4 : pos + 8], "big")
        pos += 8
        if orig_block_size == 0 and comp_size == 0:
            raise ValueError("HDF5 LZ4 empty block makes no progress")
        if len(out) + orig_block_size > orig_size:
            raise ValueError("HDF5 LZ4 block output exceeds declared size")
        if pos + comp_size > len(data):
            raise ValueError("HDF5 LZ4 truncated block payload")
        block = data[pos : pos + comp_size]
        pos += comp_size
        if comp_size == orig_block_size:
            out.extend(block)
        else:
            if lz4_codec is None:
                import numcodecs  # type: ignore[import-not-found,unused-ignore]

                lz4_codec = numcodecs.LZ4()
            decoded = bytes(lz4_codec.decode(orig_block_size.to_bytes(4, "little") + block))
            if len(decoded) != orig_block_size:
                raise ValueError(
                    f"HDF5 LZ4 block decoded {len(decoded)} bytes, expected {orig_block_size}"
                )
            out.extend(decoded)
    if len(out) != orig_size:
        raise ValueError(f"HDF5 LZ4 decoded {len(out)} bytes, header declares {orig_size}")
    return bytes(out)


def _read_and_normalize_filtered_chunk(
    readers: dict[str, _SyncRangeReader],
    reader_key: str,
    *,
    source: Any,
    obj_path: str | None,
    offset: int,
    length: int,
    filter_mask: int,
    filters: Sequence[Mapping[str, Any]],
    codecs: Sequence[Mapping[str, Any]],
    element_size: int,
    config: Any,
    storage_options: Mapping[str, Any] | None,
) -> bytes:
    reader = readers.get(reader_key)
    if reader is None:
        reader = _SyncRangeReader(
            source,
            obj_path=obj_path,
            config=config,
            storage_options=storage_options,
        )
        readers[reader_key] = reader
    raw_chunk = reader.read_range(offset, length)
    return _normalize_filtered_chunk_bytes(
        raw_chunk,
        filter_mask=filter_mask,
        filters=filters,
        codecs=codecs,
        element_size=element_size,
    )


def _apply_zarr_v3_codec_encode(
    data: bytes,
    codec: Mapping[str, Any],
    element_size: int,
) -> bytes:
    name = str(codec.get("name", ""))
    cfg = codec.get("configuration") or {}
    if name == "bytes":
        return data
    if name == "numcodecs.shuffle":
        elem = int(cfg.get("elementsize") or max(1, element_size))
        return _shuffle_bytes(data, elem)
    if name == "numcodecs.zlib":
        return zlib.compress(data, int(cfg.get("level", 6)))
    if name == "gzip":
        return gzip.compress(data, compresslevel=int(cfg.get("level", 5)))
    if name == "numcodecs.fletcher32":
        return data + _fletcher32_checksum(data).to_bytes(4, "little")
    if name == "numcodecs.bz2":
        return bz2.compress(data, compresslevel=int(cfg.get("level", 5)))
    if name == "zstd":
        import numcodecs  # type: ignore[import-not-found,unused-ignore]

        return bytes(numcodecs.Zstd(level=int(cfg.get("level", 3))).encode(data))
    if name == "numcodecs.lz4":
        import numcodecs  # type: ignore[import-not-found,unused-ignore]

        return bytes(numcodecs.LZ4(acceleration=int(cfg.get("acceleration", 1))).encode(data))
    if name == "blosc":
        import numcodecs  # type: ignore[import-not-found,unused-ignore]

        sh_map = {"noshuffle": 0, "shuffle": 1, "bitshuffle": 2}
        sh = sh_map.get(str(cfg.get("shuffle", "shuffle")), 1)
        return bytes(
            numcodecs.Blosc(
                cname=str(cfg.get("cname", "blosclz")),
                clevel=int(cfg.get("clevel", 5)),
                shuffle=sh,
                blocksize=int(cfg.get("blocksize", 0)),
            ).encode(data)
        )
    raise ValueError(f"Unsupported Zarr v3 codec {name!r} during filter_mask normalization")


def _normalize_filtered_chunk_bytes(
    raw: bytes,
    *,
    filter_mask: int,
    filters: Sequence[Mapping[str, Any]],
    codecs: Sequence[Mapping[str, Any]],
    element_size: int,
) -> bytes:
    """Normalize an HDF5 chunk with ``filter_mask != 0`` to match the array's Zarr v3 codecs."""
    if filter_mask == 0:
        return raw
    eff_filters = list(filters) if filters else _filters_from_zarr_v3_codecs(codecs, element_size)
    buf = raw
    for idx in range(len(eff_filters) - 1, -1, -1):
        if (filter_mask >> idx) & 1:
            continue
        buf = _apply_hdf5_filter_decode(buf, eff_filters[idx], element_size)
    for codec in codecs:
        if str(codec.get("name", "")) == "bytes":
            continue
        buf = _apply_zarr_v3_codec_encode(buf, codec, element_size)
    return buf


def _inline_data_uri(payload: bytes) -> str:
    return "data:application/octet-stream;base64," + base64.b64encode(payload).decode("ascii")


def _build_zarr_v3_metadata_map(
    spec: Mapping[str, Any],
    *,
    group_prefix: str | None = None,
) -> tuple[dict[str, bytes], dict[str, dict[str, Any]]]:
    """Serialize Zarr v3 ``zarr.json`` group/array metadata and chunk routing table."""
    meta_files: dict[str, bytes] = {}
    chunk_table: dict[str, dict[str, Any]] = {}
    prefix = f"{group_prefix.strip('/')}/" if group_prefix else ""

    group_attrs_map: Mapping[str, Mapping[str, Any]] = spec.get("group_attributes") or {"": {}}
    known_groups: set[str] = {prefix.rstrip("/")} if prefix else {""}
    for gpath in group_attrs_map:
        full_g = f"{prefix}{gpath.strip('/')}".strip("/")
        known_groups.add(full_g)
    for var_name in spec["arrays"]:
        full_var = f"{prefix}{var_name.lstrip('/')}"
        parts = full_var.split("/")
        for depth in range(1, len(parts)):
            known_groups.add("/".join(parts[:depth]))

    for gpath in sorted(known_groups):
        if prefix and gpath == prefix.rstrip("/"):
            rel_g = ""
        elif prefix and gpath.startswith(prefix):
            rel_g = gpath[len(prefix) :]
        else:
            rel_g = gpath
        attrs = dict(group_attrs_map.get(rel_g, {}))
        key = f"{gpath}/zarr.json" if gpath else "zarr.json"
        meta_files[key] = json.dumps(
            {"zarr_format": 3, "node_type": "group", "attributes": attrs}
        ).encode("utf-8")

    for var_name, arr in spec["arrays"].items():
        full_var = f"{prefix}{var_name.lstrip('/')}"
        v3_dtype, v3_fill = _zarr_v3_dtype_and_fill(arr)
        attrs = {k: v for k, v in (arr.get("attributes") or {}).items() if k != "_FillValue"}
        shape = [int(d) for d in arr["shape"]]
        # Zarr v3 regular chunk_grid requires strictly positive chunk_shape >= 1 on every axis.
        chunk_shape = [max(1, int(c)) for c in arr["chunk_shape"]] if shape else []
        expected_chunk_elems = 1
        for c in chunk_shape:
            expected_chunk_elems *= max(c, 1)
        expected_chunk_bytes = expected_chunk_elems * int(arr.get("element_size") or 1)
        codecs = list(arr["codecs"])
        is_uncompressed = len(codecs) == 1 and codecs[0].get("name") == "bytes"

        zarr_meta: dict[str, Any] = {
            "zarr_format": 3,
            "node_type": "array",
            "shape": shape,
            "data_type": v3_dtype,
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": chunk_shape}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": v3_fill,
            "codecs": codecs,
            "attributes": attrs,
            "storage_transformers": [],
        }
        dim_names = arr.get("dimension_names")
        if dim_names:
            zarr_meta["dimension_names"] = list(dim_names)
        meta_files[f"{full_var}/zarr.json"] = json.dumps(zarr_meta).encode("utf-8")

        inline_data = arr.get("inline_data")
        if inline_data is not None:
            if 0 in shape:
                continue
            chunk_key = (
                f"{full_var}/c" if not shape else f"{full_var}/c/{'/'.join('0' for _ in shape)}"
            )
            chunk_table[chunk_key] = {
                "inline_data": bytes(inline_data),
                "expected_bytes": expected_chunk_bytes,
                "is_uncompressed": is_uncompressed,
                "filter_mask": 0,
            }
            continue

        for coord_key, span in arr["entries"].items():
            chunk_key = (
                f"{full_var}/c"
                if not coord_key
                else f"{full_var}/c/{'/'.join(str(int(c)) for c in coord_key)}"
            )
            fmask = int(span.get("filter_mask", 0))
            entry_rec: dict[str, Any] = {
                "path": span["path"],
                "offset": int(span["offset"]),
                "length": int(span["length"]),
                "filter_mask": fmask,
                "expected_bytes": expected_chunk_bytes,
                "is_uncompressed": is_uncompressed,
                "var_name": full_var,
            }
            if fmask != 0:
                entry_rec["filters"] = list(arr.get("filters") or ())
                entry_rec["codecs"] = codecs
                entry_rec["element_size"] = int(arr.get("element_size") or 1)
            chunk_table[chunk_key] = entry_rec

    return meta_files, chunk_table


class _SyncRangeReader:
    """Thread-safe byte-range reader covering local files, HTTP(S), and object stores."""

    def __init__(
        self,
        source: Any,
        *,
        obj_path: str | None = None,
        config: Any = None,
        storage_options: Mapping[str, Any] | None = None,
    ) -> None:
        self._source = source
        self._obj_path = obj_path
        self._config = config
        self._storage_options = storage_options
        self._lock = threading.Lock()
        self._local_fd: int | None = None
        self._urllib_src: Any = None
        self._backend: str | None = None
        self._store_obj: Any = None
        self._store_path: str = ""
        self._closed = False
        self._init_backend()

    def _init_backend(self) -> None:
        from .remote import (
            RemoteRangeConfig,
            _is_fsspec_fs,
            _is_obstore_sync,
            _resolve_remote_url_backend,
            is_range_reader_obj,
            is_remote_url,
        )

        src = self._source
        if isinstance(src, str) and is_remote_url(src):
            cfg = self._config or RemoteRangeConfig()
            backend, store_obj, obj_path = _resolve_remote_url_backend(
                src, cfg, self._storage_options
            )
            self._backend = backend
            if backend == "urllib":
                self._urllib_src = store_obj
            else:
                self._store_obj = store_obj
                self._store_path = obj_path
            return

        if _is_obstore_sync(src):
            self._backend = "obstore"
            self._store_obj = src
            self._store_path = "" if self._obj_path is None else self._obj_path
            return

        if _is_fsspec_fs(src):
            if self._obj_path is None:
                raise ValueError("path is required when passing an fsspec filesystem object")
            self._backend = "fsspec"
            self._store_obj = src
            self._store_path = self._obj_path
            return

        if is_range_reader_obj(src):
            self._backend = "callable"
            self._store_obj = src
            return

        local_path = _file_uri_to_local_path(str(src)) if str(src).startswith("file://") else str(src)
        self._backend = "local"
        self._store_path = local_path

    def read_range(self, offset: int, length: int) -> bytes:
        with self._lock:
            if self._closed:
                raise ValueError("I/O operation on closed manifest range reader")
            if length == 0:
                return b""
            if self._backend == "local" and hasattr(os, "pread"):
                if self._local_fd is None:
                    self._local_fd = os.open(self._store_path, os.O_RDONLY)
                fd = self._local_fd
            else:
                fd = None
        if length == 0:
            return b""
        if self._backend == "local":
            if fd is not None:
                chunks: list[bytes] = []
                remaining = length
                cur = offset
                while remaining > 0:
                    part = os.pread(fd, remaining, cur)
                    if not part:
                        raise EOFError(
                            f"short local read at {self._store_path!r} offset={cur} remaining={remaining}"
                        )
                    chunks.append(part)
                    cur += len(part)
                    remaining -= len(part)
                return b"".join(chunks)
            with self._lock:
                if self._closed:
                    raise ValueError("I/O operation on closed manifest range reader")
                with open(self._store_path, "rb") as fh:
                    fh.seek(offset)
                    raw = fh.read(length)
            if len(raw) != length:
                raise EOFError(f"short local read at {self._store_path!r}: {len(raw)} != {length}")
            return raw

        if self._backend == "urllib":
            return self._urllib_src.read_range(offset, length)

        if self._backend == "obstore":
            from .remote import _obstore_sync_read_range

            return _obstore_sync_read_range(self._store_obj, self._store_path, offset, length)

        if self._backend == "fsspec":
            from .remote import _fsspec_sync_read_range

            return _fsspec_sync_read_range(self._store_obj, self._store_path, offset, length)

        if self._backend == "callable":
            from .remote import _validate_exact_length

            return _validate_exact_length(self._store_obj.read_range(offset, length), offset, length)

        raise RuntimeError(f"uninitialized range backend {self._backend!r}")

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._local_fd is not None:
                try:
                    os.close(self._local_fd)
                finally:
                    self._local_fd = None
            if self._urllib_src is not None:
                try:
                    self._urllib_src.close()
                finally:
                    self._urllib_src = None


def _apply_zarr_byte_range(data: bytes, byte_range: Any) -> bytes:
    if byte_range is None:
        return data
    if hasattr(byte_range, "start") and hasattr(byte_range, "end"):
        start = 0 if byte_range.start is None else int(byte_range.start)
        end = len(data) if byte_range.end is None else int(byte_range.end)
        return data[start:end]
    if hasattr(byte_range, "offset"):
        return data[int(byte_range.offset) :]
    if hasattr(byte_range, "suffix"):
        suf = int(byte_range.suffix)
        return data[-suf:] if suf > 0 else b""
    return data


def _build_zarr_store_class() -> type[Any]:
    from zarr.abc.store import Store  # type: ignore[import-not-found,unused-ignore]

    class NetcdfRustZarrManifestStore(Store):
        """Read-only Zarr v3 ``Store`` serving NetCDF-3/4 byte ranges without copying payload."""

        def __init__(
            self,
            spec: dict[str, Any],
            *,
            config: Any = None,
            storage_options: Mapping[str, Any] | None = None,
        ) -> None:
            super().__init__(read_only=True)
            self._spec = spec
            self._meta_files, self._chunk_table = _build_zarr_v3_metadata_map(spec)
            self._all_keys = tuple(sorted(set(self._meta_files) | set(self._chunk_table)))
            self._readers: dict[str, _SyncRangeReader] = {}
            for src_rec in spec["sources"]:
                label = str(src_rec["label"])
                if label not in self._readers:
                    self._readers[label] = _SyncRangeReader(
                        src_rec["source"],
                        obj_path=src_rec.get("obj_path"),
                        config=config,
                        storage_options=storage_options,
                    )

        @property
        def manifest_spec(self) -> dict[str, Any]:
            return self._spec

        def filter_descriptors(self, var_name: str) -> list[dict[str, Any]]:
            arr = self._spec["arrays"][var_name]
            return [dict(f) for f in arr.get("filters") or ()]

        def byte_ranges(self, var_name: str | None = None) -> dict[str, list[dict[str, Any]]]:
            names = [var_name] if var_name is not None else list(self._spec["arrays"])
            out: dict[str, list[dict[str, Any]]] = {}
            for name in names:
                arr = self._spec["arrays"][name]
                out[name] = [
                    {"coords": coord, **span} for coord, span in arr["entries"].items()
                ]
            return out

        def __eq__(self, other: object) -> bool:
            return (
                isinstance(other, NetcdfRustZarrManifestStore)
                and self._meta_files == other._meta_files
                and self._chunk_table == other._chunk_table
            )

        @property
        def supports_writes(self) -> bool:
            return False

        @property
        def supports_deletes(self) -> bool:
            return False

        @property
        def supports_partial_writes(self) -> bool:
            return False

        @property
        def supports_listing(self) -> bool:
            return True

        @property
        def supports_consolidated_metadata(self) -> bool:
            return False

        def _fetch_chunk_bytes(self, entry: Mapping[str, Any]) -> bytes:
            inline_data = entry.get("inline_data")
            if inline_data is not None:
                raw = bytes(inline_data)
            else:
                reader = self._readers[str(entry["path"])]
                raw = reader.read_range(int(entry["offset"]), int(entry["length"]))
                fmask = int(entry.get("filter_mask", 0))
                if fmask != 0:
                    raw = _normalize_filtered_chunk_bytes(
                        raw,
                        filter_mask=fmask,
                        filters=entry.get("filters") or (),
                        codecs=entry.get("codecs") or (),
                        element_size=int(entry.get("element_size") or 1),
                    )
            expected_bytes = int(entry.get("expected_bytes") or 0)
            if entry.get("is_uncompressed") and expected_bytes > len(raw):
                raw = raw.ljust(expected_bytes, b"\x00")
            return raw

        async def get(
            self,
            key: str,
            prototype: Any,
            byte_range: Any = None,
        ) -> Any:
            norm = key.lstrip("/")
            meta = self._meta_files.get(norm)
            if meta is not None:
                return prototype.buffer.from_bytes(_apply_zarr_byte_range(meta, byte_range))
            entry = self._chunk_table.get(norm)
            if entry is None:
                return None
            raw = await asyncio.to_thread(self._fetch_chunk_bytes, entry)
            return prototype.buffer.from_bytes(_apply_zarr_byte_range(raw, byte_range))

        async def get_partial_values(
            self,
            prototype: Any,
            key_ranges: Iterable[tuple[str, Any]],
        ) -> list[Any]:
            tasks = [self.get(key, prototype, byte_range) for key, byte_range in key_ranges]
            return list(await asyncio.gather(*tasks))

        async def exists(self, key: str) -> bool:
            norm = key.lstrip("/")
            return norm in self._meta_files or norm in self._chunk_table

        async def set(self, key: str, value: Any) -> None:
            raise NotImplementedError("NetcdfRustZarrManifestStore is read-only")

        async def delete(self, key: str) -> None:
            raise NotImplementedError("NetcdfRustZarrManifestStore is read-only")

        async def list(self) -> AsyncIterator[str]:
            for key in self._all_keys:
                yield key

        async def list_prefix(self, prefix: str) -> AsyncIterator[str]:
            norm = prefix.lstrip("/")
            for key in self._all_keys:
                if key.startswith(norm):
                    yield key

        async def list_dir(self, prefix: str) -> AsyncIterator[str]:
            norm = prefix.strip("/")
            seen: set[str] = set()
            prefix_slash = f"{norm}/" if norm else ""
            for key in self._all_keys:
                if prefix_slash and not key.startswith(prefix_slash):
                    continue
                rem = key[len(prefix_slash) :] if prefix_slash else key
                if not rem:
                    continue
                head = rem.split("/", 1)[0]
                if head not in seen:
                    seen.add(head)
                    yield head

        def close(self) -> None:
            for reader in self._readers.values():
                reader.close()

        def __enter__(self) -> NetcdfRustZarrManifestStore:
            return self

        def __exit__(self, *args: object) -> None:
            self.close()

    return NetcdfRustZarrManifestStore


def to_zarr_manifest_store(
    source: Any,
    *,
    variables: Iterable[str] | None = None,
    path: str | Sequence[str] | None = None,
    group_layout: str = "auto",
    include_attrs: bool = True,
    parallel: bool = True,
    max_open_files: int | None = None,
    num_threads: int | None = None,
    virtual_chunk_bytes: int | None = None,
    max_entries: int | None = None,
    config: Any = None,
    storage_options: Mapping[str, Any] | None = None,
    as_virtualizarr: bool = False,
    registry: Any = None,
) -> Any:
    """Build a Zarr v3 virtual ``ManifestStore`` (or VirtualiZarr store) with zero payload copy.

    Supports local NetCDF-3/CDF-5 and NetCDF-4/HDF5 files, globs, HTTP/HTTPS
    Range URLs, and S3/GCS/Azure stores via ``obstore`` or ``fsspec``.
    """
    if as_virtualizarr:
        parser = NetcdfRustVirtualiZarrParser(
            variables=variables,
            max_open_files=max_open_files,
            virtual_chunk_bytes=virtual_chunk_bytes,
            max_entries=max_entries,
            include_attrs=include_attrs,
            config=config,
            storage_options=storage_options,
        )
        return parser(source, registry=registry)

    try:
        import zarr  # type: ignore[import-not-found,unused-ignore]  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "zarr>=3.0 is required for `to_zarr_manifest_store`; "
            "install with `pip install netcdf-rust[virtualizarr]` or `pip install 'zarr>=3.0'`"
        ) from exc

    spec = build_zarr_v3_manifest_spec(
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
    )
    store_cls = _build_zarr_store_class()
    return store_cls(spec, config=config, storage_options=storage_options)


def validate_icechunk_codecs(codecs: Sequence[dict[str, Any]], var_name: str = "") -> None:
    """Validate that a Zarr v3 codec pipeline is supported by Icechunk ingestion."""
    for codec in codecs:
        name = str(codec.get("name", ""))
        if name not in _SUPPORTED_ICECHUNK_CODECS:
            raise ValueError(
                f"Codec {name!r} on variable {var_name!r} is not supported for Icechunk ingestion"
            )


def _require_icechunk() -> Any:
    try:
        import icechunk  # type: ignore[import-not-found,unused-ignore]
    except ImportError as exc:
        raise ImportError(
            "icechunk is required for `commit_to_icechunk`; install with `pip install icechunk`"
        ) from exc
    return icechunk


def _open_icechunk_repository(
    icechunk_mod: Any,
    target: str | os.PathLike[str],
    *,
    sources: Sequence[Mapping[str, Any]],
    virtual_chunk_containers: Mapping[str, Any] | None = None,
) -> Any:
    raw = os.fspath(target)
    if raw == ":memory:" or raw == "memory":
        storage = icechunk_mod.in_memory_storage()
    elif raw.startswith("s3://"):
        bucket, _, prefix = raw[5:].partition("/")
        storage = icechunk_mod.s3_storage(bucket=bucket, prefix=prefix)
    elif raw.startswith(("gs://", "gcs://")):
        rest = raw.split("://", 1)[1]
        bucket, _, prefix = rest.partition("/")
        storage = icechunk_mod.gcs_storage(bucket=bucket, prefix=prefix)
    elif raw.startswith(("az://", "abfs://", "abfss://")):
        rest = raw.split("://", 1)[1]
        container, _, prefix = rest.partition("/")
        storage = icechunk_mod.azure_storage(container=container, prefix=prefix)
    else:
        storage = icechunk_mod.local_filesystem_storage(raw)

    config = icechunk_mod.RepositoryConfig.default() if hasattr(icechunk_mod, "RepositoryConfig") else None
    if config is not None and hasattr(icechunk_mod, "VirtualChunkContainer"):
        if virtual_chunk_containers:
            for _prefix, container in virtual_chunk_containers.items():
                config.set_virtual_chunk_container(container)
        else:
            seen_prefixes: set[str] = set()
            for src_rec in sources:
                uri = str(src_rec.get("uri") or "")
                if uri.startswith("file://") and hasattr(icechunk_mod, "local_filesystem_store"):
                    if "file:///" not in seen_prefixes:
                        seen_prefixes.add("file:///")
                        config.set_virtual_chunk_container(
                            icechunk_mod.VirtualChunkContainer(
                                "file:///", icechunk_mod.local_filesystem_store("/")
                            )
                        )
                elif uri.startswith(("http://", "https://")) and hasattr(icechunk_mod, "http_store"):
                    parsed = urllib.parse.urlsplit(uri)
                    origin = f"{parsed.scheme}://{parsed.netloc}/"
                    if origin not in seen_prefixes:
                        seen_prefixes.add(origin)
                        config.set_virtual_chunk_container(
                            icechunk_mod.VirtualChunkContainer(origin, icechunk_mod.http_store())
                        )
                elif uri.startswith("s3://") and hasattr(icechunk_mod, "s3_store"):
                    bucket = uri[5:].split("/", 1)[0]
                    origin = f"s3://{bucket}/"
                    if origin not in seen_prefixes:
                        seen_prefixes.add(origin)
                        config.set_virtual_chunk_container(
                            icechunk_mod.VirtualChunkContainer(origin, icechunk_mod.s3_store())
                        )
                elif uri.startswith(("gs://", "gcs://")) and hasattr(icechunk_mod, "gcs_store"):
                    scheme, rest = uri.split("://", 1)
                    bucket = rest.split("/", 1)[0]
                    origin = f"{scheme}://{bucket}/"
                    if origin not in seen_prefixes:
                        seen_prefixes.add(origin)
                        config.set_virtual_chunk_container(
                            icechunk_mod.VirtualChunkContainer(origin, icechunk_mod.gcs_store())
                        )
                elif uri.startswith(("az://", "abfs://", "abfss://")) and hasattr(
                    icechunk_mod, "azure_store"
                ):
                    scheme, rest = uri.split("://", 1)
                    container = rest.split("/", 1)[0]
                    origin = f"{scheme}://{container}/"
                    if origin not in seen_prefixes:
                        seen_prefixes.add(origin)
                        config.set_virtual_chunk_container(
                            icechunk_mod.VirtualChunkContainer(origin, icechunk_mod.azure_store())
                        )
    if config is not None:
        return icechunk_mod.Repository.open_or_create(storage=storage, config=config)
    return icechunk_mod.Repository.open_or_create(storage=storage)


def _write_spec_to_icechunk_session(
    icechunk_mod: Any,
    session: Any,
    spec: Mapping[str, Any],
    *,
    group: str | None = None,
    config: Any = None,
    storage_options: Mapping[str, Any] | None = None,
) -> None:
    store = session.store
    for var_name, arr in spec["arrays"].items():
        validate_icechunk_codecs(arr["codecs"], str(var_name))

    meta_files, chunk_table = _build_zarr_v3_metadata_map(spec, group_prefix=group)
    for key, payload in meta_files.items():
        store.set(key, payload)

    src_by_label = {str(s["label"]): s for s in spec.get("sources") or ()}
    uri_by_label = {lbl: str(s["uri"]) for lbl, s in src_by_label.items()}
    virtual_specs: list[Any] = []
    has_spec_cls = hasattr(icechunk_mod, "VirtualChunkSpec")
    has_batch_set = hasattr(store, "set_virtual_refs")
    readers: dict[str, _SyncRangeReader] = {}

    try:
        for chunk_key, entry in chunk_table.items():
            inline_data = entry.get("inline_data")
            if inline_data is not None:
                store.set(chunk_key, inline_data)
                continue
            fmask = int(entry.get("filter_mask", 0))
            if fmask != 0:
                label = str(entry["path"])
                src_rec = src_by_label.get(label)
                normalized = _read_and_normalize_filtered_chunk(
                    readers,
                    label,
                    source=src_rec["source"] if src_rec is not None else label,
                    obj_path=src_rec.get("obj_path") if src_rec is not None else None,
                    offset=int(entry["offset"]),
                    length=int(entry["length"]),
                    filter_mask=fmask,
                    filters=entry.get("filters") or (),
                    codecs=entry.get("codecs") or (),
                    element_size=int(entry.get("element_size") or 1),
                    config=config,
                    storage_options=storage_options,
                )
                store.set(chunk_key, normalized)
                continue
            location = uri_by_label.get(str(entry["path"]), _to_file_or_remote_uri(str(entry["path"])))
            offset = int(entry["offset"])
            length = int(entry["length"])
            if has_batch_set and has_spec_cls:
                virtual_specs.append(
                    icechunk_mod.VirtualChunkSpec(
                        index=chunk_key,
                        location=location,
                        offset=offset,
                        length=length,
                    )
                )
            elif hasattr(store, "set_virtual_ref"):
                store.set_virtual_ref(chunk_key, location, offset=offset, length=length)
            else:
                raise AttributeError(
                    "Icechunk session store exposes neither `set_virtual_ref` nor `set_virtual_refs`"
                )
    finally:
        for reader in readers.values():
            reader.close()

    if virtual_specs:
        store.set_virtual_refs(virtual_specs)


def _codec_to_spec_dict(codec: Any) -> dict[str, Any]:
    if isinstance(codec, Mapping):
        return dict(codec)
    to_dict = getattr(codec, "to_dict", None)
    if callable(to_dict):
        res = to_dict()
        if isinstance(res, Mapping) and "name" in res:
            return dict(res)
    for attr in ("codec_name", "name"):
        val = getattr(codec, attr, None)
        if isinstance(val, str) and val:
            return {"name": val}
    return {"name": str(codec)}


def commit_to_icechunk(
    source: Any,
    repo_or_session: Any,
    *,
    branch: str = "main",
    message: str = "ingest via netcdf-rust",
    group: str | None = None,
    variables: Iterable[str] | None = None,
    path: str | Sequence[str] | None = None,
    include_attrs: bool = True,
    virtual_chunk_bytes: int | None = None,
    max_entries: int | None = None,
    config: Any = None,
    storage_options: Mapping[str, Any] | None = None,
    virtual_chunk_containers: Mapping[str, Any] | None = None,
) -> Any:
    """Validate codec compatibility and commit a virtual dataset or NetCDF manifest to Icechunk."""
    if hasattr(source, "vz") and hasattr(source.vz, "to_icechunk"):
        for vname, var in getattr(source, "variables", {}).items():
            data = getattr(var, "data", None)
            meta = getattr(data, "metadata", None)
            codecs = getattr(meta, "codecs", None)
            if codecs:
                codec_dicts = [_codec_to_spec_dict(c) for c in codecs]
                validate_icechunk_codecs(codec_dicts, str(vname))

        session = (
            repo_or_session.writable_session(branch)
            if hasattr(repo_or_session, "writable_session")
            else repo_or_session
        )
        if group is not None:
            source.vz.to_icechunk(session.store, group=group)
        else:
            source.vz.to_icechunk(session.store)
        return session.commit(message)

    icechunk_mod = _require_icechunk()
    if isinstance(source, Mapping) and "arrays" in source and "sources" in source:
        spec = dict(source)
    elif hasattr(source, "manifest_spec") and isinstance(source.manifest_spec, Mapping):
        spec = dict(source.manifest_spec)
    else:
        spec = build_zarr_v3_manifest_spec(
            source,
            variables=variables,
            path=path,
            group_layout="auto",
            include_attrs=include_attrs,
            virtual_chunk_bytes=virtual_chunk_bytes,
            max_entries=max_entries,
            config=config,
            storage_options=storage_options,
        )

    if isinstance(repo_or_session, (str, os.PathLike)):
        repo = _open_icechunk_repository(
            icechunk_mod,
            repo_or_session,
            sources=spec.get("sources") or (),
            virtual_chunk_containers=virtual_chunk_containers,
        )
        session = repo.writable_session(branch)
    elif hasattr(repo_or_session, "writable_session"):
        session = repo_or_session.writable_session(branch)
    else:
        session = repo_or_session

    _write_spec_to_icechunk_session(
        icechunk_mod,
        session,
        spec,
        group=group,
        config=config,
        storage_options=storage_options,
    )
    return session.commit(message)


__all__ = [
    "NetcdfRustVirtualiZarrParser",
    "build_zarr_v3_codecs",
    "build_zarr_v3_manifest_spec",
    "commit_to_icechunk",
    "scan_manifests_parallel",
    "to_zarr_manifest_store",
    "validate_icechunk_codecs",
]
