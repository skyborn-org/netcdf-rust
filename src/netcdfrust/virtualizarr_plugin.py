"""Native VirtualiZarr v2 ``ManifestStore`` parser plugin and Icechunk writer.

Optional dependencies (``virtualizarr``, ``zarr``, ``icechunk``, ``obstore``)
are imported lazily so ``import netcdfrust`` remains lightweight.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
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
    "S1": "bytes1",
}

_MULTI_BYTE_DTYPES = frozenset({"i2", "u2", "i4", "u4", "i8", "u8", "f4", "f8"})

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
    ) -> None:
        self._variables = list(variables) if variables is not None else None
        self._max_open_files = max_open_files
        self._virtual_chunk_bytes = virtual_chunk_bytes
        self._max_entries = max_entries

    def extract_manifest_spec(self, url: str | os.PathLike[str]) -> dict[str, Any]:
        """Build a pure-Python Zarr v3 manifest specification dict (zero payload reads)."""
        path = os.fspath(url)
        scanned = scan_manifests_parallel(
            [path],
            variables=self._variables,
            max_open_files=self._max_open_files,
            virtual_chunk_bytes=self._virtual_chunk_bytes,
            max_entries=self._max_entries,
        )
        per_var = scanned.get(path, {})
        arrays: dict[str, dict[str, Any]] = {}
        for var_name, m in per_var.items():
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
            codecs = build_zarr_v3_codecs(m)
            entries: dict[tuple[int, ...], dict[str, Any]] = {}
            coords = m["chunk_coords"]
            offsets = m["offsets"]
            lengths = m["lengths"]
            for i in range(int(m["chunk_count"])):
                key = tuple(int(c) for c in coords[i])
                entries[key] = {
                    "path": path,
                    "offset": int(offsets[i]),
                    "length": int(lengths[i]),
                }
            arrays[var_name] = {
                "shape": shape,
                "chunk_shape": chunk_shape,
                "chunk_grid_shape": grid_shape,
                "data_type": _ZARR_V3_DTYPES[dtype_tag],
                "fill_value": _decode_fill_value_v3(m),
                "codecs": codecs,
                "dimension_names": [str(d) for d in m.get("dimensions", ())],
                "entries": entries,
                "inline_data": m.get("inline_data"),
                "layout": m.get("layout"),
                "byte_order": m.get("byte_order"),
            }
        return {"path": path, "arrays": arrays}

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
                "install with `pip install virtualizarr` or call `extract_manifest_spec()` / `to_kerchunk_refs()`"
            ) from exc

        import numpy as np  # noqa: TID251

        spec = self.extract_manifest_spec(url)
        uri = spec["path"]
        if not uri.startswith(("file://", "http://", "https://", "s3://", "gs://", "az://")):
            uri = Path(uri).resolve().as_uri()
        manifest_arrays: dict[str, Any] = {}
        for var_name, arr in spec["arrays"].items():
            if arr.get("inline_data") is not None:
                raise NotImplementedError(
                    f"HDF5 compact inline dataset {var_name!r} is not supported in VirtualiZarr ManifestStore; "
                    "use `to_kerchunk_refs()` for base64 inline refs"
                )
            grid_shape = tuple(arr["chunk_grid_shape"]) if arr["shape"] else ()
            entries_map: dict[str, dict[str, Any]] = {}
            for coord_key, span in arr["entries"].items():
                str_key = ".".join(str(c) for c in coord_key) if coord_key else "0"
                entries_map[str_key] = {
                    "path": uri,
                    "offset": span["offset"],
                    "length": span["length"],
                }
            cm = ChunkManifest(entries=entries_map, shape=grid_shape)
            meta = create_v3_array_metadata(
                shape=tuple(arr["shape"]),
                data_type=np.dtype(arr["data_type"]),
                chunk_shape=tuple(arr["chunk_shape"]),
                fill_value=arr["fill_value"],
                codecs=arr["codecs"],
                dimension_names=tuple(arr["dimension_names"]),
            )
            manifest_arrays[var_name] = ManifestArray(metadata=meta, chunkmanifest=cm)
        group = ManifestGroup(arrays=manifest_arrays)
        if registry is not None:
            return ManifestStore(group=group, registry=registry)
        return ManifestStore(group=group)


def validate_icechunk_codecs(codecs: Sequence[dict[str, Any]], var_name: str = "") -> None:
    """Validate that a Zarr v3 codec pipeline is supported by Icechunk ingestion."""
    for codec in codecs:
        name = str(codec.get("name", ""))
        if name not in _SUPPORTED_ICECHUNK_CODECS:
            raise ValueError(
                f"Codec {name!r} on variable {var_name!r} is not supported for Icechunk ingestion"
            )


def commit_to_icechunk(
    virtual_ds: Any,
    repo_or_session: Any,
    *,
    branch: str = "main",
    message: str = "ingest via netcdf-rust",
    group: str | None = None,
) -> Any:
    """Validate codec compatibility and commit a VirtualiZarr dataset to Icechunk."""
    if not hasattr(virtual_ds, "vz") or not hasattr(virtual_ds.vz, "to_icechunk"):
        raise TypeError(
            "virtual_ds must be a VirtualiZarr virtual Dataset exposing `.vz.to_icechunk(...)`"
        )
    # Inspect Zarr v3 codec metadata on virtual variables when present.
    for vname, var in getattr(virtual_ds, "variables", {}).items():
        data = getattr(var, "data", None)
        meta = getattr(data, "metadata", None)
        codecs = getattr(meta, "codecs", None)
        if codecs:
            codec_dicts = [
                c if isinstance(c, dict) else {"name": getattr(c, "name", str(c))}
                for c in codecs
            ]
            validate_icechunk_codecs(codec_dicts, str(vname))

    if hasattr(repo_or_session, "writable_session"):
        session = repo_or_session.writable_session(branch)
        if group is not None:
            virtual_ds.vz.to_icechunk(session.store, group=group)
        else:
            virtual_ds.vz.to_icechunk(session.store)
        return session.commit(message)

    if group is not None:
        virtual_ds.vz.to_icechunk(repo_or_session.store, group=group)
    else:
        virtual_ds.vz.to_icechunk(repo_or_session.store)
    return repo_or_session.commit(message)


__all__ = [
    "NetcdfRustVirtualiZarrParser",
    "build_zarr_v3_codecs",
    "commit_to_icechunk",
    "scan_manifests_parallel",
    "validate_icechunk_codecs",
]
