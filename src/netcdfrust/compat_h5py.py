"""Zero-lock pure-Rust ``h5py``-compatible adapter over ``netcdf-rust``.

Backed by ``NcFileHandle`` (lock-free, GIL-detached, free-threaded safe reads)
and ``Nc4Editor`` / ``write_nc_dataset_spec`` (pure-Rust HDF5/NetCDF-4 writes)
with zero ``libhdf5`` or C dependencies.
"""

from __future__ import annotations

import builtins
from collections.abc import Iterator, Mapping, MutableMapping, Sequence
import io
import os
import re
import threading
from typing import TYPE_CHECKING, Any, Literal, cast

if TYPE_CHECKING:
    import numpy as np  # noqa: TID251
else:
    import importlib as _importlib

    np = _importlib.import_module("numpy")

from ._netcdfrust_rs import Nc4Editor, NcFileHandle, write_nc_dataset_spec
from .compat import (
    CompoundType,
    EnumType,
    VLType,
    _attr_value_and_tag,
    _build_extra_filter_entry,
    _build_outer_index_tuple,
    _coerce_compound_value,
    _encode_udt_payload,
    _normalize_compound_field_dtype,
    _normalize_write_dtype,
    _parse_indexing_key,
    _qualify_path,
    _to_le_bytes,
    _var_attr_tuples,
)
from .dataset import (
    dtype_from_tag,
    normalize_basic_key,
    normalize_phony_dims,
    open_handle,
    read_var_slice,
)

DEFAULT_MAX_USERBLOCK_BYTES = 64 * 1024 * 1024

_BOOL_ENUM_SPEC: dict[str, Any] = {
    "kind": "enum",
    "base": "i1",
    "members": {"FALSE": 0, "TRUE": 1},
}

_FILTER_ID_TO_NAME: dict[int, str] = {
    1: "gzip",
    2: "shuffle",
    3: "fletcher32",
    4: "szip",
    307: "bzip2",
    32000: "lzf",
    32001: "blosc",
    32004: "lz4",
    32008: "bitshuffle",
    32011: "fcidecomp",
    32015: "zstd",
    32018: "fcidecomp",
    32026: "blosc2",
}

_COMPRESSION_NAME_MAP: dict[str, str] = {
    "gzip": "deflate",
    "zlib": "deflate",
    "deflate": "deflate",
    "lzf": "lzf",
    "szip": "szip",
    "bzip2": "bzip2",
    "zstd": "zstd",
    "lz4": "lz4",
    "blosc": "blosc",
    "blosc_lz4": "blosc_lz4",
    "blosc_zstd": "blosc_zstd",
    "blosc2": "blosc2",
    "blosc2_zstd": "blosc2_zstd",
    "bitshuffle": "bitshuffle",
    "bitshuffle_lz4": "bitshuffle_lz4",
    "bitshuffle_zstd": "bitshuffle_zstd",
}

_ENUM_BASE_TAG_TO_DTYPE: dict[str, Any] = {
    "Byte": np.int8,
    "UByte": np.uint8,
    "Short": np.int16,
    "UShort": np.uint16,
    "Int": np.int32,
    "UInt": np.uint32,
    "Int64": np.int64,
    "UInt64": np.uint64,
}

_VALID_FILE_MODES = frozenset({"r", "r+", "w", "w-", "x", "a"})
_VALID_DRIVERS = frozenset({None, "sec2", "stdio", "core"})
_ENUM_HEADER_RE = re.compile(r"^Enum\s*\{\s*base:\s*(\w+),\s*members:\s*\[(.*)\]\s*\}$", re.DOTALL)
_ENUM_MEMBER_RE = re.compile(
    r'NcEnumMember\s*\{\s*name:\s*"([^"]*)",\s*value:\s*[IU](?:8|16|32|64)\((-?\d+)\)\s*\}'
)


def string_dtype(
    encoding: str = "utf-8",
    length: int | None = None,
) -> np.dtype[Any]:
    """Create an ``h5py``-compatible string dtype descriptor."""
    norm_enc = encoding.strip().lower()
    if norm_enc not in {"utf-8", "utf8", "ascii"}:
        raise ValueError(f"unsupported string_dtype encoding {encoding!r}")
    if length is not None:
        if isinstance(length, bool) or int(length) <= 0:
            raise ValueError(f"string_dtype length must be a positive integer, got {length!r}")
        return np.dtype(f"S{int(length)}")
    return np.dtype(
        "O",
        metadata={"vlen": str if norm_enc in {"utf-8", "utf8"} else bytes, "encoding": norm_enc},
    )


def vlen_dtype(basetype: Any) -> np.dtype[Any]:
    """Create an ``h5py``-compatible variable-length sequence dtype descriptor."""
    return np.dtype("O", metadata={"vlen": np.dtype(basetype)})


def enum_dtype(
    values_dict: Mapping[str, int],
    basetype: Any = np.int32,
) -> np.dtype[Any]:
    """Create an ``h5py``-compatible enumerated integer dtype descriptor."""
    dt = np.dtype(basetype)
    if dt.kind not in {"i", "u"}:
        raise TypeError(f"enum_dtype basetype must be an integer dtype, got {dt!r}")
    return np.dtype(dt, metadata={"enum": {str(k): int(v) for k, v in values_dict.items()}})


def special_dtype(**kwds: Any) -> np.dtype[Any]:
    """Legacy ``h5py.special_dtype`` constructor supporting ``vlen`` and ``enum``."""
    if len(kwds) != 1:
        raise TypeError("special_dtype expects exactly one keyword argument")
    if "vlen" in kwds:
        v = kwds["vlen"]
        if v is str:
            return string_dtype("utf-8")
        if v is bytes:
            return string_dtype("ascii")
        return vlen_dtype(v)
    if "enum" in kwds:
        basetype, values = kwds["enum"]
        return enum_dtype(values, basetype=basetype)
    raise TypeError(f"unsupported special_dtype keyword(s): {tuple(kwds.keys())!r}")


def check_string_dtype(dt: np.dtype[Any]) -> Any | None:
    """Inspect whether ``dt`` is a ``string_dtype`` and return metadata if so."""
    meta = getattr(dt, "metadata", None) or {}
    vlen = meta.get("vlen")
    if vlen in {str, bytes}:
        return {"encoding": meta.get("encoding", "utf-8" if vlen is str else "ascii"), "length": None}
    if dt.kind in {"S", "U"} and dt.itemsize > 0:
        return {"encoding": "ascii" if dt.kind == "S" else "utf-8", "length": int(dt.itemsize)}
    return None


def check_vlen_dtype(dt: np.dtype[Any]) -> np.dtype[Any] | None:
    """Return the element dtype if ``dt`` is a ``vlen_dtype``."""
    meta = getattr(dt, "metadata", None) or {}
    vlen = meta.get("vlen")
    if isinstance(vlen, np.dtype):
        return vlen
    return None


def check_enum_dtype(dt: np.dtype[Any]) -> dict[str, int] | None:
    """Return the enum mapping if ``dt`` is an ``enum_dtype``."""
    meta = getattr(dt, "metadata", None) or {}
    enum_map = meta.get("enum")
    if isinstance(enum_map, Mapping):
        return {str(k): int(v) for k, v in enum_map.items()}
    return None


def check_dtype(**kwds: np.dtype[Any]) -> Any:
    """Inspect special dtype metadata matching ``h5py.check_dtype``."""
    if len(kwds) != 1:
        raise TypeError("check_dtype expects exactly one keyword argument")
    if "vlen" in kwds:
        meta = getattr(kwds["vlen"], "metadata", None) or {}
        return meta.get("vlen")
    if "enum" in kwds:
        return check_enum_dtype(kwds["enum"])
    raise TypeError(f"unsupported check_dtype keyword(s): {tuple(kwds.keys())!r}")


def is_hdf5(
    fname: str | os.PathLike[str],
    *,
    max_userblock_bytes: int = DEFAULT_MAX_USERBLOCK_BYTES,
) -> bool:
    """Return ``True`` if ``fname`` starts with an HDF5 signature (including userblocks)."""
    if isinstance(max_userblock_bytes, bool) or max_userblock_bytes < 0:
        raise ValueError(f"max_userblock_bytes must be non-negative, got {max_userblock_bytes!r}")
    path = os.fspath(fname)
    if not os.path.isfile(path):
        return False
    try:
        size = os.path.getsize(path)
        sig = b"\x89HDF\r\n\x1a\n"
        with builtins.open(path, "rb") as fh:
            off = 0
            while off == 0 or (off <= size - 8 and off <= max_userblock_bytes):
                fh.seek(off)
                if fh.read(8) == sig:
                    return True
                off = 512 if off == 0 else off * 2
    except OSError:
        return False
    return False


def _validate_userblock_size(userblock_size: int | None) -> int:
    if userblock_size is None:
        return 0
    if isinstance(userblock_size, bool) or not isinstance(userblock_size, int):
        raise TypeError(f"userblock_size must be an integer or None, got {type(userblock_size).__name__}")
    if userblock_size < 0 or (
        userblock_size != 0 and (userblock_size < 512 or (userblock_size & (userblock_size - 1)) != 0)
    ):
        raise ValueError(
            f"User block size must be 0 or a power of 2 >= 512, got {userblock_size!r}"
        )
    return int(userblock_size)


def _scan_userblock_bytes(read_at: Any, total_size: int, max_bytes: int) -> int:
    sig = b"\x89HDF\r\n\x1a\n"
    off = 0
    while off == 0 or (off <= total_size - 8 and off <= max_bytes):
        if off + 8 > total_size:
            break
        if read_at(off, 8) == sig:
            return off
        off = 512 if off == 0 else off * 2
    return 0


def _detect_hdf5_userblock_size(
    target: Any,
    *,
    max_userblock_bytes: int = DEFAULT_MAX_USERBLOCK_BYTES,
) -> int:
    if isinstance(target, (bytes, bytearray, memoryview)):
        mv = memoryview(target)
        return _scan_userblock_bytes(
            lambda off, n: bytes(mv[off : off + n]), len(mv), max_userblock_bytes
        )
    if isinstance(target, io.IOBase):
        read_fn: Any = getattr(target, "read", None)
        if not callable(read_fn):
            return 0
        saved = target.tell() if target.seekable() else 0
        try:
            target.seek(0, io.SEEK_END)
            total = target.tell()

            def _read_stream(off: int, n: int) -> bytes:
                target.seek(off)
                return bytes(read_fn(n) or b"")

            return _scan_userblock_bytes(_read_stream, total, max_userblock_bytes)
        finally:
            if target.seekable():
                target.seek(saved)
    if isinstance(target, (str, os.PathLike)):
        path = os.fspath(target)
        if not os.path.isfile(path):
            return 0
        size = os.path.getsize(path)
        with builtins.open(path, "rb") as fh:

            def _read_file(off: int, n: int) -> bytes:
                fh.seek(off)
                return fh.read(n)

            return _scan_userblock_bytes(_read_file, size, max_userblock_bytes)
    return 0


class HardLink:
    """Descriptor representing an HDF5 hard link."""

    def __init__(self, path: str | None = None) -> None:
        self.path = None if path is None else str(path)

    def __repr__(self) -> str:
        if self.path is None:
            return "<HardLink>"
        return f"<HardLink to {self.path!r}>"


class SoftLink:
    """Descriptor representing an HDF5 symbolic link."""

    def __init__(self, path: str) -> None:
        self.path = str(path)

    def __repr__(self) -> str:
        return f"<SoftLink to {self.path!r}>"


class ExternalLink:
    """Descriptor representing an HDF5 external file link."""

    def __init__(self, filename: str | os.PathLike[str], path: str) -> None:
        self.filename = os.fspath(filename)
        self.path = str(path)

    def __repr__(self) -> str:
        return f"<ExternalLink to {self.filename!r}:{self.path!r}>"


class Datatype:
    """Minimal ``h5py.Datatype`` placeholder for named datatypes."""

    def __init__(self, dtype: np.dtype[Any], name: str = "") -> None:
        self.dtype = np.dtype(dtype)
        self.name = name


def _normalize_hdf5_path(base_path: str, key: str) -> str:
    raw = str(key)
    tokens = raw.split("/") if raw.startswith("/") else (base_path.split("/") + raw.split("/"))
    parts: list[str] = []
    for tok in tokens:
        if not tok or tok == ".":
            continue
        if tok == "..":
            if parts:
                parts.pop()
            continue
        parts.append(tok)
    return "/" + "/".join(parts) if parts else "/"


def _resolve_locking_mode(locking: bool | str | None) -> str | None:
    if locking is None:
        return None
    if isinstance(locking, bool):
        return "exclusive" if locking else "none"
    norm = str(locking).strip().lower()
    if norm in {"false", "none", "off", "0"}:
        return "none"
    if norm in {"true", "on", "1", "exclusive"}:
        return "exclusive"
    if norm in {"shared", "best_effort", "best-effort"}:
        return norm.replace("-", "_")
    raise ValueError(f"unsupported locking mode {locking!r}")


def _resolve_h5_write_dtype(datatype: Any) -> tuple[Any, np.dtype[Any], str]:
    """Return ``(dtype_spec, numpy_dtype, h5_kind)`` for HDF5 dataset creation."""
    if isinstance(datatype, (CompoundType, EnumType, VLType)):
        return datatype._to_spec(), datatype.dtype, "udt"
    if datatype is str:
        return "string", np.dtype(object), "string"
    if datatype is bytes:
        return "string", np.dtype(object), "bytes_str"
    if datatype is bool:
        return dict(_BOOL_ENUM_SPEC), np.dtype(bool), "bool"

    if isinstance(datatype, np.dtype):
        meta = getattr(datatype, "metadata", None) or {}
        if "enum" in meta:
            base_tag, _ = _normalize_write_dtype(np.dtype(datatype.str))
            enum_spec = {
                "kind": "enum",
                "base": base_tag,
                "members": {str(k): int(v) for k, v in meta["enum"].items()},
            }
            return enum_spec, datatype, "enum"
        if "vlen" in meta:
            vlen_target = meta["vlen"]
            if vlen_target is str:
                return "string", np.dtype(object), "string"
            if vlen_target is bytes:
                return "string", np.dtype(object), "bytes_str"
            base_spec, _ = _normalize_write_dtype(vlen_target)
            return {"kind": "vlen", "base": base_spec}, np.dtype(object), "vlen"

    dt = np.dtype(datatype)
    if dt == np.dtype(bool):
        return dict(_BOOL_ENUM_SPEC), np.dtype(bool), "bool"
    if dt.fields is not None:
        fields = [
            {
                "name": str(fname),
                "offset": int(dt.fields[fname][1]),
                "dtype": _normalize_compound_field_dtype(dt.fields[fname][0]),
            }
            for fname in (dt.names or ())
        ]
        return {"kind": "compound", "size": int(dt.itemsize), "fields": fields}, dt, "compound"
    if dt == np.dtype(np.complex64):
        return (
            {
                "kind": "compound",
                "size": 8,
                "fields": [
                    {"name": "r", "offset": 0, "dtype": "f4"},
                    {"name": "i", "offset": 4, "dtype": "f4"},
                ],
            },
            np.dtype(np.complex64),
            "complex",
        )
    if dt == np.dtype(np.complex128):
        return (
            {
                "kind": "compound",
                "size": 16,
                "fields": [
                    {"name": "r", "offset": 0, "dtype": "f8"},
                    {"name": "i", "offset": 8, "dtype": "f8"},
                ],
            },
            np.dtype(np.complex128),
            "complex",
        )
    if dt.kind == "S" and dt.itemsize > 1:
        return "string", dt, "fixed_bytes"
    if dt.kind == "U" or dt == np.dtype(object):
        return "string", np.dtype(object), "string"
    if dt.kind == "V" and dt.fields is None:
        return {"kind": "opaque", "size": int(dt.itemsize), "tag": ""}, dt, "opaque"

    prim_spec, np_dt = _normalize_write_dtype(dt)
    return prim_spec, np_dt, "primitive"


def _coerce_vlen_sequence_array(value: Any, target_shape: tuple[int, ...]) -> np.ndarray | None:
    """Pack a 1-D list/tuple of ragged or equal-length sequences into a 1-D object array."""
    if len(target_shape) == 1 and isinstance(value, (list, tuple)) and len(value) == target_shape[0]:
        out = np.empty(target_shape, dtype=object)
        for idx, item in enumerate(value):
            out[idx] = item
        return out
    return None


def _encode_write_payload(
    staged: np.ndarray,
    dtype_spec: Any,
    np_dtype: np.dtype[Any],
    h5_kind: str,
    fillvalue: Any = None,
) -> Any:
    if h5_kind == "bool":
        flat = np.asarray(staged, dtype=bool).ravel()
        return [1 if bool(v) else 0 for v in flat]
    if h5_kind == "complex":
        return np.ascontiguousarray(staged, dtype=np_dtype.newbyteorder("<")).tobytes()
    if h5_kind in {"fixed_bytes", "bytes_str", "string"}:
        return [
            ""
            if x is None
            else (
                x.rstrip(b"\x00").decode("utf-8", errors="replace")
                if isinstance(x, (bytes, bytearray, np.bytes_))
                else str(x)
            )
            for x in np.asarray(staged, dtype=object).ravel()
        ]
    return _encode_udt_payload(staged, dtype_spec, np_dtype, fill_value=fillvalue)


def _normalize_h5_compression(
    compression: str | int | None,
    compression_opts: Any,
) -> tuple[int | None, str | None, int | None, bool]:
    """Map ``h5py`` ``compression`` / ``compression_opts`` to writer options."""
    if compression is None:
        return None, None, None, False
    if isinstance(compression, int):
        if compression == 1:
            lvl = 4 if compression_opts is None else int(compression_opts)
            return lvl, None, None, True
        if compression == 32015:
            lvl = 3 if compression_opts is None else int(compression_opts)
            return None, "zstd", lvl, True
        if compression == 307:
            lvl = 5 if compression_opts is None else int(compression_opts)
            return None, "bzip2", lvl, True
        if compression == 32004:
            return None, "lz4", None, False
        if compression == 32000:
            return None, "lzf", None, True
        raise ValueError(f"unsupported numeric HDF5 compression filter id {compression}")
    key = str(compression).strip().lower()
    if key in {"", "none"}:
        return None, None, None, False
    mapped = _COMPRESSION_NAME_MAP.get(key)
    if mapped is None:
        raise ValueError(f"unsupported HDF5 compression {compression!r}")
    if mapped == "deflate":
        lvl = 4 if compression_opts is None else int(compression_opts)
        if not (0 <= lvl <= 9):
            raise ValueError(f"gzip compression_opts must be in 0..=9, got {lvl}")
        return lvl, None, None, True
    if mapped == "szip":
        return None, "szip", None, False
    lvl_opt: int | None = None
    if compression_opts is not None:
        if isinstance(compression_opts, (tuple, list)):
            lvl_opt = int(compression_opts[0]) if compression_opts else None
        else:
            lvl_opt = int(compression_opts)
    return None, mapped, lvl_opt, not mapped.startswith(("blosc", "bitshuffle"))


def _parse_enum_manifest_dtype(raw_dt: str) -> tuple[np.dtype[Any], str] | None:
    m = _ENUM_HEADER_RE.match(raw_dt.strip())
    if m is None:
        return None
    base_name = m.group(1)
    members = {name: int(val) for name, val in _ENUM_MEMBER_RE.findall(m.group(2))}
    if base_name in {"Byte", "UByte"} and members == {"FALSE": 0, "TRUE": 1}:
        return np.dtype(bool), "bool"
    base_np = _ENUM_BASE_TAG_TO_DTYPE.get(base_name, np.int64)
    if members:
        return enum_dtype(members, basetype=base_np), "enum"
    return np.dtype(base_np), "enum"


def _probe_compound_dtype(
    handle: NcFileHandle,
    var_name: str,
    group_path: str | None,
    shape: tuple[int, ...],
) -> tuple[np.dtype[Any], str] | None:
    try:
        if len(shape) > 0:
            zero_sel = [(True, 0, 0, 1)] * len(shape)
            sample = handle.read_slice(
                var_name,
                zero_sel,
                group_path=group_path,
                decode_complex=True,
                compound_mode="structured",
            )
        else:
            sample = handle.read_variable(
                var_name,
                group_path=group_path,
                decode_complex=True,
                compound_mode="structured",
            )
        dt = np.asarray(sample).dtype
        kind = "complex" if dt in (np.dtype(np.complex64), np.dtype(np.complex128)) else "compound"
        return dt, kind
    except Exception:
        return None


def _resolve_read_dtype(
    handle: NcFileHandle,
    var_name: str,
    group_path: str | None,
    dtype_tag: str,
    shape: tuple[int, ...],
) -> tuple[np.dtype[Any], str]:
    """Resolve accurate NumPy dtype and ``h5_kind`` without reading payload bytes."""
    if dtype_tag != "object":
        return dtype_from_tag(dtype_tag), "primitive"

    try:
        manifest = handle.variable_manifest(var_name, group_path=group_path)
    except Exception:
        return np.dtype(object), "object"

    raw_dt = str(manifest.get("dtype", "object"))
    if raw_dt == "string":
        return np.dtype(object), "string"
    if raw_dt.startswith("|V") and raw_dt[2:].isdigit():
        return np.dtype(raw_dt), "opaque"
    if raw_dt.startswith("Enum"):
        parsed_enum = _parse_enum_manifest_dtype(raw_dt)
        if parsed_enum is not None:
            return parsed_enum
        return np.dtype(np.int64), "enum"
    if raw_dt.startswith("Compound"):
        probed = _probe_compound_dtype(handle, var_name, group_path, shape)
        if probed is not None:
            return probed
    if raw_dt.startswith("VLen"):
        return np.dtype(object), "vlen"
    return np.dtype(object), "object"


def _decode_attr_scalar(val: Any) -> Any:
    if isinstance(val, np.ndarray) and val.ndim == 1 and val.size == 1:
        return val.item()
    return val


class AttributeManager(MutableMapping[str, Any]):
    """``h5py.AttributeManager`` providing dict-like HDF5 attribute access."""

    def __init__(self, owner: Group | Dataset, attrs: dict[str, Any]) -> None:
        self._owner = owner
        self._attrs = attrs

    def _require_open(self) -> File:
        root = self._owner.file
        if root._closed:
            raise ValueError("I/O operation on closed file")
        return root

    def __getitem__(self, name: str) -> Any:
        self._require_open()
        if name not in self._attrs:
            raise KeyError(f"Unable to open attribute (can't locate attribute: {name!r})")
        return _decode_attr_scalar(self._attrs[name])

    def __setitem__(self, name: str, value: Any) -> None:
        root = self._require_open()
        with root._io_lock:
            if root._closed:
                raise ValueError("I/O operation on closed file")
            if root._mode == "r":
                raise OSError("Unable to create attribute (no write intent on file)")
            dt_tag, norm_val = _attr_value_and_tag(value)
            if root._editor is not None:
                root._editor.set_attribute(self._owner.name, name, norm_val, dtype_tag=dt_tag)
            self._attrs[str(name)] = value
            root._dirty = True

    def __delitem__(self, name: str) -> None:
        root = self._require_open()
        with root._io_lock:
            if root._closed:
                raise ValueError("I/O operation on closed file")
            if root._mode == "r":
                raise OSError("Unable to delete attribute (no write intent on file)")
            if name not in self._attrs:
                raise KeyError(f"Unable to delete attribute (can't locate attribute: {name!r})")
            if root._editor is not None:
                root._editor.delete_attribute(self._owner.name, name)
            del self._attrs[name]
            root._dirty = True

    def __iter__(self) -> Iterator[str]:
        self._require_open()
        return iter(list(self._attrs.keys()))

    def __len__(self) -> int:
        self._require_open()
        return len(self._attrs)

    def __contains__(self, name: object) -> bool:
        self._require_open()
        return name in self._attrs

    def create(
        self,
        name: str,
        data: Any,
        shape: Sequence[int] | None = None,
        dtype: Any = None,
    ) -> None:
        val = data if dtype is None else np.asarray(data, dtype=np.dtype(dtype))
        if shape is not None:
            val = np.broadcast_to(np.asarray(val), tuple(int(s) for s in shape))
        self[name] = val

    def modify(self, name: str, value: Any) -> None:
        self[name] = value

    def __repr__(self) -> str:
        if self._owner.file._closed:
            return "<Attributes of closed HDF5 object>"
        return f"<Attributes of HDF5 object at {self._owner.name!r} ({len(self._attrs)})>"


class _AsStrView:
    """Wrapper returned by ``Dataset.asstr()`` decoding string elements to ``str``."""

    def __init__(self, dataset: Dataset, encoding: str = "utf-8", errors: str = "strict") -> None:
        self._dataset = dataset
        self._encoding = encoding
        self._errors = errors

    def _decode_item(self, item: Any) -> str:
        if isinstance(item, (bytes, bytearray, np.bytes_)):
            return bytes(item).rstrip(b"\x00").decode(self._encoding, errors=self._errors)
        return str(item)

    def __getitem__(self, key: Any) -> Any:
        raw = self._dataset[key]
        if isinstance(raw, (bytes, bytearray, np.bytes_, str)):
            return self._decode_item(raw)
        arr = np.asarray(raw)
        if arr.ndim == 0:
            return self._decode_item(arr.item())
        decoded = [self._decode_item(item) for item in arr.ravel()]
        return np.array(decoded, dtype=object).reshape(arr.shape)

    def __len__(self) -> int:
        return len(self._dataset)


class _AstypeView:
    """Wrapper returned by ``Dataset.astype(dtype)`` casting slices on read."""

    def __init__(self, dataset: Dataset, dtype: Any) -> None:
        self._dataset = dataset
        self._dtype = np.dtype(dtype)

    def __getitem__(self, key: Any) -> Any:
        val = self._dataset[key]
        arr = np.asarray(val, dtype=self._dtype)
        return arr.item() if np.ndim(val) == 0 and not isinstance(val, np.ndarray) else arr


class Dataset:
    """``h5py.Dataset`` backed by pure-Rust lock-free reads and in-place HDF5 writes."""

    def __init__(
        self,
        parent: Group,
        name: str,
        shape: tuple[int, ...],
        dtype: np.dtype[Any],
        dtype_tag: str,
        h5_kind: str,
        attrs: dict[str, Any],
        *,
        dim_names: tuple[str, ...] = (),
        maxshape: tuple[int | None, ...] | None = None,
        chunks: tuple[int, ...] | None = None,
        storage: Mapping[str, Any] | None = None,
        write_spec: dict[str, Any] | None = None,
        staged_data: np.ndarray | None = None,
        fillvalue: Any = None,
    ) -> None:
        self._parent = parent
        self._name = _qualify_path(parent.name, name)
        if not self._name.startswith("/"):
            self._name = "/" + self._name
        self._leaf_name = name
        self._shape = tuple(int(s) for s in shape)
        self._dtype = np.dtype(dtype)
        self._dtype_tag = dtype_tag
        self._h5_kind = h5_kind
        self._attrs_dict = attrs
        self._attrs = AttributeManager(self, attrs)
        self._dim_names = tuple(dim_names)
        self._maxshape = (
            tuple(maxshape) if maxshape is not None else tuple(int(s) for s in self._shape)
        )
        self._chunks = tuple(int(c) for c in chunks) if chunks is not None else None
        self._storage = dict(storage) if storage is not None else None
        self._write_spec = write_spec
        self._staged_data = staged_data
        self._fillvalue = fillvalue

    @property
    def file(self) -> File:
        return self._parent.file

    @property
    def parent(self) -> Group:
        return self._parent

    @property
    def name(self) -> str:
        return self._name

    @property
    def attrs(self) -> AttributeManager:
        return self._attrs

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    @property
    def dtype(self) -> np.dtype[Any]:
        return self._dtype

    @property
    def ndim(self) -> int:
        return len(self._shape)

    @property
    def size(self) -> int:
        total = 1
        for d in self._shape:
            total *= d
        return total

    @property
    def nbytes(self) -> int:
        return int(self.size * self._dtype.itemsize)

    @property
    def maxshape(self) -> tuple[int | None, ...]:
        return self._maxshape

    @property
    def chunks(self) -> tuple[int, ...] | None:
        return self._chunks

    @property
    def fillvalue(self) -> Any:
        if self._fillvalue is not None:
            return self._fillvalue
        if self._dtype == np.dtype(bool):
            return False
        if self._dtype == np.dtype(object):
            return b"" if self._h5_kind == "string" else None
        if self._dtype.kind in {"S", "U"}:
            return b"" if self._dtype.kind == "S" else ""
        if self._dtype.kind in {"i", "u", "f", "c"}:
            return self._dtype.type(0)
        return None

    @property
    def compression(self) -> str | None:
        if self._storage is not None:
            for flt in self._storage.get("filters") or []:
                fid = int(flt.get("id", 0))
                if fid in (2, 3):
                    continue
                if fid in _FILTER_ID_TO_NAME:
                    return _FILTER_ID_TO_NAME[fid]
                return str(flt.get("name") or f"filter_{fid}")
        if self._write_spec is not None:
            if self._write_spec.get("deflate_level") is not None:
                return "gzip"
            comp = self._write_spec.get("compression")
            if comp:
                return str(comp)
        return None

    @property
    def compression_opts(self) -> Any:
        if self._storage is not None:
            for flt in self._storage.get("filters") or []:
                fid = int(flt.get("id", 0))
                if fid in (2, 3):
                    continue
                cdata = flt.get("client_data") or []
                if fid == 1:
                    return int(flt.get("level", cdata[0] if cdata else 4))
                if fid in (307, 32015) and cdata:
                    return int(cdata[0])
                if cdata:
                    return tuple(int(x) for x in cdata)
                return None
        if self._write_spec is not None:
            if self._write_spec.get("deflate_level") is not None:
                return int(self._write_spec["deflate_level"])
            return self._write_spec.get("complevel")
        return None

    @property
    def shuffle(self) -> bool:
        if self._storage is not None:
            return any(int(f.get("id", 0)) == 2 for f in (self._storage.get("filters") or []))
        if self._write_spec is not None:
            return bool(self._write_spec.get("shuffle", False))
        return False

    @property
    def fletcher32(self) -> bool:
        if self._storage is not None:
            return any(int(f.get("id", 0)) == 3 for f in (self._storage.get("filters") or []))
        if self._write_spec is not None:
            return bool(self._write_spec.get("fletcher32", False))
        return False

    def __len__(self) -> int:
        if self.ndim == 0:
            raise TypeError("Attempt to take len() of scalar dataset")
        return self._shape[0]

    def __iter__(self) -> Iterator[Any]:
        if self.ndim == 0:
            raise TypeError("Can't iterate over a scalar dataset")
        for idx in range(self._shape[0]):
            yield self[idx]

    def asstr(self, encoding: str = "utf-8", errors: str = "strict") -> _AsStrView:
        """Return a view decoding string/bytes elements into Python ``str``."""
        return _AsStrView(self, encoding=encoding, errors=errors)

    def astype(self, dtype: Any) -> _AstypeView:
        """Return a view casting read slices to ``dtype``."""
        return _AstypeView(self, dtype)

    def _rel_group_path(self) -> str | None:
        return self._parent._rel_path()

    def _post_decode(self, arr: np.ndarray) -> Any:
        if self._h5_kind == "bool":
            return np.bool_(bool(arr.item())) if arr.ndim == 0 else arr.astype(bool)
        if self._h5_kind == "enum" and self._dtype.kind in {"i", "u"}:
            return self._dtype.type(arr.item()) if arr.ndim == 0 else arr.astype(self._dtype)
        if self._h5_kind == "fixed_bytes":
            if arr.ndim == 0:
                raw = arr.item()
                bval = raw.encode("utf-8") if isinstance(raw, str) else bytes(raw)
                return np.bytes_(bval)
            flat = [
                (x.encode("utf-8") if isinstance(x, str) else bytes(x))
                for x in arr.ravel()
            ]
            return np.array(flat, dtype=self._dtype).reshape(arr.shape)
        if self._dtype_tag == "S1" and arr.dtype != np.dtype("S1"):
            return arr.view("S1")
        return arr

    def _read_object_from_handle(self, handle: NcFileHandle, key: Any, cur_shape: tuple[int, ...]) -> Any:
        normalized, bool_full, scalar_axes = _parse_indexing_key(key, cur_shape)
        if bool_full is not None:
            full = np.asarray(
                handle.read_variable(
                    self._leaf_name,
                    group_path=self._rel_group_path(),
                    decode_complex=True,
                    compound_mode="structured",
                )
            )
            if full.shape != cur_shape and full.size == self.size:
                full = full.reshape(cur_shape)
            return self._post_decode(np.asarray(full[bool_full]))

        has_fancy = any(isinstance(e, np.ndarray) for e in normalized)
        if not has_fancy:
            sels, flip_axes, _ = normalize_basic_key(tuple(normalized), cur_shape)
            out = np.asarray(
                handle.read_slice(
                    self._leaf_name,
                    sels,
                    group_path=self._rel_group_path(),
                    decode_complex=True,
                    compound_mode="structured",
                )
            )
            for ax in flip_axes:
                out = np.flip(out, axis=ax)
            if out.ndim == 0 and out.dtype == np.dtype(object):
                out = np.asarray(out.item())
            return self._post_decode(out)

        full = np.asarray(
            handle.read_variable(
                self._leaf_name,
                group_path=self._rel_group_path(),
                decode_complex=True,
                compound_mode="structured",
            )
        )
        if full.shape != cur_shape and full.size == self.size:
            full = full.reshape(cur_shape)
        outer_key = _build_outer_index_tuple(normalized, cur_shape, scalar_axes)
        return self._post_decode(np.asarray(full[outer_key]))

    def _read_from_handle(self, handle: NcFileHandle, key: Any) -> Any:
        cur_shape = self._shape
        if len(cur_shape) == 0:
            if key not in ((), Ellipsis, slice(None)):
                _parse_indexing_key(key, cur_shape)
            raw = handle.read_variable(
                self._leaf_name,
                group_path=self._rel_group_path(),
                decode_complex=True,
                compound_mode="structured",
            )
            out = self._post_decode(np.asarray(raw))
            if key == ():
                return out.item() if isinstance(out, np.ndarray) and out.ndim == 0 else out
            return np.asarray(out).reshape(())

        if self._dtype_tag == "object":
            return self._read_object_from_handle(handle, key, cur_shape)

        normalized, bool_full, _scalar_axes = _parse_indexing_key(key, cur_shape)
        if bool_full is not None:
            full_arr = np.asarray(
                handle.read_variable(self._leaf_name, group_path=self._rel_group_path())
            )
            if self._dtype_tag == "S1":
                full_arr = full_arr.view("S1")
            return self._post_decode(full_arr[bool_full])

        res_arr = read_var_slice(
            handle,
            self._leaf_name,
            cur_shape,
            self._dtype_tag,
            tuple(normalized),
            group_path=self._rel_group_path(),
        )
        return self._post_decode(res_arr)

    def _read_staged_array(self, buf: np.ndarray, key: Any) -> Any:
        if len(self._shape) == 0:
            if key not in ((), Ellipsis, slice(None)):
                _parse_indexing_key(key, self._shape)
            if key == ():
                return buf.item()
            return np.asarray(buf).reshape(())
        normalized, bool_full, scalar_axes = _parse_indexing_key(key, self._shape)
        if bool_full is not None:
            return np.asarray(buf[bool_full]).copy()
        has_fancy = any(isinstance(e, np.ndarray) for e in normalized)
        if has_fancy:
            outer_key = _build_outer_index_tuple(normalized, self._shape, scalar_axes)
            return np.asarray(buf[outer_key]).copy()
        return np.asarray(buf[tuple(normalized)]).copy()

    def __getitem__(self, key: Any) -> Any:
        root = self.file
        if root._closed:
            raise ValueError("I/O operation on closed file")
        # Fast lock-free path for immutable read-only files (safe under 3.14t).
        if root._mode == "r" and root._handle is not None:
            return self._read_from_handle(root._handle, key)

        with root._io_lock:
            if root._closed:
                raise ValueError("I/O operation on closed file")
            if self._staged_data is not None:
                return self._read_staged_array(self._staged_data, key)
            if root._handle is not None:
                return self._read_from_handle(root._handle, key)
            if root._editor is not None:
                return root._with_read_handle(lambda h: self._read_from_handle(h, key))
            return self._read_staged_array(self._init_staged(self._shape), key)

    def _init_staged(self, shape: tuple[int, ...]) -> np.ndarray:
        if self._h5_kind in {"string", "vlen", "object"}:
            arr = np.empty(shape, dtype=object)
            arr.fill("" if self._h5_kind == "string" else None)
            return arr
        if self._h5_kind in {"fixed_bytes", "compound", "complex", "opaque"} or (
            self._h5_kind == "udt" and self._dtype.kind == "V"
        ):
            return np.zeros(shape, dtype=self._dtype)
        if self._h5_kind == "udt" and self._dtype == np.dtype(object):
            arr = np.empty(shape, dtype=object)
            arr.fill(None)
            return arr
        if self.fillvalue is None:
            return np.zeros(shape, dtype=self._dtype)
        return np.full(shape, self.fillvalue, dtype=self._dtype)

    def _coerce_rhs(self, value: Any, target_shape: tuple[int, ...]) -> np.ndarray:
        if self._h5_kind in {"string", "vlen", "object", "udt"}:
            if target_shape == ():
                out = np.empty((), dtype=object)
                out[()] = value
                return out
            if self._h5_kind == "vlen":
                seq_arr = _coerce_vlen_sequence_array(value, target_shape)
                if seq_arr is not None:
                    return seq_arr
            arr = np.asarray(value, dtype=object)
            return np.broadcast_to(arr, target_shape).copy()
        if self._h5_kind == "compound":
            if isinstance(value, Mapping):
                out = np.zeros(target_shape, dtype=self._dtype)
                for fname, fval in value.items():
                    out[fname] = fval
                return out
            coerced = _coerce_compound_value(value, self._dtype)
            arr = np.asarray(coerced, dtype=self._dtype)
            return np.broadcast_to(arr, target_shape).copy()
        arr = np.asarray(value, dtype=self._dtype)
        return np.broadcast_to(arr, target_shape).copy()

    def _assign_selected(self, target_buf: np.ndarray, sel: Any, value: Any) -> None:
        if self._h5_kind == "compound" and isinstance(value, Mapping):
            for fname, fval in value.items():
                target_buf[fname][sel] = fval
            return
        if isinstance(sel, np.ndarray) and sel.dtype == np.bool_:
            target_shape: tuple[int, ...] = (int(np.count_nonzero(sel)),)
        elif (
            isinstance(sel, tuple)
            and len(sel) == target_buf.ndim
            and all(isinstance(s, (int, np.integer)) for s in sel)
        ):
            target_shape = ()
        else:
            target_shape = target_buf[sel].shape
        if target_shape == () and self._h5_kind in {"string", "vlen", "object", "udt"}:
            target_buf[sel] = value
            return
        rhs = self._coerce_rhs(value, target_shape)
        target_buf[sel] = (
            rhs.item() if target_shape == () and rhs.dtype == np.dtype(object) else rhs
        )

    def _ensure_write_spec(self, editor: Nc4Editor) -> dict[str, Any]:
        if self._write_spec is None:
            dtype_spec = editor.variable_dtype_spec(self._name.lstrip("/"))
            self._write_spec = {"dtype_spec": dtype_spec}
        return self._write_spec

    def _emit_editor_region(
        self,
        editor: Nc4Editor,
        origin: list[int],
        slab_shape: list[int],
        payload_arr: np.ndarray,
    ) -> None:
        spec = self._ensure_write_spec(editor)
        dtype_spec = spec["dtype_spec"]
        full_name = self._name.lstrip("/")
        is_vlen_str = dtype_spec == "string" or (
            isinstance(dtype_spec, dict) and dtype_spec.get("kind") == "vlen"
        )
        if is_vlen_str:
            encoded = _encode_write_payload(
                payload_arr, dtype_spec, self._dtype, self._h5_kind, fillvalue=self._fillvalue
            )
            editor.write_vlen_region(full_name, dtype_spec, origin, slab_shape, encoded)
        elif self._h5_kind == "bool":
            raw_le = np.ascontiguousarray(payload_arr.astype(np.int8)).tobytes()
            editor.write_region(full_name, dtype_spec, origin, slab_shape, raw_le)
        elif self._h5_kind == "complex":
            raw_le = np.ascontiguousarray(payload_arr, dtype=self._dtype.newbyteorder("<")).tobytes()
            editor.write_region(full_name, dtype_spec, origin, slab_shape, raw_le)
        elif isinstance(dtype_spec, dict):
            raw_le = _encode_udt_payload(
                payload_arr, dtype_spec, self._dtype, fill_value=self._fillvalue
            )
            editor.write_region(full_name, dtype_spec, origin, slab_shape, raw_le)
        else:
            raw_le = _to_le_bytes(payload_arr, self._dtype)
            editor.write_region(full_name, dtype_spec, origin, slab_shape, raw_le)

        if origin and slab_shape and len(self._shape) == len(origin):
            self._shape = tuple(
                max(self._shape[ax], int(origin[ax]) + int(slab_shape[ax]))
                for ax in range(len(self._shape))
            )

    def _plan_inplace_slab(
        self,
        normalized: list[Any],
        cur_shape: tuple[int, ...],
        non_scalar_axes: list[int],
        value: Any,
    ) -> tuple[list[int], list[int], list[Any], bool] | None:
        origin: list[int] = []
        slab_shape: list[int] = []
        local_elems: list[Any] = []
        needs_rmw = False
        val_shape = ()
        if any(self._maxshape[ax] is None for ax in range(len(cur_shape))):
            try:
                val_shape = np.asarray(value).shape
            except (TypeError, ValueError):
                val_shape = ()

        for ax, elem in enumerate(normalized):
            dim_len = cur_shape[ax]
            is_unlim = self._maxshape[ax] is None
            if isinstance(elem, int):
                origin.append(elem)
                slab_shape.append(1)
                local_elems.append(0)
                continue
            if isinstance(elem, slice):
                step = 1 if elem.step is None else int(elem.step)
                if step == 0:
                    raise ValueError("slice step cannot be zero")
                if step > 0 and is_unlim and (elem.stop is None or int(elem.stop) >= 0):
                    raw_start = 0 if elem.start is None else int(elem.start)
                    start = max(0, raw_start + dim_len) if raw_start < 0 else raw_start
                    if elem.stop is None:
                        stop = dim_len
                        if val_shape and ax in non_scalar_axes:
                            pos = non_scalar_axes.index(ax)
                            val_ax = pos - (len(non_scalar_axes) - len(val_shape))
                            if 0 <= val_ax < len(val_shape):
                                req = start + (int(val_shape[val_ax]) - 1) * step + 1
                                stop = max(stop, req)
                    else:
                        stop = int(elem.stop)
                    idxs = range(start, stop, step)
                else:
                    start, stop, step = elem.indices(dim_len)
                    idxs = range(start, stop, step)
                if len(idxs) == 0:
                    return None
                if step == 1:
                    origin.append(idxs[0])
                    slab_shape.append(len(idxs))
                    local_elems.append(slice(0, len(idxs), 1))
                else:
                    needs_rmw = True
                    lo, hi = (idxs[0], idxs[-1] + 1) if step > 0 else (idxs[-1], idxs[0] + 1)
                    local_elems.append(
                        slice(0, hi - lo, step) if step > 0 else slice(idxs[0] - lo, None, step)
                    )
                    origin.append(lo)
                    slab_shape.append(hi - lo)
                continue

            idxs_arr = np.asarray(elem, dtype=np.int64)
            if idxs_arr.size == 0:
                return None
            if bool(np.any(idxs_arr < 0)) or (not is_unlim and bool(np.any(idxs_arr >= dim_len))):
                raise IndexError(f"index out of bounds for axis {ax} with size {dim_len}")
            needs_rmw = True
            lo, hi = int(idxs_arr.min()), int(idxs_arr.max()) + 1
            origin.append(lo)
            slab_shape.append(hi - lo)
            local_elems.append(idxs_arr - lo)

        if any(s == 0 for s in slab_shape):
            return None
        return origin, slab_shape, local_elems, needs_rmw

    def _read_rmw_buffer(self, origin: list[int], slab_shape: list[int], cur_shape: tuple[int, ...]) -> np.ndarray:
        read_hi = [min(origin[ax] + slab_shape[ax], cur_shape[ax]) for ax in range(len(cur_shape))]
        needs_read = all(read_hi[ax] > origin[ax] for ax in range(len(cur_shape)))
        buf_dtype: Any = object if self._h5_kind in {"string", "vlen", "object", "udt"} else None
        if not needs_read:
            return self._init_staged(tuple(slab_shape))
        bbox = tuple(slice(origin[ax], read_hi[ax]) for ax in range(len(cur_shape)))
        read_arr = self.file._with_read_handle(lambda h: self._read_from_handle(h, bbox))
        arr = np.array(read_arr, dtype=buf_dtype, copy=True) if buf_dtype is not None else np.array(read_arr, copy=True)
        if arr.shape == tuple(slab_shape):
            return arr
        buf = self._init_staged(tuple(slab_shape))
        dst_slices = tuple(slice(0, read_hi[ax] - origin[ax]) for ax in range(len(cur_shape)))
        buf[dst_slices] = arr
        return buf

    def _write_inplace(self, editor: Nc4Editor, key: Any, value: Any) -> None:
        cur_shape = self._shape
        self._ensure_write_spec(editor)

        if len(cur_shape) == 0:
            if key not in ((), Ellipsis, slice(None)):
                _parse_indexing_key(key, cur_shape)
            rhs = self._coerce_rhs(value, ())
            self._emit_editor_region(editor, [], [], rhs)
            return

        unlim_axes = {ax for ax, m in enumerate(self._maxshape) if m is None}
        normalized, bool_full, scalar_axes = _parse_indexing_key(
            key, cur_shape, unlimited_axes=unlim_axes
        )
        if bool_full is not None:
            if not bool(np.any(bool_full)):
                return
            nz = np.nonzero(bool_full)
            origin = [int(a.min()) for a in nz]
            slab_shape = [int(a.max()) - o + 1 for a, o in zip(nz, origin, strict=True)]
            buf = self._read_rmw_buffer(origin, slab_shape, cur_shape)
            assert self.file._editor is not None
            bbox = tuple(slice(o, o + s) for o, s in zip(origin, slab_shape, strict=True))
            self._assign_selected(buf, bool_full[bbox], value)
            self._emit_editor_region(self.file._editor, origin, slab_shape, buf)
            return

        scalar_set = set(scalar_axes)
        non_scalar_axes = [ax for ax in range(len(cur_shape)) if ax not in scalar_set]
        planned = self._plan_inplace_slab(normalized, cur_shape, non_scalar_axes, value)
        if planned is None:
            return
        origin, slab_shape, local_elems, needs_rmw = planned

        if needs_rmw:
            buf = self._read_rmw_buffer(origin, slab_shape, cur_shape)
            assert self.file._editor is not None
            has_fancy = any(isinstance(e, np.ndarray) for e in local_elems)
            local_key = (
                _build_outer_index_tuple(local_elems, tuple(slab_shape), scalar_axes)
                if has_fancy
                else tuple(local_elems)
            )
            self._assign_selected(buf, local_key, value)
            self._emit_editor_region(self.file._editor, origin, slab_shape, buf)
            return

        bcast_shape = tuple(slab_shape[ax] for ax in non_scalar_axes)
        if bcast_shape == () and self._h5_kind in {"string", "vlen", "object", "udt"}:
            rhs = np.empty(tuple(slab_shape), dtype=object)
            rhs.ravel()[0] = value
        else:
            rhs = self._coerce_rhs(value, bcast_shape).reshape(tuple(slab_shape))
        self._emit_editor_region(editor, origin, slab_shape, rhs)

    def __setitem__(self, key: Any, value: Any) -> None:
        root = self.file
        with root._io_lock:
            if root._closed:
                raise ValueError("I/O operation on closed file")
            if root._mode == "r":
                raise OSError("Unable to write to dataset (no write intent on file)")
            if root._editor is not None and self._staged_data is None:
                self._write_inplace(root._editor, key, value)
                root._dirty = True
                return

            if self._staged_data is None:
                self._staged_data = self._init_staged(self._shape)
            if len(self._shape) == 0:
                if key not in ((), Ellipsis, slice(None)):
                    _parse_indexing_key(key, self._shape)
                self._staged_data[()] = self._coerce_rhs(value, ()).item()
                root._dirty = True
                return

            normalized, bool_full, scalar_axes = _parse_indexing_key(key, self._shape)
            if bool_full is not None:
                if bool(np.any(bool_full)):
                    self._assign_selected(self._staged_data, bool_full, value)
                root._dirty = True
                return
            has_fancy = any(isinstance(e, np.ndarray) for e in normalized)
            if has_fancy:
                outer_key = _build_outer_index_tuple(normalized, self._shape, scalar_axes)
                self._assign_selected(self._staged_data, outer_key, value)
            else:
                self._assign_selected(self._staged_data, tuple(normalized), value)
            root._dirty = True

    def resize(self, size: int | Sequence[int], axis: int | None = None) -> None:
        """Resize dataset along unlimited ``maxshape`` axes."""
        root = self.file
        with root._io_lock:
            if root._closed:
                raise ValueError("I/O operation on closed file")
            if root._mode == "r":
                raise OSError("Unable to resize dataset (no write intent on file)")
            if self.ndim == 0:
                raise TypeError("Scalar datasets cannot be resized")
            if axis is not None:
                if isinstance(size, Sequence):
                    raise TypeError("size must be an integer when axis is specified")
                ax = int(axis)
                if ax < 0:
                    ax += self.ndim
                if not (0 <= ax < self.ndim):
                    raise IndexError(f"axis {axis} out of bounds for rank {self.ndim}")
                new_shape = tuple(int(size) if i == ax else self._shape[i] for i in range(self.ndim))
            elif isinstance(size, int):
                if self.ndim != 1:
                    raise TypeError("size tuple required for multi-dimensional dataset")
                new_shape = (int(size),)
            else:
                new_shape = tuple(int(s) for s in size)

            if len(new_shape) != self.ndim:
                raise ValueError(f"new shape {new_shape} does not match rank {self.ndim}")
            for ax_i, (new_d, old_d, max_d) in enumerate(
                zip(new_shape, self._shape, self._maxshape, strict=True)
            ):
                if new_d < 0:
                    raise ValueError(f"negative dimension size {new_d} at axis {ax_i}")
                if max_d is not None and new_d > max_d:
                    raise ValueError(
                        f"Unable to resize axis {ax_i} to {new_d} (exceeds maxshape {max_d})"
                    )
                if new_d != old_d and self._chunks is None:
                    raise TypeError("Only chunked datasets can be resized")

            old_shape = self._shape
            if new_shape == old_shape:
                return
            if self._staged_data is not None or root._editor is None:
                buf = self._init_staged(new_shape)
                if self._staged_data is not None:
                    copy_slices = tuple(
                        slice(0, min(o, n)) for o, n in zip(old_shape, new_shape, strict=True)
                    )
                    buf[copy_slices] = self._staged_data[copy_slices]
                self._staged_data = buf
                self._shape = new_shape
                root._dirty = True
                return

            # Validate all axes BEFORE mutating disk state so partial extensions cannot leak.
            self._ensure_write_spec(root._editor)
            root._editor.resize_dataset(self._name.lstrip("/"), list(new_shape))
            intermediate = tuple(min(o, n) for o, n in zip(old_shape, new_shape, strict=True))
            for ax_i, (cur_d, new_d) in enumerate(zip(intermediate, new_shape, strict=True)):
                if new_d > cur_d:
                    origin = [0] * self.ndim
                    origin[ax_i] = cur_d
                    slab_shape = [
                        new_shape[j] if j <= ax_i else intermediate[j]
                        for j in range(self.ndim)
                    ]
                    slab_shape[ax_i] = new_d - cur_d
                    fill_buf = self._init_staged(tuple(slab_shape))
                    self._emit_editor_region(root._editor, origin, slab_shape, fill_buf)
            self._shape = new_shape
            root._dirty = True

    def read_direct(
        self,
        dest: np.ndarray,
        source_sel: Any = None,
        dest_sel: Any = None,
    ) -> None:
        """Read data directly into preallocated NumPy array ``dest``."""
        src = self[slice(None) if source_sel is None else source_sel]
        if dest_sel is None:
            np.copyto(dest, src)
        else:
            dest[dest_sel] = src

    def write_direct(
        self,
        source: np.ndarray,
        source_sel: Any = None,
        dest_sel: Any = None,
    ) -> None:
        """Write data directly from NumPy array ``source`` into this dataset."""
        payload = source if source_sel is None else source[source_sel]
        self[slice(None) if dest_sel is None else dest_sel] = payload

    def refresh(self) -> None:
        """Refresh dataset shape, attributes, and storage metadata from disk (SWMR mode)."""
        root = self.file
        with root._io_lock:
            if root._closed:
                raise ValueError("I/O operation on closed file")
            if root._mode == "r" and root._filename:
                handle, _ = root._open_read_handle(root._filename)
                root._handle = handle
                root._populate_from_handle(handle)
                refreshed = root[self._name]
                if isinstance(refreshed, Dataset):
                    self._shape = refreshed._shape
                    self._storage = refreshed._storage
                    self._maxshape = refreshed._maxshape
                    self._attrs_dict.clear()
                    self._attrs_dict.update(refreshed._attrs_dict)

    def _repr_extra(self) -> list[tuple[str, Any]]:
        extra: list[tuple[str, Any]] = []
        if self._maxshape != self._shape:
            extra.append(("maxshape", self._maxshape))
        if self._chunks is not None:
            extra.append(("chunks", self._chunks))
        return extra

    def __repr__(self) -> str:
        from ._repr import render_closed_text, render_variable_text

        if self.file._closed:
            return render_closed_text("netcdfrust.compat_h5py.Dataset", self._name)
        return render_variable_text(
            "netcdfrust.compat_h5py.Dataset",
            self._name,
            dims=self._dim_names,
            shape=self._shape,
            dtype=str(self._dtype),
            extra=self._repr_extra(),
            attrs=self._attrs_dict,
        )

    def _repr_html_(self) -> str:
        from ._repr import render_closed_html, render_variable_html

        if self.file._closed:
            return render_closed_html("netcdfrust.compat_h5py.Dataset", self._name)
        return render_variable_html(
            "netcdfrust.compat_h5py.Dataset",
            self._name,
            dims=self._dim_names,
            shape=self._shape,
            dtype=str(self._dtype),
            extra=self._repr_extra(),
            attrs=self._attrs_dict,
        )


class Group(Mapping[str, Any]):
    """``h5py.Group`` exposing groups, datasets, attributes, and traversal."""

    def __init__(self, parent: Group | None, name: str, path: str) -> None:
        self._parent = parent
        self._leaf_name = name
        self._name = path
        self._children: dict[str, Group | Dataset] = {}
        self._links: dict[str, SoftLink | ExternalLink | HardLink] = {}
        self._attrs_dict: dict[str, Any] = {}
        self._attrs = AttributeManager(self, self._attrs_dict)

    @property
    def file(self) -> File:
        cur: Group = self
        while cur._parent is not None:
            cur = cur._parent
        assert isinstance(cur, File)
        return cur

    @property
    def parent(self) -> Group:
        return self if self._parent is None else self._parent

    @property
    def name(self) -> str:
        return self._name

    @property
    def attrs(self) -> AttributeManager:
        return self._attrs

    def _rel_path(self) -> str | None:
        trimmed = self._name.strip("/")
        return trimmed or None

    def _require_open(self) -> File:
        root = self.file
        if root._closed:
            raise ValueError("I/O operation on closed file")
        return root

    def _resolve_link(
        self,
        parent_grp: Group,
        link: SoftLink | ExternalLink | HardLink,
        seen: set[tuple[str, str]] | None = None,
    ) -> Group | Dataset:
        if isinstance(link, ExternalLink):
            raise KeyError(
                f"Unable to open external link to {link.filename!r}:{link.path!r} before flush"
            )
        target_raw = link.path
        if target_raw is None:
            raise KeyError("HardLink target path is not specified")
        base = "/" if isinstance(link, HardLink) or target_raw.startswith("/") else parent_grp._name
        target_norm = _normalize_hdf5_path(base, target_raw)
        if target_norm == "/":
            return self.file
        visited = set() if seen is None else seen
        marker = (parent_grp._name, target_norm)
        if marker in visited:
            raise KeyError(f"Symbolic link cycle detected at {target_norm!r}")
        visited.add(marker)
        return self.file._get_with_links(target_norm, visited)

    def _resolve_path(
        self, key: str, seen: set[tuple[str, str]] | None = None
    ) -> tuple[Group, str]:
        self._require_open()
        norm = _normalize_hdf5_path(self._name, key)
        if norm == "/":
            return self.file, ""
        parts = [p for p in norm.strip("/").split("/") if p]
        cur: Group = self.file
        for part in parts[:-1]:
            child = cur._children.get(part)
            if child is None and part in cur._links:
                child = self._resolve_link(cur, cur._links[part], seen)
            if not isinstance(child, Group):
                raise KeyError(f"Unable to open object (component not found: {part!r})")
            cur = child
        return cur, parts[-1]

    def _get_with_links(
        self, key: str, seen: set[tuple[str, str]] | None = None
    ) -> Group | Dataset:
        self._require_open()
        if key in ("", "/"):
            return self.file if key == "/" else self
        if "/" not in key and key not in (".", ".."):
            if key in self._children:
                return self._children[key]
            if key in self._links:
                return self._resolve_link(self, self._links[key], seen)
        parent_grp, leaf = self._resolve_path(key, seen)
        if not leaf:
            return parent_grp
        if leaf in parent_grp._children:
            return parent_grp._children[leaf]
        if leaf in parent_grp._links:
            return self._resolve_link(parent_grp, parent_grp._links[leaf], seen)
        raise KeyError(f"Unable to open object (object {key!r} doesn't exist)")

    def __getitem__(self, key: str) -> Group | Dataset:
        return self._get_with_links(key)

    def get(
        self,
        key: str,
        default: Any = None,
        getclass: bool = False,
        getlink: bool = False,
    ) -> Any:
        """Retrieve member, its class (``getclass=True``), or its link (``getlink=True``)."""
        self._require_open()
        if getlink:
            try:
                parent_grp, leaf = self._resolve_path(key)
            except KeyError:
                return default
            if not leaf:
                return HardLink()
            if leaf in parent_grp._links:
                return parent_grp._links[leaf]
            if leaf in parent_grp._children:
                return HardLink()
            return default
        try:
            obj = self[key]
        except KeyError:
            return default
        return type(obj) if getclass else obj

    def _assign_link(
        self, key: str, value: SoftLink | ExternalLink | HardLink | Dataset | Group
    ) -> None:
        root = self._require_open()
        with root._io_lock:
            if root._closed:
                raise ValueError("I/O operation on closed file")
            if root._mode == "r":
                raise OSError("Unable to create link (no write intent on file)")
            if root._editor is not None and root._editor.is_swmr_active():
                raise OSError("Unable to create link while SWMR write mode is active")
            norm = _normalize_hdf5_path(self._name, key)
            if norm == "/":
                raise ValueError("Link name cannot be '/'")
            parts = [p for p in norm.strip("/").split("/") if p]
            target_group: Group = self.file
            if len(parts) > 1:
                target_group = self.file.require_group("/" + "/".join(parts[:-1]))
            leaf = parts[-1]
            resolved_path = _qualify_path(target_group._name, leaf)
            if leaf in target_group._children or leaf in target_group._links:
                raise ValueError(f"Unable to create link (name already exists: {norm!r})")

            if isinstance(value, (Dataset, Group)):
                if value.file is not root:
                    raise ValueError("Cannot create hard link across different HDF5 files")
                link_obj: SoftLink | ExternalLink | HardLink = HardLink(value.name)
            else:
                link_obj = value

            if isinstance(link_obj, SoftLink):
                if not link_obj.path or "\x00" in link_obj.path:
                    raise ValueError("SoftLink target path must be non-empty without NUL bytes")
                kind, target_arg, ext_file = "soft", link_obj.path, None
            elif isinstance(link_obj, ExternalLink):
                if (
                    not link_obj.filename
                    or "\x00" in link_obj.filename
                    or not link_obj.path
                    or "\x00" in link_obj.path
                ):
                    raise ValueError("ExternalLink filename and path must be non-empty without NUL")
                kind, target_arg, ext_file = "external", link_obj.path, link_obj.filename
            else:
                if not link_obj.path:
                    raise ValueError("HardLink requires a non-empty target path")
                target_norm = _normalize_hdf5_path(target_group._name, link_obj.path)
                if target_norm == "/":
                    raise ValueError("Cannot create hard link to root '/'")
                # Validate target exists in this file before recording the hard link.
                target_obj = self.file[target_norm]
                if isinstance(target_obj, Group) and (
                    resolved_path == target_norm or resolved_path.startswith(f"{target_norm}/")
                ):
                    raise ValueError(
                        f"HardLink {norm!r} cannot create a cycle into ancestor group {target_norm!r}"
                    )
                link_obj = HardLink(target_norm)
                kind, target_arg, ext_file = "hard", target_norm.lstrip("/"), None

            if root._editor is not None:
                root._editor.add_link(kind, resolved_path.lstrip("/"), target_arg, ext_file)
                if kind == "hard":
                    target_group._children[leaf] = self.file[target_arg]
            target_group._links[leaf] = link_obj
            root._dirty = True

    def __setitem__(self, key: str, value: Any) -> None:
        root = self._require_open()
        if root._mode == "r":
            raise OSError("Unable to create dataset (no write intent on file)")
        if isinstance(value, (SoftLink, ExternalLink, HardLink, Dataset, Group)):
            self._assign_link(key, value)
            return
        self.create_dataset(key, data=value)

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        try:
            parent_grp, leaf = self._resolve_path(key)
        except KeyError:
            return False
        if not leaf:
            return True
        if leaf in parent_grp._children or leaf in parent_grp._links:
            return True
        return False

    def __iter__(self) -> Iterator[str]:
        self._require_open()
        seen = set(self._children.keys())
        names = list(self._children.keys())
        for lname in self._links:
            if lname not in seen:
                names.append(lname)
        return iter(names)

    def __len__(self) -> int:
        self._require_open()
        return len(set(self._children.keys()) | set(self._links.keys()))

    def create_group(self, name: str, track_order: bool | None = None) -> Group:
        _ = track_order
        root = self._require_open()
        with root._io_lock:
            if root._closed:
                raise ValueError("I/O operation on closed file")
            if root._mode == "r":
                raise OSError("Unable to create group (no write intent on file)")
            if root._editor is not None and root._editor.is_swmr_active():
                raise OSError("Unable to create group while SWMR write mode is active")
            norm = _normalize_hdf5_path(self._name, name)
            if norm == "/":
                raise ValueError("Unable to create group (name already exists)")
            parts = [p for p in norm.strip("/").split("/") if p]
            cur: Group = self.file
            for idx, part in enumerate(parts):
                existing = cur._children.get(part)
                is_last = idx == len(parts) - 1
                if existing is not None:
                    if is_last or not isinstance(existing, Group):
                        raise ValueError(f"Unable to create group (name already exists: {norm!r})")
                    cur = existing
                    continue
                if part in cur._links:
                    if is_last:
                        raise ValueError(f"Unable to create group (name already exists: {norm!r})")
                    try:
                        resolved = cur._resolve_link(cur, cur._links[part])
                    except KeyError as exc:
                        raise ValueError(
                            f"Unable to create group (name already exists: {norm!r})"
                        ) from exc
                    if not isinstance(resolved, Group):
                        raise ValueError(f"Unable to create group (name already exists: {norm!r})")
                    cur = resolved
                    continue
                child_path = f"{cur._name.rstrip('/')}/{part}" if cur._name != "/" else f"/{part}"
                if root._editor is not None:
                    root._editor.create_group(child_path)
                child = Group(cur, part, child_path)
                cur._children[part] = child
                cur = child
                root._dirty = True
            return cur

    def require_group(self, name: str) -> Group:
        root = self._require_open()
        with root._io_lock:
            norm = _normalize_hdf5_path(self._name, name)
            if norm == "/":
                return self.file
            parts = [p for p in norm.strip("/").split("/") if p]
            cur: Group = self.file
            for part in parts:
                existing = cur._children.get(part)
                if existing is not None:
                    if not isinstance(existing, Group):
                        raise TypeError(f"Incompatible object already exists at {norm!r}")
                    cur = existing
                elif part in cur._links:
                    try:
                        resolved = cur._resolve_link(cur, cur._links[part])
                    except KeyError as exc:
                        raise TypeError(f"Incompatible link already exists at {norm!r}") from exc
                    if not isinstance(resolved, Group):
                        raise TypeError(f"Incompatible object already exists at {norm!r}")
                    cur = resolved
                else:
                    cur = cur.create_group(part)
            return cur

    @staticmethod
    def _normalize_create_dataset_data(
        shape: int | Sequence[int] | None,
        dtype: Any,
        data: Any,
    ) -> tuple[tuple[int, ...], Any, np.dtype[Any], str, np.ndarray | None]:
        arr_data: np.ndarray | None = None
        if data is None:
            if shape is None:
                raise TypeError("Either shape or data must be specified")
            eff_shape = (int(shape),) if isinstance(shape, int) else tuple(int(d) for d in shape)
            eff_dtype = np.float32 if dtype is None else dtype
            dtype_spec, np_dtype, h5_kind = _resolve_h5_write_dtype(eff_dtype)
            return eff_shape, dtype_spec, np_dtype, h5_kind, None

        if dtype is None:
            arr_data = np.asarray(data)
            eff_dtype = string_dtype("utf-8") if arr_data.dtype.kind == "U" else arr_data.dtype
            dtype_spec, np_dtype, h5_kind = _resolve_h5_write_dtype(eff_dtype)
        else:
            dtype_spec, np_dtype, h5_kind = _resolve_h5_write_dtype(dtype)
            is_vlen_like = h5_kind == "vlen" or (
                isinstance(dtype_spec, dict) and dtype_spec.get("kind") == "vlen"
            )
            if shape is not None:
                req_shape = (int(shape),) if isinstance(shape, int) else tuple(int(d) for d in shape)
                if is_vlen_like:
                    arr_data = _coerce_vlen_sequence_array(data, req_shape)
                if arr_data is None:
                    arr_data = (
                        np.asarray(data, dtype=object)
                        if h5_kind in {"string", "vlen", "udt"}
                        else np.asarray(data, dtype=np_dtype)
                    )
            else:
                arr_data = (
                    np.asarray(data, dtype=object)
                    if h5_kind in {"string", "vlen", "udt"}
                    else np.asarray(data, dtype=np_dtype)
                )

        if shape is None:
            eff_shape = tuple(int(d) for d in arr_data.shape)
        else:
            eff_shape = (int(shape),) if isinstance(shape, int) else tuple(int(d) for d in shape)
            if arr_data.shape != eff_shape:
                arr_data = np.broadcast_to(arr_data, eff_shape).copy()
        return eff_shape, dtype_spec, np_dtype, h5_kind, arr_data

    @staticmethod
    def _resolve_create_chunks_and_filters(
        eff_shape: tuple[int, ...],
        maxshape: Sequence[int | None] | None,
        chunks: bool | int | Sequence[int] | None,
        compression: str | int | None,
        compression_opts: Any,
        shuffle: bool,
        fletcher32: bool,
        elem_size: int = 1,
    ) -> tuple[tuple[int | None, ...], tuple[int, ...] | None, dict[str, Any], dict[str, Any]]:
        if maxshape is not None:
            if len(maxshape) != len(eff_shape):
                raise ValueError(
                    f"maxshape rank {len(maxshape)} does not match shape rank {len(eff_shape)}"
                )
            eff_maxshape = tuple(None if m is None else int(m) for m in maxshape)
        else:
            eff_maxshape = eff_shape

        has_unlimited = any(m is None for m in eff_maxshape)
        deflate_lvl, extra_comp, extra_lvl, uses_h5_shuffle = _normalize_h5_compression(
            compression, compression_opts
        )
        eff_shuffle = bool(shuffle and (uses_h5_shuffle or deflate_lvl is not None or fletcher32))
        has_filters = deflate_lvl is not None or extra_comp is not None or eff_shuffle or fletcher32

        eff_chunks: tuple[int, ...] | None
        if chunks is True or (chunks is None and (has_unlimited or has_filters)):
            eff_chunks = None if len(eff_shape) == 0 else tuple(max(1, int(d)) for d in eff_shape)
        elif chunks is False or chunks is None:
            eff_chunks = None
        elif isinstance(chunks, int):
            eff_chunks = (int(chunks),)
        else:
            eff_chunks = tuple(int(c) for c in chunks)
        if eff_chunks is not None and len(eff_chunks) != len(eff_shape):
            raise ValueError(
                f"chunks rank {len(eff_chunks)} does not match shape rank {len(eff_shape)}"
            )

        write_spec: dict[str, Any] = {
            "chunks": list(eff_chunks) if eff_chunks is not None else None,
            "deflate_level": deflate_lvl,
            "shuffle": eff_shuffle,
            "fletcher32": bool(fletcher32),
            "no_fill": False,
            "compression": extra_comp,
            "complevel": extra_lvl,
            "endian": None,
        }
        storage_filters: list[dict[str, Any]] = []
        if eff_shuffle:
            storage_filters.append({"id": 2, "name": "shuffle", "client_data": []})
        if deflate_lvl is not None:
            storage_filters.append(
                {"id": 1, "name": "deflate", "client_data": [deflate_lvl], "level": deflate_lvl}
            )
        if extra_comp is not None:
            flt_entry = _build_extra_filter_entry(
                extra_comp,
                elem_size,
                extra_lvl,
                last_chunk=eff_chunks[-1] if eff_chunks else None,
            )
            if flt_entry is not None:
                storage_filters.append(flt_entry)
            else:
                storage_filters.append(
                    {
                        "id": 0,
                        "name": extra_comp,
                        "client_data": [extra_lvl] if extra_lvl is not None else [],
                    }
                )
        if fletcher32:
            storage_filters.append({"id": 3, "name": "fletcher32", "client_data": []})
        storage_meta: dict[str, Any] = {
            "layout": "chunked" if eff_chunks is not None else "contiguous",
            "chunks": list(eff_chunks) if eff_chunks is not None else None,
            "filters": storage_filters,
            "byte_order": None,
        }
        return eff_maxshape, eff_chunks, write_spec, storage_meta

    @staticmethod
    def _emit_created_dataset_to_editor(
        editor: Nc4Editor,
        full_name: str,
        dim_names: tuple[str, ...],
        eff_shape: tuple[int, ...],
        eff_maxshape: tuple[int | None, ...],
        dtype_spec: Any,
        np_dtype: np.dtype[Any],
        h5_kind: str,
        arr_data: np.ndarray | None,
        attrs: dict[str, Any],
        write_spec: dict[str, Any],
        fillvalue: Any,
    ) -> None:
        for dname, dsize, max_d in zip(dim_names, eff_shape, eff_maxshape, strict=True):
            editor.add_dimension(dname, dsize, max_d is None)

        is_vlen_or_str = dtype_spec == "string" or (
            isinstance(dtype_spec, dict) and dtype_spec.get("kind") == "vlen"
        )
        is_contiguous_bounded = write_spec["chunks"] is None and not any(
            max_d is None for max_d in eff_maxshape
        )
        total_elems = 1
        for dsize in eff_shape:
            total_elems *= dsize

        init_raw: bytes | None = None
        if is_vlen_or_str:
            if is_contiguous_bounded and total_elems > 0:
                init_raw = bytes(16 * total_elems)
        elif arr_data is not None:
            if h5_kind == "bool":
                init_raw = np.ascontiguousarray(arr_data.astype(np.int8)).tobytes()
            elif h5_kind in {"compound", "complex", "opaque", "udt"} or isinstance(dtype_spec, dict):
                encoded = _encode_write_payload(
                    arr_data, dtype_spec, np_dtype, h5_kind, fillvalue=fillvalue
                )
                if isinstance(encoded, (bytes, bytearray, memoryview)):
                    init_raw = bytes(encoded)
                else:
                    base_tag = (
                        dtype_spec.get("base")
                        if isinstance(dtype_spec, dict)
                        else None
                    )
                    elem_dt = np.dtype(base_tag) if isinstance(base_tag, str) else np_dtype
                    init_raw = _to_le_bytes(encoded, elem_dt)
            else:
                init_raw = _to_le_bytes(arr_data, np_dtype)
        elif is_contiguous_bounded and total_elems > 0:
            fill_le = write_spec.get("fill_value_le")
            if fill_le is not None:
                init_raw = bytes(fill_le) * total_elems
            elif h5_kind == "bool":
                init_raw = bytes(total_elems)
            elif isinstance(dtype_spec, dict) and "size" in dtype_spec:
                init_raw = bytes(int(dtype_spec["size"]) * total_elems)
            elif isinstance(dtype_spec, dict) and dtype_spec.get("kind") == "enum":
                base_dt = dtype_from_tag(str(dtype_spec["base"]))
                init_raw = bytes(base_dt.itemsize * total_elems)
            elif np_dtype.itemsize > 0:
                init_raw = bytes(np_dtype.itemsize * total_elems)

        attr_tuples = _var_attr_tuples(attrs, dtype_spec, write_spec.get("fill_value_le"))
        editor.add_variable(
            full_name,
            list(dim_names),
            dtype_spec,
            raw_le_bytes=init_raw,
            chunks=write_spec["chunks"],
            deflate_level=write_spec["deflate_level"],
            shuffle=write_spec["shuffle"],
            fletcher32=write_spec["fletcher32"],
            no_fill=write_spec["no_fill"],
            fill_value_le=write_spec.get("fill_value_le"),
            attrs=attr_tuples or None,
            compression=write_spec["compression"],
            complevel=write_spec["complevel"],
        )
        if arr_data is not None and is_vlen_or_str:
            encoded_vlen = _encode_write_payload(
                arr_data, dtype_spec, np_dtype, h5_kind, fillvalue=fillvalue
            )
            editor.write_vlen_region(
                full_name,
                dtype_spec,
                [0] * len(eff_shape),
                list(eff_shape),
                encoded_vlen,
            )

    def create_dataset(
        self,
        name: str,
        shape: int | Sequence[int] | None = None,
        dtype: Any = None,
        data: Any = None,
        *,
        chunks: bool | int | Sequence[int] | None = None,
        compression: str | int | None = None,
        compression_opts: Any = None,
        shuffle: bool = False,
        fletcher32: bool = False,
        fillvalue: Any = None,
        maxshape: Sequence[int | None] | None = None,
        scaleoffset: int | None = None,
        track_times: bool | None = None,
        track_order: bool | None = None,
    ) -> Dataset:
        _ = (scaleoffset, track_times, track_order)
        root = self._require_open()
        with root._io_lock:
            if root._closed:
                raise ValueError("I/O operation on closed file")
            if root._mode == "r":
                raise OSError("Unable to create dataset (no write intent on file)")
            if root._editor is not None and root._editor.is_swmr_active():
                raise OSError("Unable to create dataset while SWMR write mode is active")

            norm = _normalize_hdf5_path(self._name, name)
            if norm == "/":
                raise ValueError("dataset name cannot be '/'")
            parts = [p for p in norm.strip("/").split("/") if p]
            target_group: Group = self.file
            if len(parts) > 1:
                target_group = self.file.require_group("/" + "/".join(parts[:-1]))
            leaf = parts[-1]
            resolved_path = _qualify_path(target_group._name, leaf)
            if leaf in target_group._children or leaf in target_group._links:
                raise ValueError(f"Unable to create dataset (name already exists: {norm!r})")

            eff_shape, dtype_spec, np_dtype, h5_kind, arr_data = (
                self._normalize_create_dataset_data(shape, dtype, data)
            )
            dtype_tag = dtype_spec if isinstance(dtype_spec, str) else "object"
            elem_sz = 16 if dtype_tag in {"string", "object"} else max(1, int(np_dtype.itemsize))
            eff_maxshape, eff_chunks, write_spec, storage_meta = (
                self._resolve_create_chunks_and_filters(
                    eff_shape,
                    maxshape,
                    chunks,
                    compression,
                    compression_opts,
                    shuffle,
                    fletcher32,
                    elem_size=elem_sz,
                )
            )
            write_spec["dtype_spec"] = dtype_spec

            fill_le: bytes | None = None
            attrs: dict[str, Any] = {}
            if fillvalue is not None and isinstance(dtype_spec, str) and dtype_spec not in {"string", "S1"}:
                fill_le = np.asarray(fillvalue, dtype=np_dtype.newbyteorder("<")).tobytes()
                attrs["_FillValue"] = np_dtype.type(fillvalue)
            write_spec["fill_value_le"] = fill_le

            dim_names = root._allocate_dims(eff_shape, eff_maxshape)
            staged_buf: np.ndarray | None = None
            if root._editor is not None:
                self._emit_created_dataset_to_editor(
                    root._editor,
                    resolved_path.lstrip("/"),
                    dim_names,
                    eff_shape,
                    eff_maxshape,
                    dtype_spec,
                    np_dtype,
                    h5_kind,
                    arr_data,
                    attrs,
                    write_spec,
                    fillvalue,
                )
            elif arr_data is not None:
                staged_buf = np.array(arr_data, copy=True)

            dset = Dataset(
                target_group,
                leaf,
                eff_shape,
                np_dtype,
                dtype_tag,
                h5_kind,
                attrs,
                dim_names=dim_names,
                maxshape=eff_maxshape,
                chunks=eff_chunks,
                storage=storage_meta,
                write_spec=write_spec,
                staged_data=staged_buf,
                fillvalue=fillvalue,
            )
            target_group._children[leaf] = dset
            root._dirty = True
            return dset

    def require_dataset(
        self,
        name: str,
        shape: Sequence[int],
        dtype: Any,
        exact: bool = False,
        **kwds: Any,
    ) -> Dataset:
        root = self._require_open()
        with root._io_lock:
            req_shape = tuple(int(s) for s in shape)
            req_dt = np.dtype(dtype)
            try:
                existing = self[name]
            except KeyError:
                return self.create_dataset(name, shape=req_shape, dtype=req_dt, **kwds)
            if not isinstance(existing, Dataset):
                raise TypeError(f"Incompatible object already exists at {name!r}")
            if existing.shape != req_shape:
                raise TypeError(f"Dataset shape {existing.shape} != requested {req_shape}")
            if exact and existing.dtype != req_dt:
                raise TypeError(f"Dataset dtype {existing.dtype} != requested {req_dt}")
            return existing

    def _walk_tree(self, func: Any, *, pass_obj: bool) -> Any:
        self._require_open()

        def _walk(grp: Group, prefix: str) -> Any:
            for cname, child in grp._children.items():
                rel = f"{prefix}/{cname}" if prefix else cname
                ret = func(rel, child) if pass_obj else func(rel)
                if ret is not None:
                    return ret
                if isinstance(child, Group):
                    sub = _walk(child, rel)
                    if sub is not None:
                        return sub
            return None

        return _walk(self, "")

    def visit(self, func: Any) -> Any:
        """Recursively visit every object name below this group."""
        return self._walk_tree(func, pass_obj=False)

    def visititems(self, func: Any) -> Any:
        """Recursively visit every ``(name, object)`` below this group."""
        return self._walk_tree(func, pass_obj=True)

    def _populate_group_entry(
        self,
        handle: NcFileHandle,
        dims_list: list[tuple[str, int, bool]],
        vars_list: list[Any],
        attrs: dict[str, Any],
    ) -> None:
        self._attrs_dict.clear()
        self._attrs_dict.update(attrs)
        self._children.clear()
        self._links.clear()
        if hasattr(handle, "group_links"):
            for lname, lkind, ltarget, lfile in handle.group_links(self._rel_path()):
                if lkind == "soft":
                    self._links[str(lname)] = SoftLink(str(ltarget))
                elif lkind == "external" and lfile is not None:
                    self._links[str(lname)] = ExternalLink(str(lfile), str(ltarget))
        unlim_set = {str(dn) for dn, _dsz, is_unlim in dims_list if is_unlim}
        for entry in vars_list:
            vname = str(entry["name"])
            vdims = tuple(str(d) for d in entry["dims"])
            vshape = tuple(int(s) for s in entry["shape"])
            vdtype_tag = str(entry["dtype"])
            vstorage = entry.get("storage")
            vattrs = dict(entry["attrs"])
            resolved_dt, h5_kind = _resolve_read_dtype(
                handle, vname, self._rel_path(), vdtype_tag, vshape
            )
            chunks_raw = vstorage.get("chunks") if isinstance(vstorage, Mapping) else None
            chunks_tup = tuple(int(c) for c in chunks_raw) if chunks_raw else None
            maxshape: tuple[int | None, ...] = tuple(
                None if dn in unlim_set else sz
                for dn, sz in zip(vdims, vshape, strict=False)
            )
            if len(maxshape) != len(vshape):
                maxshape = vshape
            self._children[vname] = Dataset(
                self,
                vname,
                vshape,
                resolved_dt,
                vdtype_tag,
                h5_kind,
                vattrs,
                dim_names=vdims,
                maxshape=maxshape,
                chunks=chunks_tup,
                storage=vstorage,
                fillvalue=vattrs.get("_FillValue"),
            )

    def _populate_from_handle(self, handle: NcFileHandle) -> None:
        entries = handle.walk_groups_metadata(group_path=self._rel_path(), schema_version=2)
        groups_by_path: dict[str, Group] = {self._name: self}
        for gpath, dims_list, vars_list, attrs, child_names in entries:
            grp = groups_by_path.get(gpath)
            if grp is None:
                continue
            grp._populate_group_entry(handle, dims_list, vars_list, attrs)
            for cname in child_names:
                if str(cname) in grp._links:
                    continue
                cpath = f"{gpath.rstrip('/')}/{cname}" if gpath != "/" else f"/{cname}"
                child = Group(grp, str(cname), cpath)
                grp._children[str(cname)] = child
                groups_by_path[cpath] = child

    def _collect_write_spec(
        self,
        dims_out: list[tuple[str, int, bool]],
        attrs_out: list[tuple[str, str | None, str | None, Any]],
        vars_out: list[dict[str, Any]],
        groups_out: list[str],
        links_out: list[tuple[str, str, str, str | None]],
    ) -> None:
        if self._name != "/":
            groups_out.append(self._name)
        for ak, av in self._attrs_dict.items():
            at, aval = _attr_value_and_tag(av)
            attrs_out.append((self._name, ak, at, aval))
        for lname, link in self._links.items():
            lpath = f"{self._name.rstrip('/')}/{lname}" if self._name != "/" else lname
            lpath = lpath.lstrip("/")
            if isinstance(link, SoftLink):
                links_out.append(("soft", lpath, link.path, None))
            elif isinstance(link, ExternalLink):
                links_out.append(("external", lpath, link.path, link.filename))
            elif isinstance(link, HardLink) and link.path:
                links_out.append(("hard", lpath, link.path.lstrip("/"), None))
        for child in self._children.values():
            if isinstance(child, Dataset):
                spec = child._write_spec or {}
                dtype_spec = spec.get("dtype_spec", child._dtype_tag)
                staged = child._staged_data if child._staged_data is not None else child._init_staged(child._shape)
                data_payload = _encode_write_payload(
                    staged,
                    dtype_spec,
                    child._dtype,
                    child._h5_kind,
                    fillvalue=child._fillvalue,
                )
                for dn, sz, max_d in zip(
                    child._dim_names, child._shape, child._maxshape, strict=True
                ):
                    dims_out.append((dn, int(sz), max_d is None))
                var_attrs = _var_attr_tuples(
                    child._attrs_dict, dtype_spec, spec.get("fill_value_le")
                )
                vars_out.append(
                    {
                        "name": child._name.lstrip("/"),
                        "dims": list(child._dim_names),
                        "dtype": dtype_spec,
                        "data": data_payload,
                        "chunks": spec.get("chunks"),
                        "deflate_level": spec.get("deflate_level"),
                        "shuffle": spec.get("shuffle"),
                        "fletcher32": spec.get("fletcher32"),
                        "no_fill": spec.get("no_fill"),
                        "fill_value_le": spec.get("fill_value_le"),
                        "compression": spec.get("compression"),
                        "complevel": spec.get("complevel"),
                        "attrs": var_attrs,
                    }
                )
            else:
                child._collect_write_spec(dims_out, attrs_out, vars_out, groups_out, links_out)

    def _h5_member_parts(
        self,
    ) -> tuple[list[tuple[str, tuple[int, ...], str]], list[tuple[str, int]]]:
        datasets: list[tuple[str, tuple[int, ...], str]] = []
        groups: list[tuple[str, int]] = []
        for cname, child in self._children.items():
            if isinstance(child, Dataset):
                datasets.append((cname, child._shape, str(child._dtype)))
            else:
                groups.append((cname, len(child._children)))
        return datasets, groups

    def __repr__(self) -> str:
        from ._repr import render_closed_text, render_h5_group_text

        if self.file._closed:
            return render_closed_text("netcdfrust.compat_h5py.Group", self._name)
        datasets, groups = self._h5_member_parts()
        return render_h5_group_text(
            "netcdfrust.compat_h5py.Group",
            self._name,
            datasets=datasets,
            groups=groups,
            attrs=self._attrs_dict,
        )

    def _repr_html_(self) -> str:
        from ._repr import render_closed_html, render_h5_group_html

        if self.file._closed:
            return render_closed_html("netcdfrust.compat_h5py.Group", self._name)
        datasets, groups = self._h5_member_parts()
        return render_h5_group_html(
            "netcdfrust.compat_h5py.Group",
            self._name,
            datasets=datasets,
            groups=groups,
            attrs=self._attrs_dict,
        )


class File(Group):
    """``h5py.File`` compatible container backed by pure-Rust HDF5 reader/writer."""

    def __init__(
        self,
        name: str | os.PathLike[str] | io.BytesIO | bytes | bytearray | memoryview,
        mode: str = "r",
        driver: str | None = None,
        libver: Any = None,
        userblock_size: int | None = None,
        swmr: bool = False,
        locking: bool | str | None = None,
        *,
        phony_dims: str | None = "sort",
        security: Any = None,
        storage_mode: str = "auto",
        chunk_cache_bytes: int = 64 * 1024 * 1024,
        chunk_cache_slots: int = 521,
        lossy_metadata: bool = False,
        num_threads: int | None = None,
        io_concurrency: int | None = None,
        io_prefetch_bytes: int | None = None,
        policy: Any = None,
        max_chunk_bytes: int | None = None,
        max_object_header_bytes: int | None = None,
        max_metadata_cache_bytes: int | None = None,
        allow_external_files: bool = False,
        allow_external_links: bool = False,
        external_base_dir: str | os.PathLike[str] | None = None,
        filter_registry: Any = None,
        **kwargs: Any,
    ) -> None:
        if kwargs:
            unexpected = ", ".join(repr(k) for k in sorted(kwargs))
            raise TypeError(
                f"File.__init__() got unexpected keyword argument(s): {unexpected}. "
                "Remove unsupported keyword arguments or pass only supported File() options."
            )
        if mode not in _VALID_FILE_MODES:
            raise ValueError(f"Invalid mode {mode!r}; must be one of {sorted(_VALID_FILE_MODES)}")
        if driver not in _VALID_DRIVERS:
            raise ValueError(f"Unsupported HDF5 driver {driver!r}")
        req_userblock = (
            _validate_userblock_size(userblock_size) if userblock_size is not None else None
        )
        super().__init__(None, "/", "/")

        if isinstance(name, (str, os.PathLike)):
            path_str = os.fspath(name)
            self._stream: Any = None
        else:
            path_str = ""
            self._stream = name
        self._filename = path_str
        self._mode: Literal["r", "r+", "w", "w-", "x", "a"] = cast(
            Literal["r", "r+", "w", "w-", "x", "a"], mode
        )
        self._driver = driver or "sec2"
        self._libver = libver if libver is not None else ("earliest", "latest")
        self._swmr = bool(swmr)
        self._userblock_size = 0
        self._file_locking = _resolve_locking_mode(locking)
        self._phony_dims = normalize_phony_dims(phony_dims)
        self._security = security
        self._storage_mode = storage_mode
        self._chunk_cache_bytes = chunk_cache_bytes
        self._chunk_cache_slots = chunk_cache_slots
        self._lossy_metadata = lossy_metadata
        self._num_threads = num_threads
        self._io_concurrency = io_concurrency
        self._io_prefetch_bytes = io_prefetch_bytes
        self._policy = policy
        self._max_chunk_bytes = max_chunk_bytes
        self._max_object_header_bytes = max_object_header_bytes
        self._max_metadata_cache_bytes = max_metadata_cache_bytes
        self._allow_external_files = allow_external_files
        self._allow_external_links = allow_external_links
        self._external_base_dir = external_base_dir
        self._filter_registry = filter_registry
        self._io_lock = threading.RLock()
        self._handle: NcFileHandle | None = None
        self._editor: Nc4Editor | None = None
        self._closed = False
        self._dirty = False
        self._dim_seq = 0
        self._used_dims: set[str] = set()
        self._memory_bytes: bytes | None = None

        if mode == "r":
            detected_ub = _detect_hdf5_userblock_size(name)
            if req_userblock is not None and req_userblock != detected_ub:
                raise ValueError(
                    f"userblock_size {req_userblock} does not match existing file userblock_size {detected_ub}"
                )
            self._userblock_size = detected_ub
            handle, resolved = self._open_read_handle(name)
            if resolved is not None:
                self._filename = resolved
            self._handle = handle
            self._populate_from_handle(handle)
            return

        if mode in {"w-", "x"} and path_str and os.path.exists(path_str):
            raise FileExistsError(f"Unable to create file (file already exists: {path_str!r})")
        if mode == "r+" and not (path_str and os.path.exists(path_str)):
            raise FileNotFoundError(f"Unable to open file (file does not exist: {path_str!r})")

        if mode in {"r+", "a"} and path_str and os.path.exists(path_str):
            detected_ub = _detect_hdf5_userblock_size(path_str)
            if req_userblock is not None and req_userblock != detected_ub:
                raise ValueError(
                    f"userblock_size {req_userblock} does not match existing file userblock_size {detected_ub}"
                )
            self._userblock_size = detected_ub
            handle, _ = self._open_read_handle(path_str)
            self._handle = handle
            self._populate_from_handle(handle)
            self._handle = None
            del handle
            self._editor = Nc4Editor.open(path_str, swmr=self._swmr)
            self._used_dims = set(self._editor.dimension_names())
            self._dim_seq = len(self._used_dims)
        else:
            self._userblock_size = req_userblock or 0

    def _open_read_handle(self, target: Any) -> tuple[NcFileHandle, str | None]:
        eff_storage = "file" if self._swmr else self._storage_mode
        eff_locking = "none" if self._swmr else self._file_locking
        eff_consistency = "ignore" if self._swmr else None
        return open_handle(
            target,
            chunk_cache_bytes=self._chunk_cache_bytes,
            chunk_cache_slots=self._chunk_cache_slots,
            lossy_metadata=self._lossy_metadata,
            num_threads=self._num_threads,
            storage_mode=eff_storage,
            file_locking=eff_locking,
            consistency_policy=eff_consistency,
            max_chunk_bytes=self._max_chunk_bytes,
            max_object_header_bytes=self._max_object_header_bytes,
            max_metadata_cache_bytes=self._max_metadata_cache_bytes,
            allow_external_files=self._allow_external_files,
            allow_external_links=self._allow_external_links,
            external_base_dir=self._external_base_dir,
            phony_dims=self._phony_dims,
            filter_registry=self._filter_registry,
            security=self._security,
            io_concurrency=self._io_concurrency,
            io_prefetch_bytes=self._io_prefetch_bytes,
            policy=self._policy,
        )

    def _allocate_dims(
        self,
        shape: tuple[int, ...],
        maxshape: tuple[int | None, ...],
    ) -> tuple[str, ...]:
        names: list[str] = []
        for _sz, _mx in zip(shape, maxshape, strict=True):
            while True:
                cand = f"__h5_dim_{self._dim_seq}"
                self._dim_seq += 1
                if cand not in self._used_dims:
                    self._used_dims.add(cand)
                    names.append(cand)
                    break
        return tuple(names)

    def _with_read_handle(self, reader: Any) -> Any:
        with self._io_lock:
            if self._editor is None:
                raise ValueError("I/O operation on closed file")
            if self._swmr and self._editor.is_swmr_active():
                self._editor.swmr_flush()
                swmr_handle, _ = self._open_read_handle(self._filename)
                try:
                    return reader(swmr_handle)
                finally:
                    del swmr_handle
            self._editor.close()
            self._editor = None
            handle: NcFileHandle | None = None
            orig_exc: BaseException | None = None
            try:
                handle, _ = self._open_read_handle(self._filename)
                return reader(handle)
            except BaseException as exc:
                orig_exc = exc
                raise
            finally:
                del handle
                try:
                    self._editor = Nc4Editor.open(self._filename, swmr=self._swmr)
                except Exception:
                    self._closed = True
                    if orig_exc is None:
                        raise

    @property
    def filename(self) -> str:
        return self._filename

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def driver(self) -> str:
        return self._driver

    @property
    def libver(self) -> Any:
        return self._libver

    @property
    def userblock_size(self) -> int:
        return self._userblock_size

    @property
    def swmr_mode(self) -> bool:
        if self._editor is not None:
            return self._editor.is_swmr_active()
        return self._swmr

    @swmr_mode.setter
    def swmr_mode(self, value: bool) -> None:
        with self._io_lock:
            if self._closed:
                raise ValueError("I/O operation on closed file")
            if not value:
                if self.swmr_mode:
                    raise ValueError("Cannot exit SWMR mode once activated; close the file instead")
                return
            if self._mode == "r":
                raise ValueError("Cannot enable SWMR write mode on a read-only file")
            if self._editor is not None and self._editor.is_swmr_active():
                return
            self._swmr = True
            if self._editor is None:
                self._write_staged_spec(reopen_editor=True)
            else:
                self._editor.enter_swmr_write()

    def __bool__(self) -> bool:
        return not self._closed

    def _build_spec(self) -> dict[str, Any]:
        dims_out: list[tuple[str, int, bool]] = []
        attrs_out: list[tuple[str, str | None, str | None, Any]] = []
        vars_out: list[dict[str, Any]] = []
        groups_out: list[str] = []
        links_out: list[tuple[str, str, str, str | None]] = []
        self._collect_write_spec(dims_out, attrs_out, vars_out, groups_out, links_out)
        spec: dict[str, Any] = {
            "format": "NETCDF4",
            "fill_mode": "fill",
            "allow_zero_fixed_dims": True,
            "dims": dims_out,
            "attrs": attrs_out,
            "vars": vars_out,
            "groups": groups_out,
        }
        if links_out:
            spec["links"] = links_out
        if self._userblock_size > 0:
            spec["userblock_size"] = self._userblock_size
        return spec

    def _clear_staged_buffers(self, grp: Group) -> None:
        for child in grp._children.values():
            if isinstance(child, Dataset):
                child._staged_data = None
            else:
                self._clear_staged_buffers(child)

    def _write_staged_spec(self, *, reopen_editor: bool) -> None:
        spec = self._build_spec()
        is_in_memory = (self._driver == "core" and not self._filename) or (
            self._stream is not None and not self._filename
        )
        if is_in_memory:
            if reopen_editor and self._swmr:
                raise ValueError("SWMR write mode requires a filesystem-backed file")
            raw = write_nc_dataset_spec(None, spec, diskless_bytes=True)
            self._memory_bytes = raw
            if callable(getattr(self._stream, "write", None)):
                if callable(getattr(self._stream, "seek", None)):
                    try:
                        self._stream.seek(0)
                    except (io.UnsupportedOperation, OSError):
                        pass
                self._stream.write(raw)
                if callable(getattr(self._stream, "truncate", None)):
                    try:
                        self._stream.truncate(len(raw))
                    except (io.UnsupportedOperation, OSError):
                        pass
            return

        write_nc_dataset_spec(self._filename, spec, diskless_bytes=False)
        if reopen_editor:
            self._clear_staged_buffers(self)
            self._editor = Nc4Editor.open(self._filename, swmr=self._swmr)

    def flush(self) -> None:
        """Flush pending buffered creates and writes to storage."""
        with self._io_lock:
            if self._closed:
                raise ValueError("I/O operation on closed file")
            if self._mode == "r":
                return
            if self._editor is not None:
                if self._swmr:
                    self._editor.swmr_flush()
                else:
                    self._editor.close()
                    self._editor = Nc4Editor.open(self._filename, swmr=False)
                self._dirty = False
                return
            self._write_staged_spec(reopen_editor=True)
            self._dirty = False

    def close(self) -> None:
        """Flush changes (if writable) and release underlying file handles."""
        with self._io_lock:
            if self._closed:
                return
            if self._mode != "r":
                if self._editor is not None:
                    self._editor.close()
                    self._editor = None
                elif self._dirty or self._mode in {"w", "w-", "x", "a"}:
                    self._write_staged_spec(reopen_editor=False)
            self._handle = None
            self._closed = True
            self._dirty = False

    def __enter__(self) -> File:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def __repr__(self) -> str:
        from ._repr import display_source_name, render_closed_text, render_h5_group_text

        label = display_source_name(self._filename) or self._name
        if self._closed:
            return render_closed_text("netcdfrust.compat_h5py.File", label)
        datasets, groups = self._h5_member_parts()
        return render_h5_group_text(
            "netcdfrust.compat_h5py.File",
            label,
            badges=[f"mode={self._mode}"],
            datasets=datasets,
            groups=groups,
            attrs=self._attrs_dict,
        )

    def _repr_html_(self) -> str:
        from ._repr import display_source_name, render_closed_html, render_h5_group_html

        label = display_source_name(self._filename) or self._name
        if self._closed:
            return render_closed_html("netcdfrust.compat_h5py.File", label)
        datasets, groups = self._h5_member_parts()
        return render_h5_group_html(
            "netcdfrust.compat_h5py.File",
            label,
            badges=[f"mode={self._mode}"],
            datasets=datasets,
            groups=groups,
            attrs=self._attrs_dict,
        )


__all__ = [
    "AttributeManager",
    "DEFAULT_MAX_USERBLOCK_BYTES",
    "Dataset",
    "Datatype",
    "ExternalLink",
    "File",
    "Group",
    "HardLink",
    "SoftLink",
    "check_dtype",
    "check_enum_dtype",
    "check_string_dtype",
    "check_vlen_dtype",
    "enum_dtype",
    "is_hdf5",
    "special_dtype",
    "string_dtype",
    "vlen_dtype",
]
