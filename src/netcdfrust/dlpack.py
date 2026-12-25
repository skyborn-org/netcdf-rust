"""Zero-copy DLPack v1.0, PEP 3118 tensor export, and GPU chunk-DMA planning.

Pure-Rust CPU buffers are exported without extra C dependencies or eager imports
of NumPy, PyTorch, JAX, CuPy, or CUDA runtimes.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace as _dc_replace
import importlib
import importlib.util
import math
import struct
import sys
import threading
from typing import Any, Literal, Protocol, runtime_checkable

from ._netcdfrust_rs import (
    DlpackTensor,
    UnsupportedEncodingError,
    UnsupportedFilterError,
    dlpack_abi_version,
    dlpack_live_buffer_count,
)

MemoryOrder = Literal["C", "F"]

K_DL_CPU = 1
K_DL_CUDA = 2

_DLPACK_NUMERIC_DTYPES = frozenset(
    {"i1", "u1", "S1", "i2", "u2", "i4", "u4", "i8", "u8", "f4", "f8"}
)
_DTYPE_STRUCT_FMT: dict[str, str] = {
    "i1": "b",
    "u1": "B",
    "S1": "B",
    "i2": "h",
    "u2": "H",
    "i4": "i",
    "u4": "I",
    "i8": "q",
    "u8": "Q",
    "f4": "f",
    "f8": "d",
}

_HDF5_FILTER_DEFLATE = 1
_HDF5_FILTER_SHUFFLE = 2
_HDF5_FILTER_LZ4 = 32004
_HDF5_FILTER_ZSTD = 32015

_GPU_COMPRESSOR_FILTER_IDS: dict[int, str] = {
    _HDF5_FILTER_DEFLATE: "deflate",
    _HDF5_FILTER_LZ4: "lz4",
    _HDF5_FILTER_ZSTD: "zstd",
}
_GPU_SUPPORTED_FILTER_IDS = frozenset(
    {
        _HDF5_FILTER_DEFLATE,
        _HDF5_FILTER_SHUFFLE,
        _HDF5_FILTER_LZ4,
        _HDF5_FILTER_ZSTD,
    }
)

_DEFAULT_CUDA_MAX_BATCH_BYTES = 64 * 1024 * 1024
_DEFAULT_CUDA_COALESCE_GAP_BYTES = 65536
_DEFAULT_CUDA_MAX_CHUNKS_PER_BATCH = 1024


class CudaRuntimeUnavailableError(RuntimeError):
    """Raised when a CUDA/GPUDirect device transfer is requested without a runtime."""


def _validate_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _validate_non_negative_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return int(value)


def parse_dlpack_device(device: str | tuple[int, int] | None) -> tuple[int, int]:
    """Parse a DLPack device specifier (``None``, ``"cpu"``, ``"cuda:0"``, or ``(type, id)``)."""
    if device is None:
        return (K_DL_CPU, 0)
    if isinstance(device, tuple):
        if len(device) != 2 or any(isinstance(x, bool) or not isinstance(x, int) for x in device):
            raise ValueError(f"dl_device tuple must be (device_type, device_id), got {device!r}")
        dev_type, dev_id = int(device[0]), int(device[1])
        if dev_type == K_DL_CPU:
            if dev_id != 0:
                raise ValueError(f"CPU DLPack device_id must be 0, got {dev_id}")
            return (K_DL_CPU, 0)
        if dev_type == K_DL_CUDA:
            if dev_id < 0:
                raise ValueError(f"CUDA device_id must be non-negative, got {dev_id}")
            return (K_DL_CUDA, dev_id)
        raise ValueError(f"unsupported DLPack device_type {dev_type}; expected CPU (1) or CUDA (2)")
    if not isinstance(device, str):
        raise TypeError(f"device must be a str, (int, int) tuple, or None; got {type(device).__name__!r}")

    norm = device.strip().lower()
    if norm in {"cpu", "cpu:0"}:
        return (K_DL_CPU, 0)
    if norm.startswith("cpu:"):
        raw_id = norm.split(":", 1)[1]
        raise ValueError(f"CPU DLPack device_id must be 0, got {raw_id!r}")
    if norm == "cuda":
        return (K_DL_CUDA, 0)
    if norm.startswith("cuda:"):
        raw_id = norm.split(":", 1)[1]
        try:
            dev_id = int(raw_id)
        except ValueError as exc:
            raise ValueError(f"invalid CUDA device specifier {device!r}") from exc
        if dev_id < 0:
            raise ValueError(f"CUDA device_id must be non-negative, got {dev_id}")
        return (K_DL_CUDA, dev_id)
    raise ValueError(f"unsupported DLPack device {device!r}; expected 'cpu' or 'cuda[:<id>]'")


@dataclass(frozen=True)
class CudaDeviceStagingConfig:
    """Explicit configuration for chunk-offset GPU DMA planning and device staging."""

    device: str | tuple[int, int] = "cuda:0"
    max_batch_bytes: int = _DEFAULT_CUDA_MAX_BATCH_BYTES
    max_coalesce_gap_bytes: int = _DEFAULT_CUDA_COALESCE_GAP_BYTES
    max_chunks_per_batch: int = _DEFAULT_CUDA_MAX_CHUNKS_PER_BATCH
    prefer_gpudirect_cufile: bool = True
    allow_host_staging_fallback: bool = True
    require_direct_dma: bool = False
    fallback_on_unsupported_codec: bool = True
    allow_gpu_decompression: bool = True

    def __post_init__(self) -> None:
        _ = parse_dlpack_device(self.device)
        object.__setattr__(
            self,
            "max_batch_bytes",
            _validate_positive_int(self.max_batch_bytes, "max_batch_bytes"),
        )
        object.__setattr__(
            self,
            "max_coalesce_gap_bytes",
            _validate_non_negative_int(self.max_coalesce_gap_bytes, "max_coalesce_gap_bytes"),
        )
        object.__setattr__(
            self,
            "max_chunks_per_batch",
            _validate_positive_int(self.max_chunks_per_batch, "max_chunks_per_batch"),
        )
        for flag_name in (
            "prefer_gpudirect_cufile",
            "allow_host_staging_fallback",
            "require_direct_dma",
            "fallback_on_unsupported_codec",
            "allow_gpu_decompression",
        ):
            object.__setattr__(self, flag_name, bool(getattr(self, flag_name)))

    @property
    def dl_device(self) -> tuple[int, int]:
        return parse_dlpack_device(self.device)

    def replace(self, **changes: Any) -> CudaDeviceStagingConfig:
        """Return a new validated ``CudaDeviceStagingConfig`` with updated fields."""
        return _dc_replace(self, **changes)

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> CudaDeviceStagingConfig:
        """Construct a validated ``CudaDeviceStagingConfig`` from a mapping."""
        return cls(**dict(mapping))

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration fields to a plain dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class ChunkDmaExtent:
    """One file-backed chunk or contiguous segment scheduled for DMA transfer."""

    chunk_index: int
    chunk_coords: tuple[int, ...]
    file_offset: int
    byte_length: int
    device_offset: int
    filter_mask: int
    direct_dma_eligible: bool


@dataclass(frozen=True)
class ChunkDmaBatch:
    """Offset-sorted, gap-coalesced batch of chunk DMA extents."""

    batch_index: int
    file_offset: int
    span_bytes: int
    payload_bytes: int
    gap_bytes: int
    extents: tuple[ChunkDmaExtent, ...]


@dataclass(frozen=True)
class ChunkDmaPlan:
    """Planned GPU DMA schedule derived from a variable's zero-read chunk manifest."""

    variable_name: str
    source_path: str | None
    layout: str
    dtype: str
    byte_order: str | None
    element_size: int
    dataset_shape: tuple[int, ...]
    chunk_shape: tuple[int, ...]
    filters: tuple[dict[str, Any], ...]
    direct_dma_eligible: bool
    ineligible_reason: str | None
    batches: tuple[ChunkDmaBatch, ...]
    total_chunks: int
    total_bytes: int
    config: CudaDeviceStagingConfig
    gpu_decompress_eligible: bool = False

    def summary(self) -> dict[str, Any]:
        """Return a lightweight JSON-serializable summary of this DMA plan."""
        return {
            "variable_name": self.variable_name,
            "source_path": self.source_path,
            "layout": self.layout,
            "dtype": self.dtype,
            "byte_order": self.byte_order,
            "element_size": self.element_size,
            "dataset_shape": list(self.dataset_shape),
            "chunk_shape": list(self.chunk_shape),
            "direct_dma_eligible": self.direct_dma_eligible,
            "gpu_decompress_eligible": self.gpu_decompress_eligible,
            "ineligible_reason": self.ineligible_reason,
            "batch_count": len(self.batches),
            "total_chunks": self.total_chunks,
            "total_bytes": self.total_bytes,
            "device": self.config.dl_device,
        }


@dataclass(frozen=True)
class RawChunkRecord:
    """Metadata and optional raw compressed bytes for one on-disk chunk."""

    chunk_coords: tuple[int, ...]
    element_offsets: tuple[int, ...]
    file_offset: int
    byte_length: int
    filter_mask: int
    data: bytes | None = None


@dataclass(frozen=True)
class RawChunkBatch:
    """Batched raw on-disk chunk metadata and optional compressed payloads."""

    variable_name: str
    source_path: str | None
    layout: str
    dtype: str
    byte_order: str | None
    element_size: int
    dataset_shape: tuple[int, ...]
    chunk_shape: tuple[int, ...]
    chunk_grid_shape: tuple[int, ...]
    fill_value: bytes | None
    filters: tuple[dict[str, Any], ...]
    chunks: tuple[RawChunkRecord, ...]
    total_bytes: int

    def summary(self) -> dict[str, Any]:
        """Return a lightweight JSON-serializable summary of this raw chunk batch."""
        return {
            "variable_name": self.variable_name,
            "source_path": self.source_path,
            "layout": self.layout,
            "dtype": self.dtype,
            "byte_order": self.byte_order,
            "element_size": self.element_size,
            "dataset_shape": list(self.dataset_shape),
            "chunk_shape": list(self.chunk_shape),
            "chunk_grid_shape": list(self.chunk_grid_shape),
            "chunk_count": len(self.chunks),
            "total_bytes": self.total_bytes,
            "has_bytes": any(c.data is not None for c in self.chunks),
        }


@runtime_checkable
class GpuDecompressionBackend(Protocol):
    """Optional runtime hook for GPU-side compressed chunk DMA, decompression, and scatter."""

    def supports_filters(
        self,
        filters: Sequence[Mapping[str, Any]],
        dtype: str,
        byte_order: str | None,
    ) -> bool: ...

    def dma_and_decompress_chunks(
        self,
        plan: ChunkDmaPlan,
        raw_batch: RawChunkBatch,
        *,
        dev_id: int,
        selections: list[tuple[bool, int, int, int]] | None = None,
        order: MemoryOrder = "C",
    ) -> Any: ...


_GPU_BACKEND_LOCK = threading.RLock()
_REGISTERED_GPU_BACKEND: GpuDecompressionBackend | None = None


def register_gpu_decompression_backend(backend: GpuDecompressionBackend) -> None:
    """Register a process-level optional GPU decompression backend hook."""
    if not isinstance(backend, GpuDecompressionBackend):
        raise TypeError(
            "backend must implement GpuDecompressionBackend "
            "(supports_filters and dma_and_decompress_chunks)"
        )
    global _REGISTERED_GPU_BACKEND
    with _GPU_BACKEND_LOCK:
        _REGISTERED_GPU_BACKEND = backend


def unregister_gpu_decompression_backend() -> None:
    """Clear any registered process-level GPU decompression backend hook."""
    global _REGISTERED_GPU_BACKEND
    with _GPU_BACKEND_LOCK:
        _REGISTERED_GPU_BACKEND = None


def get_gpu_decompression_backend() -> GpuDecompressionBackend | None:
    """Return the currently registered GPU decompression backend hook, or ``None``."""
    with _GPU_BACKEND_LOCK:
        return _REGISTERED_GPU_BACKEND


@dataclass(frozen=True)
class CudaRuntimeInfo:
    """Diagnostic summary of optional CUDA / GPUDirect Storage runtime availability."""

    available: bool
    provider: str | None
    gpudirect_cufile: bool
    device_count: int
    reason: str | None = None


def _resolve_handle_and_group(
    source: Any,
    group: str | None,
    *,
    required_attrs: tuple[str, ...],
) -> tuple[Any, str | None]:
    if callable(getattr(source, "_require_open_handle", None)):
        handle = source._require_open_handle()
    elif hasattr(source, "_handle"):
        handle = source._handle
        if handle is None:
            raise RuntimeError("NetcdfDataset is closed")
    elif all(hasattr(source, attr) for attr in required_attrs):
        handle = source
    else:
        raise TypeError(f"Expected NcFileHandle or NetcdfDataset, got {type(source).__name__!r}")

    base_raw = getattr(source, "_group_path", None)
    base = base_raw.strip("/") if isinstance(base_raw, str) else ""
    if group is None:
        eff_group = base or None
    elif group.startswith("/"):
        eff_group = group.strip("/") or None
    else:
        rel = group.strip("/")
        eff_group = f"{base}/{rel}" if base and rel else (base or rel or None)
    return handle, eff_group


def _resolve_source_path(source: Any) -> str | None:
    if hasattr(source, "_source_path"):
        val = getattr(source, "_source_path")
        return str(val) if val else None
    fp = getattr(source, "filepath", None)
    if callable(fp):
        val = fp()
        return str(val) if val else None
    return None


def _is_kvikio_available() -> bool:
    if "kvikio" in sys.modules:
        return sys.modules["kvikio"] is not None
    return importlib.util.find_spec("kvikio") is not None


def _normalize_selections(
    selections: list[tuple[bool, int, int, int]] | None,
    dataset_shape: tuple[int, ...],
) -> list[tuple[bool, int, int, int]]:
    if selections is None:
        return [(True, 0, int(d), 1) for d in dataset_shape]
    if len(selections) != len(dataset_shape):
        raise ValueError(
            f"selections rank ({len(selections)}) does not match dataset rank ({len(dataset_shape)})"
        )
    out: list[tuple[bool, int, int, int]] = []
    for ax, ((is_slice, start, stop, step), dim_len) in enumerate(
        zip(selections, dataset_shape, strict=True)
    ):
        dim_i = int(dim_len)
        if not is_slice:
            idx = int(start)
            if idx < 0:
                idx += dim_i
            if idx < 0 or idx >= dim_i:
                raise IndexError(f"index {start} out of bounds for axis {ax} with size {dim_i}")
            out.append((False, idx, idx + 1, 1))
            continue
        step_i = int(step)
        if step_i <= 0:
            raise ValueError(f"selection step must be positive, got {step}")
        s_start, s_stop, s_step = slice(int(start), int(stop), step_i).indices(dim_i)
        out.append((True, s_start, s_stop, s_step))
    return out


def _is_full_selection(
    selections: list[tuple[bool, int, int, int]] | None,
    dataset_shape: tuple[int, ...],
) -> bool:
    if selections is None:
        return True
    if len(selections) != len(dataset_shape):
        return False
    for (is_slice, start, stop, step), dim_len in zip(
        _normalize_selections(selections, dataset_shape), dataset_shape, strict=True
    ):
        if not is_slice or start != 0 or stop != dim_len or step != 1:
            return False
    return True


def _filters_gpu_supported(
    filters: Sequence[Mapping[str, Any]],
    dtype: str,
    byte_order: str | None,
) -> bool:
    if dtype not in _DLPACK_NUMERIC_DTYPES:
        return False
    if byte_order == ">" and dtype not in {"i1", "u1", "S1"}:
        return False
    compressor_count = 0
    for flt in filters:
        fid = int(flt.get("id", -1))
        if fid not in _GPU_SUPPORTED_FILTER_IDS:
            return False
        if fid in _GPU_COMPRESSOR_FILTER_IDS:
            compressor_count += 1
    return compressor_count <= 1


def _check_gpu_decompress_eligibility(manifest: Mapping[str, Any]) -> bool:
    if str(manifest.get("layout", "")) != "chunked":
        return False
    return _filters_gpu_supported(
        manifest.get("filters") or (),
        str(manifest.get("dtype", "")),
        manifest.get("byte_order"),
    )


def _intersecting_chunk_coords(
    selections: list[tuple[bool, int, int, int]],
    dataset_shape: tuple[int, ...],
    chunk_shape: tuple[int, ...],
    chunk_grid_shape: tuple[int, ...],
) -> list[list[int]]:
    if not dataset_shape:
        return [[]]
    norm_sel = _normalize_selections(selections, dataset_shape)
    per_axis: list[list[int]] = []
    for (is_slice, start, stop, step), dim_len, cdim, gdim in zip(
        norm_sel, dataset_shape, chunk_shape, chunk_grid_shape, strict=True
    ):
        if dim_len == 0 or cdim <= 0 or gdim <= 0:
            return []
        if not is_slice:
            per_axis.append([int(start // cdim)])
            continue
        if start >= stop:
            return []
        c_start = start // cdim
        last_idx = start + ((stop - 1 - start) // step) * step
        c_end = min(gdim - 1, last_idx // cdim)
        if step <= cdim:
            per_axis.append(list(range(int(c_start), int(c_end) + 1)))
        else:
            coords_set = sorted({int(pos // cdim) for pos in range(start, stop, step)})
            per_axis.append(coords_set)

    out: list[list[int]] = [[]]
    for axis_coords in per_axis:
        out = [prefix + [c] for prefix in out for c in axis_coords]
    return out


def read_raw_chunks(
    source: Any,
    var_name: str,
    *,
    group: str | None = None,
    chunk_coords: Sequence[Sequence[int]] | None = None,
    selections: list[tuple[bool, int, int, int]] | None = None,
    include_bytes: bool = True,
) -> RawChunkBatch:
    """Read batched raw on-disk chunk metadata and optional compressed payloads.

    Zero CPU decompression is performed and the decoded chunk cache is not touched,
    making this the direct entry point for GPUDirect Storage (``kvikio``) and
    GPU codec runtimes (``nvcomp`` / ``cupy``).
    """
    handle, eff_group = _resolve_handle_and_group(
        source, group, required_attrs=("read_raw_chunks", "variable_manifest")
    )
    source_path = _resolve_source_path(source)
    eff_coords: list[list[int]] | None = None
    if chunk_coords is not None:
        eff_coords = [[int(c) for c in coord] for coord in chunk_coords]
    elif selections is not None:
        manifest = handle.variable_manifest(var_name, group_path=eff_group)
        ds_shape = tuple(int(d) for d in manifest.get("dataset_shape", ()))
        ch_shape = tuple(int(c) for c in manifest.get("chunk_shape", ()))
        cg_shape = tuple(int(g) for g in manifest.get("chunk_grid_shape", ()))
        if not _is_full_selection(selections, ds_shape):
            eff_coords = _intersecting_chunk_coords(selections, ds_shape, ch_shape, cg_shape)

    raw = handle.read_raw_chunks(
        var_name,
        group_path=eff_group,
        chunk_coords=eff_coords,
        include_bytes=bool(include_bytes),
    )
    offsets = [int(x) for x in raw.get("offsets", ())]
    lengths = [int(x) for x in raw.get("lengths", ())]
    filter_masks = [int(x) for x in raw.get("filter_masks", ())]
    coords_list = raw.get("chunk_coords", ())
    elem_offs_list = raw.get("element_offsets", ())
    data_list = raw.get("data")

    records: list[RawChunkRecord] = []
    total_bytes = 0
    for idx, (off, length) in enumerate(zip(offsets, lengths, strict=True)):
        fmask = filter_masks[idx] if idx < len(filter_masks) else 0
        ccoord = tuple(int(c) for c in coords_list[idx]) if idx < len(coords_list) else ()
        eoff = tuple(int(e) for e in elem_offs_list[idx]) if idx < len(elem_offs_list) else ()
        payload = data_list[idx] if (data_list is not None and idx < len(data_list)) else None
        records.append(
            RawChunkRecord(
                chunk_coords=ccoord,
                element_offsets=eoff,
                file_offset=off,
                byte_length=length,
                filter_mask=fmask,
                data=payload,
            )
        )
        total_bytes += length

    return RawChunkBatch(
        variable_name=str(raw.get("variable_name", var_name)),
        source_path=source_path,
        layout=str(raw.get("layout", "")),
        dtype=str(raw.get("dtype", "")),
        byte_order=raw.get("byte_order"),
        element_size=int(raw.get("element_size", 0)),
        dataset_shape=tuple(int(d) for d in raw.get("dataset_shape", ())),
        chunk_shape=tuple(int(c) for c in raw.get("chunk_shape", ())),
        chunk_grid_shape=tuple(int(g) for g in raw.get("chunk_grid_shape", ())),
        fill_value=raw.get("fill_value"),
        filters=tuple(dict(f) for f in (raw.get("filters") or ())),
        chunks=tuple(records),
        total_bytes=total_bytes,
    )


def _decode_fill_scalar(
    xp: Any,
    dtype_str: str,
    fill_value: bytes | None,
) -> Any:
    dt = xp.dtype(dtype_str)
    if fill_value is not None and len(fill_value) == dt.itemsize:
        endian = dtype_str[0] if dtype_str and dtype_str[0] in "<>=" else "<"
        base = dtype_str[1:] if dtype_str and dtype_str[0] in "<>=" else dtype_str
        fmt = _DTYPE_STRUCT_FMT.get(base)
        if fmt is not None:
            return struct.unpack(f"{endian}{fmt}", fill_value)[0]
    return 0


def scatter_decompressed_chunks(
    xp: Any,
    raw_batch: RawChunkBatch,
    chunk_byte_buffers: Sequence[Any],
    *,
    selections: list[tuple[bool, int, int, int]] | None = None,
    order: MemoryOrder = "C",
) -> Any:
    """Scatter decompressed 1D–4D chunk byte buffers directly into a selection-sized array on ``xp``.

    Allocates only the output selection shape (never the full un-sliced dataset
    shape), handles trailing edge chunks, sparse missing chunks (initialized
    from ``raw_batch.fill_value``), negative slice bounds/indices, HDF5 byte
    order, and ``C``/``F`` contiguous memory layout without host bounce copies
    when ``xp`` is a device array module such as ``cupy``.
    """
    dtype_str = "u1" if raw_batch.dtype == "S1" else f"{raw_batch.byte_order or '<'}{raw_batch.dtype}"
    fill_scalar = _decode_fill_scalar(xp, dtype_str, raw_batch.fill_value)
    dataset_shape = raw_batch.dataset_shape
    norm_sel = _normalize_selections(selections, dataset_shape)
    out_shape = tuple(
        max(0, (s_stop - s_start + s_step - 1) // s_step)
        for is_slice, s_start, s_stop, s_step in norm_sel
        if is_slice
    )
    out = xp.full(out_shape, fill_scalar, dtype=dtype_str)
    if math.prod(out_shape) == 0:
        return xp.asfortranarray(out) if (order == "F" and out.ndim > 1) else out

    chunk_shape = raw_batch.chunk_shape
    elem_size = max(1, raw_batch.element_size)
    expected_chunk_bytes = math.prod(chunk_shape) * elem_size

    for rec, raw_u8 in zip(raw_batch.chunks, chunk_byte_buffers, strict=True):
        dst_key: list[slice] = []
        src_key: list[int | slice] = []
        intersects = True
        for (is_slice, s_start, s_stop, s_step), origin, cdim, ddim in zip(
            norm_sel, rec.element_offsets, chunk_shape, dataset_shape, strict=True
        ):
            orig_i = int(origin)
            valid = min(int(cdim), max(0, int(ddim) - orig_i))
            chunk_end = orig_i + valid
            if not is_slice:
                if not (orig_i <= s_start < chunk_end):
                    intersects = False
                    break
                src_key.append(s_start - orig_i)
                continue
            lo = max(s_start, orig_i)
            hi = min(s_stop, chunk_end)
            if lo >= hi:
                intersects = False
                break
            k_first = (lo - s_start + s_step - 1) // s_step
            first_ds = s_start + k_first * s_step
            if first_ds >= hi:
                intersects = False
                break
            k_last = (hi - 1 - s_start) // s_step
            last_ds = s_start + k_last * s_step
            src_key.append(slice(first_ds - orig_i, last_ds - orig_i + 1, s_step))
            dst_key.append(slice(k_first, k_last + 1))
        if not intersects:
            continue
        if int(raw_u8.nbytes) < expected_chunk_bytes:
            raise ValueError(
                f"decompressed chunk {rec.chunk_coords} has {int(raw_u8.nbytes)} bytes, "
                f"expected at least {expected_chunk_bytes}"
            )
        chunk_view = raw_u8[:expected_chunk_bytes].view(dtype_str).reshape(chunk_shape)
        if dst_key:
            out[tuple(dst_key)] = chunk_view[tuple(src_key)]
        else:
            out[()] = chunk_view[tuple(src_key)]

    if order == "F" and out.ndim > 1:
        return xp.asfortranarray(out)
    return out


class KvikioNvcompBackend:
    """Optional GPU backend combining ``kvikio.CuFile``, ``nvcomp``, and ``cupy``.

    All GPU libraries are imported lazily inside ``dma_and_decompress_chunks`` so
    CPU wheels incur zero CUDA/C dependencies.
    """

    def supports_filters(
        self,
        filters: Sequence[Mapping[str, Any]],
        dtype: str,
        byte_order: str | None,
    ) -> bool:
        return _filters_gpu_supported(filters, dtype, byte_order)

    @staticmethod
    def _import_nvcomp() -> Any:
        try:
            return importlib.import_module("nvidia.nvcomp")
        except ImportError:
            return importlib.import_module("nvcomp")

    @staticmethod
    def _read_u8_slice(cur: Any, start: int, length: int) -> bytes:
        sl = cur[start : start + length]
        if hasattr(sl, "get"):
            return bytes(sl.get().tobytes())
        return bytes(sl.tobytes())

    @classmethod
    def _strip_zlib_frame_device(cls, cur: Any) -> Any:
        nbytes = int(cur.nbytes)
        if nbytes < 6:
            raise ValueError(
                f"HDF5 deflate chunk shorter than 6-byte zlib frame ({nbytes} bytes)"
            )
        cmf, flg = cls._read_u8_slice(cur, 0, 2)
        if (cmf & 0x0F) != 8 or (cmf >> 4) > 7 or (((cmf << 8) | flg) % 31) != 0:
            raise ValueError(
                f"invalid RFC 1950 zlib header in HDF5 deflate chunk: 0x{cmf:02x}{flg:02x}"
            )
        hdr_len = 6 if (flg & 0x20) else 2
        if nbytes < hdr_len + 4:
            raise ValueError(f"HDF5 deflate chunk truncated ({nbytes} bytes)")
        return cur[hdr_len : nbytes - 4]

    @classmethod
    def _decode_lz4_framed_device(cls, cupy: Any, nvcomp: Any, cur: Any) -> Any:
        nbytes = int(cur.nbytes)
        if nbytes < 8:
            raise ValueError(f"HDF5 LZ4 chunk shorter than 8-byte header ({nbytes} bytes)")
        (orig_size,) = struct.unpack(">Q", cls._read_u8_slice(cur, 0, 8))
        if orig_size == 0:
            return cupy.empty((0,), dtype=cupy.uint8)
        codec = nvcomp.Codec(algorithm="lz4")
        blocks: list[Any] = []
        pos = 8
        decoded_total = 0
        while pos < nbytes and decoded_total < orig_size:
            if pos + 8 > nbytes:
                raise ValueError("HDF5 LZ4 chunk has truncated block header")
            orig_block_size, comp_size = struct.unpack(">II", cls._read_u8_slice(cur, pos, 8))
            pos += 8
            if decoded_total + orig_block_size > orig_size:
                raise ValueError("HDF5 LZ4 block exceeds declared original size")
            if orig_block_size == 0 and comp_size == 0:
                raise ValueError("HDF5 LZ4 empty block makes no progress")
            if pos + comp_size > nbytes:
                raise ValueError("HDF5 LZ4 chunk has truncated block payload")
            block_slice = cur[pos : pos + comp_size]
            pos += comp_size
            if comp_size == orig_block_size:
                blocks.append(block_slice)
            else:
                dec = cupy.asarray(codec.decode(block_slice), dtype=cupy.uint8).ravel()
                if int(dec.nbytes) != orig_block_size:
                    raise ValueError(
                        f"HDF5 LZ4 block decoded to {int(dec.nbytes)} bytes, expected {orig_block_size}"
                    )
                blocks.append(dec)
            decoded_total += orig_block_size
        if decoded_total != orig_size:
            raise ValueError(
                f"HDF5 LZ4 decoded {decoded_total} bytes, expected declared {orig_size}"
            )
        return blocks[0] if len(blocks) == 1 else cupy.concatenate(blocks)

    @classmethod
    def _reverse_device_filters(
        cls,
        cupy: Any,
        nvcomp: Any,
        dev_u8: Any,
        filters: Sequence[Mapping[str, Any]],
        filter_mask: int,
        element_size: int,
        uncompressed_bytes: int,
    ) -> Any:
        cur = dev_u8
        # HDF5 filter pipelines decode in reverse order of encoding.
        for idx in range(len(filters) - 1, -1, -1):
            if filter_mask & (1 << idx):
                continue
            flt = filters[idx]
            fid = int(flt.get("id", -1))
            if fid == _HDF5_FILTER_DEFLATE:
                raw_deflate = cls._strip_zlib_frame_device(cur)
                decoded = nvcomp.Codec(algorithm="deflate").decode(raw_deflate)
                cur = cupy.asarray(decoded, dtype=cupy.uint8).ravel()
            elif fid == _HDF5_FILTER_LZ4:
                cur = cls._decode_lz4_framed_device(cupy, nvcomp, cur)
            elif fid == _HDF5_FILTER_ZSTD:
                decoded = nvcomp.Codec(algorithm="zstd").decode(cur)
                cur = cupy.asarray(decoded, dtype=cupy.uint8).ravel()
            elif fid == _HDF5_FILTER_SHUFFLE:
                cd = flt.get("client_data") or ()
                width = int(cd[0]) if cd else element_size
                if width <= 0:
                    raise ValueError(f"invalid HDF5 shuffle element width: {width}")
                if width > 1:
                    n_elems = int(cur.nbytes) // width
                    complete = n_elems * width
                    if complete > 0:
                        unshuffled = cur[:complete].reshape(width, n_elems).T.ravel()
                        if complete < int(cur.nbytes):
                            cur = cupy.concatenate([unshuffled, cur[complete:]])
                        else:
                            cur = unshuffled
            else:
                raise UnsupportedFilterError(f"GPU backend does not support HDF5 filter id {fid}")
        if int(cur.nbytes) < uncompressed_bytes:
            raise ValueError(
                f"GPU-decoded chunk has {int(cur.nbytes)} bytes, expected {uncompressed_bytes}"
            )
        return cur

    def dma_and_decompress_chunks(
        self,
        plan: ChunkDmaPlan,
        raw_batch: RawChunkBatch,
        *,
        dev_id: int,
        selections: list[tuple[bool, int, int, int]] | None = None,
        order: MemoryOrder = "C",
    ) -> Any:
        from contextlib import nullcontext

        cupy = importlib.import_module("cupy")
        needs_nvcomp = any(
            int(f.get("id", -1)) in _GPU_COMPRESSOR_FILTER_IDS for f in raw_batch.filters
        )
        nvcomp = self._import_nvcomp() if needs_nvcomp else None
        use_cufile = (
            plan.config.prefer_gpudirect_cufile
            and raw_batch.source_path is not None
            and raw_batch.layout == "chunked"
            and _is_kvikio_available()
        )
        kvikio = importlib.import_module("kvikio") if use_cufile else None

        uncompressed_bytes = math.prod(raw_batch.chunk_shape) * max(1, raw_batch.element_size)
        decoded_chunks: list[Any] = []

        with cupy.cuda.Device(dev_id):
            cf_ctx = (
                kvikio.CuFile(raw_batch.source_path, "r")
                if (kvikio is not None and raw_batch.source_path is not None)
                else nullcontext(None)
            )
            with cf_ctx as cf:
                for rec in raw_batch.chunks:
                    if cf is not None:
                        dev_raw = cupy.empty((rec.byte_length,), dtype=cupy.uint8)
                        cf.pread(dev_raw, size=rec.byte_length, file_offset=rec.file_offset)
                    else:
                        if rec.data is None:
                            raise RuntimeError(
                                "RawChunkBatch has no payload bytes and CuFile direct DMA is unavailable"
                            )
                        dev_raw = cupy.asarray(memoryview(rec.data), dtype=cupy.uint8)
                    decoded = self._reverse_device_filters(
                        cupy,
                        nvcomp,
                        dev_raw,
                        raw_batch.filters,
                        rec.filter_mask,
                        raw_batch.element_size,
                        uncompressed_bytes,
                    )
                    decoded_chunks.append(decoded)

            return scatter_decompressed_chunks(
                cupy,
                raw_batch,
                decoded_chunks,
                selections=selections,
                order=order,
            )


def _auto_detect_gpu_decompression_backend(rt: CudaRuntimeInfo) -> GpuDecompressionBackend | None:
    if not rt.available or rt.provider not in {"kvikio+cupy", "cupy"}:
        return None
    import importlib

    for mod_name in ("nvidia.nvcomp", "nvcomp"):
        try:
            importlib.import_module(mod_name)
            return KvikioNvcompBackend()
        except Exception:
            continue
    return None


def _check_direct_dma_eligibility(
    manifest: Mapping[str, Any],
    *,
    selections: list[tuple[bool, int, int, int]] | None,
) -> tuple[bool, str | None]:
    dtype_tag = str(manifest["dtype"])
    if dtype_tag not in _DLPACK_NUMERIC_DTYPES:
        return False, "unsupported_dtype"
    filters = manifest.get("filters") or []
    filter_masks = manifest.get("filter_masks")
    has_active_filter = bool(filters) or (
        filter_masks is not None and any(int(m) != 0 for m in filter_masks)
    )
    if has_active_filter:
        return False, "compressed_or_filtered"
    byte_order = manifest.get("byte_order")
    elem_size = int(manifest.get("element_size", 0))
    if byte_order == ">" and elem_size > 1:
        return False, "non_little_endian"
    layout = str(manifest.get("layout", ""))
    if manifest.get("inline_data") is not None or layout == "compact":
        return False, "compact_inline"
    if layout == "classic_record":
        return False, "record_interleaved"
    if layout not in {"chunked", "contiguous", "classic_contiguous"}:
        return False, "unsupported_layout"
    dataset_shape = tuple(int(d) for d in manifest.get("dataset_shape", ()))
    if not _is_full_selection(selections, dataset_shape):
        return False, "partial_selection"
    if math.prod(dataset_shape) == 0:
        return True, None
    if int(manifest.get("chunk_count", 0)) == 0:
        return False, "empty_or_zero_chunks"
    return True, None


def _compute_device_byte_offset(
    coords: Sequence[int],
    chunk_shape: Sequence[int],
    dataset_shape: Sequence[int],
    element_size: int,
) -> int:
    if not coords or not chunk_shape or not dataset_shape:
        return 0
    linear_elem = 0
    stride = 1
    for ax in range(len(dataset_shape) - 1, -1, -1):
        origin = int(coords[ax]) * int(chunk_shape[ax])
        linear_elem += origin * stride
        stride *= max(1, int(dataset_shape[ax]))
    return linear_elem * max(1, element_size)


def _coalesce_chunk_batches(
    extents: list[ChunkDmaExtent],
    config: CudaDeviceStagingConfig,
) -> tuple[ChunkDmaBatch, ...]:
    if not extents:
        return ()
    ordered = sorted(extents, key=lambda e: (e.file_offset, e.chunk_index))
    batches: list[ChunkDmaBatch] = []
    cur: list[ChunkDmaExtent] = []
    batch_start = 0
    batch_end = 0
    payload_bytes = 0
    gap_bytes = 0

    for ext in ordered:
        ext_end = ext.file_offset + ext.byte_length
        if not cur:
            cur = [ext]
            batch_start = ext.file_offset
            batch_end = ext_end
            payload_bytes = ext.byte_length
            gap_bytes = 0
            continue
        gap = max(0, ext.file_offset - batch_end)
        new_end = max(batch_end, ext_end)
        new_span = new_end - batch_start
        can_merge = (
            gap <= config.max_coalesce_gap_bytes
            and new_span <= config.max_batch_bytes
            and len(cur) < config.max_chunks_per_batch
        )
        if can_merge:
            cur.append(ext)
            batch_end = new_end
            payload_bytes += ext.byte_length
            gap_bytes += gap
        else:
            batches.append(
                ChunkDmaBatch(
                    batch_index=len(batches),
                    file_offset=batch_start,
                    span_bytes=batch_end - batch_start,
                    payload_bytes=payload_bytes,
                    gap_bytes=gap_bytes,
                    extents=tuple(cur),
                )
            )
            cur = [ext]
            batch_start = ext.file_offset
            batch_end = ext_end
            payload_bytes = ext.byte_length
            gap_bytes = 0

    if cur:
        batches.append(
            ChunkDmaBatch(
                batch_index=len(batches),
                file_offset=batch_start,
                span_bytes=batch_end - batch_start,
                payload_bytes=payload_bytes,
                gap_bytes=gap_bytes,
                extents=tuple(cur),
            )
        )
    return tuple(batches)


def _raise_for_ineligible_direct_dma(plan: ChunkDmaPlan) -> None:
    reason = plan.ineligible_reason or "unsupported_layout"
    if reason == "compressed_or_filtered":
        filter_names = [str(f.get("name") or f.get("id")) for f in plan.filters]
        raise UnsupportedFilterError(
            f"Direct GPUDirect/CUDA chunk DMA for variable {plan.variable_name!r} "
            f"cannot bypass HDF5 filter pipeline {filter_names!r}; "
            "enable allow_host_staging_fallback=True and fallback_on_unsupported_codec=True "
            "or set require_direct_dma=False"
        )
    raise UnsupportedEncodingError(
        f"Direct GPUDirect/CUDA chunk DMA is ineligible for variable {plan.variable_name!r} "
        f"(reason={reason!r}, layout={plan.layout!r}, dtype={plan.dtype!r}, "
        f"byte_order={plan.byte_order!r}); set require_direct_dma=False to use host-staged transfer"
    )


def plan_chunk_dma(
    source: Any,
    var_name: str,
    *,
    group: str | None = None,
    selections: list[tuple[bool, int, int, int]] | None = None,
    config: CudaDeviceStagingConfig | None = None,
) -> ChunkDmaPlan:
    """Build an offset-sorted, gap-coalesced DMA transfer plan from a variable's chunk manifest."""
    eff_cfg = config if config is not None else CudaDeviceStagingConfig()
    handle, eff_group = _resolve_handle_and_group(
        source, group, required_attrs=("variable_manifest",)
    )
    manifest = handle.variable_manifest(var_name, group_path=eff_group)
    source_path = _resolve_source_path(source)
    dataset_shape = tuple(int(d) for d in manifest.get("dataset_shape", ()))
    chunk_shape = tuple(int(c) for c in manifest.get("chunk_shape", ()))
    filters = tuple(dict(f) for f in (manifest.get("filters") or ()))
    element_size = int(manifest.get("element_size", 0))
    direct_eligible, reason = _check_direct_dma_eligibility(manifest, selections=selections)
    gpu_decompress_eligible = _check_gpu_decompress_eligibility(manifest)

    offsets = [int(x) for x in manifest.get("offsets", ())]
    lengths = [int(x) for x in manifest.get("lengths", ())]
    filter_masks = [int(x) for x in manifest.get("filter_masks", ())]
    coords = manifest.get("chunk_coords", ())

    extents: list[ChunkDmaExtent] = []
    total_bytes = 0
    for idx, (off, length) in enumerate(zip(offsets, lengths, strict=True)):
        fmask = filter_masks[idx] if idx < len(filter_masks) else 0
        ccoord = tuple(int(c) for c in coords[idx]) if idx < len(coords) else ()
        dev_off = _compute_device_byte_offset(ccoord, chunk_shape, dataset_shape, element_size)
        extents.append(
            ChunkDmaExtent(
                chunk_index=idx,
                chunk_coords=ccoord,
                file_offset=off,
                byte_length=length,
                device_offset=dev_off,
                filter_mask=fmask,
                direct_dma_eligible=direct_eligible and fmask == 0,
            )
        )
        total_bytes += length

    batches = _coalesce_chunk_batches(extents, eff_cfg)
    plan = ChunkDmaPlan(
        variable_name=str(manifest.get("variable_name", var_name)),
        source_path=source_path,
        layout=str(manifest.get("layout", "")),
        dtype=str(manifest.get("dtype", "")),
        byte_order=manifest.get("byte_order"),
        element_size=element_size,
        dataset_shape=dataset_shape,
        chunk_shape=chunk_shape,
        filters=filters,
        direct_dma_eligible=direct_eligible,
        ineligible_reason=reason,
        batches=batches,
        total_chunks=len(extents),
        total_bytes=total_bytes,
        config=eff_cfg,
        gpu_decompress_eligible=gpu_decompress_eligible,
    )
    if eff_cfg.require_direct_dma and not plan.direct_dma_eligible and math.prod(dataset_shape) > 0:
        _raise_for_ineligible_direct_dma(plan)
    return plan


def cuda_runtime_info() -> CudaRuntimeInfo:
    """Probe optional CUDA / GPUDirect Storage providers without failing on CPU hosts."""
    import importlib

    try:
        kvikio = importlib.import_module("kvikio")
        cupy = importlib.import_module("cupy")
        count = int(cupy.cuda.runtime.getDeviceCount())
        if count > 0:
            _ = kvikio
            return CudaRuntimeInfo(
                available=True,
                provider="kvikio+cupy",
                gpudirect_cufile=True,
                device_count=count,
            )
    except Exception:
        pass

    try:
        cupy = importlib.import_module("cupy")
        count = int(cupy.cuda.runtime.getDeviceCount())
        if count > 0:
            return CudaRuntimeInfo(
                available=True,
                provider="cupy",
                gpudirect_cufile=False,
                device_count=count,
            )
    except Exception:
        pass

    try:
        torch = importlib.import_module("torch")
        if bool(torch.cuda.is_available()):
            count = int(torch.cuda.device_count())
            if count > 0:
                return CudaRuntimeInfo(
                    available=True,
                    provider="torch",
                    gpudirect_cufile=False,
                    device_count=count,
                )
    except Exception:
        pass

    return CudaRuntimeInfo(
        available=False,
        provider=None,
        gpudirect_cufile=False,
        device_count=0,
        reason=(
            "No active CUDA/cuFile runtime detected (checked optional kvikio, cupy, and torch CUDA). "
            "CPU wheels ship without mandatory C/CUDA libraries; install an optional CUDA backend "
            "or pass device='cpu'."
        ),
    )


def _execute_cuda_transfer(
    source: Any,
    handle: Any,
    eff_group: str | None,
    var_name: str,
    plan: ChunkDmaPlan,
    *,
    group: str | None,
    selections: list[tuple[bool, int, int, int]] | None,
    order: MemoryOrder,
    read_only: bool,
    dev_id: int,
    gpu_backend: GpuDecompressionBackend | None = None,
) -> Any:
    cfg = plan.config
    if plan.dtype not in _DLPACK_NUMERIC_DTYPES:
        raise TypeError(f"DLPack export does not support NetCDF dtype {plan.dtype!r}")
    is_empty = math.prod(plan.dataset_shape) == 0

    explicit_or_reg_backend = (
        gpu_backend if gpu_backend is not None else get_gpu_decompression_backend()
    )
    rt: CudaRuntimeInfo | None = None
    active_backend: GpuDecompressionBackend | None = None
    if cfg.allow_gpu_decompression and plan.layout == "chunked":
        if explicit_or_reg_backend is not None:
            if explicit_or_reg_backend.supports_filters(plan.filters, plan.dtype, plan.byte_order):
                active_backend = explicit_or_reg_backend
        elif plan.gpu_decompress_eligible:
            rt = cuda_runtime_info()
            candidate = _auto_detect_gpu_decompression_backend(rt)
            if candidate is not None and candidate.supports_filters(
                plan.filters, plan.dtype, plan.byte_order
            ):
                if dev_id >= rt.device_count:
                    raise ValueError(
                        f"CUDA device index {dev_id} out of range (detected {rt.device_count} CUDA device(s))"
                    )
                active_backend = candidate

    if active_backend is not None:
        can_cufile = (
            cfg.prefer_gpudirect_cufile
            and plan.source_path is not None
            and (rt.gpudirect_cufile if rt is not None else _is_kvikio_available())
        )
        raw_batch = read_raw_chunks(
            source,
            var_name,
            group=group,
            selections=selections,
            include_bytes=not can_cufile,
        )
        return active_backend.dma_and_decompress_chunks(
            plan,
            raw_batch,
            dev_id=dev_id,
            selections=selections,
            order=order,
        )

    if not plan.direct_dma_eligible and not is_empty:
        if cfg.require_direct_dma or not cfg.allow_host_staging_fallback or (
            plan.ineligible_reason == "compressed_or_filtered" and not cfg.fallback_on_unsupported_codec
        ):
            _raise_for_ineligible_direct_dma(plan)

    if rt is None:
        rt = cuda_runtime_info()

    if not rt.available:
        raise CudaRuntimeUnavailableError(
            f"Cannot stage variable {var_name!r} to DLPack device 'cuda:{dev_id}': {rt.reason} "
            f"(plan={plan.summary()!r})"
        )
    if dev_id >= rt.device_count:
        raise ValueError(
            f"CUDA device index {dev_id} out of range (detected {rt.device_count} CUDA device(s))"
        )

    import importlib

    can_linear_cufile = (
        cfg.prefer_gpudirect_cufile
        and rt.gpudirect_cufile
        and plan.direct_dma_eligible
        and plan.source_path is not None
        and not is_empty
        and (order == "C" or len(plan.dataset_shape) <= 1)
    )
    if (
        can_linear_cufile
        and plan.layout in {"contiguous", "classic_contiguous"}
        and len(plan.batches) == 1
        and plan.batches[0].gap_bytes == 0
    ):
        kvikio = importlib.import_module("kvikio")
        cupy = importlib.import_module("cupy")
        assert plan.source_path is not None

        dt_str = "u1" if plan.dtype == "S1" else f"<{plan.dtype}"
        with cupy.cuda.Device(dev_id):
            dev_arr = cupy.empty(plan.dataset_shape, dtype=dt_str, order=order)
            with kvikio.CuFile(plan.source_path, "r") as cf:
                batch = plan.batches[0]
                cf.pread(dev_arr, size=batch.span_bytes, file_offset=batch.file_offset)
            return dev_arr
    if (
        can_linear_cufile
        and plan.layout == "chunked"
        and len(plan.dataset_shape) == 1
        and plan.chunk_shape is not None
        and len(plan.chunk_shape) == 1
        and plan.chunk_shape[0] > 0
        and plan.total_chunks == math.ceil(plan.dataset_shape[0] / plan.chunk_shape[0])
    ):
        kvikio = importlib.import_module("kvikio")
        cupy = importlib.import_module("cupy")
        assert plan.source_path is not None

        dt_str = "u1" if plan.dtype == "S1" else f"<{plan.dtype}"
        with cupy.cuda.Device(dev_id):
            dev_arr = cupy.empty(plan.dataset_shape, dtype=dt_str, order=order)
            dev_bytes = dev_arr.ravel().view(cupy.uint8)
            total_dev_bytes = int(dev_bytes.nbytes)
            with kvikio.CuFile(plan.source_path, "r") as cf:
                for batch in plan.batches:
                    for ext in batch.extents:
                        remaining = total_dev_bytes - int(ext.device_offset)
                        if remaining <= 0:
                            continue
                        xfer_len = min(int(ext.byte_length), remaining)
                        cf.pread(
                            dev_bytes[ext.device_offset : ext.device_offset + xfer_len],
                            size=xfer_len,
                            file_offset=ext.file_offset,
                        )
            return dev_arr
    if (
        can_linear_cufile
        and plan.layout == "chunked"
        and len(plan.dataset_shape) >= 2
        and plan.chunk_shape
        and not plan.filters
    ):
        cupy = importlib.import_module("cupy")
        if hasattr(cupy, "full"):
            raw_batch = read_raw_chunks(
                source,
                var_name,
                group=group,
                selections=selections,
                include_bytes=False,
            )
            return KvikioNvcompBackend().dma_and_decompress_chunks(
                plan,
                raw_batch,
                dev_id=dev_id,
                selections=selections,
                order=order,
            )

    norm_sel = _normalize_selections(selections, plan.dataset_shape) if selections is not None else None
    cpu_tensor = handle.read_tensor(
        var_name,
        group_path=eff_group,
        selections=norm_sel,
        order=order,
        read_only=read_only,
    )
    if rt.provider in {"cupy", "kvikio+cupy"}:
        cupy = importlib.import_module("cupy")
        with cupy.cuda.Device(dev_id):
            try:
                return cupy.asarray(cupy.from_dlpack(cpu_tensor))
            except Exception:
                return cupy.asarray(memoryview(cpu_tensor))
    torch = importlib.import_module("torch")
    return torch.from_dlpack(cpu_tensor).to(device=f"cuda:{dev_id}")


def _resolve_device_and_handle(
    source: Any,
    group: str | None,
    device: str | tuple[int, int] | None,
    staging_config: CudaDeviceStagingConfig | None,
) -> tuple[tuple[int, int], Any, str | None]:
    eff_device = (
        staging_config.dl_device
        if (device is None and staging_config is not None)
        else parse_dlpack_device(device)
    )
    handle, eff_group = _resolve_handle_and_group(
        source, group, required_attrs=("read_tensor", "read_dlpack")
    )
    return eff_device, handle, eff_group


def _normalize_handle_selections(
    handle: Any,
    source: Any,
    var_name: str,
    eff_group: str | None,
    selections: list[tuple[bool, int, int, int]] | None,
) -> list[tuple[bool, int, int, int]] | None:
    if selections is None:
        return None
    if hasattr(handle, "variable_manifest"):
        manifest = handle.variable_manifest(var_name, group_path=eff_group)
        dataset_shape = tuple(int(d) for d in manifest.get("dataset_shape", ()))
        return _normalize_selections(selections, dataset_shape)
    vars_map = getattr(source, "variables", None)
    if isinstance(vars_map, Mapping) and var_name in vars_map:
        shape = getattr(vars_map[var_name], "shape", None)
        if shape is not None:
            return _normalize_selections(selections, tuple(int(d) for d in shape))
    return selections


def read_tensor(
    source: Any,
    var_name: str,
    *,
    group: str | None = None,
    selections: list[tuple[bool, int, int, int]] | None = None,
    order: MemoryOrder = "C",
    read_only: bool = False,
    device: str | tuple[int, int] | None = None,
    staging_config: CudaDeviceStagingConfig | None = None,
    gpu_backend: GpuDecompressionBackend | None = None,
) -> Any:
    """Read a numeric NetCDF variable into a zero-copy ``DlpackTensor`` or CUDA device tensor."""
    eff_device, handle, eff_group = _resolve_device_and_handle(
        source, group, device, staging_config
    )
    if eff_device == (K_DL_CPU, 0):
        norm_sel = _normalize_handle_selections(
            handle, source, var_name, eff_group, selections
        )
        return handle.read_tensor(
            var_name,
            group_path=eff_group,
            selections=norm_sel,
            order=order,
            read_only=read_only,
        )

    eff_cfg = (
        staging_config.replace(device=eff_device)
        if staging_config is not None
        else CudaDeviceStagingConfig(device=eff_device)
    )
    plan_cfg = (
        eff_cfg.replace(require_direct_dma=False)
        if (eff_cfg.allow_gpu_decompression and eff_cfg.require_direct_dma)
        else eff_cfg
    )
    plan = plan_chunk_dma(
        source,
        var_name,
        group=group,
        selections=selections,
        config=plan_cfg,
    )
    if plan_cfg is not eff_cfg:
        plan = _dc_replace(plan, config=eff_cfg)
    return _execute_cuda_transfer(
        source,
        handle,
        eff_group,
        var_name,
        plan,
        group=group,
        selections=selections,
        order=order,
        read_only=read_only,
        dev_id=eff_device[1],
        gpu_backend=gpu_backend,
    )


def read_dlpack(
    source: Any,
    var_name: str,
    *,
    group: str | None = None,
    selections: list[tuple[bool, int, int, int]] | None = None,
    order: MemoryOrder = "C",
    read_only: bool = False,
    max_version: tuple[int, int] | None = None,
    copy: bool | None = None,
    device: str | tuple[int, int] | None = None,
    staging_config: CudaDeviceStagingConfig | None = None,
    gpu_backend: GpuDecompressionBackend | None = None,
) -> Any:
    """Read a numeric NetCDF variable directly into a DLPack ``PyCapsule``."""
    eff_device, handle, eff_group = _resolve_device_and_handle(
        source, group, device, staging_config
    )
    if eff_device == (K_DL_CPU, 0):
        norm_sel = _normalize_handle_selections(
            handle, source, var_name, eff_group, selections
        )
        return handle.read_dlpack(
            var_name,
            group_path=eff_group,
            selections=norm_sel,
            order=order,
            read_only=read_only,
            max_version=max_version,
            copy=copy,
        )

    dev_tensor = read_tensor(
        source,
        var_name,
        group=group,
        selections=selections,
        order=order,
        read_only=read_only,
        device=eff_device,
        staging_config=staging_config,
        gpu_backend=gpu_backend,
    )
    if max_version is not None or copy is not None:
        return dev_tensor.__dlpack__(max_version=max_version, copy=copy)
    return dev_tensor.__dlpack__()


def to_dlpack_capsule(
    tensor: DlpackTensor,
    *,
    stream: Any = None,
    max_version: tuple[int, int] | None = None,
    dl_device: tuple[int, int] | None = None,
    copy: bool | None = None,
) -> Any:
    """Export a ``DlpackTensor`` as a versioned or legacy DLPack ``PyCapsule``."""
    return tensor.__dlpack__(
        stream=stream,
        max_version=max_version,
        dl_device=dl_device,
        copy=copy,
    )


__all__ = [
    "ChunkDmaBatch",
    "ChunkDmaExtent",
    "ChunkDmaPlan",
    "CudaDeviceStagingConfig",
    "CudaRuntimeInfo",
    "CudaRuntimeUnavailableError",
    "DlpackTensor",
    "GpuDecompressionBackend",
    "K_DL_CPU",
    "K_DL_CUDA",
    "KvikioNvcompBackend",
    "MemoryOrder",
    "RawChunkBatch",
    "RawChunkRecord",
    "cuda_runtime_info",
    "dlpack_abi_version",
    "dlpack_live_buffer_count",
    "get_gpu_decompression_backend",
    "parse_dlpack_device",
    "plan_chunk_dma",
    "read_dlpack",
    "read_raw_chunks",
    "read_tensor",
    "register_gpu_decompression_backend",
    "scatter_decompressed_chunks",
    "to_dlpack_capsule",
    "unregister_gpu_decompression_backend",
]
