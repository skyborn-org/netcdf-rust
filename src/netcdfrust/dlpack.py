"""Zero-copy DLPack v1.0, PEP 3118 tensor export, and GPU chunk-DMA planning.

Pure-Rust CPU buffers are exported without extra C dependencies or eager imports
of NumPy, PyTorch, JAX, CuPy, or CUDA runtimes.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace as _dc_replace
import math
from typing import Any, Literal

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
            "ineligible_reason": self.ineligible_reason,
            "batch_count": len(self.batches),
            "total_chunks": self.total_chunks,
            "total_bytes": self.total_bytes,
            "device": self.config.dl_device,
        }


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


def _is_full_selection(
    selections: list[tuple[bool, int, int, int]] | None,
    dataset_shape: tuple[int, ...],
) -> bool:
    if selections is None:
        return True
    if len(selections) != len(dataset_shape):
        return False
    for (is_slice, start, stop, step), dim_len in zip(selections, dataset_shape, strict=True):
        if not is_slice or start != 0 or stop != dim_len or step != 1:
            return False
    return True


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
    handle: Any,
    eff_group: str | None,
    var_name: str,
    plan: ChunkDmaPlan,
    *,
    selections: list[tuple[bool, int, int, int]] | None,
    order: MemoryOrder,
    read_only: bool,
    dev_id: int,
) -> Any:
    cfg = plan.config
    if plan.dtype not in _DLPACK_NUMERIC_DTYPES:
        raise TypeError(f"DLPack export does not support NetCDF dtype {plan.dtype!r}")
    is_empty = math.prod(plan.dataset_shape) == 0
    if not plan.direct_dma_eligible and not is_empty:
        if cfg.require_direct_dma or not cfg.allow_host_staging_fallback or (
            plan.ineligible_reason == "compressed_or_filtered" and not cfg.fallback_on_unsupported_codec
        ):
            _raise_for_ineligible_direct_dma(plan)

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

    cpu_tensor = handle.read_tensor(
        var_name,
        group_path=eff_group,
        selections=selections,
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
) -> Any:
    """Read a numeric NetCDF variable into a zero-copy ``DlpackTensor`` or CUDA device tensor."""
    eff_device, handle, eff_group = _resolve_device_and_handle(
        source, group, device, staging_config
    )
    if eff_device == (K_DL_CPU, 0):
        return handle.read_tensor(
            var_name,
            group_path=eff_group,
            selections=selections,
            order=order,
            read_only=read_only,
        )

    eff_cfg = (
        staging_config.replace(device=eff_device)
        if staging_config is not None
        else CudaDeviceStagingConfig(device=eff_device)
    )
    plan = plan_chunk_dma(
        source,
        var_name,
        group=group,
        selections=selections,
        config=eff_cfg,
    )
    return _execute_cuda_transfer(
        handle,
        eff_group,
        var_name,
        plan,
        selections=selections,
        order=order,
        read_only=read_only,
        dev_id=eff_device[1],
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
) -> Any:
    """Read a numeric NetCDF variable directly into a DLPack ``PyCapsule``."""
    eff_device, handle, eff_group = _resolve_device_and_handle(
        source, group, device, staging_config
    )
    if eff_device == (K_DL_CPU, 0):
        return handle.read_dlpack(
            var_name,
            group_path=eff_group,
            selections=selections,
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
    "K_DL_CPU",
    "K_DL_CUDA",
    "MemoryOrder",
    "cuda_runtime_info",
    "dlpack_abi_version",
    "dlpack_live_buffer_count",
    "parse_dlpack_device",
    "plan_chunk_dma",
    "read_dlpack",
    "read_tensor",
    "to_dlpack_capsule",
]
