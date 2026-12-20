"""Zero-copy DLPack v1.0 and PEP 3118 tensor export helpers.

Pure-Rust CPU buffers are exported without extra C dependencies or eager imports
of NumPy, PyTorch, JAX, or CuPy.
"""

from __future__ import annotations

from typing import Any, Literal

from ._netcdfrust_rs import DlpackTensor, dlpack_abi_version, dlpack_live_buffer_count

MemoryOrder = Literal["C", "F"]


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


def read_tensor(
    source: Any,
    var_name: str,
    *,
    group: str | None = None,
    selections: list[tuple[bool, int, int, int]] | None = None,
    order: MemoryOrder = "C",
    read_only: bool = False,
) -> DlpackTensor:
    """Read a numeric NetCDF variable into a zero-copy ``DlpackTensor`` wrapper."""
    handle, eff_group = _resolve_handle_and_group(
        source, group, required_attrs=("read_tensor", "read_dlpack")
    )
    return handle.read_tensor(
        var_name,
        group_path=eff_group,
        selections=selections,
        order=order,
        read_only=read_only,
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
) -> Any:
    """Read a numeric NetCDF variable directly into a DLPack ``PyCapsule``."""
    handle, eff_group = _resolve_handle_and_group(
        source, group, required_attrs=("read_tensor", "read_dlpack")
    )
    return handle.read_dlpack(
        var_name,
        group_path=eff_group,
        selections=selections,
        order=order,
        read_only=read_only,
        max_version=max_version,
        copy=copy,
    )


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
    "DlpackTensor",
    "MemoryOrder",
    "dlpack_abi_version",
    "dlpack_live_buffer_count",
    "read_dlpack",
    "read_tensor",
    "to_dlpack_capsule",
]
