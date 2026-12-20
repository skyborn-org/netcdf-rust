"""Lazy public facade for multi-file virtual dataset helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ._netcdfrust_rs import aggregate_netcdf, create_virtual_variable
    from .xarray_plugin import MfNcBackendArray, MfNcFileBackendArray, open_mfdataset

__all__ = [
    "MfNcBackendArray",
    "MfNcFileBackendArray",
    "aggregate_netcdf",
    "create_virtual_variable",
    "open_mfdataset",
]


def __getattr__(name: str) -> Any:
    if name in ("aggregate_netcdf", "create_virtual_variable"):
        from . import _netcdfrust_rs

        val = getattr(_netcdfrust_rs, name)
        globals()[name] = val
        return val
    if name in __all__:
        from . import xarray_plugin

        val = getattr(xarray_plugin, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
