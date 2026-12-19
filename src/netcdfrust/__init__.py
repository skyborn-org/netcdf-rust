"""Pure-Rust NetCDF-3 (CDF-1/2/5) and NetCDF-4 (HDF5) reader and xarray backend.

Public symbols are resolved lazily so that ``import netcdfrust`` does not import
NumPy or xarray.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ._netcdfrust_rs import NcFileHandle, __version__
    from .dataset import NetcdfDataset, NetcdfVariable, open, open_dataset
    from .xarray_plugin import (
        FileHandlePool,
        NetcdfRustBackendArray,
        NetcdfRustBackendEntrypoint,
        NetcdfRustDataStore,
        clear_file_cache,
    )

_LAZY: dict[str, str] = {
    "NcFileHandle": "._netcdfrust_rs",
    "__version__": "._netcdfrust_rs",
    "NetcdfDataset": ".dataset",
    "NetcdfVariable": ".dataset",
    "open": ".dataset",
    "open_dataset": ".dataset",
    "FileHandlePool": ".xarray_plugin",
    "NetcdfRustBackendArray": ".xarray_plugin",
    "NetcdfRustBackendEntrypoint": ".xarray_plugin",
    "NetcdfRustDataStore": ".xarray_plugin",
    "clear_file_cache": ".xarray_plugin",
}

__all__ = [
    "FileHandlePool",
    "NcFileHandle",
    "NetcdfDataset",
    "NetcdfRustBackendArray",
    "NetcdfRustBackendEntrypoint",
    "NetcdfRustDataStore",
    "NetcdfVariable",
    "__version__",
    "clear_file_cache",
    "open",
    "open_dataset",
]


def __getattr__(name: str) -> Any:
    module_name = _LAZY.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module_name, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
