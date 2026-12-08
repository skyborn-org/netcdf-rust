"""Pure-Rust NetCDF-3 (CDF-1/2/5) and NetCDF-4 (HDF5) reader and xarray backend."""

from __future__ import annotations

from ._netcdfrust_rs import NcFileHandle, __version__
from .dataset import NetcdfDataset, NetcdfVariable, open, open_dataset
from .xarray_plugin import NetcdfRustBackendArray, NetcdfRustBackendEntrypoint, NetcdfRustDataStore

__all__ = [
    "NcFileHandle",
    "NetcdfDataset",
    "NetcdfRustBackendArray",
    "NetcdfRustBackendEntrypoint",
    "NetcdfRustDataStore",
    "NetcdfVariable",
    "__version__",
    "open",
    "open_dataset",
]
