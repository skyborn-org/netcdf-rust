"""Pure-Rust NetCDF-3 (CDF-1/2/5) and NetCDF-4 (HDF5) reader and xarray backend.

Public symbols are resolved lazily so that ``import netcdfrust`` does not import
NumPy or xarray.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ._netcdfrust_rs import (
        CfLintReport,
        CooperativeHostLease,
        DiffReport,
        LiveRssGovernor,
        MfNcStore,
        NcFileHandle,
        ProgressReporter,
        __version__,
        adjust_batch_window,
        adjust_vertical_chunk_levels,
        compare_netcdf,
        compile_cdl,
        concat_netcdf,
        consolidate_chunks,
        convert_netcdf_kind,
        decode_cf_times,
        dump_cdl,
        get_log_level,
        lint_cf,
        list_archive_members,
        plan_streaming_rechunk,
        plan_two_stage_rechunk,
        plan_worker_pool,
        probe_system_memory,
        probe_system_topology,
        profile_netcdf_read,
        rechunk_netcdf,
        recover_file,
        scan_file,
        set_log_level,
        subset_netcdf,
        transpose_netcdf,
    )
    from .ops import TraceIoReport, trace_io
    from .budget import (
        ResourceBudget,
        get_num_threads,
        get_resource_budget,
        resource_budget,
        set_num_threads,
    )
    from .catalog import NetcdfCatalog
    from .dataset import (
        NetcdfDataset,
        NetcdfVariable,
        open,
        open_dataset,
        open_datatree,
        open_groups_as_dict,
    )
    from .mfdataset import MfNcBackendArray, MfNcFileBackendArray, open_mfdataset
    from .session import PlannedSession, get_active_session, planned_session
    from .xarray_plugin import (
        FileHandlePool,
        NetcdfRustBackendArray,
        NetcdfRustBackendEntrypoint,
        NetcdfRustDataStore,
        clear_file_cache,
    )

_LAZY: dict[str, str] = {
    "CfLintReport": "._netcdfrust_rs",
    "CooperativeHostLease": "._netcdfrust_rs",
    "DiffReport": "._netcdfrust_rs",
    "LiveRssGovernor": "._netcdfrust_rs",
    "MfNcStore": "._netcdfrust_rs",
    "NcFileHandle": "._netcdfrust_rs",
    "ProgressReporter": "._netcdfrust_rs",
    "__version__": "._netcdfrust_rs",
    "adjust_batch_window": "._netcdfrust_rs",
    "adjust_vertical_chunk_levels": "._netcdfrust_rs",
    "compare_netcdf": "._netcdfrust_rs",
    "compile_cdl": "._netcdfrust_rs",
    "concat_netcdf": "._netcdfrust_rs",
    "consolidate_chunks": "._netcdfrust_rs",
    "convert_netcdf_kind": "._netcdfrust_rs",
    "decode_cf_times": "._netcdfrust_rs",
    "dump_cdl": "._netcdfrust_rs",
    "get_log_level": "._netcdfrust_rs",
    "lint_cf": "._netcdfrust_rs",
    "list_archive_members": "._netcdfrust_rs",
    "plan_streaming_rechunk": "._netcdfrust_rs",
    "plan_two_stage_rechunk": "._netcdfrust_rs",
    "plan_worker_pool": "._netcdfrust_rs",
    "probe_system_memory": "._netcdfrust_rs",
    "probe_system_topology": "._netcdfrust_rs",
    "profile_netcdf_read": "._netcdfrust_rs",
    "rechunk_netcdf": "._netcdfrust_rs",
    "recover_file": "._netcdfrust_rs",
    "scan_file": "._netcdfrust_rs",
    "set_log_level": "._netcdfrust_rs",
    "subset_netcdf": "._netcdfrust_rs",
    "transpose_netcdf": "._netcdfrust_rs",
    "TraceIoReport": ".ops",
    "trace_io": ".ops",
    "ResourceBudget": ".budget",
    "get_num_threads": ".budget",
    "get_resource_budget": ".budget",
    "resource_budget": ".budget",
    "set_num_threads": ".budget",
    "NetcdfCatalog": ".catalog",
    "NetcdfDataset": ".dataset",
    "NetcdfVariable": ".dataset",
    "open": ".dataset",
    "open_dataset": ".dataset",
    "open_datatree": ".dataset",
    "open_groups_as_dict": ".dataset",
    "MfNcBackendArray": ".mfdataset",
    "MfNcFileBackendArray": ".mfdataset",
    "open_mfdataset": ".mfdataset",
    "PlannedSession": ".session",
    "get_active_session": ".session",
    "planned_session": ".session",
    "FileHandlePool": ".xarray_plugin",
    "NetcdfRustBackendArray": ".xarray_plugin",
    "NetcdfRustBackendEntrypoint": ".xarray_plugin",
    "NetcdfRustDataStore": ".xarray_plugin",
    "clear_file_cache": ".xarray_plugin",
}

__all__ = [
    "CfLintReport",
    "CooperativeHostLease",
    "DiffReport",
    "FileHandlePool",
    "LiveRssGovernor",
    "MfNcBackendArray",
    "MfNcFileBackendArray",
    "MfNcStore",
    "NcFileHandle",
    "NetcdfCatalog",
    "NetcdfDataset",
    "NetcdfRustBackendArray",
    "NetcdfRustBackendEntrypoint",
    "NetcdfRustDataStore",
    "NetcdfVariable",
    "PlannedSession",
    "ProgressReporter",
    "ResourceBudget",
    "TraceIoReport",
    "__version__",
    "adjust_batch_window",
    "adjust_vertical_chunk_levels",
    "clear_file_cache",
    "compare_netcdf",
    "compile_cdl",
    "concat_netcdf",
    "consolidate_chunks",
    "convert_netcdf_kind",
    "decode_cf_times",
    "dump_cdl",
    "get_active_session",
    "get_log_level",
    "get_num_threads",
    "get_resource_budget",
    "lint_cf",
    "list_archive_members",
    "open",
    "open_dataset",
    "open_datatree",
    "open_groups_as_dict",
    "open_mfdataset",
    "plan_streaming_rechunk",
    "plan_two_stage_rechunk",
    "plan_worker_pool",
    "planned_session",
    "probe_system_memory",
    "probe_system_topology",
    "profile_netcdf_read",
    "rechunk_netcdf",
    "recover_file",
    "resource_budget",
    "scan_file",
    "set_log_level",
    "set_num_threads",
    "subset_netcdf",
    "trace_io",
    "transpose_netcdf",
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
