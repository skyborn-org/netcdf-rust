"""Basic import, typing stub, curated export, and CLI tests for netcdf-rust."""

from __future__ import annotations

import pathlib
import subprocess
import sys

import pytest

import netcdfrust
import netcdfrust.internals as nc_internals


def test_public_exports() -> None:
    import netcdfx

    assert isinstance(netcdfrust.__version__, str)
    assert netcdfrust.__version__
    assert set(netcdfrust._LAZY) | set(netcdfrust._LAZY_MODULES) == set(netcdfrust.__all__)
    assert set(netcdfx.__all__) == set(netcdfrust.__all__)
    assert set(netcdfrust._LAZY).isdisjoint(set(netcdfrust._DEPRECATED_LAZY))

    for symbol in (
        "compat",
        "compat_h5py",
        "NetcdfCatalog",
        "NetcdfDataset",
        "NetcdfVariable",
        "open",
        "open_dataset",
        "Dataset",
        "AcddConfig",
        "ArchivalCfReport",
        "ArchivalValidationConfig",
        "ArchivalValidationReport",
        "CfLintConfig",
        "CudaRuntimeUnavailableError",
        "ExtractBatch",
        "ExtractConfig",
        "ExtractResult",
        "LintDiagnostic",
        "OptimizeConfig",
        "commit_to_icechunk",
        "ensemble_diff",
        "ensemble_mean",
        "extract_mask",
        "extract_points",
        "extract_trajectory",
        "iter_extract_mask",
        "iter_extract_points",
        "iter_extract_trajectory",
        "lint_cf_archival",
        "optimize_defaults",
        "optimize_netcdf",
        "to_zarr_manifest_store",
        "validate_archival",
    ):
        assert symbol in netcdfrust.__all__, f"missing from __all__: {symbol}"
        assert hasattr(netcdfrust, symbol), f"missing export: {symbol}"
        assert getattr(netcdfx, symbol) is getattr(netcdfrust, symbol)

    for internal_symbol in (
        "NcFileHandle",
        "Nc4Editor",
        "ArrowArrayHolder",
        "CooperativeHostLease",
        "LiveRssGovernor",
        "FileHandlePool",
        "NetcdfRustBackendArray",
        "NetcdfRustBackendEntrypoint",
        "NetcdfRustDataStore",
        "ChunkDmaBatch",
        "probe_storage_medium",
    ):
        assert internal_symbol not in netcdfrust.__all__, f"internal leaked into __all__: {internal_symbol}"
        assert internal_symbol in nc_internals.__all__
        expected_obj = getattr(nc_internals, internal_symbol)
        with pytest.warns(DeprecationWarning, match=internal_symbol):
            legacy_obj = getattr(netcdfrust, internal_symbol)
        assert legacy_obj is expected_obj
        with pytest.warns(DeprecationWarning, match=internal_symbol):
            alias_obj = getattr(netcdfx, internal_symbol)
        assert alias_obj is expected_obj


def test_typing_artifacts_present() -> None:
    import netcdfx

    pkg_dir = pathlib.Path(netcdfrust.__file__).resolve().parent
    alias_dir = pathlib.Path(netcdfx.__file__).resolve().parent
    assert (pkg_dir / "py.typed").is_file()
    assert (pkg_dir / "_netcdfrust_rs.pyi").is_file()
    assert (alias_dir / "py.typed").is_file()


def test_cli_version_and_info() -> None:
    res = subprocess.run(
        [sys.executable, "-B", "-m", "netcdfrust.cli", "--version"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert res.stdout.strip() == f"netcdf-rust {netcdfrust.__version__}"
