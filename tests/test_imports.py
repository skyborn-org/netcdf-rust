"""Basic import, typing stub, and CLI tests for netcdf-rust."""

from __future__ import annotations

import pathlib
import subprocess
import sys

import netcdfrust


def test_public_exports() -> None:
    import netcdfx

    assert isinstance(netcdfrust.__version__, str)
    assert netcdfrust.__version__
    assert set(netcdfrust._LAZY) == set(netcdfrust.__all__)
    assert set(netcdfx.__all__) == set(netcdfrust.__all__)
    for symbol in (
        "NcFileHandle",
        "NetcdfCatalog",
        "NetcdfDataset",
        "NetcdfRustBackendArray",
        "NetcdfRustBackendEntrypoint",
        "NetcdfRustDataStore",
        "NetcdfVariable",
        "open",
        "open_dataset",
        # Wave 1-3 top-level lazy re-exports
        "AcddConfig",
        "ArchivalCfReport",
        "ArchivalValidationConfig",
        "ArchivalValidationReport",
        "CfLintConfig",
        "ChunkDmaBatch",
        "ChunkDmaExtent",
        "ChunkDmaPlan",
        "CudaDeviceStagingConfig",
        "CudaRuntimeInfo",
        "CudaRuntimeUnavailableError",
        "ExtractBatch",
        "ExtractConfig",
        "ExtractResult",
        "LintDiagnostic",
        "OptimizeConfig",
        "build_zarr_v3_manifest_spec",
        "commit_to_icechunk",
        "cuda_runtime_info",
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
        "parse_dlpack_device",
        "plan_chunk_dma",
        "probe_storage_medium",
        "to_zarr_manifest_store",
        "validate_archival",
        "validate_icechunk_codecs",
    ):
        assert symbol in netcdfrust.__all__, f"missing from __all__: {symbol}"
        assert hasattr(netcdfrust, symbol), f"missing export: {symbol}"
        assert getattr(netcdfx, symbol) is getattr(netcdfrust, symbol)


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
