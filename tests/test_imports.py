"""Basic import, typing stub, and CLI tests for netcdf-rust."""

from __future__ import annotations

import pathlib
import subprocess
import sys

import netcdfrust


def test_public_exports() -> None:
    assert isinstance(netcdfrust.__version__, str)
    assert netcdfrust.__version__
    for symbol in (
        "NcFileHandle",
        "NetcdfDataset",
        "NetcdfRustBackendArray",
        "NetcdfRustBackendEntrypoint",
        "NetcdfRustDataStore",
        "NetcdfVariable",
        "open",
        "open_dataset",
    ):
        assert hasattr(netcdfrust, symbol), f"missing export: {symbol}"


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
