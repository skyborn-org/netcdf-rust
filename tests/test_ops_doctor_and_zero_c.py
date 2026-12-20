"""Tests for repack_netcdf, compare_netcdf, validate_netcdf, doctor, and zero-C interop."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import netcdfrust as ncr


def _make_sample_classic(path: Path) -> None:
    import xarray as xr

    temps = np.arange(12, dtype=np.float32).reshape(3, 4) + 270.0
    ds = xr.Dataset(
        {
            "ta": (
                ("time", "x"),
                temps,
                {"units": "K", "standard_name": "air_temperature"},
            )
        },
        coords={
            "time": (
                "time",
                np.array([0.0, 1.0, 2.0], dtype=np.float64),
                {"units": "days since 2024-01-01", "calendar": "standard"},
            )
        },
        attrs={"Conventions": "CF-1.8", "title": "zero-c sample"},
    )
    ncr.to_netcdf(ds, path, format="CLASSIC")


def test_import_and_doctor_avoid_heavy_optional_imports() -> None:
    code = (
        "import json, sys, netcdfrust; "
        "from netcdfrust.diagnostics import format_doctor_report; "
        "assert 'numpy' not in sys.modules, 'numpy imported eagerly'; "
        "assert 'xarray' not in sys.modules, 'xarray imported eagerly'; "
        "rep = netcdfrust.doctor(); "
        "assert 'netcdf-rust' in format_doctor_report(rep); "
        "assert 'numpy' not in sys.modules, 'doctor imported numpy'; "
        "assert 'xarray' not in sys.modules, 'doctor imported xarray'; "
        "assert rep['name'] == 'netcdf-rust'; "
        "assert rep['system']['topology']['logical_cpus'] >= 1; "
        "print(json.dumps(rep))"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert "zero_c_linkage" in payload
    assert "resource_budget" in payload
    assert "xarray_backend" in payload
    assert isinstance(payload["filters"], list)


def test_doctor_reports_active_resource_budget_and_cli_json() -> None:
    with ncr.resource_budget(max_mem="64MiB", num_threads=2, auto_stream="always"):
        rep = ncr.doctor()
    rb = rep["resource_budget"]
    assert rb["active_budget"]["max_mem"] == 64 * 1024 * 1024
    assert rb["active_budget"]["num_threads"] == 2
    assert rb["active_budget"]["auto_stream"] == "always"
    assert rb["active_num_threads"] == 2

    proc = subprocess.run(
        [sys.executable, "-B", "-m", "netcdfrust.cli", "doctor", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    cli_rep = json.loads(proc.stdout)
    assert cli_rep["version"] == rep["version"]
    assert "zero_c_linkage" in cli_rep


def test_repack_compare_validate_and_zero_c_roundtrip(tmp_path: Path) -> None:
    src = tmp_path / "src_classic.nc"
    dst = tmp_path / "dst_nc4.nc"
    dry = tmp_path / "dry_nc4.nc"
    _make_sample_classic(src)

    val_ok = ncr.validate_netcdf(src, check_standard_names=False)
    assert val_ok["integrity"]["exit_code"] == 0
    assert "cf" in val_ok
    assert val_ok["exit_code"] in (0, 1)

    dry_rep = ncr.repack_netcdf(
        src,
        dry,
        format="nc4",
        default_chunks=[2, 4],
        deflate_level=4,
        shuffle=True,
        dry_run=True,
    )
    assert dry_rep["dry_run"] is True
    assert not dry.exists()

    rep = ncr.repack_netcdf(
        src,
        dst,
        format="nc4",
        default_chunks=[2, 4],
        deflate_level=4,
        shuffle=True,
    )
    assert rep["engine"] == "convert_netcdf_kind"
    assert dst.is_file()
    assert rep["input_bytes"] > 0
    assert rep["output_bytes"] > 0
    assert rep["compression_ratio"] is not None

    diff = ncr.compare_netcdf(str(src), str(dst), compare_format=False, compare_chunking=False)
    assert diff.exit_code == 0

    rechunked = tmp_path / "rechunked.nc"
    rch_rep = ncr.repack_netcdf(
        dst,
        rechunked,
        default_chunks=[3, 2],
        max_mem_bytes=4 * 1024 * 1024,
        temp_dir=tmp_path,
    )
    assert rch_rep["engine"] == "rechunk_netcdf"
    assert rechunked.is_file()
    assert ncr.compare_netcdf(str(dst), str(rechunked), compare_format=False, compare_chunking=False).exit_code == 0

    corrupt = tmp_path / "corrupt.nc"
    corrupt.write_bytes(b"CDF\x01\x00\x00\x00")
    val_bad = ncr.validate_netcdf(corrupt, check_standard_names=False)
    assert val_bad["valid"] is False
    assert val_bad["exit_code"] == 1

    # Verify CLI repack roundtrip produces a valid file without C libraries.
    cli_out = tmp_path / "cli_out.nc"
    cli_proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "netcdfrust.cli",
            "repack",
            str(src),
            "-o",
            str(cli_out),
            "-k",
            "nc4",
            "-d",
            "2",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    cli_rep = json.loads(cli_proc.stdout)
    assert cli_rep["output_bytes"] > 0
    assert cli_out.is_file()
    with ncr.open_dataset(cli_out) as ds:
        assert ds["ta"].shape == (3, 4)
        np.testing.assert_allclose(ds["ta"].values, np.arange(12, dtype=np.float32).reshape(3, 4) + 270.0)


def test_repack_rejects_missing_input(tmp_path: Path) -> None:
    with pytest.raises((FileNotFoundError, OSError)):
        ncr.repack_netcdf(tmp_path / "missing.nc", tmp_path / "out.nc", format="nc4")
