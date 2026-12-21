"""Tests for the sanitized HDD-protected scaling benchmark harness."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

_BENCH_SCRIPT = Path(__file__).resolve().parent.parent / "benchmarks" / "bench_hdd_scaling.py"


def test_hdd_scaling_benchmark_help() -> None:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-B", str(_BENCH_SCRIPT), "--help"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    for flag in (
        "--glob",
        "--var",
        "--counts",
        "--threads",
        "--io-concurrency",
        "--repeats",
        "--skip-netcdf4-read",
        "--skip-write",
        "--write-max-slices",
        "--write-output-dir",
        "--json-out",
        "--smoke",
    ):
        assert flag in proc.stdout


def test_hdd_scaling_benchmark_smoke(tmp_path: Path) -> None:
    pytest.importorskip("netCDF4")
    pytest.importorskip("xarray")

    json_out = tmp_path / "smoke_report.json"
    md_out = tmp_path / "smoke_report.md"
    write_dir = tmp_path / "write_tmp"
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            str(_BENCH_SCRIPT),
            "--smoke",
            "--write-output-dir",
            str(write_dir),
            "--json-out",
            str(json_out),
            "--md-out",
            str(md_out),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert json_out.is_file()
    assert md_out.is_file()
    assert list(write_dir.glob("*.nc")) == []

    report = json.loads(json_out.read_text(encoding="utf-8"))
    assert report["probe"]["var"] == "ta"
    assert report["probe"]["storage_medium"] in {"solid_state", "rotational", "tape_or_offline", "unknown"}
    assert report["probe"]["filesystem_kind"] in {"local", "network", "fuse", "unknown"}

    single = report["single_file_read"]
    assert single["nr_hdd"]["single_file_decoupled_runs"] >= 0
    assert single["nr_parallel"]["single_file_decoupled_runs"] == 0
    for row in single.values():
        assert row["parity"]["bit_exact"] is True
        assert row["parity"]["max_abs_diff"] == 0.0
        assert row["parity"]["nan_mask_mismatches"] == 0

    mf = report["file_count_scaling"]
    assert [item["count"] for item in mf] == [1, 2]
    for item in mf:
        if item["count"] >= 2:
            assert item["modes"]["nr_hdd"]["decoupled_pipeline_runs"] >= 1
        assert item["modes"]["nr_parallel"]["decoupled_pipeline_runs"] == 0
        for row in item["modes"].values():
            assert row["parity"]["bit_exact"] is True
            assert row["parity"]["max_abs_diff"] == 0.0
            assert row["parity"]["nan_mask_mismatches"] == 0

    thread_rows = report["thread_scaling"]
    assert [item["threads"] for item in thread_rows] == [1, 2]
    assert thread_rows[1]["result"]["decoupled_pipeline_runs"] >= 1
    for item in thread_rows:
        assert item["result"]["parity"]["bit_exact"] is True

    writes = report["write_comparison"]
    assert set(writes.keys()) >= {"nr_uncompressed", "nr_zlib", "nr_zstd", "nc4_uncompressed", "nc4_zlib"}
    for row in writes.values():
        assert row["output_bytes"] > 0
        assert row["bit_exact_readback"] is True
