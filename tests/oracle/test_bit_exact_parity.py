"""Bit-exact read, dual-readback write roundtrip, and fault-injection parity tests."""

from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
GATE_SCRIPT = REPO_ROOT / "tools" / "check_regression.py"
REQUIRE_ORACLE = os.environ.get("NETCDF_RUST_REQUIRE_ORACLE") == "1"

if REQUIRE_ORACLE:
    import netCDF4  # noqa: F401
else:
    pytest.importorskip("netCDF4")


def _load_gate_module() -> Any:
    spec = importlib.util.spec_from_file_location("nc_parity_gate", GATE_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GATE = _load_gate_module()


def _assert_zero_drift(rows: list[dict[str, Any]]) -> dict[str, Any]:
    failures, summary = GATE.check_report(
        {"rows": rows},
        max_abs_tol=0.0,
        rmse_tol=0.0,
        require_finite=True,
    )
    assert not failures, "\n".join(failures)
    assert summary["rows"] > 0
    assert summary["worst_max_abs"] == 0.0
    assert summary["nan_mask_mismatches"] == 0
    assert summary["sha256_mismatches"] == 0
    return summary


def test_multichunk_compressed_cf_and_groups_bit_exact_read_parity(tmp_path: pathlib.Path) -> None:
    rows = GATE._synthetic_multichunk_parity_rows(tmp_path)
    summary = _assert_zero_drift(rows)
    assert summary["rows"] >= 60


def test_netcdf4_classic_and_nc4_write_readback_bit_exact_parity(tmp_path: pathlib.Path) -> None:
    rows = GATE._write_parity_rows(tmp_path)
    summary = _assert_zero_drift(rows)
    assert summary["rows"] == 16


def test_rust_writer_dual_readback_bit_exact_parity() -> None:
    writer_dir_env = os.environ.get("NETCDF_RUST_WRITER_PARITY_DIR")
    if not writer_dir_env:
        if REQUIRE_ORACLE:
            pytest.fail("NETCDF_RUST_WRITER_PARITY_DIR must be set when NETCDF_RUST_REQUIRE_ORACLE=1")
        pytest.skip("NETCDF_RUST_WRITER_PARITY_DIR not set")
    writer_dir = pathlib.Path(writer_dir_env)
    rows = GATE._writer_dual_readback_rows(writer_dir)
    summary = _assert_zero_drift(rows)
    assert summary["rows"] >= 80


@pytest.mark.parametrize(
    ("kind", "expected_token"),
    [
        ("ulp_f64", "max_abs="),
        ("ulp_f32", "max_abs="),
        ("bit_i32", "max_abs=1"),
        ("bit_u64_wide", "max_abs=1"),
        ("nan_flip", "non-finite/NaN/Inf mask differs"),
        ("fill_flip", "fill mask differs"),
    ],
)
def test_gate_rejects_single_ulp_bit_mask_and_sha256_corruption(
    tmp_path: pathlib.Path,
    kind: str,
    expected_token: str,
) -> None:
    fv: Any = None
    if kind == "ulp_f64":
        ref = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float64)
        got = ref.copy()
        got[1, 2] = np.nextafter(ref[1, 2], np.float64(np.inf))
    elif kind == "ulp_f32":
        ref = np.array([[250.0, 251.5], [252.25, 253.75]], dtype=np.float32)
        got = ref.copy()
        got[0, 1] = np.nextafter(ref[0, 1], np.float32(np.inf))
    elif kind == "bit_i32":
        ref = np.array([10, 20, 30, 40], dtype=np.int32)
        got = ref.copy()
        got[2] ^= np.int32(1)
    elif kind == "bit_u64_wide":
        ref = np.array([9_007_199_254_740_993, 18_000_000_000_000_000_001], dtype=np.uint64)
        got = ref.copy()
        got[1] ^= np.uint64(1)
    elif kind == "nan_flip":
        ref = np.array([1.0, np.nan, 3.0], dtype=np.float64)
        got = np.array([1.0, 0.0, 3.0], dtype=np.float64)
    else:
        fv = -9999
        ref = np.array([1, -9999, 3], dtype=np.int32)
        got = np.array([1, -9998, 3], dtype=np.int32)

    row = GATE._metrics(got, ref, fill_value=fv, check_fill_mask=fv is not None)
    row.update(
        {
            "case": f"inject:{kind}",
            "group": "/obs",
            "variable": f"var_{kind}",
            "slice": "[1:3, 0:2]",
            "mode": "raw",
        }
    )
    report_path = tmp_path / f"{kind}.json"
    report_path.write_text(json.dumps(GATE._json_safe({"rows": [row]})), encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, "-B", str(GATE_SCRIPT), "--input", str(report_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    combined = proc.stdout + proc.stderr
    assert f"var_{kind}" in combined
    assert "[1:3, 0:2]" in combined
    assert expected_token in combined
    assert "sha256 mismatch" in combined
    assert "first_mismatch" in combined
