#!/usr/bin/env python3
"""Structured numerical regression gate for NetCDF read/write parity.

Two sources of truth are compared against ``netcdfrust`` through xarray:

* **read parity**: every numeric variable of the committed ``testdata/netcdf4``
  fixtures versus the reference ``netCDF4`` library;
* **write parity**: freshly written classic (CDF-1/2/5) and NetCDF-4 files
  (written by the reference library with deterministic data) read back.

For each variable the gate records ``finite`` (NaN/Inf pattern equality),
``max_abs`` and ``rmse`` and fails when a threshold is exceeded. The default
thresholds are zero because decoding is expected to be bit-exact.

Usage::

    python -B tools/check_regression.py                      # run + gate
    python -B tools/check_regression.py --report out.json    # also dump JSON
    python -B tools/check_regression.py --input out.json     # gate a saved report
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import tempfile
from typing import Any

sys.dont_write_bytecode = True

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIXTURE_DIR = ROOT / "testdata" / "netcdf4"
# Fixtures whose reference-library behaviour is known to differ or that use
# features outside the numeric parity contract (mirrors tests/oracle).
EXCLUDED_FIXTURES = frozenset(
    {
        "nc4_descendant_unlimited.nc",
        "nc4_groups.nc",
        "nc4_szip.nc",
        "nc4_user_attribute_values.nc",
        "nc4_user_typed_attributes.nc",
    }
)
WRITE_FORMATS = ("NETCDF3_CLASSIC", "NETCDF3_64BIT_OFFSET", "NETCDF3_64BIT_DATA", "NETCDF4")


def _metrics(got: Any, ref: Any) -> dict[str, Any]:
    """Return finite / max_abs / rmse metrics for two numeric arrays."""
    import numpy as np

    got = np.asarray(got, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    if got.shape != ref.shape:
        return {"shape_match": False, "finite": False, "max_abs": math.inf, "rmse": math.inf}
    got_finite = np.isfinite(got)
    ref_finite = np.isfinite(ref)
    pattern_ok = bool(np.array_equal(got_finite, ref_finite))
    both = got_finite & ref_finite
    if both.any():
        diff = got[both] - ref[both]
        max_abs = float(np.max(np.abs(diff)))
        rmse = float(np.sqrt(np.mean(diff * diff)))
    else:
        max_abs = 0.0
        rmse = 0.0
    return {
        "shape_match": True,
        "finite": pattern_ok,
        "max_abs": max_abs,
        "rmse": rmse,
        "count": int(got.size),
    }


def _compare_datasets(path: pathlib.Path, label: str) -> list[dict[str, Any]]:
    import xarray as xr

    from netcdfrust.xarray_plugin import NetcdfRustBackendEntrypoint

    rows: list[dict[str, Any]] = []
    with (
        xr.open_dataset(path, engine="netcdf4") as ref,
        xr.open_dataset(path, engine=NetcdfRustBackendEntrypoint) as got,
    ):
        for name in ref.variables:
            if ref[name].dtype.kind not in {"f", "i", "u"}:
                continue
            if name not in got.variables:
                rows.append(
                    {
                        "case": label,
                        "variable": str(name),
                        "shape_match": False,
                        "finite": False,
                        "max_abs": math.inf,
                        "rmse": math.inf,
                    }
                )
                continue
            row = _metrics(got[name].values, ref[name].values)
            row.update({"case": label, "variable": str(name)})
            rows.append(row)
    return rows


def _read_parity_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(FIXTURE_DIR.glob("*.nc")):
        if path.name in EXCLUDED_FIXTURES:
            continue
        rows.extend(_compare_datasets(path, f"read:{path.name}"))
    return rows


def _write_parity_rows(workdir: pathlib.Path) -> list[dict[str, Any]]:
    import netCDF4
    import numpy as np

    rng = np.random.default_rng(20240607)
    rows: list[dict[str, Any]] = []
    for fmt in WRITE_FORMATS:
        path = workdir / f"write_{fmt.lower()}.nc"
        with netCDF4.Dataset(path, "w", format=fmt) as nc:
            nc.createDimension("t", None)
            nc.createDimension("y", 7)
            nc.createDimension("x", 5)
            f64 = nc.createVariable("f64", "f8", ("t", "y", "x"))
            f32 = nc.createVariable("f32", "f4", ("t", "y", "x"))
            i32 = nc.createVariable("i32", "i4", ("y", "x"))
            i16 = nc.createVariable("i16", "i2", ("x",))
            for var in (f64, f32, i32, i16):
                var.set_auto_maskandscale(False)
            f64[:] = rng.standard_normal((3, 7, 5))
            f32[:] = rng.standard_normal((3, 7, 5)).astype(np.float32)
            i32[:] = rng.integers(-1000, 1000, size=(7, 5), dtype=np.int32)
            i16[:] = rng.integers(-100, 100, size=5, dtype=np.int16)
        rows.extend(_compare_datasets(path, f"write:{fmt}"))
    return rows


def build_report() -> dict[str, Any]:
    rows = _read_parity_rows()
    with tempfile.TemporaryDirectory(prefix="nc_regression_") as tmp:
        rows.extend(_write_parity_rows(pathlib.Path(tmp)))
    return {"rows": rows}


def check_report(
    report: dict[str, Any],
    *,
    max_abs_tol: float,
    rmse_tol: float,
    require_finite: bool,
) -> list[str]:
    failures: list[str] = []
    rows = report.get("rows", [])
    if not rows:
        failures.append("report contains no rows")
    for row in rows:
        tag = f"{row.get('case')}::{row.get('variable')}"
        if not row.get("shape_match", True):
            failures.append(f"{tag}: shape/variable mismatch")
            continue
        if require_finite and not row.get("finite", False):
            failures.append(f"{tag}: non-finite pattern differs from reference")
        max_abs = float(row.get("max_abs", math.inf))
        rmse = float(row.get("rmse", math.inf))
        if not math.isfinite(max_abs) or max_abs > max_abs_tol:
            failures.append(f"{tag}: max_abs={max_abs:.6g} > {max_abs_tol:.6g}")
        if not math.isfinite(rmse) or rmse > rmse_tol:
            failures.append(f"{tag}: rmse={rmse:.6g} > {rmse_tol:.6g}")
    return failures


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    return value


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--input", type=pathlib.Path, help="Gate a previously saved JSON report.")
    parser.add_argument("--report", type=pathlib.Path, help="Write the measured report to this JSON file.")
    parser.add_argument("--max-abs", type=float, default=0.0, help="Max allowed absolute error.")
    parser.add_argument("--rmse", type=float, default=0.0, help="Max allowed RMSE.")
    parser.add_argument("--allow-nonfinite", action="store_true", help="Do not require NaN/Inf parity.")
    parser.add_argument(
        "--require-oracle",
        action="store_true",
        help="Fail instead of skipping when the reference netCDF4 library is unavailable.",
    )
    args = parser.parse_args()

    if args.input is not None:
        report = json.loads(args.input.read_text(encoding="utf-8"))
    else:
        try:
            import netCDF4  # noqa: F401
        except ImportError:
            message = "netCDF4 reference library not installed"
            if args.require_oracle:
                print(f"Regression check failed: {message}", file=sys.stderr)
                return 1
            print(f"REGRESSION_SKIPPED: {message}")
            return 0
        report = build_report()
        if args.report is not None:
            args.report.write_text(json.dumps(_json_safe(report), indent=2), encoding="utf-8")

    failures = check_report(
        report,
        max_abs_tol=args.max_abs,
        rmse_tol=args.rmse,
        require_finite=not args.allow_nonfinite,
    )
    if failures:
        print("Regression check failed:")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    rows = report["rows"]
    worst = max((float(r.get("max_abs", 0.0)) for r in rows), default=0.0)
    print(f"REGRESSION_OK rows={len(rows)} worst_max_abs={worst:.6g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
