"""End-to-end tests for pure-Rust ZFP (32013) and SZ3 (32024) scientific float codecs."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

import netcdfrust as ncr


def _make_smooth_array(shape: tuple[int, ...], dtype: np.dtype[np.floating]) -> np.ndarray:
    size = int(np.prod(shape))
    idx = np.arange(size, dtype=np.float64)
    vals = np.sin(idx * 0.07) * 30.0 + np.cos(idx * 0.013) * 10.0 + 285.0
    return vals.reshape(shape).astype(dtype)


@pytest.mark.parametrize(
    ("shape", "dtype", "chunks"),
    [
        ((37,), np.float32, (16,)),
        ((13, 19), np.float64, (7, 10)),
        ((5, 7, 9), np.float32, (5, 7, 9)),
        ((3, 5, 4, 6), np.float64, (3, 5, 4, 6)),
    ],
)
def test_zfp_modes_roundtrip_all_ranks_and_dtypes(shape, dtype, chunks):
    arr = _make_smooth_array(shape, np.dtype(dtype))
    dims = {f"d{i}": s for i, s in enumerate(shape)}
    dim_names = tuple(dims)
    ds_in = {"dims": dims, "vars": {"v": (dim_names, arr)}}

    raw_rev = ncr.to_bytes(
        ds_in,
        encoding={"v": {"compression": "zfp", "zfp_reversible": True, "chunksizes": chunks}},
    )
    with ncr.open(raw_rev) as ds:
        got_rev = ds["v"][:]
    np.testing.assert_array_equal(got_rev, arr)
    assert float(np.max(np.abs(got_rev.astype(np.float64) - arr.astype(np.float64)))) == 0.0

    tol = 1e-2
    raw_acc = ncr.to_bytes(
        ds_in,
        encoding={
            "v": {
                "compression": "zfp",
                "zfp_mode": "accuracy",
                "zfp_tolerance": tol,
                "chunksizes": chunks,
            }
        },
    )
    with ncr.open(raw_acc) as ds:
        got_acc = ds["v"][:]
    assert float(np.max(np.abs(got_acc.astype(np.float64) - arr.astype(np.float64)))) <= tol

    raw_prec = ncr.to_bytes(
        ds_in,
        encoding={"v": {"compression": "zfp", "zfp_precision": 16, "chunksizes": chunks}},
    )
    with ncr.open(raw_prec) as ds:
        got_prec = ds["v"][:]
    assert got_prec.shape == arr.shape
    assert np.all(np.isfinite(got_prec))

    raw_rate = ncr.to_bytes(
        ds_in,
        encoding={"v": {"compression": "zfp", "zfp_rate": 12.0, "chunksizes": chunks}},
    )
    with ncr.open(raw_rate) as ds:
        got_rate = ds["v"][:]
    assert got_rate.shape == arr.shape
    assert np.all(np.isfinite(got_rate))


@pytest.mark.parametrize(
    ("shape", "dtype", "chunks"),
    [
        ((41,), np.float32, (20,)),
        ((11, 17), np.float64, (11, 17)),
        ((6, 5, 7), np.float32, (6, 5, 7)),
        ((3, 4, 5, 4), np.float64, (3, 4, 5, 4)),
    ],
)
def test_sz3_modes_roundtrip_all_ranks_and_dtypes(shape, dtype, chunks):
    arr = _make_smooth_array(shape, np.dtype(dtype))
    dims = {f"d{i}": s for i, s in enumerate(shape)}
    dim_names = tuple(dims)
    ds_in = {"dims": dims, "vars": {"v": (dim_names, arr)}}
    data_range = float(np.max(arr) - np.min(arr))

    # bound == 0 -> bit-exact lossless
    raw_lossless = ncr.to_bytes(
        ds_in,
        encoding={"v": {"compression": "sz3", "sz3_mode": "abs", "sz3_abs_bound": 0.0, "chunksizes": chunks}},
    )
    with ncr.open(raw_lossless) as ds:
        got_lossless = ds["v"][:]
    np.testing.assert_array_equal(got_lossless, arr)

    abs_eb = 5e-3
    raw_abs = ncr.to_bytes(
        ds_in,
        encoding={"v": {"compression": "sz3", "sz3_abs_bound": abs_eb, "chunksizes": chunks}},
    )
    with ncr.open(raw_abs) as ds:
        got_abs = ds["v"][:]
    assert float(np.max(np.abs(got_abs.astype(np.float64) - arr.astype(np.float64)))) <= abs_eb

    rel_eb = 1e-3
    raw_rel = ncr.to_bytes(
        ds_in,
        encoding={"v": {"compression": "sz3", "sz3_rel_bound": rel_eb, "chunksizes": chunks}},
    )
    with ncr.open(raw_rel) as ds:
        got_rel = ds["v"][:]
    assert float(np.max(np.abs(got_rel.astype(np.float64) - arr.astype(np.float64)))) <= rel_eb * data_range

    raw_and = ncr.to_bytes(
        ds_in,
        encoding={
            "v": {
                "compression": "sz3",
                "sz3_mode": "abs_and_rel",
                "sz3_abs_bound": abs_eb,
                "sz3_rel_bound": rel_eb,
                "sz3_quant_bins": 1024,
                "chunksizes": chunks,
            }
        },
    )
    with ncr.open(raw_and) as ds:
        got_and = ds["v"][:]
    assert float(np.max(np.abs(got_and.astype(np.float64) - arr.astype(np.float64)))) <= min(
        abs_eb, rel_eb * data_range
    )

    raw_or = ncr.to_bytes(
        ds_in,
        encoding={
            "v": {
                "compression": "sz3",
                "sz3_mode": "abs_or_rel",
                "sz3_abs_bound": abs_eb,
                "sz3_rel_bound": rel_eb,
                "chunksizes": chunks,
            }
        },
    )
    with ncr.open(raw_or) as ds:
        got_or = ds["v"][:]
    assert float(np.max(np.abs(got_or.astype(np.float64) - arr.astype(np.float64)))) <= max(
        abs_eb, rel_eb * data_range
    )


def test_zfp_and_sz3_preserve_nan_inf_and_file_roundtrip(tmp_path):
    arr = np.array(
        [[1.0, np.nan, np.inf, -np.inf], [-0.0, 2.5, 3.75, -4.25]],
        dtype=np.float64,
    )
    out = tmp_path / "lossy.nc"
    ncr.to_netcdf(
        {"dims": {"y": 2, "x": 4}, "vars": {"a": (("y", "x"), arr), "b": (("y", "x"), arr)}},
        out,
        encoding={
            "a": {"compression": "zfp:mode=accuracy,tolerance=1e-3", "chunksizes": (2, 4)},
            "b": {"compression": "sz3:mode=abs,abs=1e-3", "chunksizes": (2, 4)},
        },
    )
    with ncr.open(out) as ds:
        for name in ("a", "b"):
            got = ds[name][:]
            np.testing.assert_array_equal(np.isnan(got), np.isnan(arr))
            np.testing.assert_array_equal(np.isposinf(got), np.isposinf(arr))
            np.testing.assert_array_equal(np.isneginf(got), np.isneginf(arr))
            finite = np.isfinite(arr)
            assert float(np.max(np.abs(got[finite] - arr[finite]))) <= 1e-3


def test_zfp_and_sz3_compress_smooth_fields_and_reject_invalid_options():
    smooth = np.linspace(250.0, 310.0, 64 * 64, dtype=np.float64).reshape(64, 64)
    raw_size = smooth.nbytes
    zfp_bytes = ncr.to_bytes(
        {"dims": {"y": 64, "x": 64}, "vars": {"t": (("y", "x"), smooth)}},
        encoding={"t": {"compression": "zfp", "zfp_tolerance": 1e-2, "chunksizes": (64, 64)}},
    )
    sz3_bytes = ncr.to_bytes(
        {"dims": {"y": 64, "x": 64}, "vars": {"t": (("y", "x"), smooth)}},
        encoding={"t": {"compression": "sz3", "sz3_abs_bound": 1e-2, "chunksizes": (64, 64)}},
    )
    assert len(zfp_bytes) < raw_size
    assert len(sz3_bytes) < raw_size

    int_ds = {"dims": {"x": 8}, "vars": {"i": (("x",), np.arange(8, dtype=np.int32))}}
    for bad_enc in (
        {"compression": "zfp", "chunksizes": (8,)},
        {"compression": "sz3", "chunksizes": (8,)},
    ):
        with pytest.raises((ValueError, TypeError)):
            ncr.to_bytes(int_ds, encoding={"i": bad_enc})

    flt_ds = {"dims": {"x": 8}, "vars": {"f": (("x",), np.arange(8, dtype=np.float32))}}
    for bad_fenc in (
        {"compression": "zfp", "zfp_rate": -1.0, "chunksizes": (8,)},
        {"compression": "zfp", "zfp_precision": 99, "chunksizes": (8,)},
        {"compression": "zfp", "zfp_tolerance": float("nan"), "chunksizes": (8,)},
        {"compression": "zfp", "zfp_mode": "unknown", "chunksizes": (8,)},
        {"compression": "sz3", "sz3_mode": "psnr", "sz3_abs_bound": 1.0, "chunksizes": (8,)},
        {"compression": "sz3", "sz3_mode": "abs_and_rel", "sz3_abs_bound": 1.0, "chunksizes": (8,)},
        {"compression": "sz3", "sz3_abs_bound": -0.1, "chunksizes": (8,)},
        {"compression": "sz3", "sz3_quant_bins": 17, "chunksizes": (8,)},
        {"compression": "zstd", "zfp_rate": 8.0, "chunksizes": (8,)},
        {"compression": "zstd", "sz3_abs_bound": 1e-3, "chunksizes": (8,)},
        {"zfp_rate": 8.0, "chunksizes": (8,)},
        {"compression": "zfp:mode=rate,rate=8", "zfp_rate": 8.0, "chunksizes": (8,)},
        {"compression": "zfp", "zfp_mode": "reversible", "zfp_tolerance": 1e-3, "chunksizes": (8,)},
        {"compression": "zfp", "zfp_mode": "reversible", "complevel": 16, "chunksizes": (8,)},
        {
            "compression": "zfp",
            "zfp_mode": "accuracy",
            "zfp_tolerance": 1e-3,
            "complevel": 16,
            "chunksizes": (8,),
        },
        {"compression": "zfp", "zfp_tolerance": 1.0, "zfp_accuracy": True, "chunksizes": (8,)},
        {"compression": "zfp", "zfp_reversible": False, "zfp_mode": "reversible", "chunksizes": (8,)},
        {"compression": "sz3", "complevel": 4, "chunksizes": (8,)},
        {"compression": "sz3:mode=abs,rel=1e-4", "chunksizes": (8,)},
        {"compression": "sz3:mode=rel,abs=1e-3,rel=1e-4", "chunksizes": (8,)},
        {"compression": "sz3", "sz3_abs_bound": 1.0, "sz3_abs": True, "chunksizes": (8,)},
    ):
        with pytest.raises(ValueError):
            ncr.to_bytes(flt_ds, encoding={"f": bad_fenc})

    code = (
        "import sys, netcdfrust; "
        "_ = netcdfrust.to_netcdf, netcdfrust.to_bytes; "
        "assert 'numpy' not in sys.modules; "
        "assert 'dask' not in sys.modules"
    )
    subprocess.run([sys.executable, "-B", "-c", code], check=True)
