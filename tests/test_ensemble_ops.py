"""Dual-path parity tests for streaming ensemble_mean and ensemble_diff (ncra/ncbo parity)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import netcdfrust
from netcdfrust.cli import main as cli_main
from netcdfrust.compat import Dataset as CompatDataset
from netcdfrust.ops import ensemble_diff, ensemble_mean


def _write_cf_member(
    path: Path,
    *,
    tas_packed: np.ndarray,
    precip_f32: np.ndarray,
    fill_i16: int = -9999,
    missing_f32: float = -888.0,
    scale: float = 0.01,
    offset: float = 273.15,
    chunked: bool = True,
) -> None:
    nt, ny, nx = tas_packed.shape
    with CompatDataset(path, "w", format="NETCDF4") as ds:
        ds.Conventions = "CF-1.12"
        ds.history = "2026-01-01T00:00:00Z: model_run"
        ds.createDimension("time", nt)
        ds.createDimension("lat", ny)
        ds.createDimension("lon", nx)

        t = ds.createVariable("time", "f8", ("time",))
        t.units = "days since 2025-01-01"
        t[:] = np.arange(nt, dtype=np.float64)

        lat = ds.createVariable("lat", "f4", ("lat",))
        lat.units = "degrees_north"
        lat[:] = np.linspace(-45.0, 45.0, ny, dtype=np.float32)

        lon = ds.createVariable("lon", "f4", ("lon",))
        lon.units = "degrees_east"
        lon[:] = np.linspace(0.0, 300.0, nx, dtype=np.float32)

        chunks = (1, max(1, ny // 2), max(1, nx // 2)) if chunked else None
        vtas = ds.createVariable(
            "tas",
            "i2",
            ("time", "lat", "lon"),
            fill_value=np.int16(fill_i16),
            chunksizes=chunks,
            zlib=chunked,
            complevel=2 if chunked else 0,
        )
        vtas.units = "K"
        vtas.scale_factor = np.float64(scale)
        vtas.add_offset = np.float64(offset)
        vtas.set_auto_maskandscale(False)
        vtas[:] = tas_packed

        vpr = ds.createVariable(
            "pr",
            "f4",
            ("time", "lat", "lon"),
            fill_value=np.float32(-999.0),
            chunksizes=chunks,
        )
        vpr.units = "kg m-2 s-1"
        vpr.missing_value = np.array([missing_f32], dtype=np.float32)
        vpr[:] = precip_f32


def test_ensemble_mean_and_diff_parity_against_f64_xarray(tmp_path: Path) -> None:
    rng = np.random.default_rng(2026)
    shape = (3, 4, 5)
    fill_i16 = -9999
    missing_f32 = -888.0
    member_paths: list[Path] = []

    for idx in range(6):
        p = tmp_path / f"run_{idx:02d}.nc"
        tas_raw = rng.integers(-2000, 3500, size=shape, dtype=np.int16)
        pr_raw = rng.normal(loc=5.0 + idx * 0.25, scale=1.5, size=shape).astype(np.float32)
        # Sparse missing values across different members.
        tas_raw[idx % 3, 1, 2] = fill_i16
        pr_raw[0, idx % 4, 3] = np.float32(-999.0)
        pr_raw[1, 2, idx % 5] = np.float32(missing_f32)
        if idx % 2 == 0:
            pr_raw[2, 0, 1] = np.float32("nan")
        # All-missing cells across EVERY ensemble member.
        tas_raw[0, 0, 0] = fill_i16
        pr_raw[2, 3, 4] = np.float32(missing_f32)
        _write_cf_member(
            p,
            tas_packed=tas_raw,
            precip_f32=pr_raw,
            fill_i16=fill_i16,
            missing_f32=missing_f32,
            scale=0.01 + 0.002 * idx,
            offset=273.15 + idx * 0.5,
        )
        member_paths.append(p)

    # Reference computation via xarray/NumPy float64.
    xr_members = [xr.open_dataset(p, mask_and_scale=True) for p in member_paths]
    try:
        tas_stack = np.stack([ds["tas"].values.astype(np.float64) for ds in xr_members], axis=0)
        pr_stack = np.stack([ds["pr"].values.astype(np.float64) for ds in xr_members], axis=0)
        with np.errstate(invalid="ignore"):
            ref_tas_mean = np.nanmean(tas_stack, axis=0)
            ref_pr_mean = np.nanmean(pr_stack, axis=0)
        ref_tas_anom = xr_members[0]["tas"].values.astype(np.float64) - ref_tas_mean
        ref_pr_anom = xr_members[0]["pr"].values.astype(np.float64) - ref_pr_mean
        ref_lat = xr_members[0]["lat"].values.copy()
        ref_lon = xr_members[0]["lon"].values.copy()
    finally:
        for ds in xr_members:
            ds.close()

    assert np.isnan(ref_tas_mean[0, 0, 0])
    assert np.isnan(ref_pr_mean[2, 3, 4])

    # Run with tight memory budget to force multi-slab streaming.
    mean_out = tmp_path / "clim_streamed.nc"
    rep = ensemble_mean(
        member_paths,
        mean_out,
        max_mem_bytes=96,
        auto_stream="always",
        max_open_files=2,
        append_history=True,
    )
    assert rep["input_count"] == 6
    assert rep["max_open_files"] <= 2
    assert all(v["should_stream"] for v in rep["variables"])
    assert any(v["slab_count"] > 1 for v in rep["variables"])

    with xr.open_dataset(mean_out, mask_and_scale=True) as got_mean:
        np.testing.assert_allclose(
            got_mean["tas"].values, ref_tas_mean, rtol=1e-11, atol=1e-12, equal_nan=True
        )
        np.testing.assert_allclose(
            got_mean["pr"].values, ref_pr_mean, rtol=1e-11, atol=1e-12, equal_nan=True
        )
        np.testing.assert_allclose(got_mean["lat"].values, ref_lat, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(got_mean["lon"].values, ref_lon, rtol=0.0, atol=0.0)

    # Anomaly (member 0 minus climatology) via resource_budget context + ensemble_diff.
    anom_out = tmp_path / "anom_streamed.nc"
    with netcdfrust.resource_budget(max_mem=96, auto_stream="always"):
        diff_rep = ensemble_diff(member_paths[0], mean_out, anom_out, op="sub")
    assert diff_rep["operation"] == "ensemble_diff_sub"
    assert all(v["should_stream"] for v in diff_rep["variables"])

    with xr.open_dataset(anom_out, mask_and_scale=True) as got_anom:
        np.testing.assert_allclose(
            got_anom["tas"].values, ref_tas_anom, rtol=1e-11, atol=1e-12, equal_nan=True
        )
        np.testing.assert_allclose(
            got_anom["pr"].values, ref_pr_anom, rtol=1e-11, atol=1e-12, equal_nan=True
        )


def test_ensemble_binary_operators_and_classic_output(tmp_path: Path) -> None:
    left = tmp_path / "left.nc"
    right = tmp_path / "right.nc"
    a = np.arange(12, dtype=np.float64).reshape(3, 4) + 10.0
    b = np.full((3, 4), 2.0, dtype=np.float64)
    a[1, 2] = np.nan

    netcdfrust.to_netcdf(xr.Dataset({"val": (("y", "x"), a)}), left, format="CLASSIC")
    netcdfrust.to_netcdf(xr.Dataset({"val": (("y", "x"), b)}), right, format="CLASSIC")

    for op_name, fn in (
        ("sub", lambda x, y: x - y),
        ("add", lambda x, y: x + y),
        ("mul", lambda x, y: x * y),
        ("div", lambda x, y: x / y),
    ):
        out = tmp_path / f"out_{op_name}.nc"
        rep = ensemble_diff(left, right, out, op=op_name, format="classic")
        assert rep["target_format"] == "NETCDF3_CLASSIC"
        with xr.open_dataset(out, mask_and_scale=True) as ds:
            np.testing.assert_allclose(
                ds["val"].values, fn(a, b), rtol=1e-11, atol=1e-12, equal_nan=True
            )


def test_ensemble_mismatched_shape_and_offline_policy(tmp_path: Path) -> None:
    f_a = tmp_path / "shape_a.nc"
    f_b = tmp_path / "shape_b.nc"
    netcdfrust.to_netcdf(
        xr.Dataset({"tas": (("y", "x"), np.ones((3, 4), dtype=np.float64))}), f_a, format="NETCDF4"
    )
    netcdfrust.to_netcdf(
        xr.Dataset({"tas": (("y", "x"), np.ones((3, 5), dtype=np.float64))}), f_b, format="NETCDF4"
    )
    bad_out = tmp_path / "should_not_exist.nc"

    with pytest.raises(ValueError, match="shape mismatch"):
        ensemble_mean([f_a, f_b], bad_out)
    assert not bad_out.exists()

    with pytest.raises(ValueError, match="shape mismatch"):
        ensemble_diff(f_a, f_b, bad_out)
    assert not bad_out.exists()

    with pytest.raises(OSError, match="offline/archival storage"):
        ensemble_mean(
            [f_a],
            bad_out,
            storage_medium="tape_or_offline",
            offline_storage_policy="fail_fast",
        )


def test_cli_ensemble_mean_and_anomaly_history(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    secret = tmp_path / "private_dir"
    secret.mkdir()
    r0 = secret / "ens_0.nc"
    r1 = secret / "ens_1.nc"
    netcdfrust.to_netcdf(
        xr.Dataset(
            {"tas": (("lat", "lon"), np.array([[10.0, 20.0], [30.0, np.nan]], dtype=np.float64))},
            attrs={"history": "seed_history"},
        ),
        r0,
        format="NETCDF4",
    )
    netcdfrust.to_netcdf(
        xr.Dataset(
            {"tas": (("lat", "lon"), np.array([[14.0, 24.0], [np.nan, np.nan]], dtype=np.float64))},
        ),
        r1,
        format="NETCDF4",
    )

    clim = secret / "clim.nc"
    dry_out = secret / "dry.nc"
    assert cli_main(["ensemble-mean", str(r0), str(r1), "-o", str(dry_out), "--dry-run", "--json"]) == 0
    dry_rep = json.loads(capsys.readouterr().out)
    assert dry_rep["dry_run"] is True
    assert not dry_out.exists()

    assert cli_main(["ensemble-mean", str(r0), str(r1), "-o", str(clim), "--max-mem", "64MiB", "--json"]) == 0
    clim_rep = json.loads(capsys.readouterr().out)
    assert clim_rep["input_count"] == 2
    with xr.open_dataset(clim, mask_and_scale=True) as ds:
        expected = np.array([[12.0, 22.0], [30.0, np.nan]], dtype=np.float64)
        np.testing.assert_allclose(ds["tas"].values, expected, rtol=1e-11, atol=1e-12, equal_nan=True)
        hist = str(ds.attrs["history"])
        assert "private_dir" not in hist
        assert "ncx ensemble-mean" in hist.splitlines()[0]

    anom = secret / "anom.nc"
    assert cli_main(["anomaly", str(r0), str(clim), "-o", str(anom), "--json"]) == 0
    anom_rep = json.loads(capsys.readouterr().out)
    assert anom_rep["operation"] == "ensemble_diff_sub"
    with xr.open_dataset(anom, mask_and_scale=True) as ds:
        expected_anom = np.array([[-2.0, -2.0], [0.0, np.nan]], dtype=np.float64)
        np.testing.assert_allclose(
            ds["tas"].values, expected_anom, rtol=1e-11, atol=1e-12, equal_nan=True
        )
