"""Tests for preferred_chunks metadata exposure and Dask chunk alignment."""

from __future__ import annotations

import pathlib

import netCDF4
import numpy as np
import pytest
import xarray as xr

import netcdfrust


def test_preferred_chunks_and_dask_alignment_match_netcdf4(tmp_path: pathlib.Path) -> None:
    pytest.importorskip("dask")
    path = tmp_path / "chunked_grid.nc"
    expected_chunks = (4, 5, 6)
    data = np.arange(8 * 10 * 12, dtype=np.float32).reshape(8, 10, 12)
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("time", 8)
        nc.createDimension("lat", 10)
        nc.createDimension("lon", 12)
        var = nc.createVariable("tas", "f4", ("time", "lat", "lon"), chunksizes=expected_chunks)
        var[:] = data
        contig = nc.createVariable("flat", "f4", ("lon",), contiguous=True)
        contig[:] = np.arange(12, dtype=np.float32)

    with netcdfrust.open(path) as raw_ds:
        assert raw_ds["tas"].chunk_shape == expected_chunks
        assert raw_ds["flat"].chunk_shape is None

    with (
        xr.open_dataset(path, engine="netcdf-rust", chunks={}) as ds_rs,
        xr.open_dataset(path, engine="netcdf4", chunks={}) as ds_nc,
    ):
        assert ds_rs["tas"].encoding["preferred_chunks"] == {
            "time": 4,
            "lat": 5,
            "lon": 6,
        }
        assert ds_rs["tas"].encoding["preferred_chunks"] == ds_nc["tas"].encoding["preferred_chunks"]
        assert ds_rs["tas"].chunks == ds_nc["tas"].chunks
        assert ds_rs["tas"].chunksizes == {"time": (4, 4), "lat": (5, 5), "lon": (6, 6)}
        assert "preferred_chunks" not in ds_rs["flat"].encoding
        np.testing.assert_array_equal(ds_rs["tas"].compute().values, data)


def test_to_netcdf_default_auto_chunking_matches_compat_and_netcdf4(
    tmp_path: pathlib.Path,
) -> None:
    import netcdfrust.compat as nc_compat

    rng = np.random.default_rng(0)
    spec_daily = (0.01 * rng.standard_normal((1, 410240))).astype(np.float32)
    spec_hourly = (0.01 * rng.standard_normal((24, 410240))).astype(np.float32)
    grid_daily = np.broadcast_to(
        np.cos(np.linspace(-np.pi / 2, np.pi / 2, 960, dtype=np.float32))[None, :, None],
        (1, 960, 1920),
    ).copy() + (1e-4 * rng.standard_normal((1, 960, 1920))).astype(np.float32)

    ds = xr.Dataset(
        {
            "spec_daily": (("time", "spectral_coeff"), spec_daily),
            "spec_hourly": (("time24", "spectral_coeff"), spec_hourly),
            "grid_daily": (("time", "latitude", "longitude"), grid_daily),
        },
        coords={
            "time": np.array([0], dtype=np.int64),
            "time24": np.arange(24, dtype=np.int64),
            "latitude": np.linspace(90.0, -90.0, 960, dtype=np.float64),
            "longitude": np.linspace(0.0, 360.0, 1920, endpoint=False, dtype=np.float64),
        },
    )
    enc = {
        v: {"dtype": "float32", "zlib": True, "complevel": 5, "shuffle": True}
        for v in ("spec_daily", "spec_hourly", "grid_daily")
    }

    p_native = tmp_path / "native_to_netcdf.nc"
    p_compat = tmp_path / "compat_dataset.nc"
    p_nc4 = tmp_path / "netcdf4.nc"

    netcdfrust.to_netcdf(ds, p_native, encoding=enc, atomic=False)
    with nc_compat.Dataset(p_compat, "w", format="NETCDF4") as root:
        for dname, dsz in ds.sizes.items():
            root.createDimension(dname, int(dsz))
        for cname, cda in ds.coords.items():
            cv = root.createVariable(cname, cda.dtype, cda.dims)
            cv[:] = cda.values
        for vname in ("spec_daily", "spec_hourly", "grid_daily"):
            da = ds[vname]
            vv = root.createVariable(
                vname,
                np.float32,
                da.dims,
                zlib=True,
                complevel=5,
                shuffle=True,
            )
            vv[:] = da.values
    ds.to_netcdf(p_nc4, engine="netcdf4", encoding=enc)

    expected_chunks = {
        "spec_daily": (1, 410240),
        "spec_hourly": (12, 205120),
        "grid_daily": (1, 960, 1920),
    }
    for path in (p_native, p_compat, p_nc4):
        with netcdfrust.open(path) as handle:
            for vname, exp_cs in expected_chunks.items():
                assert handle[vname].chunk_shape == exp_cs

    size_native = p_native.stat().st_size
    size_compat = p_compat.stat().st_size
    size_nc4 = p_nc4.stat().st_size
    assert size_native <= int(size_compat * 1.02)
    assert size_native <= int(size_nc4 * 1.02)


def test_to_netcdf_streaming_default_auto_chunking_avoids_micro_chunks(
    tmp_path: pathlib.Path,
) -> None:
    dask_array = pytest.importorskip("dask.array")
    data = dask_array.from_array(np.arange(1024, dtype=np.float32).reshape(1, 1024), chunks=(1, 1024))
    ds = xr.Dataset(
        {"spec": (("time", "coeff"), data)},
        coords={"time": np.array([0], dtype=np.int64)},
    )
    out = tmp_path / "streaming_auto_chunk.nc"
    netcdfrust.to_netcdf(
        ds,
        out,
        encoding={"spec": {"dtype": "float32", "zlib": True, "complevel": 5, "shuffle": True}},
        atomic=False,
    )
    with netcdfrust.open(out) as handle:
        assert handle["spec"].chunk_shape == (1, 1024)
