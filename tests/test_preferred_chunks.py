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
