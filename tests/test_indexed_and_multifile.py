"""Tests for empty string/UDT slices, nested Char bytes, outer/vectorized indexing, and MfNcStore."""

from __future__ import annotations

import pathlib
import pickle

import numpy as np
import pytest
import xarray as xr

import netcdfrust

netCDF4 = pytest.importorskip("netCDF4")


def test_empty_string_vlen_compound_and_nested_char(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "types.nc"
    with netCDF4.Dataset(path, "w", format="NETCDF4") as nc:
        nc.createDimension("n", 3)
        s_var = nc.createVariable("labels", str, ("n",))
        s_var[:] = np.array(["alpha", "beta", "gamma"], dtype=object)

        vlen_t = nc.createVLType(np.int32, "ivlen")
        v_var = nc.createVariable("seqs", vlen_t, ("n",))
        v_var[0] = np.array([1, 2], dtype=np.int32)
        v_var[1] = np.array([], dtype=np.int32)
        v_var[2] = np.array([3, 4, 5], dtype=np.int32)

        dt = np.dtype([("id", "i4"), ("flag", "S1")])
        ct = nc.createCompoundType(dt, "rec_t")
        c_var = nc.createVariable("recs", ct, ("n",))
        c_var[:] = np.array([(1, b"A"), (2, b"B"), (3, b"C")], dtype=dt)

    with netcdfrust.open(path) as ds:
        empty_s = ds["labels"][0:0]
        assert empty_s.shape == (0,)
        assert empty_s.dtype == np.dtype("object")

        empty_v = ds["seqs"][0:0]
        assert empty_v.shape == (0,)
        assert empty_v.dtype == np.dtype("object")

        empty_c = ds["recs"][0:0]
        assert empty_c.shape == (0,)
        assert empty_c.dtype == np.dtype("object")

        recs = ds["recs"][:]
        assert recs[0]["flag"] == b"A"
        assert recs[1]["flag"] == b"B"
        assert isinstance(recs[0]["flag"], bytes)

    with netCDF4.Dataset(path, "r") as ref:
        assert ref["recs"][0]["flag"] == b"A"


def test_negative_step_outer_and_vectorized_indexing(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "chunked.nc"
    data = np.arange(8 * 10 * 12, dtype=np.float32).reshape(8, 10, 12)
    with netCDF4.Dataset(path, "w", format="NETCDF4") as nc:
        nc.createDimension("t", 8)
        nc.createDimension("y", 10)
        nc.createDimension("x", 12)
        v = nc.createVariable("temp", "f4", ("t", "y", "x"), chunksizes=(2, 3, 4), zlib=True)
        v[:] = data
        c = nc.createVariable("code", "S1", ("t", "x"), chunksizes=(2, 4))
        chars = np.array([[bytes([65 + ((i + j) % 26)]) for j in range(12)] for i in range(8)], dtype="S1")
        c[:] = chars

    with (
        xr.open_dataset(path, engine="netcdf4") as ref,
        xr.open_dataset(path, engine="netcdf-rust") as got,
    ):
        rev = got["temp"].isel(t=slice(None, None, -1), y=slice(7, 1, -2)).values
        assert rev.flags["C_CONTIGUOUS"]
        np.testing.assert_array_equal(rev, data[::-1, 7:1:-2, :])

        outer = got["temp"].isel(t=[5, 0, 5, -1], y=[9, 2, 1], x=slice(10, 2, -2)).values
        np.testing.assert_array_equal(outer, data[[5, 0, 5, -1]][:, [9, 2, 1], 10:2:-2])

        empty_outer = got["temp"].isel(t=[]).values
        assert empty_outer.shape == (0, 10, 12)

        t_idx = xr.DataArray(np.array([[0, 6], [2, 7]]), dims=("p", "q"))
        x_idx = xr.DataArray(np.array([[1, 11], [5, -1]]), dims=("p", "q"))
        vec_sep = got["temp"].isel(t=t_idx, x=x_idx)
        vec_sep_ref = ref["temp"].isel(t=t_idx, x=x_idx)
        np.testing.assert_array_equal(vec_sep.values, vec_sep_ref.values)

        y_idx = xr.DataArray(np.array([9, 1, 9]), dims=("pts",))
        x_idx2 = xr.DataArray(np.array([0, 7, 11]), dims=("pts",))
        vec_adj = got["temp"].isel(y=y_idx, x=x_idx2)
        vec_adj_ref = ref["temp"].isel(y=y_idx, x=x_idx2)
        np.testing.assert_array_equal(vec_adj.values, vec_adj_ref.values)

        np.testing.assert_array_equal(
            got["code"].isel(t=[3, 0, 7], x=slice(None, None, -1)).values,
            ref["code"].isel(t=[3, 0, 7], x=slice(None, None, -1)).values,
        )


def test_mfdataset_parallel_scan_sorting_and_virtual_array(tmp_path: pathlib.Path) -> None:
    paths: list[pathlib.Path] = []
    specs = [
        ("f2.nc", "days since 2024-01-03 00:00:00", np.array([0.0, 1.0]), 200.0),
        ("f0.nc", "days since 2024-01-01 00:00:00", np.array([0.0, 1.0]), 0.0),
        ("f1.nc", "hours since 2024-01-02 00:00:00", np.array([0.0, 24.0]), 100.0),
    ]
    for fname, t_units, t_vals, offset in specs:
        p = tmp_path / fname
        paths.append(p)
        with netCDF4.Dataset(p, "w", format="NETCDF4") as nc:
            nc.createDimension("time", 2)
            nc.createDimension("lat", 3)
            nc.createDimension("lon", 4)
            t = nc.createVariable("time", "f8", ("time",))
            t.units = t_units
            t.calendar = "proleptic_gregorian"
            t[:] = t_vals
            lat = nc.createVariable("lat", "f4", ("lat",))
            lat[:] = np.array([-10.0, 0.0, 10.0], dtype=np.float32)
            lon = nc.createVariable("lon", "f4", ("lon",))
            lon[:] = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float32)
            v = nc.createVariable("t2m", "f4", ("time", "lat", "lon"), chunksizes=(1, 3, 4))
            v[:] = (np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4) + offset)
            extra = nc.createVariable("drop_var", "f4", ("time",))
            extra[:] = np.array([1.0, 2.0], dtype=np.float32)

    store = netcdfrust.MfNcStore.open([str(p) for p in paths], max_open_files=2, num_threads=2)
    assert store.num_files == 3
    assert len(store.metadata()) == 3
    assert len(store.cf_time_coordinates()) == 3

    ds = netcdfrust.open_mfdataset(
        str(tmp_path / "f*.nc"),
        combine="by_coords",
        max_open_files=2,
        drop_variables=["drop_var"],
    )
    try:
        assert "drop_var" not in ds
        assert ds.sizes == {"time": 6, "lat": 3, "lon": 4}
        assert not hasattr(ds["t2m"].data, "dask")
        vals = ds["t2m"].values
        assert vals[0, 0, 0] == 0.0
        assert vals[2, 0, 0] == 100.0
        assert vals[4, 0, 0] == 200.0
        np.testing.assert_array_equal(ds["t2m"].isel(time=[5, 0, 3, 1]).values, vals[[5, 0, 3, 1]])
        np.testing.assert_array_equal(ds["t2m"].isel(time=slice(None, None, -1)).values, vals[::-1])

        raw_backend = ds["t2m"].variable._data.array
        assert isinstance(raw_backend, netcdfrust.MfNcBackendArray)
        restored = pickle.loads(pickle.dumps(raw_backend))
        np.testing.assert_array_equal(
            restored[xr.core.indexing.BasicIndexer((slice(1, 5), slice(None), slice(None)))],
            vals[1:5],
        )
    finally:
        ds.close()

    ds_nested = netcdfrust.open_mfdataset(
        [str(paths[1]), str(paths[2]), str(paths[0])],
        concat_dim="time",
        combine="nested",
        parallel=False,
        chunks={},
    )
    try:
        assert ds_nested["t2m"].chunks is not None
        loaded = ds_nested.load()
        assert not hasattr(loaded["t2m"].data, "dask")
    finally:
        ds_nested.close()
