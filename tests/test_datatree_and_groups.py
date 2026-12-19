"""Tests for hierarchical NetCDF-4 DataTree and open_groups_as_dict support."""

from __future__ import annotations

import io
import pathlib

import numpy as np
import pytest
import xarray as xr

import netcdfrust

netCDF4 = pytest.importorskip("netCDF4")


def _write_nested_file(path: pathlib.Path) -> None:
    with netCDF4.Dataset(path, "w", format="NETCDF4") as nc:
        nc.title = "hierarchy root"
        nc.createDimension("x", 4)
        rx = nc.createVariable("x", "f8", ("x",))
        rx[:] = np.arange(4, dtype=np.float64)

        obs = nc.createGroup("obs")
        obs.sensor = "lidar"
        obs.createDimension("t", 3)
        ot = obs.createVariable("t", "f4", ("t",))
        ot[:] = np.array([1.0, 2.0, 3.0], dtype=np.float32)

        sub = obs.createGroup("sub")
        sub.createDimension("k", 2)
        sk = sub.createVariable("val", "i4", ("k",))
        sk[:] = np.array([10, 20], dtype=np.int32)
        sd = sub.createVariable("drop_me", "i4", ("k",))
        sd[:] = np.array([99, 100], dtype=np.int32)

        model = nc.createGroup("model")
        model.createDimension("n", 2)
        mv = model.createVariable("score", "f8", ("n",))
        mv[:] = np.array([0.25, 0.75], dtype=np.float64)


def test_group_paths_and_walk_metadata(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "nested.nc"
    _write_nested_file(path)

    handle = netcdfrust.NcFileHandle.open(str(path))
    assert handle.group_paths() == ["/", "/obs", "/obs/sub", "/model"]
    assert handle.group_paths("obs") == ["/obs", "/obs/sub"]

    walked = handle.walk_groups_metadata()
    assert [entry[0] for entry in walked] == ["/", "/obs", "/obs/sub", "/model"]


def test_open_groups_and_datatree_parity(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "nested.nc"
    _write_nested_file(path)

    ref_groups = xr.open_groups(path, engine="netcdf4")
    got_groups = xr.open_groups(path, engine="netcdf-rust")
    try:
        assert set(got_groups) == set(ref_groups)
        for key in ref_groups:
            xr.testing.assert_identical(got_groups[key], ref_groups[key])
            assert got_groups[key].encoding["source"] == str(path)
    finally:
        for ds in ref_groups.values():
            ds.close()
        for ds in got_groups.values():
            ds.close()

    with (
        xr.open_datatree(path, engine="netcdf4") as ref_dt,
        xr.open_datatree(path, engine="netcdf-rust") as got_dt,
    ):
        xr.testing.assert_identical(got_dt, ref_dt)

    with netcdfrust.open_datatree(path, drop_variables=["drop_me"]) as dropped_dt:
        assert "drop_me" not in dropped_dt["obs/sub"].ds
        np.testing.assert_array_equal(dropped_dt["obs/sub"]["val"].values, np.array([10, 20]))


def test_open_groups_subtree_and_bytesio(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "nested.nc"
    _write_nested_file(path)

    ref_sub = xr.open_groups(path, engine="netcdf4", group="obs")
    got_sub = netcdfrust.open_groups_as_dict(path, group="obs")
    try:
        assert set(got_sub) == set(ref_sub)
        for key in ref_sub:
            xr.testing.assert_identical(got_sub[key], ref_sub[key])
    finally:
        for ds in ref_sub.values():
            ds.close()
        for ds in got_sub.values():
            ds.close()

    raw = path.read_bytes()
    with netcdfrust.open_datatree(io.BytesIO(raw)) as mem_dt:
        assert "source" not in mem_dt.ds.encoding
        np.testing.assert_array_equal(mem_dt["model"]["score"].values, np.array([0.25, 0.75]))
