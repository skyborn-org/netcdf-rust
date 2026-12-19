"""Unstructured-grid compatibility tests (UGRID, MPAS, ICON, SCRIP, ESMF, Exodus, HEALPix)."""

from __future__ import annotations

import pathlib

import numpy as np
import pytest
import xarray as xr

import netcdfrust

netCDF4 = pytest.importorskip("netCDF4")


@pytest.mark.parametrize("fmt", ["NETCDF4", "NETCDF3_64BIT_DATA"])
def test_ugrid_mixed_connectivity_preserves_dtype_and_attrs(
    tmp_path: pathlib.Path,
    fmt: str,
) -> None:
    path = tmp_path / f"ugrid_{fmt.lower()}.nc"
    conn = np.array([[1, 2, 3, -1], [2, 4, 5, 3]], dtype=np.int64)
    with netCDF4.Dataset(path, "w", format=fmt) as nc:
        nc.createDimension("node", 5)
        nc.createDimension("face", 2)
        nc.createDimension("max_nodes", 4)
        mesh = nc.createVariable("mesh2d", "i4", ())
        mesh.cf_role = "mesh_topology"
        mesh.topology_dimension = 2
        mesh.node_coordinates = "node_lon node_lat"
        mesh.face_node_connectivity = "face_node_connectivity"
        fnc = nc.createVariable(
            "face_node_connectivity",
            "i8",
            ("face", "max_nodes"),
            fill_value=np.int64(-1),
        )
        fnc.cf_role = "face_node_connectivity"
        fnc.start_index = np.int64(1)
        fnc.location = "face"
        fnc.mesh = "mesh2d"
        fnc[:] = conn

    with (
        xr.open_dataset(path, engine="netcdf4", mask_and_scale=False) as ref,
        xr.open_dataset(path, engine="netcdf-rust", mask_and_scale=False) as got,
    ):
        da = got["face_node_connectivity"]
        assert da.dtype == np.dtype("int64")
        np.testing.assert_array_equal(da.values, conn)
        assert int(da.attrs["_FillValue"]) == -1
        assert int(da.attrs["start_index"]) == 1
        assert da.attrs["cf_role"] == "face_node_connectivity"
        assert da.attrs["mesh"] == "mesh2d"
        assert got["face_node_connectivity"].dtype == ref["face_node_connectivity"].dtype

    with (
        xr.open_dataset(path, engine="netcdf4", mask_and_scale=True) as ref_m,
        xr.open_dataset(path, engine="netcdf-rust", mask_and_scale=True) as got_m,
    ):
        np.testing.assert_allclose(
            got_m["face_node_connectivity"].values,
            ref_m["face_node_connectivity"].values,
            rtol=0,
            atol=0,
            equal_nan=True,
        )
        assert int(got_m["face_node_connectivity"].encoding["_FillValue"]) == -1


def test_mpas_icon_scrip_esmf_exodus_healpix_fixtures(tmp_path: pathlib.Path) -> None:
    mpas = tmp_path / "mpas.nc"
    with netCDF4.Dataset(mpas, "w", format="NETCDF3_64BIT_DATA") as nc:
        nc.createDimension("nCells", 2)
        nc.createDimension("maxEdges", 4)
        ned = nc.createVariable("nEdgesOnCell", "i4", ("nCells",))
        ned[:] = np.array([3, 4], dtype=np.int32)
        coc = nc.createVariable("cellsOnCell", "i4", ("nCells", "maxEdges"))
        coc[:] = np.array([[2, 1, 2, 0], [1, 2, 1, 2]], dtype=np.int32)
    with xr.open_dataset(mpas, engine="netcdf-rust", mask_and_scale=False) as ds:
        assert ds["cellsOnCell"].dtype == np.dtype("int32")
        assert ds["nEdgesOnCell"].dtype == np.dtype("int32")
        assert ds["cellsOnCell"].values[0, 3] == 0

    icon = tmp_path / "icon.nc"
    with netCDF4.Dataset(icon, "w", format="NETCDF4") as nc:
        nc.createDimension("nv", 3)
        nc.createDimension("ncells", 2)
        voc = nc.createVariable("vertex_of_cell", "i4", ("nv", "ncells"))
        voc.start_index = 1
        voc[:] = np.array([[1, 2], [2, 3], [3, 4]], dtype=np.int32)
    with xr.open_dataset(icon, engine="netcdf-rust", mask_and_scale=False) as ds:
        assert ds["vertex_of_cell"].shape == (3, 2)
        assert ds["vertex_of_cell"].dtype == np.dtype("int32")

    scrip = tmp_path / "scrip.nc"
    with netCDF4.Dataset(scrip, "w", format="NETCDF4") as nc:
        nc.createDimension("grid_size", 2)
        nc.createDimension("grid_corners", 4)
        clon = nc.createVariable("grid_corner_lon", "f8", ("grid_size", "grid_corners"))
        clon[:] = np.array([[359.0, 1.0, 1.0, np.nan], [0.0, 10.0, 10.0, 0.0]])
    with xr.open_dataset(scrip, engine="netcdf-rust") as ds:
        assert np.isnan(ds["grid_corner_lon"].values[0, 3])
        assert ds["grid_corner_lon"].values[0, 0] == 359.0

    esmf = tmp_path / "esmf.nc"
    with netCDF4.Dataset(esmf, "w", format="NETCDF4") as nc:
        nc.createDimension("elementCount", 2)
        nc.createDimension("maxNodePElement", 4)
        ec = nc.createVariable("elementConn", "i4", ("elementCount", "maxNodePElement"), fill_value=-1)
        ec.start_index = 1
        ec[:] = np.array([[1, 2, 3, -1], [2, 4, 5, 3]], dtype=np.int32)
        nec = nc.createVariable("numElementConn", "i1", ("elementCount",))
        nec[:] = np.array([3, 4], dtype=np.int8)
    with xr.open_dataset(esmf, engine="netcdf-rust", mask_and_scale=False) as ds:
        assert ds["elementConn"].dtype == np.dtype("int32")
        assert int(ds["elementConn"].attrs["_FillValue"]) == -1

    exodus = tmp_path / "exodus.nc"
    with netCDF4.Dataset(exodus, "w", format="NETCDF4") as nc:
        nc.createDimension("num_el_in_blk1", 2)
        nc.createDimension("num_nod_per_el1", 3)
        nc.createDimension("num_qa_rec", 1)
        nc.createDimension("len_string", 4)
        c1 = nc.createVariable("connect1", "i4", ("num_el_in_blk1", "num_nod_per_el1"))
        c1[:] = np.array([[1, 2, 3], [2, 3, 4]], dtype=np.int32)
        qa = nc.createVariable("qa_records", "S1", ("num_qa_rec", "len_string"))
        qa[:] = np.frombuffer(b"test", dtype="S1").reshape(1, 4)
    with (
        xr.open_dataset(exodus, engine="netcdf4", mask_and_scale=False) as ref_ex,
        xr.open_dataset(exodus, engine="netcdf-rust", mask_and_scale=False) as ds,
    ):
        assert ds["connect1"].dtype == np.dtype("int32")
        np.testing.assert_array_equal(ds["qa_records"].values, ref_ex["qa_records"].values)
        assert ds["qa_records"].values.tobytes().startswith(b"test")

    healpix = tmp_path / "healpix.nc"
    with netCDF4.Dataset(healpix, "w", format="NETCDF4") as nc:
        nc.createDimension("cell", 12)
        crs = nc.createVariable("crs", "i4", ())
        crs.grid_mapping_name = "healpix"
        crs.healpix_nside = 1
        crs.healpix_order = "nested"
        data = nc.createVariable("var", "f4", ("cell",))
        data.grid_mapping = "crs"
        data[:] = np.arange(12, dtype=np.float32)
    with xr.open_dataset(healpix, engine="netcdf-rust") as ds:
        assert ds["crs"].attrs["grid_mapping_name"] == "healpix"
        np.testing.assert_array_equal(ds["var"].values, np.arange(12, dtype=np.float32))


def test_mpas_multifile_chunks_and_load_materialization(tmp_path: pathlib.Path) -> None:
    files: list[pathlib.Path] = []
    for idx in range(3):
        p = tmp_path / f"mpas_t{idx}.nc"
        files.append(p)
        with netCDF4.Dataset(p, "w", format="NETCDF4") as nc:
            nc.createDimension("Time", None)
            nc.createDimension("nCells", 6)
            v = nc.createVariable("pressure", "f4", ("Time", "nCells"), chunksizes=(1, 3))
            v[:] = np.arange(6, dtype=np.float32).reshape(1, 6) + idx * 10.0

    with xr.open_mfdataset(
        files,
        engine="netcdf-rust",
        combine="nested",
        concat_dim="Time",
        parallel=True,
    ) as ds:
        assert ds["pressure"].encoding["preferred_chunks"] == {"Time": 1, "nCells": 3}
        loaded = ds.load()
        assert all(not hasattr(var.data, "dask") for var in loaded.variables.values())
        assert loaded["pressure"].shape == (3, 6)

    with netcdfrust.open_mfdataset(
        files,
        combine="nested",
        concat_dim="Time",
        chunks={},
        parallel=True,
    ) as fast_ds:
        assert fast_ds["pressure"].encoding["preferred_chunks"] == {"Time": 1, "nCells": 3}
        loaded_fast = fast_ds.load()
        assert all(not hasattr(var.data, "dask") for var in loaded_fast.variables.values())
