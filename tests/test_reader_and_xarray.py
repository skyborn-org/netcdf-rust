"""Zero-C-library reader, lazy slicing, thread-safety, and xarray backend tests."""

from __future__ import annotations

import concurrent.futures
import io
import pathlib

import numpy as np
import pytest
import xarray as xr

import netcdfrust

TESTDATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "testdata"


def _fixture(subdir: str, name: str) -> pathlib.Path:
    path = TESTDATA_DIR / subdir / name
    if not path.exists():
        pytest.skip(f"fixture {subdir}/{name} not found")
    return path


def test_open_nc4_and_classic_fixtures() -> None:
    nc4_path = _fixture("netcdf4", "nc4_basic.nc")
    with netcdfrust.open(nc4_path) as ds:
        assert ds.file_format in {"NETCDF4", "NETCDF4_CLASSIC"}
        assert len(ds.dimensions) >= 1
        assert len(ds.variables) >= 1

    cdf1_path = _fixture("pnetcdf", "pnetcdf_cdf1_fixed.nc")
    with netcdfrust.open(cdf1_path) as ds:
        assert ds.file_format == "CLASSIC"
        assert len(ds.variables) >= 1

    cdf5_path = _fixture("pnetcdf", "pnetcdf_cdf5_unsigned_int64.nc")
    with netcdfrust.open(cdf5_path) as ds:
        assert ds.file_format == "CDF5"


def test_open_from_bytes_and_bytesio() -> None:
    nc4_path = _fixture("netcdf4", "nc4_compressed.nc")
    raw = nc4_path.read_bytes()

    with netcdfrust.open(raw) as from_bytes, netcdfrust.open(io.BytesIO(raw)) as from_bio:
        assert set(from_bytes.variables) == set(from_bio.variables)
        first_var = next(iter(from_bytes.variables))
        np.testing.assert_array_equal(from_bytes[first_var][:], from_bio[first_var][:])

    ds_xr = xr.open_dataset(io.BytesIO(raw), engine="netcdf-rust")
    ds_alias = xr.open_dataset(io.BytesIO(raw), engine="netcdfrust")
    xr.testing.assert_identical(ds_xr, ds_alias)
    ds_xr.close()
    ds_alias.close()


def test_xarray_lazy_slicing_negative_steps_and_empty() -> None:
    nc4_path = _fixture("netcdf4", "nc4_compressed.nc")
    with xr.open_dataset(nc4_path, engine="netcdf-rust") as ds:
        assert len(ds.data_vars) >= 1
        var_name = next(iter(ds.data_vars))
        da = ds[var_name]
        full = da.values
        if da.ndim >= 1 and da.shape[0] >= 2:
            # Negative step, strided slice, scalar index, and empty slice
            np.testing.assert_array_equal(da.isel({da.dims[0]: slice(None, None, -1)}).values, full[::-1])
            np.testing.assert_array_equal(da.isel({da.dims[0]: slice(0, None, 2)}).values, full[::2])
            np.testing.assert_array_equal(da.isel({da.dims[0]: -1}).values, full[-1])
            empty = da.isel({da.dims[0]: slice(0, 0)}).values
            assert empty.shape[0] == 0


def test_xarray_groups_and_scalars() -> None:
    groups_path = _fixture("netcdf4", "nc4_groups.nc")
    with netcdfrust.open(groups_path) as ds:
        assert len(ds.groups) >= 1
        child = next(iter(ds.groups))
    with xr.open_dataset(groups_path, engine="netcdf-rust", group=child) as sub_ds:
        assert len(sub_ds.variables) >= 1

    scalar_path = _fixture("netcdf4", "nc4_scalar_variable.nc")
    with xr.open_dataset(scalar_path, engine="netcdf-rust") as ds:
        for name in ds.data_vars:
            _ = ds[name].values


def test_xarray_vlen_and_descendant_unlimited() -> None:
    path = _fixture("netcdf4", "nc4_descendant_unlimited.nc")
    with xr.open_dataset(path, engine="netcdf-rust") as ds:
        assert ds["short"].shape == (7, 2)
        assert list(ds["labels"].values[:2]) == ["a", "b"]
        seqs = ds["sequences"].values
        assert len(seqs) == 7
        np.testing.assert_array_equal(seqs[0], np.array([7, 8], dtype=np.int32))
        assert len(seqs[1]) == 0


def test_lock_free_concurrent_reads() -> None:
    nc4_path = _fixture("netcdf4", "nc4_compressed.nc")
    with xr.open_dataset(nc4_path, engine="netcdf-rust") as ds:
        var_name = next(iter(ds.data_vars))
        expected = ds[var_name].values

        def read_once(_idx: int) -> np.ndarray:
            return ds[var_name].values

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(read_once, range(16)))
        for res in results:
            np.testing.assert_array_equal(res, expected)


def test_xarray_enum_read_indexing_and_pickle(tmp_path: pathlib.Path) -> None:
    import pickle

    h5py = pytest.importorskip("h5py")
    netCDF4 = pytest.importorskip("netCDF4")

    src = tmp_path / "enum_groups.nc"
    with netCDF4.Dataset(src, "w", format="NETCDF4") as nc:
        nc.createDimension("x", 4)
        q_enum = nc.createEnumType(np.int8, "quality", {"bad": 0, "good": 1, "missing": -1})
        v = nc.createVariable("flag", q_enum, ("x",), fill_value=-1)
        v[:] = [0, 1, -1, 1]
        grp = nc.createGroup("sub")
        grp.createDimension("y", 3)
        sv_inherited = grp.createVariable("inherited_flag", q_enum, ("y",))
        sv_inherited[:] = [1, 0, 1]
        sub_enum = grp.createEnumType(np.uint16, "status", {"off": 0, "on": 10})
        sv_local = grp.createVariable("local_status", sub_enum, ("y",))
        sv_local[:] = [0, 10, 0]

    # Direct NcFileHandle default enum_mode="object" remains unchanged.
    from netcdfrust.internals import NcFileHandle

    handle = NcFileHandle.open(str(src))
    direct_vals = handle.read_variable("flag")
    assert direct_vals.dtype == object
    assert list(direct_vals) == [0, 1, -1, 1]

    # xarray reads enum as base integer array with enum metadata in encoding["dtype"].
    with xr.open_dataset(src, engine="netcdf-rust", mask_and_scale=False) as ds:
        assert ds["flag"].dtype == np.dtype(np.int8)
        np.testing.assert_array_equal(ds["flag"].values, np.array([0, 1, -1, 1], dtype=np.int8))
        assert ds["flag"].encoding["dtype"].metadata == {
            "enum": {"bad": 0, "good": 1, "missing": -1},
            "enum_name": "quality",
        }
        # Vectorized indexing falls back cleanly and returns base integer values.
        vidx = xr.DataArray([2, 0, 3], dims="p")
        np.testing.assert_array_equal(ds["flag"].isel(x=vidx).values, np.array([-1, 0, 1], dtype=np.int8))

        # BackendArray pickling preserves enum_mode="int" and integer dtype.
        ba = ds["flag"]._variable._data.array
        ba_roundtrip = pickle.loads(pickle.dumps(ba))
        assert ba_roundtrip.dtype == np.dtype(np.int8)
        np.testing.assert_array_equal(
            np.asarray(xr.core.indexing.LazilyIndexedArray(ba_roundtrip)),
            np.array([0, 1, -1, 1], dtype=np.int8),
        )

    # Subgroup resolves both local and ancestor-group committed enum types.
    with xr.open_dataset(src, engine="netcdf-rust", group="sub", mask_and_scale=False) as dsub:
        assert dsub["inherited_flag"].encoding["dtype"].metadata == {
            "enum": {"bad": 0, "good": 1, "missing": -1},
            "enum_name": "quality",
        }
        assert dsub["local_status"].encoding["dtype"].metadata == {
            "enum": {"off": 0, "on": 10},
            "enum_name": "status",
        }
        np.testing.assert_array_equal(dsub["local_status"].values, np.array([0, 10, 0], dtype=np.uint16))

    # Anonymous (uncommitted) HDF5 enum dataset exposes metadata={"enum": ...} without enum_name.
    anon_path = tmp_path / "anon_enum.h5"
    anon_dt = h5py.enum_dtype({"zero": 0, "one": 1}, basetype=np.uint8)
    with h5py.File(anon_path, "w") as hf:
        hf.create_dataset("anon_flag", data=np.array([0, 1, 0], dtype=np.uint8), dtype=anon_dt)
    with xr.open_dataset(anon_path, engine="netcdf-rust", phony_dims="access") as danon:
        assert danon["anon_flag"].dtype == np.dtype(np.uint8)
        np.testing.assert_array_equal(danon["anon_flag"].values, np.array([0, 1, 0], dtype=np.uint8))
        assert danon["anon_flag"].encoding["dtype"].metadata == {"enum": {"zero": 0, "one": 1}}
