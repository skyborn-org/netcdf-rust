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
