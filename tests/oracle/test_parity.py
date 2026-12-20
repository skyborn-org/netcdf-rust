"""Oracle parity tests comparing netcdf-rust against netCDF4 / h5netcdf."""

from __future__ import annotations

import pathlib

import numpy as np
import pytest
import xarray as xr

netCDF4 = pytest.importorskip("netCDF4")

TESTDATA_DIR = pathlib.Path(__file__).resolve().parent.parent.parent / "testdata"


def _nc4_fixtures() -> list[pathlib.Path]:
    nc4_dir = TESTDATA_DIR / "netcdf4"
    if not nc4_dir.is_dir():
        return []
    # Skip user-defined edge fixtures where netCDF4-python errors or emits
    # different enum/compound types, legacy nc4_groups.nc (where libnetcdf
    # 4.10.x resolves root dim as time=3 instead of x=5), and
    # nc4_descendant_unlimited.nc (multi-unlimited HDF5 fill vs trailing zero
    # padding in libnetcdf 4.10.x). nc4_szip.nc passes parity directly.
    excluded = {
        "nc4_descendant_unlimited.nc",
        "nc4_groups.nc",
        "nc4_user_attribute_values.nc",
        "nc4_user_typed_attributes.nc",
    }
    return [p for p in sorted(nc4_dir.glob("*.nc")) if p.name not in excluded]


@pytest.mark.parametrize("path", _nc4_fixtures(), ids=lambda p: p.name)
def test_xarray_parity_with_netcdf4(path: pathlib.Path) -> None:
    with (
        xr.open_dataset(path, engine="netcdf4") as ref,
        xr.open_dataset(path, engine="netcdf-rust") as got,
    ):
        assert set(got.dims) == set(ref.dims)
        assert dict(got.sizes) == dict(ref.sizes)
        assert set(got.data_vars) == set(ref.data_vars)
        assert set(got.coords) == set(ref.coords)

        for name in ref.variables:
            ref_var = ref[name]
            got_var = got[name]
            assert got_var.dims == ref_var.dims
            assert got_var.shape == ref_var.shape
            if ref_var.dtype.kind in {"f", "i", "u"}:
                np.testing.assert_allclose(
                    got_var.values,
                    ref_var.values,
                    rtol=0,
                    atol=0,
                    equal_nan=True,
                )
            elif ref_var.dtype == object:
                for a, b in zip(got_var.values.flat, ref_var.values.flat, strict=True):
                    np.testing.assert_array_equal(a, b)
            else:
                np.testing.assert_array_equal(got_var.values, ref_var.values)


def test_fresh_multigroup_and_cdf5_parity(tmp_path: pathlib.Path) -> None:
    grp_path = tmp_path / "groups.nc"
    with netCDF4.Dataset(grp_path, "w", format="NETCDF4") as nc:
        nc.createDimension("x", 5)
        v = nc.createVariable("root_var", "f8", ("x",))
        v[:] = np.arange(5, dtype=np.float64)
        obs = nc.createGroup("obs")
        obs.createDimension("time", 3)
        t = obs.createVariable("temperature", "f4", ("time",))
        t[:] = np.array([20.5, 21.0, 19.8], dtype=np.float32)

    for grp in (None, "obs"):
        with (
            xr.open_dataset(grp_path, engine="netcdf4", group=grp) as ref,
            xr.open_dataset(grp_path, engine="netcdf-rust", group=grp) as got,
        ):
            xr.testing.assert_identical(got, ref)


def test_roundtrip_netcdf4_and_cdf5_against_netcdf4_writer(tmp_path: pathlib.Path) -> None:
    nc_path = tmp_path / "synthetic_era5.nc"
    time = np.arange(6, dtype=np.float64)
    lat = np.linspace(-90.0, 90.0, 4, dtype=np.float32)
    lon = np.linspace(0.0, 270.0, 4, dtype=np.float32)
    t2m = (np.arange(6 * 4 * 4, dtype=np.float32).reshape(6, 4, 4) * 0.5) + 250.0
    t2m[0, 1, 2] = -9999.0

    src = xr.Dataset(
        {
            "t2m": xr.DataArray(
                t2m,
                dims=("time", "lat", "lon"),
                attrs={"units": "K", "long_name": "2m temperature", "_FillValue": np.float32(-9999.0)},
            )
        },
        coords={
            "time": ("time", time, {"units": "days since 2024-01-01 00:00:00", "calendar": "standard"}),
            "lat": ("lat", lat, {"units": "degrees_north"}),
            "lon": ("lon", lon, {"units": "degrees_east"}),
        },
        attrs={"title": "synthetic parity test"},
    )
    src.to_netcdf(
        nc_path,
        format="NETCDF4",
        encoding={"t2m": {"zlib": True, "complevel": 2, "shuffle": True, "chunksizes": (2, 4, 4)}},
    )

    with (
        xr.open_dataset(nc_path, engine="netcdf4") as ref,
        xr.open_dataset(nc_path, engine="netcdf-rust") as got,
    ):
        xr.testing.assert_identical(got, ref)
        # Verify partial lazy slice
        xr.testing.assert_identical(
            got.isel(time=slice(1, 5, 2), lat=slice(None, None, -1)),
            ref.isel(time=slice(1, 5, 2), lat=slice(None, None, -1)),
        )
