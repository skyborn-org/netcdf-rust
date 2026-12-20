"""Tests for pure-Rust CF axis, bounds, CRS, and calendar time decode bindings."""

from __future__ import annotations

import pathlib

import numpy as np
import pytest

import netcdfrust

cftime = pytest.importorskip("cftime")
netCDF4 = pytest.importorskip("netCDF4")


@pytest.mark.parametrize(
    ("calendar", "units", "values"),
    [
        ("standard", "days since 1970-01-01 00:00:00", [0.0, 1.5, 365.25]),
        ("proleptic_gregorian", "hours since 2000-02-28 12:00:00", [0.0, 12.0, 36.0]),
        ("noleap", "days since 2000-02-28 00:00:00", [0.0, 1.0, 365.0]),
        ("all_leap", "days since 2001-02-28 00:00:00", [0.0, 1.0, 2.0]),
        ("360_day", "days since 2000-02-29 00:00:00", [0.0, 1.0, 2.0]),
        ("julian", "days since 1900-01-01 00:00:00", [0.0, 100.0]),
        ("proleptic_gregorian", "milliseconds since 2024-01-01 00:00:00", [0.0, 500.0, 1250.0]),
        ("proleptic_gregorian", "microseconds since 2024-01-01 00:00:00", [0.0, 1500.0]),
    ],
)
def test_decode_cf_times_matches_cftime(
    calendar: str,
    units: str,
    values: list[float],
) -> None:
    got = netcdfrust.decode_cf_times(values, units, calendar)
    ref = cftime.num2date(values, units, calendar=calendar)
    assert len(got) == len(ref)
    for (y, mo, d, h, mi, s, ns), dt in zip(got, ref, strict=True):
        assert (y, mo, d, h, mi, s) == (
            dt.year,
            dt.month,
            dt.day,
            dt.hour,
            dt.minute,
            dt.second,
        )
        assert ns // 1000 == dt.microsecond


def test_decode_cf_times_nanoseconds_months_years_and_errors() -> None:
    ns_got = netcdfrust.decode_cf_times(
        [0.0, 42.0, 1_000_000_005.0],
        "nanoseconds since 2024-01-01 00:00:00",
        "proleptic_gregorian",
    )
    assert ns_got[0] == (2024, 1, 1, 0, 0, 0, 0)
    assert ns_got[1] == (2024, 1, 1, 0, 0, 0, 42)
    assert ns_got[2] == (2024, 1, 1, 0, 0, 1, 5)

    months_got = netcdfrust.decode_cf_times(
        [0.0, 1.0, 12.0],
        "calendar_months since 2024-01-15 00:00:00",
        "proleptic_gregorian",
    )
    assert [t[:3] for t in months_got] == [(2024, 1, 15), (2024, 2, 15), (2025, 1, 15)]

    years_got = netcdfrust.decode_cf_times(
        [0.0, 2.0],
        "calendar_years since 2020-03-01 00:00:00",
        "proleptic_gregorian",
    )
    assert [t[:3] for t in years_got] == [(2020, 3, 1), (2022, 3, 1)]

    months_360 = netcdfrust.decode_cf_times(
        [0.0, 1.0, 12.0],
        "months since 2024-01-15 00:00:00",
        "360_day",
    )
    assert [t[:3] for t in months_360] == [(2024, 1, 15), (2024, 2, 15), (2025, 1, 15)]

    years_360 = netcdfrust.decode_cf_times(
        [0.0, 2.0],
        "years since 2020-03-01 00:00:00",
        "360_day",
    )
    assert [t[:3] for t in years_360] == [(2020, 3, 1), (2022, 3, 1)]

    with pytest.raises(ValueError, match="calendar_months"):
        netcdfrust.decode_cf_times([0.0], "months since 2024-01-15 00:00:00", "proleptic_gregorian")
    with pytest.raises(ValueError, match="calendar_years"):
        netcdfrust.decode_cf_times([0.0], "years since 2020-03-01 00:00:00", "proleptic_gregorian")
    with pytest.raises(ValueError):
        netcdfrust.decode_cf_times([0.0], "days since 2020-01-01", "bogus_calendar")
    with pytest.raises(ValueError):
        netcdfrust.decode_cf_times([0.0], "days since 2020-01-01", "none")


def test_file_handle_cf_discovery_and_time_variable_decode(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "cf_discovery.nc"
    with netCDF4.Dataset(path, "w", format="NETCDF4") as nc:
        nc.createDimension("time", 3)
        nc.createDimension("lat", 2)
        nc.createDimension("lon", 2)
        nc.createDimension("nv", 2)

        t = nc.createVariable("time", "f8", ("time",))
        t.units = "days since 2024-01-01 00:00:00"
        t.calendar = "noleap"
        t[:] = np.array([0.0, 10.0, 59.0])

        lat = nc.createVariable("lat", "f4", ("lat",))
        lat.units = "degrees_north"
        lat.bounds = "lat_bnds"
        lat[:] = np.array([-30.0, 30.0], dtype=np.float32)

        lat_bnds = nc.createVariable("lat_bnds", "f4", ("lat", "nv"))
        lat_bnds[:] = np.array([[-45.0, -15.0], [15.0, 45.0]], dtype=np.float32)

        lon = nc.createVariable("lon", "f4", ("lon",))
        lon.units = "degrees_east"
        lon[:] = np.array([0.0, 180.0], dtype=np.float32)

        crs = nc.createVariable("crs", "i4", ())
        crs.grid_mapping_name = "latitude_longitude"
        crs.semi_major_axis = 6378137.0
        crs.inverse_flattening = 298.257223563

        temp = nc.createVariable("temp", "f4", ("time", "lat", "lon"))
        temp.grid_mapping = "crs"
        temp[:] = np.zeros((3, 2, 2), dtype=np.float32)

        bad_t = nc.createVariable("bad_time", "f8", ("lat",))
        bad_t.units = "days since 2020-01-01"
        bad_t.calendar = "invalid_cal"

    handle = netcdfrust.NcFileHandle.open(str(path))
    axes = handle.cf_coordinate_axes()
    assert {a[2] for a in axes} == {"T", "Y", "X"}

    var_axes = handle.cf_variable_axes("temp")
    assert [a[2] for a in var_axes] == ["T", "Y", "X"]

    assert handle.cf_variable_bounds("lat") == "lat_bnds"
    assert handle.cf_variable_bounds("lon") is None

    crs_info = handle.cf_variable_crs("temp")
    assert crs_info is not None
    assert crs_info["grid_mapping_name"] == "latitude_longitude"
    assert crs_info["epsg"] == 4326

    tcoords = handle.cf_time_coordinates()
    assert len(tcoords) == 1
    assert tcoords[0]["name"] == "time"
    assert tcoords[0]["calendar"] == "noleap"

    ok_t, errs_t = handle.cf_time_coordinates_with_errors()
    assert len(ok_t) == 1
    assert errs_t == [] or errs_t[0][0] == "bad_time"

    t_for_temp = handle.cf_variable_time_coordinate("temp")
    assert t_for_temp is not None and t_for_temp["name"] == "time"

    meta, decoded = handle.decode_cf_time_variable("time")
    assert meta["calendar"] == "noleap"
    assert [d[:3] for d in decoded] == [(2024, 1, 1), (2024, 1, 11), (2024, 3, 1)]
