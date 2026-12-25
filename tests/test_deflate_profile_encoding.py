from __future__ import annotations

import pathlib

import netCDF4
import numpy as np
import pytest
import xarray as xr

import netcdfrust


def _gridded_climate_f32(shape: tuple[int, int, int] = (24, 48, 48)) -> np.ndarray:
    nt, ny, nx = shape
    t = np.linspace(0.0, 2.0 * np.pi, nt, dtype=np.float32)[:, None, None]
    y = np.linspace(-1.0, 1.0, ny, dtype=np.float32)[None, :, None]
    x = np.linspace(0.0, 2.0 * np.pi, nx, dtype=np.float32)[None, None, :]
    field = 288.0 - 25.0 * (y * y) + 3.5 * np.sin(x + 0.3 * t) + 0.1 * np.cos(3.0 * x - 2.0 * y)
    return np.ascontiguousarray(field, dtype=np.float32)


def test_deflate_profile_api_and_level_maps() -> None:
    levels = netcdfrust.deflate_profile_levels()
    assert set(levels) == {"fast", "balanced", "compact"}
    assert levels["fast"] == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    assert levels["balanced"] == [0, 4, 4, 4, 4, 5, 6, 7, 8, 9]
    assert levels["compact"] == [0, 6, 6, 6, 6, 7, 8, 9, 9, 9]

    assert netcdfrust.DeflateProfile.fast().name == "fast"
    assert netcdfrust.DeflateProfile.balanced().name == "balanced"
    assert netcdfrust.DeflateProfile.compact().name == "compact"
    assert netcdfrust.DeflateProfile().name == "balanced"
    assert netcdfrust.DeflateProfile("COMPACT").effective_level(1) == 6
    assert netcdfrust.DeflateProfile.balanced().level_map() == [0, 4, 4, 4, 4, 5, 6, 7, 8, 9]

    assert netcdfrust.resolve_deflate_level(1, None) == 4
    assert netcdfrust.resolve_deflate_level(1, "fast") == 1
    assert netcdfrust.resolve_deflate_level(1, "balanced") == 4
    assert netcdfrust.resolve_deflate_level(1, netcdfrust.DeflateProfile.compact()) == 6

    with pytest.raises(ValueError, match="deflate_profile"):
        netcdfrust.DeflateProfile("invalid_profile")
    with pytest.raises(ValueError, match="deflate_profile"):
        netcdfrust.resolve_deflate_level(1, "extreme")


def test_deflate_profile_metadata_parity_and_size_ordering(tmp_path: pathlib.Path) -> None:
    arr = _gridded_climate_f32()
    ds = xr.Dataset(
        {"t2m": (("time", "lat", "lon"), arr)},
        coords={
            "time": np.arange(arr.shape[0], dtype=np.int32),
            "lat": np.linspace(-89.0, 89.0, arr.shape[1], dtype=np.float32),
            "lon": np.linspace(0.0, 357.5, arr.shape[2], dtype=np.float32),
        },
    )

    sizes: dict[str, int] = {}
    for prof in ("fast", "balanced", "compact"):
        out = tmp_path / f"to_nc_{prof}.nc"
        netcdfrust.to_netcdf(
            ds,
            out,
            format="NETCDF4",
            encoding={
                "t2m": {
                    "zlib": True,
                    "complevel": 1,
                    "shuffle": True,
                    "chunksizes": (12, 48, 48),
                    "deflate_profile": prof,
                }
            },
        )
        sizes[prof] = out.stat().st_size

        h = netcdfrust.NcFileHandle.open(str(out))
        flts = h.variable_filters("t2m")
        del h
        deflate_flt = next(f for f in flts if f["id"] == 1)
        assert deflate_flt["client_data"] == [1]

        with netCDF4.Dataset(out, "r") as c_ds:
            c_flt = c_ds.variables["t2m"].filters()
            assert c_flt["zlib"] is True
            assert c_flt["shuffle"] is True
            assert c_flt["complevel"] == 1
            got = np.asarray(c_ds.variables["t2m"][:], dtype=np.float32)
            np.testing.assert_array_equal(got, arr)

    # Default (omitted deflate_profile) matches explicit "balanced".
    default_bytes = netcdfrust.to_bytes(
        ds,
        format="NETCDF4",
        encoding={
            "t2m": {
                "zlib": True,
                "complevel": 1,
                "shuffle": True,
                "chunksizes": (12, 48, 48),
            }
        },
    )
    assert len(default_bytes) == sizes["balanced"]
    assert sizes["compact"] <= sizes["balanced"] <= sizes["fast"]
    assert sizes["balanced"] < sizes["fast"]

    with pytest.raises(ValueError, match="deflate_profile"):
        netcdfrust.to_netcdf(
            ds,
            tmp_path / "bad_profile.nc",
            encoding={"t2m": {"zlib": True, "complevel": 1, "deflate_profile": "turbo"}},
        )


def test_deflate_profile_compat_and_streaming_paths(tmp_path: pathlib.Path) -> None:
    arr = _gridded_climate_f32((16, 32, 32))
    # 1. compat.Dataset in-place Nc4Editor path ("w", unlimited dims)
    compat_sizes: dict[str, int] = {}
    for prof in ("fast", "compact"):
        out = tmp_path / f"compat_{prof}.nc"
        with netcdfrust.Dataset(out, "w", format="NETCDF4") as nc:
            nc.createDimension("time", None)
            nc.createDimension("lat", arr.shape[1])
            nc.createDimension("lon", arr.shape[2])
            var = nc.createVariable(
                "t2m",
                "f4",
                ("time", "lat", "lon"),
                zlib=True,
                complevel=1,
                shuffle=True,
                chunksizes=(8, 32, 32),
                deflate_profile=prof,
            )
            var[:, :, :] = arr
        compat_sizes[prof] = out.stat().st_size
        with netCDF4.Dataset(out, "r") as c_ds:
            assert c_ds.variables["t2m"].filters()["complevel"] == 1
            np.testing.assert_array_equal(np.asarray(c_ds.variables["t2m"][:]), arr)
    assert compat_sizes["compact"] <= compat_sizes["fast"]

    with netcdfrust.Dataset(tmp_path / "compat_bad.nc", "w", format="NETCDF4") as nc:
        nc.createDimension("n", 8)
        with pytest.raises(ValueError, match="deflate_profile"):
            nc.createVariable("x", "f4", ("n",), zlib=True, complevel=1, deflate_profile="unknown")

    # 2. StreamingNcWriter path (chunked dask input)
    dask_array = pytest.importorskip("dask.array")
    da_dask = dask_array.from_array(arr, chunks=(8, 32, 32))
    stream_ds = xr.Dataset({"t2m": (("time", "lat", "lon"), da_dask)})
    stream_sizes: dict[str, int] = {}
    for prof in ("fast", "balanced", "compact"):
        out = tmp_path / f"stream_{prof}.nc"
        netcdfrust.to_netcdf(
            stream_ds,
            out,
            format="NETCDF4",
            encoding={
                "t2m": {
                    "zlib": True,
                    "complevel": 1,
                    "shuffle": True,
                    "chunksizes": (8, 32, 32),
                    "deflate_profile": prof,
                }
            },
        )
        stream_sizes[prof] = out.stat().st_size
        with netCDF4.Dataset(out, "r") as c_ds:
            assert c_ds.variables["t2m"].filters()["complevel"] == 1
            np.testing.assert_array_equal(np.asarray(c_ds.variables["t2m"][:]), arr)
    assert stream_sizes["compact"] <= stream_sizes["balanced"] <= stream_sizes["fast"]
