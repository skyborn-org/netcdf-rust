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
    fast = netcdfrust.DeflateProfile.fast()
    balanced = netcdfrust.DeflateProfile.balanced()
    compact = netcdfrust.DeflateProfile.compact()

    assert fast.name == "fast"
    assert balanced.name == "balanced"
    assert compact.name == "compact"
    assert netcdfrust.DeflateProfile().name == "balanced"
    assert fast.level_map() == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    assert balanced.level_map() == [0, 4, 4, 4, 4, 5, 6, 7, 8, 9]
    assert compact.level_map() == [0, 6, 6, 6, 6, 7, 8, 9, 9, 9]

    assert fast.effective_level(1) == 1
    assert balanced.effective_level(1) == 4
    assert compact.effective_level(1) == 6
    assert netcdfrust.DeflateProfile("COMPACT").effective_level(5) == 7

    with pytest.raises(ValueError, match="0..=9"):
        balanced.effective_level(10)
    with pytest.raises(ValueError, match="deflate_profile"):
        netcdfrust.DeflateProfile("invalid_profile")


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
    with pytest.raises(TypeError, match="deflate_profile"):
        netcdfrust.to_netcdf(
            ds,
            tmp_path / "bad_profile_type.nc",
            encoding={"t2m": {"zlib": True, "complevel": 1, "deflate_profile": 123}},
        )


def test_deflate_profile_compat_streaming_and_scalar(tmp_path: pathlib.Path) -> None:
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
            sc = nc.createVariable(
                "scalar_flag",
                "f4",
                (),
                zlib=False,
                deflate_profile=prof,
            )
            sc[...] = np.float32(273.15)
        compat_sizes[prof] = out.stat().st_size
        with netCDF4.Dataset(out, "r") as c_ds:
            assert c_ds.variables["t2m"].filters()["complevel"] == 1
            np.testing.assert_array_equal(np.asarray(c_ds.variables["t2m"][:]), arr)
            assert np.float32(c_ds.variables["scalar_flag"][()]) == np.float32(273.15)
    assert compat_sizes["compact"] <= compat_sizes["fast"]

    with netcdfrust.Dataset(tmp_path / "compat_bad.nc", "w", format="NETCDF4") as nc:
        nc.createDimension("n", 8)
        with pytest.raises(ValueError, match="deflate_profile"):
            nc.createVariable("x", "f4", ("n",), zlib=True, complevel=1, deflate_profile="unknown")

    # 2. 0-D scalar with zlib=False and deflate_profile succeeds across batch, to_bytes, and streaming.
    scalar_ds = xr.Dataset({"s": ((), np.float32(42.5))})
    scalar_enc = {"s": {"zlib": False, "deflate_profile": "balanced"}}
    raw_scalar = netcdfrust.to_bytes(scalar_ds, format="NETCDF4", encoding=scalar_enc)
    scalar_path = tmp_path / "scalar_batch.nc"
    netcdfrust.to_netcdf(scalar_ds, scalar_path, format="NETCDF4", encoding=scalar_enc)
    with netCDF4.Dataset(scalar_path, "r") as c_ds:
        assert np.float32(c_ds.variables["s"][()]) == np.float32(42.5)
    assert len(raw_scalar) > 0

    # 3. StreamingNcWriter path (chunked dask input)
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

    # 0-D scalar through streaming path (mixed with 1-D dask variable).
    stream_scalar_ds = xr.Dataset(
        {
            "arr": (("x",), dask_array.from_array(np.arange(16, dtype=np.float32), chunks=(8,))),
            "s": ((), np.float32(1.25)),
        }
    )
    stream_scalar_path = tmp_path / "stream_scalar.nc"
    netcdfrust.to_netcdf(
        stream_scalar_ds,
        stream_scalar_path,
        format="NETCDF4",
        encoding={"s": {"zlib": False, "deflate_profile": "balanced"}},
    )
    with netCDF4.Dataset(stream_scalar_path, "r") as c_ds:
        assert np.float32(c_ds.variables["s"][()]) == np.float32(1.25)


def test_deflate_profile_streaming_append_and_region(tmp_path: pathlib.Path) -> None:
    dask_array = pytest.importorskip("dask.array")
    base = _gridded_climate_f32((8, 48, 48))
    ext = _gridded_climate_f32((8, 48, 48)) * 1.01 + 1.5
    reg_patch = _gridded_climate_f32((8, 48, 48)) * 0.99 - 2.0

    def _run_append(prof: str, *, streaming: bool) -> int:
        p = tmp_path / f"append_{'dask' if streaming else 'mem'}_{prof}.nc"
        init_ds = xr.Dataset({"t2m": (("time", "lat", "lon"), base)})
        netcdfrust.to_netcdf(
            init_ds,
            p,
            format="NETCDF4",
            unlimited_dims=["time"],
            encoding={
                "t2m": {
                    "zlib": True,
                    "complevel": 1,
                    "shuffle": True,
                    "chunksizes": (8, 48, 48),
                    "deflate_profile": prof,
                }
            },
        )
        src = dask_array.from_array(ext, chunks=(8, 48, 48)) if streaming else ext
        app_ds = xr.Dataset({"t2m": (("time", "lat", "lon"), src)})
        netcdfrust.to_netcdf(
            app_ds,
            p,
            mode="a",
            append_dim="time",
            encoding={"t2m": {"deflate_profile": prof}},
        )
        with netCDF4.Dataset(p, "r") as c_ds:
            assert c_ds.variables["t2m"].filters()["complevel"] == 1
            got = np.asarray(c_ds.variables["t2m"][:], dtype=np.float32)
            np.testing.assert_array_equal(got[:8], base)
            np.testing.assert_array_equal(got[8:], ext)
        return p.stat().st_size

    def _run_region(prof: str, *, streaming: bool) -> int:
        p = tmp_path / f"region_{'dask' if streaming else 'mem'}_{prof}.nc"
        full = np.concatenate([base, ext], axis=0)
        init_ds = xr.Dataset({"t2m": (("time", "lat", "lon"), full)})
        netcdfrust.to_netcdf(
            init_ds,
            p,
            format="NETCDF4",
            encoding={
                "t2m": {
                    "zlib": True,
                    "complevel": 1,
                    "shuffle": True,
                    "chunksizes": (8, 48, 48),
                    "deflate_profile": prof,
                }
            },
        )
        src = dask_array.from_array(reg_patch, chunks=(8, 48, 48)) if streaming else reg_patch
        reg_ds = xr.Dataset({"t2m": (("time", "lat", "lon"), src)})
        netcdfrust.to_netcdf(
            reg_ds,
            p,
            mode="a",
            region={"time": slice(8, 16)},
            encoding={"t2m": {"deflate_profile": prof}},
        )
        with netCDF4.Dataset(p, "r") as c_ds:
            assert c_ds.variables["t2m"].filters()["complevel"] == 1
            got = np.asarray(c_ds.variables["t2m"][:], dtype=np.float32)
            np.testing.assert_array_equal(got[:8], base)
            np.testing.assert_array_equal(got[8:], reg_patch)
        return p.stat().st_size

    dask_app_fast = _run_append("fast", streaming=True)
    dask_app_compact = _run_append("compact", streaming=True)
    mem_app_fast = _run_append("fast", streaming=False)
    mem_app_compact = _run_append("compact", streaming=False)
    assert dask_app_compact < dask_app_fast
    assert dask_app_fast == mem_app_fast
    assert dask_app_compact == mem_app_compact

    dask_reg_fast = _run_region("fast", streaming=True)
    dask_reg_compact = _run_region("compact", streaming=True)
    mem_reg_fast = _run_region("fast", streaming=False)
    mem_reg_compact = _run_region("compact", streaming=False)
    assert dask_reg_compact < dask_reg_fast
    assert dask_reg_fast == mem_reg_fast
    assert dask_reg_compact == mem_reg_compact
