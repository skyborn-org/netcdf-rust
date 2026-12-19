"""Oracle parity tests for encoding['source'], drop_variables, Classic/scipy, and open_mfdataset."""

from __future__ import annotations

import io
import pathlib

import numpy as np
import pytest
import xarray as xr

from netcdfrust import xarray_plugin

netCDF4 = pytest.importorskip("netCDF4")
scipy_nc = pytest.importorskip("scipy.io.netcdf")


def test_source_encoding_and_drop_variables_skip_construction(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "source_drop.nc"
    with netCDF4.Dataset(path, "w", format="NETCDF4") as nc:
        nc.createDimension("x", 4)
        x = nc.createVariable("x", "f8", ("x",))
        x[:] = np.arange(4, dtype=np.float64)
        keep = nc.createVariable("keep", "f4", ("x",))
        keep[:] = np.arange(4, dtype=np.float32)
        skip = nc.createVariable("skip", "f4", ("x",))
        skip[:] = np.ones(4, dtype=np.float32) * 7.0

    with (
        xr.open_dataset(path, engine="netcdf4") as ref,
        xr.open_dataset(path, engine="netcdf-rust") as got,
    ):
        assert got.encoding["source"] == ref.encoding["source"] == str(path)

    with xr.open_dataset(io.BytesIO(path.read_bytes()), engine="netcdf-rust") as mem_ds:
        assert "source" not in mem_ds.encoding

    constructed: list[str] = []
    orig_init = xarray_plugin.NetcdfRustBackendArray.__init__

    def spy_init(self: object, datastore: object, var_name: str, *args: object, **kwargs: object) -> None:
        constructed.append(var_name)
        orig_init(self, datastore, var_name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(xarray_plugin.NetcdfRustBackendArray, "__init__", spy_init)
    with xr.open_dataset(path, engine="netcdf-rust", drop_variables=["skip"]) as ds:
        assert "skip" not in ds
        assert "skip" not in constructed
        assert "keep" in constructed


@pytest.mark.parametrize("fmt", ["NETCDF3_CLASSIC", "NETCDF3_64BIT_OFFSET", "NETCDF3_64BIT_DATA"])
def test_classic_formats_oracle_parity(tmp_path: pathlib.Path, fmt: str) -> None:
    path = tmp_path / f"{fmt.lower()}.nc"
    with netCDF4.Dataset(path, "w", format=fmt) as nc:
        nc.createDimension("rec", None)
        nc.createDimension("x", 3)
        nc.createDimension("strlen", 6)

        scalar = nc.createVariable("scalar_i4", "i4", ())
        scalar.assignValue(42)

        single_rec = nc.createVariable("rec_f4", "f4", ("rec",))
        single_rec[:] = np.array([1.5, 2.5, 3.5], dtype=np.float32)

        multi_rec = nc.createVariable("rec_i2", "i2", ("rec", "x"))
        multi_rec.missing_value = np.array([-99, -98], dtype=np.int16)
        multi_rec[:] = np.array([[1, -99, 3], [-98, 5, 6], [7, 8, 9]], dtype=np.int16)

        ch = nc.createVariable("tag", "S1", ("strlen",))
        ch[:] = np.frombuffer(b"ab\x00cd\x00", dtype="S1")

        if fmt == "NETCDF3_64BIT_DATA":
            for name, dtype in [("u1", "u1"), ("u2", "u2"), ("u4", "u4"), ("i8", "i8"), ("u8", "u8")]:
                v = nc.createVariable(f"v_{name}", dtype, ("x",))
                v[:] = np.array([1, 2, 3], dtype=dtype)
        else:
            u = nc.createVariable("u1_signed", "i1", ("x",))
            u._Unsigned = "true"
            u[:] = np.array([-1, 0, 127], dtype=np.int8)

    with (
        xr.open_dataset(path, engine="netcdf4", mask_and_scale=False) as ref,
        xr.open_dataset(path, engine="netcdf-rust", mask_and_scale=False) as got,
    ):
        assert set(got.variables) == set(ref.variables)
        for name in ref.variables:
            assert got[name].dtype == ref[name].dtype
            np.testing.assert_array_equal(got[name].values, ref[name].values)

    if fmt in {"NETCDF3_CLASSIC", "NETCDF3_64BIT_OFFSET"}:
        with (
            xr.open_dataset(path, engine="scipy", mask_and_scale=False) as sp_ref,
            xr.open_dataset(path, engine="netcdf-rust", mask_and_scale=False) as got,
        ):
            for name in ("scalar_i4", "rec_f4", "rec_i2", "tag"):
                np.testing.assert_array_equal(got[name].values, sp_ref[name].values)


def test_classic_zero_record_and_streaming_numrecs(tmp_path: pathlib.Path) -> None:
    empty_path = tmp_path / "zero_rec.nc"
    with netCDF4.Dataset(empty_path, "w", format="NETCDF3_CLASSIC") as nc:
        nc.createDimension("rec", None)
        nc.createDimension("x", 2)
        nc.createVariable("r", "f4", ("rec", "x"))

    with (
        xr.open_dataset(empty_path, engine="netcdf4") as ref,
        xr.open_dataset(empty_path, engine="netcdf-rust") as got,
    ):
        assert dict(got.sizes) == dict(ref.sizes) == {"rec": 0, "x": 2}
        assert got["r"].shape == (0, 2)

    stream_path = tmp_path / "streaming.nc"
    with netCDF4.Dataset(stream_path, "w", format="NETCDF3_CLASSIC") as nc:
        nc.createDimension("rec", None)
        v = nc.createVariable("r", "f4", ("rec",))
        v[:] = np.array([10.0, 20.0, 30.0], dtype=np.float32)
    raw = bytearray(stream_path.read_bytes())
    raw[4:8] = (0xFFFFFFFF).to_bytes(4, "big")
    stream_path.write_bytes(raw)

    with xr.open_dataset(stream_path, engine="netcdf-rust") as got:
        np.testing.assert_allclose(
            got["r"].values,
            np.array([10.0, 20.0, 30.0], dtype=np.float32),
            rtol=0,
            atol=0,
            equal_nan=True,
        )


def test_xarray_open_mfdataset_oracle_parity(tmp_path: pathlib.Path) -> None:
    files: list[pathlib.Path] = []
    for i in range(3):
        p = tmp_path / f"part_{i}.nc"
        files.append(p)
        with netCDF4.Dataset(p, "w", format="NETCDF4") as nc:
            nc.createDimension("time", 2)
            nc.createDimension("x", 4)
            t = nc.createVariable("time", "f8", ("time",))
            t.units = "days since 2024-01-01"
            t[:] = np.array([i * 2.0, i * 2.0 + 1.0])
            x = nc.createVariable("x", "f8", ("x",))
            x[:] = np.arange(4, dtype=np.float64)
            v = nc.createVariable("temp", "f4", ("time", "x"))
            v[:] = (np.arange(8, dtype=np.float32).reshape(2, 4) + i * 10.0)

    for combine_mode, extra in [
        ("by_coords", {}),
        ("nested", {"concat_dim": "time"}),
    ]:
        with (
            xr.open_mfdataset(files, engine="netcdf4", combine=combine_mode, **extra) as ref,
            xr.open_mfdataset(files, engine="netcdf-rust", combine=combine_mode, **extra) as got,
        ):
            for name in ref.variables:
                if ref[name].dtype.kind in {"f", "i", "u"}:
                    np.testing.assert_allclose(
                        got[name].values,
                        ref[name].values,
                        rtol=0,
                        atol=0,
                        equal_nan=True,
                    )
                else:
                    np.testing.assert_array_equal(got[name].values, ref[name].values)
