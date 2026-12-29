"""Cross-mode storage/threading/streaming parity vs netCDF4 and h5netcdf."""

from __future__ import annotations

import importlib.util
import pathlib
from typing import Any

import numpy as np
import pytest
import xarray as xr

import netcdfrust as ncr

netCDF4 = pytest.importorskip("netCDF4")


def _write_nc4_fixture(path: pathlib.Path) -> None:
    rng = np.random.default_rng(7)
    data = rng.normal(loc=280.0, scale=8.0, size=(8, 6, 8)).astype(np.float32)
    data[1, 2, 3] = -9999.0
    data[5, 4, 6] = np.nan
    ds = xr.Dataset(
        {
            "temp": (
                ("time", "lat", "lon"),
                data,
                {"units": "K", "long_name": "air temp", "_FillValue": np.float32(-9999.0)},
            )
        },
        coords={
            "time": ("time", np.arange(8, dtype=np.float64), {"units": "days since 2024-01-01"}),
            "lat": ("lat", np.linspace(-50.0, 50.0, 6, dtype=np.float32), {"units": "degrees_north"}),
            "lon": ("lon", np.linspace(0.0, 35.0, 8, dtype=np.float32), {"units": "degrees_east"}),
        },
        attrs={"title": "cross-mode consistency"},
    )
    ds.to_netcdf(
        path,
        format="NETCDF4",
        engine="netcdf4",
        encoding={"temp": {"zlib": True, "complevel": 3, "shuffle": True, "chunksizes": (2, 3, 4)}},
    )


def _write_classic_fixture(path: pathlib.Path) -> None:
    with netCDF4.Dataset(path, "w", format="NETCDF3_CLASSIC") as nc:
        nc.createDimension("time", None)
        nc.createDimension("x", 6)
        t = nc.createVariable("time", "f8", ("time",))
        t[:] = np.arange(4, dtype=np.float64)
        v = nc.createVariable("press", "f4", ("time", "x"), fill_value=np.float32(-999.0))
        arr = np.arange(24, dtype=np.float32).reshape(4, 6) + 1000.0
        arr[2, 4] = -999.0
        v[:] = arr


@pytest.mark.parametrize("storage_mode", ["file", "mmap", "block_cache"])
@pytest.mark.parametrize("num_threads", [1, 4])
def test_storage_and_thread_modes_match_netcdf4_and_h5netcdf(
    tmp_path: pathlib.Path,
    storage_mode: str,
    num_threads: int,
) -> None:
    has_h5netcdf = (
        importlib.util.find_spec("h5netcdf") is not None and importlib.util.find_spec("h5py") is not None
    )
    nc4 = tmp_path / "fixture.nc"
    _write_nc4_fixture(nc4)

    with (
        xr.open_dataset(nc4, engine="netcdf4") as ref_nc4,
        xr.open_dataset(
            nc4,
            engine="netcdf-rust",
            backend_kwargs={"storage_mode": storage_mode, "num_threads": num_threads},
        ) as got,
    ):
        assert dict(got.sizes) == dict(ref_nc4.sizes)
        for name in ("time", "lat", "lon", "temp"):
            if ref_nc4[name].dtype.kind in {"f", "i", "u"}:
                np.testing.assert_allclose(
                    got[name].values, ref_nc4[name].values, rtol=0, atol=0, equal_nan=True
                )
            else:
                np.testing.assert_array_equal(got[name].values, ref_nc4[name].values)

        sub_got = got["temp"].isel(time=slice(1, 7, 2), lat=slice(None, None, -1), lon=slice(2, 8))
        sub_nc4 = ref_nc4["temp"].isel(time=slice(1, 7, 2), lat=slice(None, None, -1), lon=slice(2, 8))
        np.testing.assert_allclose(sub_got.values, sub_nc4.values, rtol=0, atol=0, equal_nan=True)

        if has_h5netcdf:
            with xr.open_dataset(nc4, engine="h5netcdf") as ref_h5:
                assert dict(got.sizes) == dict(ref_h5.sizes)
                for name in ("time", "lat", "lon", "temp"):
                    if ref_h5[name].dtype.kind in {"f", "i", "u"}:
                        np.testing.assert_allclose(
                            got[name].values, ref_h5[name].values, rtol=0, atol=0, equal_nan=True
                        )
                    else:
                        np.testing.assert_array_equal(got[name].values, ref_h5[name].values)
                sub_h5 = ref_h5["temp"].isel(time=slice(1, 7, 2), lat=slice(None, None, -1), lon=slice(2, 8))
                np.testing.assert_allclose(sub_got.values, sub_h5.values, rtol=0, atol=0, equal_nan=True)


def test_from_bytes_and_classic_match_netcdf4_oracle(tmp_path: pathlib.Path) -> None:
    nc4 = tmp_path / "nc4.nc"
    classic = tmp_path / "classic.nc"
    _write_nc4_fixture(nc4)
    _write_classic_fixture(classic)

    raw_nc4 = nc4.read_bytes()
    with (
        xr.open_dataset(nc4, engine="netcdf4") as ref_nc4,
        ncr.open_dataset(raw_nc4) as got_bytes,
    ):
        np.testing.assert_allclose(
            got_bytes["temp"].values,
            ref_nc4["temp"].values,
            rtol=0,
            atol=0,
            equal_nan=True,
        )

    for mode in ("file", "mmap", "block_cache"):
        with (
            xr.open_dataset(classic, engine="netcdf4") as ref_classic,
            xr.open_dataset(
                classic,
                engine="netcdf-rust",
                backend_kwargs={"storage_mode": mode},
            ) as got_classic,
        ):
            np.testing.assert_allclose(
                got_classic["press"].values,
                ref_classic["press"].values,
                rtol=0,
                atol=0,
                equal_nan=True,
            )


def test_tight_budget_streaming_dispatch_is_observable_and_exact(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from netcdfrust import dataset

    nc4 = tmp_path / "stream.nc"
    _write_nc4_fixture(nc4)

    observed_max_mem: list[int | None] = []
    observed_threads: list[int | None] = []
    orig_active_max_mem = dataset.active_max_mem
    orig_active_threads = dataset.active_num_threads

    def spy_max_mem(explicit: Any = None) -> int | None:
        val = orig_active_max_mem(explicit)
        observed_max_mem.append(val)
        return val

    def spy_threads(explicit: Any = None) -> int | None:
        val = orig_active_threads(explicit)
        observed_threads.append(val)
        return val

    monkeypatch.setattr(dataset, "active_max_mem", spy_max_mem)
    monkeypatch.setattr(dataset, "active_num_threads", spy_threads)

    with xr.open_dataset(nc4, engine="netcdf4") as ref:
        with ncr.resource_budget(max_mem="1MiB", auto_stream="always", num_threads=2):
            with xr.open_dataset(nc4, engine="netcdf-rust", chunks={"time": 2}) as got_stream:
                assert got_stream["temp"].chunks is not None
                np.testing.assert_allclose(
                    got_stream["temp"].values,
                    ref["temp"].values,
                    rtol=0,
                    atol=0,
                    equal_nan=True,
                )

        with ncr.resource_budget(auto_stream="never"):
            with xr.open_dataset(nc4, engine="netcdf-rust") as got_eager:
                assert got_eager["temp"].chunks is None
                np.testing.assert_allclose(
                    got_eager["temp"].values,
                    ref["temp"].values,
                    rtol=0,
                    atol=0,
                    equal_nan=True,
                )

    assert 1024 * 1024 in observed_max_mem
    assert 2 in observed_threads
    assert None in observed_max_mem
