"""Tests for bounded-memory chunked/Dask streaming writes and xarray writable store."""

from __future__ import annotations

import pathlib
import tracemalloc
from typing import Any

import numpy as np
import pytest

import netcdfrust as ncr
from netcdfrust.budget import resource_budget
from netcdfrust.mfdatatree import datatree_to_netcdf
from netcdfrust.xarray_plugin import NetcdfRustWritableDataStore, open_writable_store

netCDF4 = pytest.importorskip("netCDF4")
xr = pytest.importorskip("xarray")
da = pytest.importorskip("dask.array")


def _install_compute_spy(monkeypatch: pytest.MonkeyPatch) -> list[tuple[tuple[int, ...], int]]:
    calls: list[tuple[tuple[int, ...], int]] = []
    orig_compute = da.Array.compute

    def _spy(self: Any, **kwargs: Any) -> Any:
        calls.append((tuple(int(s) for s in self.shape), int(self.nbytes)))
        return orig_compute(self, **kwargs)

    monkeypatch.setattr(da.Array, "compute", _spy)
    return calls


def test_streaming_dask_write_bounded_memory_and_slab_compute_spy(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shape = (48, 64, 64)
    chunks = (4, 64, 64)
    raw = (np.arange(np.prod(shape), dtype=np.float32).reshape(shape) * np.float32(0.125)) - np.float32(50.0)
    darr = da.from_array(raw, chunks=chunks)
    ds_dask = xr.Dataset(
        data_vars={"temp": (("time", "y", "x"), darr, {"units": "K"})},
        coords={
            "time": ("time", np.arange(shape[0], dtype=np.int32)),
            "y": ("y", np.linspace(-10.0, 10.0, shape[1], dtype=np.float64)),
            "x": ("x", np.linspace(0.0, 20.0, shape[2], dtype=np.float64)),
        },
        attrs={"title": "streaming-dask"},
    )
    ds_mono = xr.Dataset(
        data_vars={"temp": (("time", "y", "x"), raw, {"units": "K"})},
        coords=ds_dask.coords,
        attrs=ds_dask.attrs,
    )

    mono_path = tmp_path / "mono.nc"
    stream_path = tmp_path / "stream.nc"
    enc = {"temp": {"chunksizes": (4, 32, 32), "zlib": True, "complevel": 2, "shuffle": True}}
    ncr.to_netcdf(ds_mono, mono_path, encoding=enc, unlimited_dims=["time"])

    calls = _install_compute_spy(monkeypatch)
    budget_bytes = 128 * 1024
    tracemalloc.start()
    try:
        with resource_budget(max_mem=budget_bytes):
            ncr.to_netcdf(ds_dask, stream_path, encoding=enc, unlimited_dims=["time"])
        _cur, peak_py = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert len(calls) >= 12
    assert all(c_shape != shape for c_shape, _nb in calls)
    assert max(nb for _sh, nb in calls) <= budget_bytes
    assert peak_py < raw.nbytes // 2

    with netCDF4.Dataset(mono_path, "r") as nc_ref, netCDF4.Dataset(stream_path, "r") as nc_got:
        assert nc_got.title == "streaming-dask"
        assert nc_got.dimensions["time"].isunlimited()
        assert len(nc_got.dimensions["time"]) == shape[0]
        np.testing.assert_allclose(nc_got.variables["temp"][:], nc_ref.variables["temp"][:])
        np.testing.assert_array_equal(nc_got.variables["time"][:], nc_ref.variables["time"][:])
        np.testing.assert_array_equal(nc_got.variables["y"][:], nc_ref.variables["y"][:])


def test_streaming_dask_write_incremental_cf_encoding_and_quantization(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shape = (24, 32, 32)
    chunks = (6, 16, 16)
    base_temp = np.linspace(250.0, 310.0, int(np.prod(shape)), dtype=np.float64).reshape(shape)
    base_temp[1, 3, 4] = np.nan
    base_temp[19, 10, 12] = np.nan
    base_q = (
        np.sin(np.arange(int(np.prod(shape)), dtype=np.float32) * np.float32(0.03)) * np.float32(45.0)
    ).reshape(shape)
    base_q[5, 2, 1] = np.nan
    times = np.array(
        [np.datetime64("2024-01-01") + np.timedelta64(i, "D") for i in range(shape[0])],
        dtype="datetime64[ns]",
    )

    ds_mono = xr.Dataset(
        data_vars={
            "temp": (("time", "y", "x"), base_temp, {"units": "K"}),
            "qfield": (("time", "y", "x"), base_q, {"units": "kg kg-1"}),
            "event_time": (("time",), times),
        },
        coords={"time": ("time", np.arange(shape[0], dtype=np.int32))},
    )
    ds_dask = xr.Dataset(
        data_vars={
            "temp": (("time", "y", "x"), da.from_array(base_temp, chunks=chunks), {"units": "K"}),
            "qfield": (("time", "y", "x"), da.from_array(base_q, chunks=chunks), {"units": "kg kg-1"}),
            "event_time": (("time",), da.from_array(times, chunks=(6,))),
        },
        coords={"time": ("time", np.arange(shape[0], dtype=np.int32))},
    )

    encoding: dict[str, dict[str, Any]] = {
        "temp": {
            "dtype": "int16",
            "scale_factor": 0.01,
            "add_offset": 280.0,
            "_FillValue": -32767,
            "chunksizes": (6, 16, 16),
            "zlib": True,
            "complevel": 2,
        },
        "qfield": {
            "chunksizes": (6, 16, 16),
            "quantize_mode": "bitgroom",
            "significant_digits": 3,
            "byte_order": "big",
            "zlib": True,
            "complevel": 2,
        },
        "event_time": {
            "units": "days since 2024-01-01",
            "calendar": "proleptic_gregorian",
        },
    }

    mono_path = tmp_path / "cf_mono.nc"
    stream_path = tmp_path / "cf_stream.nc"
    ncr.to_netcdf(ds_mono, mono_path, encoding=encoding, unlimited_dims=["time"])

    calls = _install_compute_spy(monkeypatch)
    ncr.to_netcdf(
        ds_dask,
        stream_path,
        encoding=encoding,
        unlimited_dims=["time"],
        max_mem_bytes=32 * 1024,
    )
    assert len(calls) > 2
    assert all(sh != shape for sh, _nb in calls)

    with netCDF4.Dataset(mono_path, "r") as nc_ref, netCDF4.Dataset(stream_path, "r") as nc_got:
        for vname in ("temp", "qfield", "event_time"):
            nc_ref.variables[vname].set_auto_maskandscale(False)
            nc_got.variables[vname].set_auto_maskandscale(False)
            np.testing.assert_array_equal(
                nc_got.variables[vname][:],
                nc_ref.variables[vname][:],
            )
        assert float(nc_got.variables["temp"].scale_factor) == pytest.approx(0.01)
        assert float(nc_got.variables["temp"].add_offset) == pytest.approx(280.0)
        assert int(nc_got.variables["temp"]._FillValue) == -32767
        assert nc_got.variables["qfield"].endian() == "big"
        assert nc_got.variables["event_time"].units == "days since 2024-01-01"

    # Also verify auto_pack=True on a Dask array matches monolithic auto_pack=True.
    auto_mono = tmp_path / "autopack_mono.nc"
    auto_stream = tmp_path / "autopack_stream.nc"
    auto_enc = {"temp": {"dtype": "int16", "auto_pack": True}}
    ncr.to_netcdf(
        {
            "dims": {"time": shape[0], "y": shape[1], "x": shape[2]},
            "vars": {"temp": (("time", "y", "x"), base_temp)},
        },
        auto_mono,
        encoding=auto_enc,
    )
    ncr.to_netcdf(
        {
            "dims": {"time": shape[0], "y": shape[1], "x": shape[2]},
            "vars": {"temp": (("time", "y", "x"), da.from_array(base_temp, chunks=chunks))},
        },
        auto_stream,
        encoding=auto_enc,
        max_mem_bytes=32 * 1024,
    )
    with netCDF4.Dataset(auto_mono, "r") as nc_ref, netCDF4.Dataset(auto_stream, "r") as nc_got:
        nc_ref.variables["temp"].set_auto_maskandscale(False)
        nc_got.variables["temp"].set_auto_maskandscale(False)
        np.testing.assert_array_equal(nc_got.variables["temp"][:], nc_ref.variables["temp"][:])
        assert float(nc_got.variables["temp"].scale_factor) == pytest.approx(
            float(nc_ref.variables["temp"].scale_factor)
        )
        assert float(nc_got.variables["temp"].add_offset) == pytest.approx(
            float(nc_ref.variables["temp"].add_offset)
        )


@pytest.mark.parametrize("fmt", ["NETCDF3_CLASSIC", "NETCDF3_64BIT_DATA", "NETCDF4_CLASSIC"])
def test_streaming_dask_write_classic_and_nc4_classic_parity(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    fmt: str,
) -> None:
    shape = (16, 20, 24)
    chunks = (4, 20, 24)
    arr = np.arange(int(np.prod(shape)), dtype=np.float32).reshape(shape) * np.float32(0.5)
    times = np.array(
        [np.datetime64("2024-05-01") + np.timedelta64(i, "h") for i in range(shape[0])],
        dtype="datetime64[ns]",
    )
    mono_ds = xr.Dataset(
        data_vars={"pr": (("time", "y", "x"), arr, {"units": "mm", "long_name": "precip"})},
        coords={"time": ("time", times)},
        attrs={"title": "classic-stream", "Conventions": "CF-1.8"},
    )
    dask_ds = xr.Dataset(
        data_vars={
            "pr": (
                ("time", "y", "x"),
                da.from_array(arr, chunks=chunks),
                {"units": "mm", "long_name": "precip"},
            )
        },
        coords={"time": ("time", da.from_array(times, chunks=(4,)))},
        attrs=mono_ds.attrs,
    )
    mono_path = tmp_path / f"mono_{fmt}.nc"
    stream_path = tmp_path / f"stream_{fmt}.nc"
    extra_kw = {"profile": "archival_nc4_classic"} if fmt == "NETCDF4_CLASSIC" else {}

    ncr.to_netcdf(mono_ds, mono_path, format=fmt, unlimited_dims=["time"], **extra_kw)
    calls = _install_compute_spy(monkeypatch)
    ncr.to_netcdf(
        dask_ds,
        stream_path,
        format=fmt,
        unlimited_dims=["time"],
        max_mem_bytes=16 * 1024,
        **extra_kw,
    )
    assert len(calls) >= 4
    assert all(sh != shape for sh, _nb in calls)

    with netCDF4.Dataset(mono_path, "r") as nc_ref, netCDF4.Dataset(stream_path, "r") as nc_got:
        assert nc_got.data_model == nc_ref.data_model
        assert nc_got.dimensions["time"].isunlimited()
        np.testing.assert_allclose(nc_got.variables["pr"][:], nc_ref.variables["pr"][:])
        np.testing.assert_allclose(nc_got.variables["time"][:], nc_ref.variables["time"][:])


def test_streaming_chunked_iterable_and_incremental_append_modes(
    tmp_path: pathlib.Path,
) -> None:
    shape = (12, 8, 10)
    full = np.arange(int(np.prod(shape)), dtype=np.float64).reshape(shape)
    yielded = 0

    def slab_gen() -> Any:
        nonlocal yielded
        for start in range(0, shape[0], 4):
            yielded += 1
            yield full[start : start + 4]

    iter_path = tmp_path / "iterable.nc"
    ncr.to_netcdf(
        {"dims": {"t": shape[0], "y": shape[1], "x": shape[2]}, "vars": {"v": (("t", "y", "x"), slab_gen())}},
        iter_path,
        format="NETCDF4",
        unlimited_dims=["t"],
        max_mem_bytes=1024,
    )
    assert yielded == 3
    with netCDF4.Dataset(iter_path, "r") as nc:
        np.testing.assert_array_equal(nc.variables["v"][:], full)

    # Incremental append_dim and region updates with Dask arrays.
    extra = np.arange(6 * 8 * 10, dtype=np.float64).reshape(6, 8, 10) + 1000.0
    ncr.to_netcdf(
        {
            "dims": {"t": 6, "y": 8, "x": 10},
            "vars": {"v": (("t", "y", "x"), da.from_array(extra, chunks=(2, 8, 10)))},
        },
        iter_path,
        mode="a",
        append_dim="t",
        max_mem_bytes=1024,
    )
    patch = np.full((4, 8, 10), -5.5, dtype=np.float64)
    ncr.to_netcdf(
        {
            "dims": {"t": 4, "y": 8, "x": 10},
            "vars": {"v": (("t", "y", "x"), da.from_array(patch, chunks=(2, 8, 10)))},
        },
        iter_path,
        mode="a",
        region={"t": slice(2, 6)},
        max_mem_bytes=1024,
    )
    expected = np.concatenate([full, extra], axis=0)
    expected[2:6] = patch
    with netCDF4.Dataset(iter_path, "r") as nc:
        np.testing.assert_array_equal(nc.variables["v"][:], expected)

    # Mixed Dask + variable-length string variable in NETCDF4.
    mixed_path = tmp_path / "mixed_str.nc"
    labels = np.array(["alpha", "beta", "gamma", "delta"], dtype=object)
    mixed_ds = xr.Dataset(
        {
            "temp": (("t", "s"), da.from_array(np.arange(32, dtype=np.float32).reshape(8, 4), chunks=(2, 4))),
            "station": ("s", labels),
        }
    )
    ncr.to_netcdf(mixed_ds, mixed_path, max_mem_bytes=64)
    with netCDF4.Dataset(mixed_path, "r") as nc:
        assert list(nc.variables["station"][:]) == ["alpha", "beta", "gamma", "delta"]
        np.testing.assert_array_equal(nc.variables["temp"][:], np.arange(32, dtype=np.float32).reshape(8, 4))


def test_streaming_datatree_dask_write_and_append(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    times = np.array(
        ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-06"],
        dtype="datetime64[ns]",
    )
    temp_vals = np.linspace(275.0, 295.0, 6 * 8 * 8, dtype=np.float64).reshape(6, 8, 8)
    temp_vals[2, 1, 3] = np.nan
    q_vals = (np.arange(6 * 8 * 8, dtype=np.float32).reshape(6, 8, 8) + np.float32(1.0)) * np.float32(0.1)

    dt_mono = xr.DataTree.from_dict(
        {
            "/": xr.Dataset(
                coords={
                    "time": times,
                    "y": np.arange(8, dtype=np.float64),
                    "x": np.arange(8, dtype=np.float64),
                },
                attrs={"title": "dt-stream"},
            ),
            "/obs": xr.Dataset(
                data_vars={"temp": (("time", "y", "x"), temp_vals), "q": (("time", "y", "x"), q_vals)},
                attrs={"sensor": "ir"},
            ),
            "/empty_grp": xr.Dataset(attrs={"note": "empty"}),
        }
    )
    dt_dask = xr.DataTree.from_dict(
        {
            "/": xr.Dataset(
                coords={
                    "time": da.from_array(times, chunks=(2,)),
                    "y": np.arange(8, dtype=np.float64),
                    "x": np.arange(8, dtype=np.float64),
                },
                attrs={"title": "dt-stream"},
            ),
            "/obs": xr.Dataset(
                data_vars={
                    "temp": (("time", "y", "x"), da.from_array(temp_vals, chunks=(2, 8, 8))),
                    "q": (("time", "y", "x"), da.from_array(q_vals, chunks=(2, 8, 8))),
                },
                attrs={"sensor": "ir"},
            ),
            "/empty_grp": xr.Dataset(attrs={"note": "empty"}),
        }
    )
    enc: dict[str, Any] = {
        "/": {"time": {"units": "days since 2024-01-01", "calendar": "proleptic_gregorian"}},
        "/obs": {
            "temp": {
                "dtype": "int16",
                "scale_factor": 0.01,
                "add_offset": 280.0,
                "_FillValue": -9999,
                "chunksizes": (2, 4, 4),
                "zlib": True,
                "complevel": 2,
            },
            "q": {
                "chunksizes": (2, 4, 4),
                "quantize_mode": "bitgroom",
                "significant_digits": 3,
                "byte_order": "big",
            },
        },
    }
    mono_path = tmp_path / "dt_mono.nc"
    stream_path = tmp_path / "dt_stream.nc"
    datatree_to_netcdf(dt_mono, mono_path, encoding=enc, unlimited_dims=["time"])

    calls = _install_compute_spy(monkeypatch)
    datatree_to_netcdf(dt_dask, stream_path, encoding=enc, unlimited_dims=["time"], max_mem_bytes=512)
    assert len(calls) >= 6
    assert all(sh != (6, 8, 8) for sh, _nb in calls)

    with netCDF4.Dataset(mono_path, "r") as nc_ref, netCDF4.Dataset(stream_path, "r") as nc_got:
        assert nc_got.title == "dt-stream"
        assert nc_got.groups["empty_grp"].note == "empty"
        assert nc_got.dimensions["time"].isunlimited()
        for vname in ("temp", "q"):
            v_ref = nc_ref.groups["obs"].variables[vname]
            v_got = nc_got.groups["obs"].variables[vname]
            v_ref.set_auto_maskandscale(False)
            v_got.set_auto_maskandscale(False)
            np.testing.assert_array_equal(v_got[:], v_ref[:])
        np.testing.assert_array_equal(nc_got.variables["time"][:], nc_ref.variables["time"][:])

    # Append mode with Dask variable.
    extra_dt = xr.DataTree.from_dict(
        {
            "/": xr.Dataset(
                {
                    "extra": (
                        ("z", "w"),
                        da.from_array(np.arange(24, dtype=np.float32).reshape(6, 4), chunks=(2, 4)),
                    )
                }
            )
        }
    )
    datatree_to_netcdf(extra_dt, stream_path, mode="a", group="/appended", max_mem_bytes=64)
    with netCDF4.Dataset(stream_path, "r") as nc_got:
        np.testing.assert_array_equal(
            nc_got.groups["appended"].variables["extra"][:],
            np.arange(24, dtype=np.float32).reshape(6, 4),
        )


def test_xarray_writable_store_adapter_dask_streaming(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from xarray.backends.common import ArrayWriter
    from xarray.backends.writers import dump_to_store

    out_path = tmp_path / "writable_store.nc"
    shape = (12, 8, 8)
    raw = np.linspace(270.0, 290.0, int(np.prod(shape)), dtype=np.float64).reshape(shape)
    raw[1, 2, 3] = np.nan
    ds = xr.Dataset(
        data_vars={
            "temp": (
                ("time", "y", "x"),
                da.from_array(raw, chunks=(4, 8, 8)),
                {"units": "K"},
            )
        },
        coords={
            "time": np.arange(shape[0], dtype=np.int32),
            "y": np.arange(shape[1], dtype=np.float64),
            "x": np.arange(shape[2], dtype=np.float64),
        },
        attrs={"source": "writable-store"},
    )
    enc = {
        "temp": {
            "dtype": "int16",
            "scale_factor": 0.01,
            "add_offset": 280.0,
            "_FillValue": -32767,
            "chunksizes": (4, 8, 8),
            "zlib": True,
            "complevel": 2,
        }
    }

    from netcdfrust.xarray_plugin import _NetcdfRustWritableArray

    write_calls: list[tuple[tuple[int, ...], int]] = []
    orig_setitem = _NetcdfRustWritableArray.__setitem__

    def _spy_setitem(self: Any, key: Any, value: Any) -> None:
        arr_v = np.asarray(value)
        write_calls.append((tuple(int(s) for s in arr_v.shape), int(arr_v.nbytes)))
        return orig_setitem(self, key, value)

    monkeypatch.setattr(_NetcdfRustWritableArray, "__setitem__", _spy_setitem)

    store = open_writable_store(out_path, mode="w", format="NETCDF4")
    assert isinstance(store, NetcdfRustWritableDataStore)
    writer = ArrayWriter(lock=store._state.lock)
    try:
        dump_to_store(ds, store, writer=writer, encoding=enc, unlimited_dims=["time"])
        child = store.get_child_store("sub")
        sub_ds = xr.Dataset({"val": ("k", da.from_array(np.arange(6, dtype=np.float32), chunks=(3,)))})
        dump_to_store(sub_ds, child, writer=writer)
        writer.sync(compute=True)
    finally:
        store.close()

    # 3 chunks of temp (4, 8, 8) + 2 chunks of val (3,) + 3 in-memory coords
    assert len(write_calls) >= 8
    assert all(sh != shape for sh, _nb in write_calls)

    with netCDF4.Dataset(out_path, "r") as nc:
        assert nc.source == "writable-store"
        assert nc.dimensions["time"].isunlimited()
        np.testing.assert_allclose(nc.variables["temp"][:], raw, atol=0.02)
        np.testing.assert_array_equal(nc.groups["sub"].variables["val"][:], np.arange(6, dtype=np.float32))
    with xr.open_dataset(out_path, engine="netcdf-rust") as got:
        np.testing.assert_allclose(got["temp"].values, raw, atol=0.02)


def test_datatree_dask_bytes_stream_and_append_packing(tmp_path: pathlib.Path) -> None:
    import io

    arr = np.linspace(260.0, 310.0, 48, dtype=np.float64).reshape(6, 8)
    dt_dask = xr.DataTree.from_dict(
        {
            "/": xr.Dataset({"time": np.arange(6, dtype=np.int32)}),
            "/obs": xr.Dataset({"temp": (("time", "x"), da.from_array(arr, chunks=(2, 8)))}),
        }
    )
    enc = {
        "/obs": {
            "temp": {
                "dtype": "int16",
                "scale_factor": 0.01,
                "add_offset": 280.0,
                "_FillValue": -32767,
            }
        }
    }
    raw_bytes = datatree_to_netcdf(dt_dask, path=None, encoding=enc)
    assert isinstance(raw_bytes, bytes) and len(raw_bytes) > 0
    mem_path = tmp_path / "from_bytes.nc"
    mem_path.write_bytes(raw_bytes)
    with netCDF4.Dataset(mem_path, "r") as nc:
        np.testing.assert_allclose(nc.groups["obs"].variables["temp"][:], arr, atol=0.02)

    bio = io.BytesIO()
    res_bio = datatree_to_netcdf(dt_dask, path=bio, encoding=enc)
    assert res_bio is None and len(bio.getvalue()) > 0
    bio_path = tmp_path / "from_bio.nc"
    bio_path.write_bytes(bio.getvalue())
    with netCDF4.Dataset(bio_path, "r") as nc:
        np.testing.assert_allclose(nc.groups["obs"].variables["temp"][:], arr, atol=0.02)

    # Append mode with packed Dask variable must not double-pack.
    app_path = tmp_path / "append_pack.nc"
    base_dt = xr.DataTree.from_dict({"/": xr.Dataset({"time": np.arange(6, dtype=np.int32)})})
    datatree_to_netcdf(base_dt, app_path)
    extra_dt = xr.DataTree.from_dict(
        {"/": xr.Dataset({"temp": (("time", "x"), da.from_array(arr, chunks=(2, 8)))})}
    )
    datatree_to_netcdf(
        extra_dt,
        app_path,
        mode="a",
        group="/extra",
        encoding={"/extra": enc["/obs"]},
        max_mem_bytes=64,
    )
    with netCDF4.Dataset(app_path, "r") as nc:
        np.testing.assert_allclose(nc.groups["extra"].variables["temp"][:], arr, atol=0.02)


def test_dask_object_strings_cftime_and_unicode_iterable(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cftime = pytest.importorskip("cftime")

    obj_strs = np.array([["alpha", "beta"], ["gamma", "delta"], ["eps", "zeta"]], dtype=object)
    times = np.array(
        [cftime.DatetimeNoLeap(2000, 1, 1 + i) for i in range(6)],
        dtype=object,
    )
    ds = xr.Dataset(
        data_vars={
            "labels": (("t", "c"), da.from_array(obj_strs, chunks=(1, 2))),
        },
        coords={"time": ("time", da.from_array(times, chunks=2))},
    )
    calls = _install_compute_spy(monkeypatch)
    out_nc = tmp_path / "obj_cftime.nc"
    ncr.to_netcdf(ds, out_nc, format="NETCDF4", max_mem_bytes=64)
    assert all(sh != (3, 2) for sh, _nb in calls)
    with netCDF4.Dataset(out_nc, "r") as nc:
        assert nc.variables["labels"].dtype is str
        assert list(nc.variables["labels"][:].ravel()) == list(obj_strs.ravel())
        assert " since " in nc.variables["time"].units.lower()
    with xr.open_dataset(out_nc, engine="netcdf-rust") as got:
        assert len(got["time"]) == 6

    # cftime Dask coordinate without units into NETCDF4_CLASSIC
    ds_classic = xr.Dataset(
        data_vars={"v": ("time", da.from_array(np.arange(6, dtype=np.float32), chunks=2))},
        coords={"time": ("time", da.from_array(times, chunks=2))},
    )
    classic_nc = tmp_path / "cftime_classic.nc"
    ncr.to_netcdf(ds_classic, classic_nc, format="NETCDF4_CLASSIC", max_mem_bytes=32)
    with netCDF4.Dataset(classic_nc, "r") as nc:
        assert nc.data_model == "NETCDF4_CLASSIC"
        assert nc.variables["time"].dtype != np.dtype("int64")

    # Single-pass chunked iterable of Unicode strings must preserve slab 0.
    def _str_gen() -> Any:
        yield np.array(["s0_a", "s0_b"], dtype="U8")
        yield np.array(["s1_c", "s1_d"], dtype="U8")

    gen_nc = tmp_path / "unicode_iter.nc"
    ncr.to_netcdf({"u": (("k",), _str_gen())}, gen_nc, format="NETCDF4", unlimited_dims=["k"])
    with netCDF4.Dataset(gen_nc, "r") as nc:
        assert list(nc.variables["u"][:]) == ["s0_a", "s0_b", "s1_c", "s1_d"]


def test_streaming_append_fixed_bytes_and_strings(tmp_path: pathlib.Path) -> None:
    out_nc = tmp_path / "append_str.nc"
    init_ds = xr.Dataset(
        data_vars={
            "code": (("t",), da.from_array(np.array([b"AA", b"BB"], dtype="S2"), chunks=1)),
            "note": (("t",), da.from_array(np.array(["n0", "n1"], dtype=object), chunks=1)),
        },
        coords={"t": ("t", np.array([0, 1], dtype=np.int32))},
    )
    ncr.to_netcdf(init_ds, out_nc, format="NETCDF4", unlimited_dims=["t"])

    ext_ds = xr.Dataset(
        data_vars={
            "code": (("t",), da.from_array(np.array([b"CC", b"DD", b"EE"], dtype="S2"), chunks=2)),
            "note": (("t",), da.from_array(np.array(["n2", "n3", "n4"], dtype=object), chunks=2)),
        },
        coords={"t": ("t", np.array([2, 3, 4], dtype=np.int32))},
    )
    ncr.to_netcdf(ext_ds, out_nc, mode="a", append_dim="t", max_mem_bytes=16)
    with netCDF4.Dataset(out_nc, "r") as nc:
        assert len(nc.dimensions["t"]) == 5
        assert [b"".join(row) for row in nc.variables["code"][:]] == [b"AA", b"BB", b"CC", b"DD", b"EE"]
        assert list(nc.variables["note"][:]) == ["n0", "n1", "n2", "n3", "n4"]


def test_chunked_array_like_auto_pack(tmp_path: pathlib.Path) -> None:
    class _ChunkedArrayLike:
        def __init__(self, arr: np.ndarray, chunks: tuple[tuple[int, ...], ...]) -> None:
            self._arr = arr
            self.shape = arr.shape
            self.dtype = arr.dtype
            self.ndim = arr.ndim
            self.chunks = chunks

        def __getitem__(self, item: Any) -> np.ndarray:
            return self._arr[item]

    raw = np.linspace(100.0, 200.0, 40, dtype=np.float64).reshape(8, 5)
    raw[2, 3] = np.nan
    chunked = _ChunkedArrayLike(raw, ((2, 2, 2, 2), (5,)))
    out_nc = tmp_path / "chunked_autopack.nc"
    ncr.to_netcdf(
        {"v": (("t", "x"), chunked)},
        out_nc,
        encoding={"v": {"dtype": "int16", "auto_pack": True}},
        max_mem_bytes=160,
    )
    with netCDF4.Dataset(out_nc, "r") as nc:
        v = nc.variables["v"]
        assert float(v.scale_factor) != 1.0
        assert float(v.add_offset) != 0.0
        np.testing.assert_allclose(v[:], raw, atol=0.01)


def test_nc_editor_slab_bitgroom_quantization_parity(tmp_path: pathlib.Path) -> None:
    from xarray.backends.common import ArrayWriter
    from xarray.backends.writers import dump_to_store

    rng = np.random.default_rng(7)
    arr = rng.normal(loc=285.0, scale=12.0, size=(6, 7)).astype(np.float64)
    labels = np.array(["r0", "r1", "r2", "r3", "r4", "r5"], dtype=object)

    ds_mono = xr.Dataset(
        {"fld": (("t", "x"), arr), "lbl": (("t",), labels)},
        coords={"t": np.arange(6, dtype=np.int32)},
    )
    enc = {"fld": {"significant_digits": 3, "quantize_mode": "bitgroom", "chunksizes": (2, 7)}}
    mono_nc = tmp_path / "bg_mono.nc"
    ncr.to_netcdf(ds_mono, mono_nc, format="NETCDF4", encoding=enc, unlimited_dims=["t"])

    # 1) Mixed Dask + NC_STRING via Nc4Editor path
    ds_dask = xr.Dataset(
        {
            "fld": (("t", "x"), da.from_array(arr, chunks=(2, 7))),
            "lbl": (("t",), da.from_array(labels, chunks=2)),
        },
        coords={"t": np.arange(6, dtype=np.int32)},
    )
    mixed_nc = tmp_path / "bg_mixed.nc"
    ncr.to_netcdf(ds_dask, mixed_nc, format="NETCDF4", encoding=enc, unlimited_dims=["t"], max_mem_bytes=128)

    # 2) NetcdfRustWritableDataStore slab path
    store_nc = tmp_path / "bg_store.nc"
    store = open_writable_store(store_nc, mode="w", format="NETCDF4")
    writer = ArrayWriter(lock=store._state.lock)
    try:
        dump_to_store(ds_dask, store, writer=writer, encoding=enc, unlimited_dims=["t"])
        writer.sync(compute=True)
    finally:
        store.close()

    # 3) mode="a" append_dim + region update on BitGroom variable
    app_nc = tmp_path / "bg_append.nc"
    ds_part = ds_dask.isel(t=slice(0, 4))
    ncr.to_netcdf(ds_part, app_nc, format="NETCDF4", encoding=enc, unlimited_dims=["t"], max_mem_bytes=128)
    ncr.to_netcdf(ds_dask.isel(t=slice(4, 6)), app_nc, mode="a", append_dim="t", max_mem_bytes=128)

    with (
        netCDF4.Dataset(mono_nc, "r") as nc_ref,
        netCDF4.Dataset(mixed_nc, "r") as nc_mix,
        netCDF4.Dataset(store_nc, "r") as nc_st,
        netCDF4.Dataset(app_nc, "r") as nc_app,
    ):
        ref_vals = nc_ref.variables["fld"][:]
        np.testing.assert_array_equal(nc_mix.variables["fld"][:], ref_vals)
        np.testing.assert_array_equal(nc_st.variables["fld"][:], ref_vals)
        np.testing.assert_array_equal(nc_app.variables["fld"][:], ref_vals)

    # Region update must match exact BitGroom parity at target origin
    ncr.to_netcdf(
        xr.Dataset({"fld": (("t", "x"), da.from_array(arr[2:4], chunks=(1, 7)))}),
        app_nc,
        mode="a",
        region={"t": slice(2, 4)},
        max_mem_bytes=64,
    )
    with netCDF4.Dataset(app_nc, "r") as nc_app, netCDF4.Dataset(mono_nc, "r") as nc_ref:
        np.testing.assert_array_equal(nc_app.variables["fld"][:], nc_ref.variables["fld"][:])


def test_writable_store_fixed_bytes_and_classic_strings(tmp_path: pathlib.Path) -> None:
    from xarray.backends.common import ArrayWriter
    from xarray.backends.writers import dump_to_store

    fixed_arr = np.array([b"AA1", b"BB2", b"CC3", b"DD4"], dtype="S3")
    ds_s3 = xr.Dataset(
        {"code": (("k",), da.from_array(fixed_arr, chunks=2))},
        coords={"k": np.arange(4, dtype=np.int32)},
    )
    nc4_path = tmp_path / "store_fixed_nc4.nc"
    store = open_writable_store(nc4_path, mode="w", format="NETCDF4")
    writer = ArrayWriter(lock=store._state.lock)
    try:
        dump_to_store(ds_s3, store, writer=writer)
        writer.sync(compute=True)
    finally:
        store.close()
    with netCDF4.Dataset(nc4_path, "r") as nc:
        assert nc.variables["code"].dtype == np.dtype("S1")
        assert [b"".join(r) for r in nc.variables["code"][:]] == [b"AA1", b"BB2", b"CC3", b"DD4"]

    ds_u = xr.Dataset(
        {"tag": (("k",), np.array(["u0", "u1"], dtype="U4"))},
        coords={"k": np.arange(2, dtype=np.int32)},
    )
    classic_path = tmp_path / "store_classic.nc"
    store_c = open_writable_store(classic_path, mode="w", format="NETCDF4_CLASSIC")
    writer_c = ArrayWriter(lock=store_c._state.lock)
    try:
        dump_to_store(ds_u, store_c, writer=writer_c)
        writer_c.sync(compute=True)
    finally:
        store_c.close()
    with netCDF4.Dataset(classic_path, "r") as nc:
        assert nc.data_model == "NETCDF4_CLASSIC"
        assert nc.variables["tag"].dtype == np.dtype("S1")

    store_bad = open_writable_store(tmp_path / "store_bad.nc", mode="w", format="NETCDF4_CLASSIC")
    try:
        with pytest.raises(ValueError, match="incompatible with format='NETCDF4_CLASSIC'"):
            store_bad.prepare_variable(
                "tag",
                xr.Variable(("k",), np.array(["u0", "u1"], dtype="U4"), {}, {"dtype": "string"}),
            )
    finally:
        store_bad.close()


def test_uncompressed_fixed_dim_streaming_editor_stays_chunked_and_matches_monolithic(
    tmp_path: pathlib.Path,
) -> None:
    import math

    rng = np.random.default_rng(17)
    arr = rng.standard_normal((256, 256)).astype(np.float64)
    arr[0, 0] = np.nan
    arr[129, 73] = np.nan
    labels = np.array(["alpha", "beta"], dtype=object)

    ds_mono = xr.Dataset(
        {
            "field": (("y", "x"), arr),
            "label": (("s",), labels),
        }
    )
    ds_stream = xr.Dataset(
        {
            "field": (("y", "x"), da.from_array(arr, chunks=(32, 256))),
            "label": (("s",), labels),
        }
    )
    max_mem = 128 * 1024

    mono_path = tmp_path / "mono_uncompressed.nc"
    ncr.to_netcdf(ds_mono, mono_path, format="NETCDF4")
    with netCDF4.Dataset(mono_path, "r") as nc_ref:
        nc_ref.set_auto_mask(False)
        ref_field = np.asarray(nc_ref.variables["field"][:], dtype=np.float64)
        ref_labels = list(nc_ref.variables["label"][:])

    # 1. Mixed vlen-string + uncompressed fixed-dim streaming Dask write.
    mixed_path = tmp_path / "mixed_uncompressed.nc"
    ncr.to_netcdf(ds_stream, mixed_path, format="NETCDF4", max_mem_bytes=max_mem)

    # 2. Append-mode new uncompressed fixed-dim streaming Dask variable.
    append_path = tmp_path / "append_uncompressed.nc"
    ncr.to_netcdf(
        xr.Dataset({"label": (("s",), labels)}),
        append_path,
        format="NETCDF4",
    )
    ncr.to_netcdf(
        xr.Dataset({"field": (("y", "x"), da.from_array(arr, chunks=(32, 256)))}),
        append_path,
        mode="a",
        format="NETCDF4",
        max_mem_bytes=max_mem,
    )

    # 3. Mixed DataTree (vlen-string + uncompressed fixed-dim streaming Dask variable).
    dt_path = tmp_path / "datatree_uncompressed.nc"
    dt = xr.DataTree(dataset=ds_stream)
    datatree_to_netcdf(dt, dt_path, format="NETCDF4", max_mem_bytes=max_mem)

    for path in (mixed_path, append_path, dt_path):
        with ncr.open(path) as handle:
            cs = handle["field"].chunk_shape
            assert cs is not None, f"expected chunked storage in {path.name}"
            assert math.prod(cs) * arr.itemsize <= max_mem
            assert math.prod(cs) < arr.size
        with netCDF4.Dataset(path, "r") as nc:
            nc.set_auto_mask(False)
            assert nc.variables["field"].chunking() != "contiguous"
            got_field = np.asarray(nc.variables["field"][:], dtype=np.float64)
            assert np.array_equal(got_field, ref_field, equal_nan=True)
            assert list(nc.variables["label"][:]) == ref_labels

    # Default auto-chunking with max_mem_bytes=None still avoids contiguous eager allocation.
    default_path = tmp_path / "mixed_uncompressed_default_chunk.nc"
    ncr.to_netcdf(ds_stream, default_path, format="NETCDF4")
    with ncr.open(default_path) as handle:
        assert handle["field"].chunk_shape is not None
    with netCDF4.Dataset(default_path, "r") as nc:
        nc.set_auto_mask(False)
        assert nc.variables["field"].chunking() != "contiguous"
        got_default = np.asarray(nc.variables["field"][:], dtype=np.float64)
        assert np.array_equal(got_default, ref_field, equal_nan=True)


def test_explicit_contiguous_preserved_on_nc4_editor_callers(tmp_path: pathlib.Path) -> None:
    import netcdfrust.compat as nc_compat
    from xarray.backends.common import ArrayWriter
    from xarray.backends.writers import dump_to_store

    arr = np.arange(16 * 16, dtype=np.float64).reshape(16, 16)
    labels = np.array(["a", "b"], dtype=object)

    # 1. Streaming write with explicit contiguous=True keeps contiguous layout.
    stream_contig = tmp_path / "stream_contig.nc"
    ds_stream = xr.Dataset(
        {
            "field": (("y", "x"), da.from_array(arr, chunks=(8, 16))),
            "label": (("s",), labels),
        }
    )
    ncr.to_netcdf(
        ds_stream,
        stream_contig,
        format="NETCDF4",
        encoding={"field": {"contiguous": True}},
        max_mem_bytes=1024,
    )
    with netCDF4.Dataset(stream_contig, "r") as nc:
        assert nc.variables["field"].chunking() == "contiguous"
        np.testing.assert_array_equal(nc.variables["field"][:], arr)

    # 2. Writable store prepare_variable with contiguous=True keeps contiguous layout.
    store_contig = tmp_path / "store_contig.nc"
    store = open_writable_store(store_contig, mode="w", format="NETCDF4")
    writer = ArrayWriter(lock=store._state.lock)
    try:
        dump_to_store(
            xr.Dataset({"field": (("y", "x"), da.from_array(arr, chunks=(8, 16)))}),
            store,
            writer=writer,
            encoding={"field": {"contiguous": True}},
        )
        writer.sync(compute=True)
    finally:
        store.close()
    with netCDF4.Dataset(store_contig, "r") as nc:
        assert nc.variables["field"].chunking() == "contiguous"
        np.testing.assert_array_equal(nc.variables["field"][:], arr)

    # 3. compat.Dataset with contiguous=True and NC_STRING _FillValue keeps contiguous layout.
    compat_contig = tmp_path / "compat_contig_str.nc"
    with nc_compat.Dataset(compat_contig, "w", format="NETCDF4") as root:
        root.createDimension("s", 3)
        sv = root.createVariable("name", str, ("s",), contiguous=True, fill_value="missing")
        sv[:] = np.array(["x", "y", "z"], dtype=object)
    with netCDF4.Dataset(compat_contig, "r") as nc:
        assert nc.variables["name"].chunking() == "contiguous"
        assert list(nc.variables["name"][:]) == ["x", "y", "z"]
