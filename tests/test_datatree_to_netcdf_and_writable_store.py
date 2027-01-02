"""Tests for DataTree dispatch in to_netcdf, datatree_to_netcdf parity, and NetcdfRustWritableDataStore."""

from __future__ import annotations

import io
import pathlib
import re
from typing import Any

import dask.array as da
import netCDF4
import numpy as np
import pytest
import xarray as xr
from dask.delayed import Delayed
from xarray.backends.writers import ArrayWriter, dump_to_store

import netcdfrust
import netcdfx
from netcdfrust import datatree_to_netcdf, open_datatree, to_netcdf
from netcdfrust.mfdatatree import datatree_to_netcdf as mf_datatree_to_netcdf
from netcdfrust.write import _iter_dataset_sources
from netcdfrust.xarray_plugin import NetcdfRustWritableDataStore, open_writable_store


def _make_sample_datatree() -> xr.DataTree:
    root_ds = xr.Dataset(
        {"surface_temp": (("time", "x"), np.arange(12, dtype=np.float32).reshape(3, 4))},
        coords={
            "time": np.arange(3, dtype=np.int32),
            "x": np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64),
        },
        attrs={"title": "root-tree", "version": 1},
    )
    child_ds = xr.Dataset(
        {"pressure": (("time", "x"), np.linspace(1000.0, 1011.0, 12, dtype=np.float64).reshape(3, 4))},
        attrs={"sensor": "barometer"},
    )
    grandchild_ds = xr.Dataset(
        {"humidity": (("x",), np.array([0.4, 0.5, 0.6, 0.7], dtype=np.float32))},
        attrs={"calibrated": 1},
    )
    empty_ds = xr.Dataset(attrs={"note": "empty-group"})
    return xr.DataTree.from_dict(
        {
            "/": root_ds,
            "/obs": child_ds,
            "/obs/nested": grandchild_ds,
            "/empty": empty_ds,
        }
    )


def test_top_level_datatree_to_netcdf_export() -> None:
    assert "datatree_to_netcdf" in netcdfrust.__all__
    assert "datatree_to_netcdf" in netcdfx.__all__
    assert datatree_to_netcdf is mf_datatree_to_netcdf
    assert netcdfx.datatree_to_netcdf is mf_datatree_to_netcdf


def test_to_netcdf_dispatches_datatree_roundtrip_and_modes(tmp_path: pathlib.Path) -> None:
    dt = _make_sample_datatree()
    out_path = tmp_path / "tree_roundtrip.nc"

    ret = to_netcdf(dt, out_path, unlimited_dims={"/": ["time"]})
    assert ret == str(out_path)

    with open_datatree(out_path) as got:
        xr.testing.assert_identical(got, dt)

    with netCDF4.Dataset(out_path, "r") as nc:
        assert nc.dimensions["time"].isunlimited()
        assert nc.getncattr("title") == "root-tree"
        assert set(nc.groups.keys()) == {"obs", "empty"}
        assert set(nc.groups["obs"].groups.keys()) == {"nested"}
        assert nc.groups["obs"].getncattr("sensor") == "barometer"
        assert nc.groups["empty"].getncattr("note") == "empty-group"

    with pytest.raises(FileExistsError):
        to_netcdf(dt, out_path, mode="x")

    extra_dt = xr.DataTree.from_dict(
        {
            "/": xr.Dataset({"wind": ("x", np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))}),
            "/detail": xr.Dataset({"gust": ("x", np.array([2.0, 3.0, 4.0, 5.0], dtype=np.float32))}),
        }
    )
    to_netcdf(extra_dt, out_path, mode="a", group="/extra")
    with netCDF4.Dataset(out_path, "r") as nc:
        assert "extra" in nc.groups
        np.testing.assert_allclose(nc.groups["extra"].variables["wind"][:], [1.0, 2.0, 3.0, 4.0])
        np.testing.assert_allclose(
            nc.groups["extra"].groups["detail"].variables["gust"][:], [2.0, 3.0, 4.0, 5.0]
        )

    raw_bytes = to_netcdf(dt, None)
    assert isinstance(raw_bytes, bytes) and len(raw_bytes) > 0
    bytes_path = tmp_path / "from_bytes.nc"
    bytes_path.write_bytes(raw_bytes)
    with open_datatree(bytes_path) as got_bytes:
        xr.testing.assert_identical(got_bytes, dt)

    bio = io.BytesIO()
    assert to_netcdf(dt, bio) is None
    assert len(bio.getvalue()) > 0
    bio_path = tmp_path / "from_bio.nc"
    bio_path.write_bytes(bio.getvalue())
    with open_datatree(bio_path) as got_bio:
        xr.testing.assert_identical(got_bio, dt)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mode": "a", "append_dim": "time"},
        {"mode": "a", "region": {"time": slice(0, 1)}},
        {"cloud_optimized": True},
        {"file_space_page_size": 4096},
        {"profile": "archival_nc4_classic"},
        {"verify_on_close": True},
    ],
)
def test_to_netcdf_rejects_flat_only_args_for_datatree(
    tmp_path: pathlib.Path,
    kwargs: dict[str, Any],
) -> None:
    dt = _make_sample_datatree()
    with pytest.raises(ValueError, match="flat-only argument"):
        to_netcdf(dt, tmp_path / "bad.nc", **kwargs)


def test_to_netcdf_rejects_write_inherited_coords_for_flat_dataset(tmp_path: pathlib.Path) -> None:
    ds = xr.Dataset({"a": ("x", np.arange(3, dtype=np.float32))})
    with pytest.raises(ValueError, match="write_inherited_coords"):
        to_netcdf(ds, tmp_path / "flat.nc", write_inherited_coords=True)


def test_iter_dataset_sources_rejects_datatree() -> None:
    dt = _make_sample_datatree()
    with pytest.raises(TypeError, match="DataTree"):
        _iter_dataset_sources(dt)


def test_datatree_compute_false_returns_delayed_and_defers_write(tmp_path: pathlib.Path) -> None:
    dt = xr.DataTree.from_dict(
        {
            "/": xr.Dataset(
                {
                    "a": (
                        ("t", "x"),
                        da.from_array(np.arange(12, dtype=np.float32).reshape(3, 4), chunks=(2, 4)),
                    )
                },
                coords={"t": np.arange(3, dtype=np.int32), "x": np.arange(4, dtype=np.int32)},
            ),
            "/sub": xr.Dataset(
                {"b": (("t", "x"), da.from_array(np.ones((3, 4), dtype=np.float64), chunks=(2, 4)))}
            ),
        }
    )

    p1 = tmp_path / "delayed_direct.nc"
    task1 = datatree_to_netcdf(dt, p1, compute=False, max_mem_bytes=256)
    assert isinstance(task1, Delayed)
    assert not p1.exists()
    res1 = task1.compute()
    assert res1 == str(p1)
    assert p1.exists()
    with open_datatree(p1) as got1:
        xr.testing.assert_identical(got1, dt.compute())

    p2 = tmp_path / "delayed_to_netcdf.nc"
    task2 = to_netcdf(dt, p2, compute=False, max_mem_bytes=256)
    assert isinstance(task2, Delayed)
    assert not p2.exists()
    res2 = task2.compute()
    assert res2 == str(p2)
    assert p2.exists()
    with open_datatree(p2) as got2:
        xr.testing.assert_identical(got2, dt.compute())


def test_datatree_write_inherited_coords_write_and_append_modes(tmp_path: pathlib.Path) -> None:
    dt = _make_sample_datatree()

    # Default write_inherited_coords=False does not duplicate inherited coords in child groups.
    no_inherit_path = tmp_path / "no_inherit.nc"
    datatree_to_netcdf(dt, no_inherit_path, write_inherited_coords=False)
    with netCDF4.Dataset(no_inherit_path, "r") as nc:
        assert "time" in nc.variables and "x" in nc.variables
        assert "time" not in nc.groups["obs"].variables
        assert "x" not in nc.groups["obs"].variables
        assert "x" not in nc.groups["obs"].groups["nested"].variables

    # write_inherited_coords=True via to_netcdf writes inherited coords into descendant groups.
    inherit_path = tmp_path / "inherit_write.nc"
    to_netcdf(dt, inherit_path, write_inherited_coords=True)
    with netCDF4.Dataset(inherit_path, "r") as nc:
        assert "time" in nc.groups["obs"].variables
        assert "x" in nc.groups["obs"].variables
        np.testing.assert_array_equal(nc.groups["obs"].variables["time"][:], [0, 1, 2])
        np.testing.assert_array_equal(nc.groups["obs"].variables["x"][:], [10.0, 20.0, 30.0, 40.0])
        assert "x" in nc.groups["obs"].groups["nested"].variables
        np.testing.assert_array_equal(
            nc.groups["obs"].groups["nested"].variables["x"][:], [10.0, 20.0, 30.0, 40.0]
        )
    with open_datatree(inherit_path) as got:
        xr.testing.assert_identical(got, dt)

    # Append mode with write_inherited_coords=True vs False.
    base_dt = xr.DataTree.from_dict({"/": xr.Dataset(attrs={"base": "ok"})})
    app_inherit_path = tmp_path / "append_inherit.nc"
    datatree_to_netcdf(base_dt, app_inherit_path)
    to_netcdf(dt, app_inherit_path, mode="a", group="/appended", write_inherited_coords=True)
    with netCDF4.Dataset(app_inherit_path, "r") as nc:
        app_obs = nc.groups["appended"].groups["obs"]
        assert "time" in app_obs.variables
        assert "x" in app_obs.variables
        np.testing.assert_array_equal(app_obs.variables["x"][:], [10.0, 20.0, 30.0, 40.0])
        assert "x" in app_obs.groups["nested"].variables

    app_no_inherit_path = tmp_path / "append_no_inherit.nc"
    datatree_to_netcdf(base_dt, app_no_inherit_path)
    datatree_to_netcdf(dt, app_no_inherit_path, mode="a", group="/appended", write_inherited_coords=False)
    with netCDF4.Dataset(app_no_inherit_path, "r") as nc:
        app_obs = nc.groups["appended"].groups["obs"]
        assert "time" not in app_obs.variables
        assert "x" not in app_obs.variables


def test_writable_store_prepare_variable_unlimited_dims_and_check_encoding(
    tmp_path: pathlib.Path,
) -> None:
    out_path = tmp_path / "writable_prepare.nc"
    store = open_writable_store(out_path, mode="w", format="NETCDF4")
    assert isinstance(store, NetcdfRustWritableDataStore)
    try:
        # Unsupported encoding key must raise ValueError when check_encoding=True.
        bad_var = xr.Variable(
            ("time", "x"),
            np.zeros((3, 4), dtype=np.float32),
            encoding={"unsupported_key": 123},
        )
        with pytest.raises(ValueError, match="unsupported_key"):
            store.prepare_variable("bad", bad_var, check_encoding=True, unlimited_dims=["time"])

        # contiguous=True with unlimited dim must raise when check_encoding=True.
        contig_var = xr.Variable(
            ("time", "x"),
            np.zeros((3, 4), dtype=np.float32),
            encoding={"contiguous": True},
        )
        with pytest.raises(ValueError, match="contiguous"):
            store.prepare_variable("bad_contig", contig_var, check_encoding=True, unlimited_dims=["time"])

        # Direct prepare_variable with unlimited_dims creates matching dim as unlimited.
        valid_var = xr.Variable(
            ("time", "x"),
            np.arange(12, dtype=np.float32).reshape(3, 4),
            attrs={"units": "K"},
            encoding={"zlib": True, "complevel": 4, "shuffle": True, "chunksizes": (2, 4)},
        )
        target, source = store.prepare_variable(
            "temp", valid_var, check_encoding=True, unlimited_dims=["time"]
        )
        target[...] = source

        # check_encoding=False ignores unknown keys and drops contiguous on unlimited dims.
        relaxed_var = xr.Variable(
            ("time", "x"),
            np.ones((3, 4), dtype=np.float32),
            encoding={"unknown_extra_meta": "ignored", "contiguous": True},
        )
        target2, source2 = store.prepare_variable(
            "flag", relaxed_var, check_encoding=False, unlimited_dims=["time"]
        )
        target2[...] = source2
    finally:
        store.close()

    with netCDF4.Dataset(out_path, "r") as nc:
        assert nc.dimensions["time"].isunlimited()
        assert not nc.dimensions["x"].isunlimited()
        assert len(nc.dimensions["time"]) == 3
        assert len(nc.dimensions["x"]) == 4
        np.testing.assert_allclose(nc.variables["temp"][:], np.arange(12, dtype=np.float32).reshape(3, 4))
        assert nc.variables["temp"].getncattr("units") == "K"
        np.testing.assert_allclose(nc.variables["flag"][:], np.ones((3, 4), dtype=np.float32))


@pytest.mark.parametrize("open_mode", ["a", "r+"])
def test_writable_store_append_and_rplus_exposes_existing_and_updated_metadata(
    tmp_path: pathlib.Path,
    open_mode: str,
) -> None:
    path = tmp_path / f"existing_{open_mode.replace('+', 'plus')}.nc"
    dt = xr.DataTree.from_dict(
        {
            "/": xr.Dataset(
                {"a": ("x", np.array([1.0, 2.0, 3.0], dtype=np.float32), {"units": "m"})},
                attrs={"root_attr": "initial", "count": 7},
            ),
            "/sub": xr.Dataset(
                {"b": ("y", np.array([10, 20], dtype=np.int16), {"long_name": "sub_b"})},
                attrs={"sub_attr": "hello"},
            ),
        }
    )
    datatree_to_netcdf(dt, path)

    store = open_writable_store(path, mode=open_mode, format="NETCDF4")
    try:
        root_attrs = store.get_attrs()
        assert root_attrs["root_attr"] == "initial"
        assert int(root_attrs["count"]) == 7

        root_vars = store.get_variables()
        assert "a" in root_vars
        assert root_vars["a"].dims == ("x",)
        assert root_vars["a"].shape == (3,)
        assert root_vars["a"].attrs["units"] == "m"
        np.testing.assert_allclose(root_vars["a"].values, [1.0, 2.0, 3.0])

        child = store.get_child_store("sub")
        sub_attrs = child.get_attrs()
        assert sub_attrs["sub_attr"] == "hello"

        sub_vars = child.get_variables()
        assert "b" in sub_vars
        assert sub_vars["b"].dims == ("y",)
        assert sub_vars["b"].shape == (2,)
        assert sub_vars["b"].attrs["long_name"] == "sub_b"
        np.testing.assert_array_equal(sub_vars["b"].values, [10, 20])

        # Mutate attrs and add a new variable via dump_to_store; store metadata updates immediately.
        store.set_attribute("updated_attr", "yes")
        assert store.get_attrs()["updated_attr"] == "yes"

        writer = ArrayWriter(lock=store._state.lock)
        new_ds = xr.Dataset(
            {"c": ("x", np.array([4.0, 5.0, 6.0], dtype=np.float32), {"units": "s"})},
            attrs={"added_by_dump": 1},
        )
        dump_to_store(new_ds, store, writer=writer)
        writer.sync(compute=True)

        assert "c" in store.get_variables()
        assert "a" in store.get_variables()
        assert store.get_attrs()["added_by_dump"] == 1
    finally:
        store.close()

    with netCDF4.Dataset(path, "r") as nc:
        assert nc.getncattr("root_attr") == "initial"
        assert nc.getncattr("updated_attr") == "yes"
        assert int(nc.getncattr("added_by_dump")) == 1
        np.testing.assert_allclose(nc.variables["a"][:], [1.0, 2.0, 3.0])
        np.testing.assert_allclose(nc.variables["c"][:], [4.0, 5.0, 6.0])
        np.testing.assert_array_equal(nc.groups["sub"].variables["b"][:], [10, 20])


def test_datatree_unlimited_dims_mapping_normalizes_strings_and_empty_entries(
    tmp_path: pathlib.Path,
) -> None:
    dt = xr.DataTree.from_dict(
        {
            "/": xr.Dataset({"base": ("base_dim", np.array([1.0, 2.0], dtype=np.float32))}),
            "/str_node": xr.Dataset({"val": (("step", "s"), np.arange(6, dtype=np.float32).reshape(2, 3))}),
            "/override_empty": xr.Dataset({"val": ("frame", np.array([3.0, 4.0], dtype=np.float32))}),
            "/blank_str": xr.Dataset({"val": ("cycle", np.array([5.0, 6.0], dtype=np.float32))}),
        }
    )

    unlim_map = {
        "/": (),
        "/str_node": "step",
        "/override_empty": (),
        "/root/override_empty": ["frame"],
        "/blank_str": "",
    }
    write_path = tmp_path / "unlim_write.nc"
    to_netcdf(dt, write_path, group="/root", unlimited_dims=unlim_map)
    with netCDF4.Dataset(write_path, "r") as nc:
        root = nc.groups["root"]
        assert not root.dimensions["base_dim"].isunlimited()
        str_grp = root.groups["str_node"]
        assert str_grp.dimensions["step"].isunlimited()
        assert not str_grp.dimensions["s"].isunlimited()
        assert not root.groups["override_empty"].dimensions["frame"].isunlimited()
        assert not root.groups["blank_str"].dimensions["cycle"].isunlimited()

    append_path = tmp_path / "unlim_append.nc"
    datatree_to_netcdf(xr.DataTree.from_dict({"/": xr.Dataset(attrs={"init": 1})}), append_path)
    append_map = {
        "/": (),
        "/str_node": "step",
        "/override_empty": (),
        "/app/override_empty": ["frame"],
        "/blank_str": "",
    }
    to_netcdf(dt, append_path, mode="a", group="/app", unlimited_dims=append_map)
    with netCDF4.Dataset(append_path, "r") as nc:
        app = nc.groups["app"]
        assert not app.dimensions["base_dim"].isunlimited()
        str_grp = app.groups["str_node"]
        assert str_grp.dimensions["step"].isunlimited()
        assert not str_grp.dimensions["s"].isunlimited()
        assert not app.groups["override_empty"].dimensions["frame"].isunlimited()
        assert not app.groups["blank_str"].dimensions["cycle"].isunlimited()


def test_writable_store_get_variables_reflects_writes_before_close(
    tmp_path: pathlib.Path,
) -> None:
    out_path = tmp_path / "live_reads.nc"
    store = open_writable_store(out_path, mode="w", format="NETCDF4")
    try:
        initial = np.zeros((3, 4), dtype=np.float32)
        updated = np.arange(12, dtype=np.float32).reshape(3, 4)
        updated[0, 1] = np.nan
        num_var = xr.Variable(("time", "x"), initial, attrs={"units": "K"})
        target, _ = store.prepare_variable("temp", num_var, unlimited_dims=["time"])
        cached_before_write = store.get_variables()["temp"]

        target[...] = updated
        np.testing.assert_allclose(store.get_variables()["temp"].values, updated, equal_nan=True)
        np.testing.assert_allclose(cached_before_write.values, updated, equal_nan=True)

        target[1:2, :] = np.full((1, 4), 99.0, dtype=np.float32)
        expected = updated.copy()
        expected[1:2, :] = 99.0
        np.testing.assert_allclose(store.get_variables()["temp"].values, expected, equal_nan=True)

        str_var = xr.Variable(("x",), np.array(["a", "b", "c", "d"], dtype=object))
        str_target, _ = store.prepare_variable("label", str_var)
        str_target[...] = np.array(["north", "south", "east", "west"], dtype=object)
        np.testing.assert_array_equal(
            store.get_variables()["label"].values,
            np.array(["north", "south", "east", "west"], dtype=object),
        )
    finally:
        store.close()


def _make_failing_streaming_datatree(*, with_string: bool = False) -> xr.DataTree:
    def _boom(_block: np.ndarray) -> np.ndarray:
        raise RuntimeError("injected mid-write chunk failure")

    arr = da.from_array(np.arange(12, dtype=np.float32).reshape(3, 4), chunks=(1, 4))
    failing = arr.map_blocks(_boom, dtype=np.float32)
    root_vars: dict[str, Any] = {"val": (("t", "x"), failing)}
    if with_string:
        root_vars["label"] = ("x", np.array(["a", "b", "c", "d"], dtype=object))
    return xr.DataTree.from_dict(
        {
            "/": xr.Dataset(root_vars),
            "/sub": xr.Dataset({"k": ("x", np.arange(4, dtype=np.int32))}),
        }
    )


def test_datatree_atomic_preserves_target_on_mid_write_error(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sentinel = b"ORIGINAL-SENTINEL-PAYLOAD"

    # 1. StreamingNcWriter path (numeric Dask array failing mid-write).
    p_stream = tmp_path / "stream_atomic.nc"
    p_stream.write_bytes(sentinel)
    dt_stream_fail = _make_failing_streaming_datatree(with_string=False)
    with pytest.raises(RuntimeError, match="injected mid-write chunk failure"):
        to_netcdf(dt_stream_fail, p_stream, atomic=True, max_mem_bytes=256)
    assert p_stream.read_bytes() == sentinel

    # 2. Mixed Nc4Editor streaming path (Dask array + NC_STRING failing mid-write).
    p_mixed = tmp_path / "mixed_atomic.nc"
    p_mixed.write_bytes(sentinel)
    dt_mixed_fail = _make_failing_streaming_datatree(with_string=True)
    with pytest.raises(RuntimeError, match="injected mid-write chunk failure"):
        datatree_to_netcdf(dt_mixed_fail, p_mixed, atomic=True, max_mem_bytes=256)
    assert p_mixed.read_bytes() == sentinel
    # No leftover sibling temp files should remain.
    assert [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")] == []

    # 3. In-memory compat spec path passes atomic=True and atomic=False through.
    captured_specs: list[dict[str, Any]] = []
    import netcdfrust.write as write_mod

    orig_emit = write_mod._emit_compat_dataset_spec

    def _spy_emit(spec: Any, *, path: Any | None = None, stream: Any | None = None) -> Any:
        captured_specs.append(dict(spec))
        return orig_emit(spec, path=path, stream=stream)

    monkeypatch.setattr(write_mod, "_emit_compat_dataset_spec", _spy_emit)
    dt = _make_sample_datatree()
    p_mem_atomic = tmp_path / "mem_atomic.nc"
    to_netcdf(dt, p_mem_atomic, atomic=True)
    assert captured_specs[-1]["atomic"] is True

    p_mem_direct = tmp_path / "mem_direct.nc"
    to_netcdf(dt, p_mem_direct, atomic=False)
    assert captured_specs[-1]["atomic"] is False

    # Verify in-memory atomic=True preserves target when writer raises mid-write.
    p_mem_err = tmp_path / "mem_err.nc"
    p_mem_err.write_bytes(sentinel)

    def _failing_emit(spec: Any, *, path: Any | None = None, stream: Any | None = None) -> Any:
        assert spec["atomic"] is True
        raise RuntimeError("injected in-memory write failure")

    monkeypatch.setattr(write_mod, "_emit_compat_dataset_spec", _failing_emit)
    with pytest.raises(RuntimeError, match="injected in-memory write failure"):
        to_netcdf(dt, p_mem_err, atomic=True)
    assert p_mem_err.read_bytes() == sentinel


def test_datatree_mode_x_exclusive_atomic_and_direct(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import netcdfrust.write as write_mod

    dt = _make_sample_datatree()
    dt_dask = xr.DataTree.from_dict(
        {
            "/": xr.Dataset(
                {
                    "a": (
                        ("t", "x"),
                        da.from_array(np.arange(12, dtype=np.float32).reshape(3, 4), chunks=(2, 4)),
                    )
                }
            ),
            "/sub": xr.Dataset({"b": ("x", np.arange(4, dtype=np.int32))}),
        }
    )

    publish_calls: list[tuple[str, str]] = []
    orig_publish = write_mod._publish_exclusive_atomic

    def _spy_publish(tmp_p: str, dst_p: str) -> None:
        publish_calls.append((tmp_p, dst_p))
        orig_publish(tmp_p, dst_p)

    monkeypatch.setattr(write_mod, "_publish_exclusive_atomic", _spy_publish)

    # In-memory mode="x", atomic=True
    p_mem_x = tmp_path / "mem_x.nc"
    to_netcdf(dt, p_mem_x, mode="x", atomic=True)
    assert len(publish_calls) == 1
    assert publish_calls[-1][1] == str(p_mem_x)
    with open_datatree(p_mem_x) as got:
        xr.testing.assert_identical(got, dt)
    with pytest.raises(FileExistsError):
        to_netcdf(dt, p_mem_x, mode="x", atomic=True)

    # Streaming mode="x", atomic=True
    p_stream_x = tmp_path / "stream_x.nc"
    to_netcdf(dt_dask, p_stream_x, mode="x", atomic=True, max_mem_bytes=256)
    assert len(publish_calls) == 2
    assert publish_calls[-1][1] == str(p_stream_x)
    with open_datatree(p_stream_x) as got_s:
        xr.testing.assert_identical(got_s, dt_dask.compute())
    with pytest.raises(FileExistsError):
        to_netcdf(dt_dask, p_stream_x, mode="x", atomic=True, max_mem_bytes=256)

    # Explicit atomic=False on both in-memory and streaming mode="x" (no temp-file publish).
    p_mem_x_direct = tmp_path / "mem_x_direct.nc"
    to_netcdf(dt, p_mem_x_direct, mode="x", atomic=False)
    p_stream_x_direct = tmp_path / "stream_x_direct.nc"
    to_netcdf(dt_dask, p_stream_x_direct, mode="x", atomic=False, max_mem_bytes=256)
    assert len(publish_calls) == 2
    with pytest.raises(FileExistsError):
        to_netcdf(dt, p_mem_x_direct, mode="x", atomic=False)


def test_datatree_append_history_across_outputs(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dt_plain = _make_sample_datatree()
    dt_with_hist = xr.DataTree.from_dict(
        {
            "/": xr.Dataset(
                {"a": ("x", np.arange(3, dtype=np.float32))},
                attrs={"history": "prior-entry"},
            ),
            "/child": xr.Dataset({"b": ("x", np.ones(3, dtype=np.float32))}),
        }
    )

    # 1. append_history=True prepends timestamped entry and preserves prior history.
    p_bool = tmp_path / "hist_bool.nc"
    to_netcdf(dt_with_hist, p_bool, append_history=True)
    with netCDF4.Dataset(p_bool, "r") as nc:
        lines = str(nc.getncattr("history")).splitlines()
        assert len(lines) == 2
        assert re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z: netcdfrust\.datatree_to_netcdf$", lines[0])
        assert lines[1] == "prior-entry"
        assert "history" not in nc.groups["child"].ncattrs()

    # 2. Custom string on disk, bytes (path=None), and BytesIO stream.
    p_custom = tmp_path / "hist_custom.nc"
    to_netcdf(dt_plain, p_custom, append_history="custom pipeline v2")
    with netCDF4.Dataset(p_custom, "r") as nc:
        assert nc.getncattr("history") == "custom pipeline v2"

    raw = to_netcdf(dt_with_hist, None, append_history="bytes-step")
    assert isinstance(raw, bytes)
    with open_datatree(io.BytesIO(raw)) as got_bytes:
        assert got_bytes.attrs["history"] == "bytes-step\nprior-entry"

    bio = io.BytesIO()
    assert to_netcdf(dt_with_hist, bio, append_history="stream-step") is None
    with open_datatree(io.BytesIO(bio.getvalue())) as got_bio:
        assert got_bio.attrs["history"] == "stream-step\nprior-entry"

    # 3. Streaming Dask path with NETCDFRUST_APPEND_HISTORY=1 and explicit False override.
    dt_dask = xr.DataTree.from_dict(
        {
            "/": xr.Dataset(
                {"a": (("t", "x"), da.from_array(np.ones((2, 3), dtype=np.float32), chunks=(1, 3)))},
                attrs={"history": "seed-stream"},
            ),
            "/sub": xr.Dataset({"b": ("x", np.arange(3, dtype=np.int32))}),
        }
    )
    monkeypatch.setenv("NETCDFRUST_APPEND_HISTORY", "1")
    p_env = tmp_path / "hist_env_stream.nc"
    to_netcdf(dt_dask, p_env, max_mem_bytes=256)
    with netCDF4.Dataset(p_env, "r") as nc:
        lines = str(nc.getncattr("history")).splitlines()
        assert len(lines) == 2
        assert "netcdfrust.datatree_to_netcdf" in lines[0]
        assert lines[1] == "seed-stream"

    p_override = tmp_path / "hist_override.nc"
    to_netcdf(dt_plain, p_override, append_history=False)
    with netCDF4.Dataset(p_override, "r") as nc:
        assert "history" not in nc.ncattrs()
