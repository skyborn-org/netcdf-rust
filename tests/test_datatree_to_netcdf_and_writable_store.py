"""Tests for DataTree dispatch in to_netcdf, datatree_to_netcdf parity, and NetcdfRustWritableDataStore."""

from __future__ import annotations

import io
import pathlib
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
        {"append_history": "note"},
        {"append_history": True},
        {"append_history": False},
        {"atomic": False},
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
            "/str_node": xr.Dataset(
                {"val": (("step", "s"), np.arange(6, dtype=np.float32).reshape(2, 3))}
            ),
            "/override_empty": xr.Dataset(
                {"val": ("frame", np.array([3.0, 4.0], dtype=np.float32))}
            ),
            "/blank_str": xr.Dataset(
                {"val": ("cycle", np.array([5.0, 6.0], dtype=np.float32))}
            ),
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
        np.testing.assert_allclose(
            store.get_variables()["temp"].values, updated, equal_nan=True
        )
        np.testing.assert_allclose(cached_before_write.values, updated, equal_nan=True)

        target[1:2, :] = np.full((1, 4), 99.0, dtype=np.float32)
        expected = updated.copy()
        expected[1:2, :] = 99.0
        np.testing.assert_allclose(
            store.get_variables()["temp"].values, expected, equal_nan=True
        )

        str_var = xr.Variable(("x",), np.array(["a", "b", "c", "d"], dtype=object))
        str_target, _ = store.prepare_variable("label", str_var)
        str_target[...] = np.array(["north", "south", "east", "west"], dtype=object)
        np.testing.assert_array_equal(
            store.get_variables()["label"].values,
            np.array(["north", "south", "east", "west"], dtype=object),
        )
    finally:
        store.close()
