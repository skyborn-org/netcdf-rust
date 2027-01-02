"""Tests for hierarchical NetCDF-4 DataTree and open_groups_as_dict support."""

from __future__ import annotations

import io
import pathlib

import numpy as np
import pytest
import xarray as xr

import netcdfrust

netCDF4 = pytest.importorskip("netCDF4")


def _write_nested_file(path: pathlib.Path) -> None:
    with netCDF4.Dataset(path, "w", format="NETCDF4") as nc:
        nc.title = "hierarchy root"
        nc.createDimension("x", 4)
        rx = nc.createVariable("x", "f8", ("x",))
        rx[:] = np.arange(4, dtype=np.float64)

        obs = nc.createGroup("obs")
        obs.sensor = "lidar"
        obs.createDimension("t", 3)
        ot = obs.createVariable("t", "f4", ("t",))
        ot[:] = np.array([1.0, 2.0, 3.0], dtype=np.float32)

        sub = obs.createGroup("sub")
        sub.createDimension("k", 2)
        sk = sub.createVariable("val", "i4", ("k",))
        sk[:] = np.array([10, 20], dtype=np.int32)
        sd = sub.createVariable("drop_me", "i4", ("k",))
        sd[:] = np.array([99, 100], dtype=np.int32)

        model = nc.createGroup("model")
        model.createDimension("n", 2)
        mv = model.createVariable("score", "f8", ("n",))
        mv[:] = np.array([0.25, 0.75], dtype=np.float64)


def test_group_paths_and_walk_metadata(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "nested.nc"
    _write_nested_file(path)

    handle = netcdfrust.NcFileHandle.open(str(path))
    assert handle.group_paths() == ["/", "/obs", "/obs/sub", "/model"]
    assert handle.group_paths("obs") == ["/obs", "/obs/sub"]

    walked = handle.walk_groups_metadata()
    assert [entry[0] for entry in walked] == ["/", "/obs", "/obs/sub", "/model"]


def test_open_groups_and_datatree_parity(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "nested.nc"
    _write_nested_file(path)

    ref_groups = xr.open_groups(path, engine="netcdf4")
    got_groups = xr.open_groups(path, engine="netcdf-rust")
    try:
        assert set(got_groups) == set(ref_groups)
        for key in ref_groups:
            xr.testing.assert_identical(got_groups[key], ref_groups[key])
            assert got_groups[key].encoding["source"] == str(path)
    finally:
        for ds in ref_groups.values():
            ds.close()
        for ds in got_groups.values():
            ds.close()

    with (
        xr.open_datatree(path, engine="netcdf4") as ref_dt,
        xr.open_datatree(path, engine="netcdf-rust") as got_dt,
    ):
        xr.testing.assert_identical(got_dt, ref_dt)

    with netcdfrust.open_datatree(path, drop_variables=["drop_me"]) as dropped_dt:
        assert "drop_me" not in dropped_dt["obs/sub"].ds
        np.testing.assert_array_equal(dropped_dt["obs/sub"]["val"].values, np.array([10, 20]))


def test_open_groups_subtree_and_bytesio(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "nested.nc"
    _write_nested_file(path)

    ref_sub = xr.open_groups(path, engine="netcdf4", group="obs")
    got_sub = netcdfrust.open_groups_as_dict(path, group="obs")
    try:
        assert set(got_sub) == set(ref_sub)
        for key in ref_sub:
            xr.testing.assert_identical(got_sub[key], ref_sub[key])
    finally:
        for ds in ref_sub.values():
            ds.close()
        for ds in got_sub.values():
            ds.close()

    raw = path.read_bytes()
    with netcdfrust.open_datatree(io.BytesIO(raw)) as mem_dt:
        assert "source" not in mem_dt.ds.encoding
        np.testing.assert_array_equal(mem_dt["model"]["score"].values, np.array([0.25, 0.75]))


def test_xarray_group_engine_auto_detection(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from xarray.backends import plugins

    from netcdfrust.xarray_plugin import NetcdfRustBackendEntrypoint

    path = tmp_path / "auto_detect.nc"
    _write_nested_file(path)

    assert NetcdfRustBackendEntrypoint.supports_groups is True
    all_engines = plugins.list_engines()
    assert all_engines["netcdf-rust"].supports_groups is True

    # Simulate an environment where netcdf-rust is the available group-capable engine.
    only_rust = {"netcdf-rust": all_engines["netcdf-rust"]}
    monkeypatch.setattr(plugins, "list_engines", lambda: only_rust)

    assert plugins.guess_engine(path, must_support_groups=True) == "netcdf-rust"
    with (
        xr.open_datatree(path) as auto_dt,
        xr.open_datatree(path, engine="netcdf-rust") as explicit_dt,
    ):
        xr.testing.assert_identical(auto_dt, explicit_dt)

    auto_groups = xr.open_groups(path)
    explicit_groups = xr.open_groups(path, engine="netcdf-rust")
    try:
        assert set(auto_groups) == set(explicit_groups)
        for key in explicit_groups:
            xr.testing.assert_identical(auto_groups[key], explicit_groups[key])
    finally:
        for ds in auto_groups.values():
            ds.close()
        for ds in explicit_groups.values():
            ds.close()


def test_open_datatree_and_groups_xarray_options(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "options.nc"
    with netCDF4.Dataset(path, "w", format="NETCDF4") as nc:
        nc.createDimension("x", 4)
        vx = nc.createVariable("x", "f8", ("x",))
        vx[:] = np.arange(4, dtype=np.float64)
        packed = nc.createVariable("packed", "i2", ("x",))
        packed.scale_factor = 0.5
        packed.add_offset = 1.0
        packed[:] = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)

        obs = nc.createGroup("obs")
        obs.createDimension("x", 4)
        ov = obs.createVariable("temp", "i2", ("x",))
        ov.scale_factor = 0.25
        ov[:] = np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float64)

    with (
        netcdfrust.open_datatree(
            path,
            chunks={"x": 2},
            cache=True,
            backend_kwargs={"chunk_cache_bytes": 1024 * 1024},
        ) as dt_chunked,
        xr.open_datatree(path, engine="netcdf4", chunks={"x": 2}, cache=True) as ref_chunked,
    ):
        assert dt_chunked["packed"].chunks is not None
        assert dt_chunked["obs"]["temp"].chunks is not None
        xr.testing.assert_identical(dt_chunked.compute(), ref_chunked.compute())

    with netcdfrust.open_datatree(path, decode_cf=False, cache=False) as dt_raw:
        assert dt_raw["packed"].dtype == np.int16
        assert dt_raw["packed"].attrs["scale_factor"] == 0.5
        assert dt_raw["obs"]["temp"].dtype == np.int16

    groups_chunked = netcdfrust.open_groups_as_dict(
        path,
        chunks={"x": 2},
        cache=True,
        backend_kwargs={"chunk_cache_bytes": 1024 * 1024},
    )
    ref_groups = xr.open_groups(path, engine="netcdf4", chunks={"x": 2}, cache=True)
    try:
        assert set(groups_chunked) == set(ref_groups)
        assert groups_chunked["/"]["packed"].chunks is not None
        for key in ref_groups:
            xr.testing.assert_identical(groups_chunked[key].compute(), ref_groups[key].compute())
    finally:
        for ds in groups_chunked.values():
            ds.close()
        for ds in ref_groups.values():
            ds.close()

    groups_raw = netcdfrust.open_groups_as_dict(path, decode_cf=False, cache=True)
    # Upstream xarray.open_groups passes open_backend_dataset_parameters=(), which drops
    # decode_cf=False for backends like netcdf4; pass mask_and_scale=False explicitly on
    # the reference call so ref_raw reflects undecoded int16 data.
    ref_raw = xr.open_groups(path, engine="netcdf4", decode_cf=False, mask_and_scale=False, cache=True)
    try:
        assert set(groups_raw) == set(ref_raw)
        assert groups_raw["/"]["packed"].dtype == np.int16
        assert groups_raw["/obs"]["temp"].dtype == np.int16
        for key in ref_raw:
            xr.testing.assert_identical(groups_raw[key], ref_raw[key])
    finally:
        for ds in groups_raw.values():
            ds.close()
        for ds in ref_raw.values():
            ds.close()


def test_open_groups_as_dict_closes_handles_on_error(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from netcdfrust.xarray_plugin import NetcdfRustBackendEntrypoint, NetcdfRustDataStore

    path = tmp_path / "err_cleanup.nc"
    _write_nested_file(path)

    closed_stores: list[int] = []
    orig_close = NetcdfRustDataStore.close

    def _tracked_close(self: NetcdfRustDataStore) -> None:
        closed_stores.append(id(self))
        orig_close(self)

    monkeypatch.setattr(NetcdfRustDataStore, "close", _tracked_close)

    ep = NetcdfRustBackendEntrypoint()
    orig_decode = ep._decode_store
    decode_calls = 0

    def _failing_decode(store: NetcdfRustDataStore, **kwargs: object) -> xr.Dataset:
        nonlocal decode_calls
        decode_calls += 1
        if decode_calls == 2:
            raise RuntimeError("boom on second group")
        return orig_decode(store, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(ep, "_decode_store", _failing_decode)

    with pytest.raises(RuntimeError, match="boom on second group"):
        ep.open_groups_as_dict(path)

    # First group store (via ds.close()) and root_store (via finally) must both be closed.
    assert len(closed_stores) >= 2


def test_datatree_and_group_apis_require_xarray_2024_10(monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    import xarray.backends.common as backends_common
    import xarray.core.treenode as treenode

    from netcdfrust.xarray_plugin import NetcdfRustBackendEntrypoint

    monkeypatch.setattr(xr, "__version__", "2023.12.0")
    ep = NetcdfRustBackendEntrypoint()
    fake_dt = types.SimpleNamespace(children={}, subtree=[])

    # Missing xr.DataTree blocks open_datatree, open_mfdatatree, datatree_to_netcdf, and to_netcdf.
    monkeypatch.delattr(xr, "DataTree", raising=False)
    for api_fn, args, expected_msg in (
        (
            netcdfrust.open_datatree,
            ("missing.nc",),
            r"netcdfrust\.open_datatree requires xarray>=2024\.10\.0 \(installed: 2023\.12\.0\)",
        ),
        (
            ep.open_datatree,
            ("missing.nc",),
            r"NetcdfRustBackendEntrypoint\.open_datatree requires xarray>=2024\.10\.0 \(installed: 2023\.12\.0\)",
        ),
        (
            netcdfrust.open_mfdatatree,
            (["missing.nc"],),
            r"netcdfrust\.open_mfdatatree requires xarray>=2024\.10\.0 \(installed: 2023\.12\.0\)",
        ),
        (
            netcdfrust.datatree_to_netcdf,
            (fake_dt, "out.nc"),
            r"netcdfrust\.datatree_to_netcdf requires xarray>=2024\.10\.0 \(installed: 2023\.12\.0\)",
        ),
        (
            netcdfrust.to_netcdf,
            (fake_dt, "out.nc"),
            r"netcdfrust\.datatree_to_netcdf requires xarray>=2024\.10\.0 \(installed: 2023\.12\.0\)",
        ),
    ):
        with pytest.raises(ImportError, match=expected_msg):
            api_fn(*args)
    monkeypatch.undo()

    # Missing xr.open_datatree blocks netcdfrust.open_datatree.
    monkeypatch.setattr(xr, "__version__", "2023.12.0")
    monkeypatch.delattr(xr, "open_datatree", raising=False)
    with pytest.raises(
        ImportError,
        match=r"netcdfrust\.open_datatree requires xarray>=2024\.10\.0 \(installed: 2023\.12\.0\)",
    ):
        netcdfrust.open_datatree("missing.nc")
    monkeypatch.undo()

    # Missing xr.open_groups blocks netcdfrust.open_groups_as_dict.
    monkeypatch.setattr(xr, "__version__", "2023.12.0")
    monkeypatch.delattr(xr, "open_groups", raising=False)
    with pytest.raises(
        ImportError,
        match=r"netcdfrust\.open_groups_as_dict requires xarray>=2024\.10\.0 \(installed: 2023\.12\.0\)",
    ):
        netcdfrust.open_groups_as_dict("missing.nc")
    monkeypatch.undo()

    # Missing NodePath blocks both open_groups_as_dict entry points.
    monkeypatch.setattr(xr, "__version__", "2023.12.0")
    monkeypatch.delattr(treenode, "NodePath", raising=False)
    with pytest.raises(
        ImportError,
        match=r"netcdfrust\.open_groups_as_dict requires xarray>=2024\.10\.0 \(installed: 2023\.12\.0\)",
    ):
        netcdfrust.open_groups_as_dict("missing.nc")
    with pytest.raises(
        ImportError,
        match=r"NetcdfRustBackendEntrypoint\.open_groups_as_dict requires xarray>=2024\.10\.0 \(installed: 2023\.12\.0\)",
    ):
        ep.open_groups_as_dict("missing.nc")
    monkeypatch.undo()

    # Missing datatree_from_dict_with_io_cleanup blocks both open_datatree entry points.
    monkeypatch.setattr(xr, "__version__", "2023.12.0")
    monkeypatch.delattr(backends_common, "datatree_from_dict_with_io_cleanup", raising=False)
    with pytest.raises(
        ImportError,
        match=r"netcdfrust\.open_datatree requires xarray>=2024\.10\.0 \(installed: 2023\.12\.0\)",
    ):
        netcdfrust.open_datatree("missing.nc")
    with pytest.raises(
        ImportError,
        match=r"NetcdfRustBackendEntrypoint\.open_datatree requires xarray>=2024\.10\.0 \(installed: 2023\.12\.0\)",
    ):
        ep.open_datatree("missing.nc")
