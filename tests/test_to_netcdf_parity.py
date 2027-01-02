"""Tests for xarray.Dataset.to_netcdf parity: group, mode='x', path=None, and NC_STRING appends."""

from __future__ import annotations

import concurrent.futures
import io
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import netcdfrust as ncr


def _open_xr_dataset(source: Any, **kwargs: Any) -> Any:
    xr = pytest.importorskip("xarray")
    return xr.open_dataset(source, engine="netcdf-rust", **kwargs)


def test_mode_x_creates_file_and_rejects_existing(tmp_path: Path) -> None:
    xr = pytest.importorskip("xarray")
    ds = xr.Dataset(
        {"temp": (("x",), np.array([1.5, 2.5, 3.5], dtype=np.float32))},
        coords={"x": np.arange(3, dtype=np.int32)},
        attrs={"source": "exclusive"},
    )

    for atomic in (True, False):
        out = tmp_path / f"exclusive_atomic_{atomic}.nc"
        rep = ncr.to_netcdf(ds, out, mode="x", atomic=atomic)
        assert rep["output_path"] == str(out)
        assert out.exists()

        with pytest.raises(FileExistsError):
            ncr.to_netcdf(ds, out, mode="x", atomic=atomic)

        with _open_xr_dataset(out) as got:
            np.testing.assert_array_equal(got["temp"].values, ds["temp"].values)
            assert got.attrs["source"] == "exclusive"


def test_mode_x_atomic_concurrent_writers_do_not_overwrite(tmp_path: Path) -> None:
    out = tmp_path / "race_exclusive.nc"
    barrier = threading.Barrier(4)

    def _worker(idx: int) -> tuple[int, str]:
        payload = {
            "dims": {"x": 8},
            "attrs": {"winner": idx},
            "vars": {"v": (("x",), np.full(8, float(idx), dtype=np.float64))},
        }
        barrier.wait()
        try:
            ncr.to_netcdf(payload, out, mode="x", atomic=True)
            return idx, "ok"
        except FileExistsError:
            return idx, "exists"

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_worker, range(4)))

    winners = [idx for idx, status in results if status == "ok"]
    losers = [idx for idx, status in results if status == "exists"]
    assert len(winners) == 1
    assert len(losers) == 3

    with ncr.open(out) as fh:
        assert fh.attrs["winner"] == winners[0]
        np.testing.assert_array_equal(fh["v"][:], np.full(8, float(winners[0]), dtype=np.float64))
    # No leftover temporary files.
    assert [p.name for p in tmp_path.iterdir()] == ["race_exclusive.nc"]


def test_path_none_returns_bytes_for_root_and_subgroup(monkeypatch: pytest.MonkeyPatch) -> None:
    xr = pytest.importorskip("xarray")

    def fail_temp(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("temporary disk file must not be created for path=None")

    monkeypatch.setattr(tempfile, "NamedTemporaryFile", fail_temp)
    monkeypatch.setattr(tempfile, "mkstemp", fail_temp)

    ds = xr.Dataset(
        {
            "temp": (("x",), np.array([10.0, 20.0, 30.0], dtype=np.float32)),
            "label": (("x",), np.array(["a", "bb", "ccc"], dtype=object)),
        },
        coords={"x": np.arange(3, dtype=np.int32)},
        attrs={"title": "in-memory"},
    )

    raw_root = ncr.to_netcdf(ds)
    assert isinstance(raw_root, bytes)
    assert raw_root[:4] == b"\x89HDF"
    with _open_xr_dataset(io.BytesIO(raw_root)) as got:
        np.testing.assert_array_equal(got["temp"].values, ds["temp"].values)
        assert list(got["label"].values) == ["a", "bb", "ccc"]
        assert got.attrs["title"] == "in-memory"

    raw_sub = ncr.to_netcdf(ds, group="/a/b")
    assert isinstance(raw_sub, bytes)
    assert raw_sub[:4] == b"\x89HDF"
    with _open_xr_dataset(io.BytesIO(raw_sub), group="/a/b") as got:
        np.testing.assert_array_equal(got["temp"].values, ds["temp"].values)
        assert list(got["label"].values) == ["a", "bb", "ccc"]
        assert got.attrs["title"] == "in-memory"

    raw_via_to_bytes = ncr.to_bytes(ds, group="nested/sub")
    assert isinstance(raw_via_to_bytes, bytes)
    with _open_xr_dataset(io.BytesIO(raw_via_to_bytes), group="/nested/sub") as got:
        np.testing.assert_array_equal(got["temp"].values, ds["temp"].values)
        assert got.attrs["title"] == "in-memory"


def test_path_none_rejects_invalid_combinations() -> None:
    payload = {"dims": {"x": 3}, "vars": {"v": (("x",), np.arange(3, dtype=np.float32))}}

    with pytest.raises(ValueError, match="mode='w' or 'x'"):
        ncr.to_netcdf(payload, None, mode="a")
    with pytest.raises(ValueError, match="append_dim"):
        ncr.to_netcdf(payload, None, mode="w", append_dim="x")
    with pytest.raises(ValueError, match="region"):
        ncr.to_netcdf(payload, None, mode="w", region={"x": slice(0, 3)})
    with pytest.raises(ValueError, match="max_mem_bytes"):
        ncr.to_netcdf(payload, None, max_mem_bytes=1024)


def test_path_none_with_compute_false() -> None:
    pytest.importorskip("dask")
    payload = {"dims": {"x": 4}, "vars": {"v": (("x",), np.arange(4, dtype=np.float32))}}

    delayed = ncr.to_netcdf(payload, None, group="/delayed/grp", compute=False)
    raw = delayed.compute()
    assert isinstance(raw, bytes)
    with _open_xr_dataset(io.BytesIO(raw), group="/delayed/grp") as got:
        np.testing.assert_array_equal(got["v"].values, np.arange(4, dtype=np.float32))


def test_multi_group_write_and_append_roundtrip(tmp_path: Path) -> None:
    xr = pytest.importorskip("xarray")
    out = tmp_path / "multi_group.nc"

    ds1 = xr.Dataset(
        {"obs_t": (("station",), np.array([280.5, 281.2], dtype=np.float64))},
        coords={"station": np.array([101, 102], dtype=np.int32)},
        attrs={"group_role": "observations"},
    )
    ds2 = xr.Dataset(
        {
            "mod_t": (("time", "x"), np.arange(6, dtype=np.float32).reshape(2, 3)),
            "note": (("time",), np.array(["init", "fcst"], dtype=object)),
        },
        coords={"time": np.array([0, 6], dtype=np.int32)},
        attrs={"group_role": "model_surface"},
    )

    ncr.to_netcdf(ds1, out, mode="x", group="/obs")
    ncr.to_netcdf(ds2, out, mode="a", group="/model/surface")

    with _open_xr_dataset(out, group="/obs") as got1:
        np.testing.assert_array_equal(got1["obs_t"].values, ds1["obs_t"].values)
        np.testing.assert_array_equal(got1["station"].values, ds1["station"].values)
        assert got1.attrs["group_role"] == "observations"

    with _open_xr_dataset(out, group="/model/surface") as got2:
        np.testing.assert_array_equal(got2["mod_t"].values, ds2["mod_t"].values)
        assert list(got2["note"].values) == ["init", "fcst"]
        assert got2.attrs["group_role"] == "model_surface"

    # Cross-check with netCDF4 oracle as well.
    nc4 = pytest.importorskip("netCDF4")
    with nc4.Dataset(out, "r") as root:
        assert "obs" in root.groups
        assert "model" in root.groups
        assert "surface" in root.groups["model"].groups
        assert root.groups["obs"].getncattr("group_role") == "observations"
        assert root.groups["model"].groups["surface"].getncattr("group_role") == "model_surface"


def test_streaming_dask_writes_and_appends_to_subgroups(tmp_path: Path) -> None:
    xr = pytest.importorskip("xarray")
    da = pytest.importorskip("dask.array")
    out = tmp_path / "dask_subgroups.nc"

    ds_ab = xr.Dataset(
        {"val": (("y", "x"), da.from_array(np.arange(12, dtype=np.float32).reshape(3, 4), chunks=(2, 2)))},
        attrs={"branch": "ab"},
    )
    ds_ac = xr.Dataset(
        {
            "val2": (
                ("y", "x"),
                da.from_array(np.arange(12, 24, dtype=np.float32).reshape(3, 4), chunks=(2, 2)),
            ),
            "tag": (("y",), da.from_array(np.array(["r0", "r1", "r2"], dtype=object), chunks=(2,))),
        },
        attrs={"branch": "ac"},
    )

    ncr.to_netcdf(ds_ab, out, mode="w", group="/a/b")
    ncr.to_netcdf(ds_ac, out, mode="a", group="/a/c")

    with _open_xr_dataset(out, group="/a/b") as got_ab:
        np.testing.assert_array_equal(got_ab["val"].values, np.arange(12, dtype=np.float32).reshape(3, 4))
        assert got_ab.attrs["branch"] == "ab"

    with _open_xr_dataset(out, group="/a/c") as got_ac:
        np.testing.assert_array_equal(
            got_ac["val2"].values, np.arange(12, 24, dtype=np.float32).reshape(3, 4)
        )
        assert list(got_ac["tag"].values) == ["r0", "r1", "r2"]
        assert got_ac.attrs["branch"] == "ac"


def test_eager_mode_a_nc_string_add_append_dim_and_region(tmp_path: Path) -> None:
    xr = pytest.importorskip("xarray")
    out = tmp_path / "strings_append.nc"

    ds0 = xr.Dataset(
        {
            "temp": (("time",), np.array([1.0, 2.0], dtype=np.float32)),
            "station_name": (("time",), np.array(["alpha", "beta"], dtype=object)),
        }
    )
    ncr.to_netcdf(ds0, out, mode="w", unlimited_dims=["time"])

    # 1. Append a brand-new NC_STRING variable.
    ds_new_var = xr.Dataset({"quality": (("time",), np.array(["good", "ok"], dtype=object))})
    ncr.to_netcdf(ds_new_var, out, mode="a")

    # 2. Extend unlimited time dimension with both numeric and NC_STRING variables.
    ds_ext = xr.Dataset(
        {
            "temp": (("time",), np.array([3.0, 4.0], dtype=np.float32)),
            "station_name": (("time",), np.array(["gamma", "delta"], dtype=object)),
            "quality": (("time",), np.array(["good", "warn"], dtype=object)),
        }
    )
    rep = ncr.to_netcdf(ds_ext, out, mode="a", append_dim="time")
    assert rep["appended_count"] == 2

    # 3. Update a region slice on an NC_STRING variable.
    ds_reg = xr.Dataset({"station_name": (("time",), np.array(["BETA_UPDATED"], dtype=object))})
    ncr.to_netcdf(ds_reg, out, mode="a", region={"time": slice(1, 2)})

    with _open_xr_dataset(out) as got:
        np.testing.assert_array_equal(got["temp"].values, np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))
        assert list(got["station_name"].values) == ["alpha", "BETA_UPDATED", "gamma", "delta"]
        assert list(got["quality"].values) == ["good", "ok", "good", "warn"]


def test_subgroup_append_dim_and_region_updates(tmp_path: Path) -> None:
    xr = pytest.importorskip("xarray")
    out = tmp_path / "subgroup_incremental.nc"

    ds0 = xr.Dataset(
        {
            "v": (("time", "x"), np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)),
            "lbl": (("time",), np.array(["t0", "t1"], dtype=object)),
        },
        attrs={"grp": "sensor"},
    )
    ncr.to_netcdf(ds0, out, mode="w", group="/sensor/raw", unlimited_dims=["time"])

    ds_more = xr.Dataset(
        {
            "v": (("time", "x"), np.array([[5.0, 6.0]], dtype=np.float32)),
            "lbl": (("time",), np.array(["t2"], dtype=object)),
        }
    )
    rep = ncr.to_netcdf(ds_more, out, mode="a", group="/sensor/raw", append_dim="time")
    assert rep["appended_count"] == 1

    ds_patch = xr.Dataset(
        {
            "v": (("time", "x"), np.array([[30.0, 40.0]], dtype=np.float32)),
            "lbl": (("time",), np.array(["t1_patched"], dtype=object)),
        }
    )
    ncr.to_netcdf(ds_patch, out, mode="a", group="/sensor/raw", region={"time": slice(1, 2)})

    with _open_xr_dataset(out, group="/sensor/raw") as got:
        expected = np.array([[1.0, 2.0], [30.0, 40.0], [5.0, 6.0]], dtype=np.float32)
        np.testing.assert_array_equal(got["v"].values, expected)
        assert list(got["lbl"].values) == ["t0", "t1_patched", "t2"]
        assert got.attrs["grp"] == "sensor"


def test_invalid_group_format_and_profile_combinations(tmp_path: Path) -> None:
    payload = {"dims": {"x": 3}, "vars": {"v": (("x",), np.arange(3, dtype=np.float32))}}
    out = tmp_path / "invalid_group.nc"

    with pytest.raises(ValueError, match="NETCDF4"):
        ncr.to_netcdf(payload, out, group="/sub", format="NETCDF3_CLASSIC")
    assert not out.exists()

    with pytest.raises(ValueError, match="NETCDF4"):
        ncr.to_netcdf(payload, out, group="/sub", format="NETCDF4_CLASSIC")
    assert not out.exists()

    with pytest.raises(ValueError, match="NETCDF4"):
        ncr.to_netcdf(payload, out, group="/sub", profile="archival_nc4_classic")
    assert not out.exists()

    with pytest.raises(ValueError, match="NETCDF4"):
        ncr.to_netcdf(payload, None, group="/sub", format="NETCDF3_CLASSIC")

    # Appending a subgroup into an existing classic file must also fail cleanly.
    classic_out = tmp_path / "existing_classic.nc"
    ncr.to_netcdf(payload, classic_out, format="NETCDF3_CLASSIC")
    with pytest.raises(ValueError, match="NETCDF4"):
        ncr.to_netcdf(payload, classic_out, mode="a", group="/sub")


def test_plain_mapping_inputs_do_not_import_xarray(tmp_path: Path) -> None:
    out = tmp_path / "no_xarray.nc"
    code = (
        "import sys, numpy as np, netcdfrust as ncr; "
        f"p = {str(out)!r}; "
        "ds = {'dims': {'x': 3}, 'attrs': {'k': 'v'}, 'vars': {'a': (('x',), np.arange(3, dtype=np.float32))}}; "
        "raw = ncr.to_netcdf(ds, group='/g1'); "
        "assert isinstance(raw, bytes); "
        "ncr.to_netcdf(ds, p, mode='x', group='/g1'); "
        "ncr.to_netcdf(ds, p, mode='a', group='/g2'); "
        "assert 'xarray' not in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_string_only_append_dim_and_streaming_subgroup_incremental(tmp_path: Path) -> None:
    xr = pytest.importorskip("xarray")
    da = pytest.importorskip("dask.array")

    # String-only append_dim (eager) at root and inside subgroup.
    out_str = tmp_path / "string_only.nc"
    ds_init = xr.Dataset({"msg": (("t",), np.array(["m0", "m1"], dtype=object))})
    ncr.to_netcdf(ds_init, out_str, mode="a", group="/logs", unlimited_dims=["t"])
    ds_next = xr.Dataset({"msg": (("t",), np.array(["m2", "m3"], dtype=object))})
    rep = ncr.to_netcdf(ds_next, out_str, mode="a", group="/logs", append_dim="t")
    assert rep["appended_count"] == 2
    with _open_xr_dataset(out_str, group="/logs") as got:
        assert list(got["msg"].values) == ["m0", "m1", "m2", "m3"]

    # Streaming Dask append_dim and region inside a named subgroup.
    out_dask = tmp_path / "dask_subgroup_inc.nc"
    ds0 = xr.Dataset(
        {
            "v": (("t", "x"), da.from_array(np.arange(6, dtype=np.float32).reshape(2, 3), chunks=(1, 3))),
            "s": (("t",), da.from_array(np.array(["a", "b"], dtype=object), chunks=(1,))),
        }
    )
    ncr.to_netcdf(ds0, out_dask, mode="w", group="/stream/sub", unlimited_dims=["t"])

    ds_add = xr.Dataset(
        {
            "v": (("t", "x"), da.from_array(np.arange(6, 12, dtype=np.float32).reshape(2, 3), chunks=(1, 3))),
            "s": (("t",), da.from_array(np.array(["c", "d"], dtype=object), chunks=(1,))),
        }
    )
    ncr.to_netcdf(ds_add, out_dask, mode="a", group="/stream/sub", append_dim="t")

    ds_reg = xr.Dataset(
        {
            "v": (("t", "x"), da.from_array(np.full((1, 3), 99.0, dtype=np.float32), chunks=(1, 3))),
            "s": (("t",), da.from_array(np.array(["B_NEW"], dtype=object), chunks=(1,))),
        }
    )
    ncr.to_netcdf(ds_reg, out_dask, mode="a", group="/stream/sub", region={"t": slice(1, 2)})

    with _open_xr_dataset(out_dask, group="/stream/sub") as got:
        expected = np.array([[0, 1, 2], [99, 99, 99], [6, 7, 8], [9, 10, 11]], dtype=np.float32)
        np.testing.assert_array_equal(got["v"].values, expected)
        assert list(got["s"].values) == ["a", "B_NEW", "c", "d"]


def test_stream_target_with_group() -> None:
    xr = pytest.importorskip("xarray")
    ds = xr.Dataset(
        {"a": (("x",), np.array([1, 2, 3], dtype=np.int32))},
        attrs={"note": "stream_group"},
    )
    buf = io.BytesIO()
    rep = ncr.to_netcdf(ds, buf, group="/buf/sub")
    assert rep["bytes_written"] == len(buf.getvalue())
    buf.seek(0)
    with _open_xr_dataset(buf, group="/buf/sub") as got:
        np.testing.assert_array_equal(got["a"].values, ds["a"].values)
        assert got.attrs["note"] == "stream_group"


def test_append_subgroup_and_nc_string_rejected_for_existing_netcdf4_classic(tmp_path: Path) -> None:
    xr = pytest.importorskip("xarray")
    da = pytest.importorskip("dask.array")
    netCDF4 = pytest.importorskip("netCDF4")

    out = tmp_path / "existing_nc4_classic.nc"
    base_payload = {"dims": {"x": 3}, "vars": {"v": (("x",), np.arange(3, dtype=np.float32))}}
    ncr.to_netcdf(base_payload, out, format="NETCDF4_CLASSIC")

    # Eager subgroup append into existing NETCDF4_CLASSIC must fail cleanly
    with pytest.raises(ValueError, match="NETCDF4_CLASSIC"):
        ncr.to_netcdf(base_payload, out, mode="a", group="/sub")

    # Streaming Dask subgroup append into existing NETCDF4_CLASSIC must also fail cleanly
    ds_stream = xr.Dataset({"w": (("x",), da.from_array(np.ones(3, dtype=np.float32), chunks=(2,)))})
    with pytest.raises(ValueError, match="NETCDF4_CLASSIC"):
        ncr.to_netcdf(ds_stream, out, mode="a", group="/sub")

    # Appending NC_STRING variable into existing NETCDF4_CLASSIC must fail cleanly
    str_payload = {
        "dims": {"x": 3},
        "vars": {"labels": (("x",), np.array(["a", "b", "c"], dtype=object))},
    }
    with pytest.raises(ValueError, match="NETCDF4_CLASSIC"):
        ncr.to_netcdf(str_payload, out, mode="a")

    # Original file remains valid NETCDF4_CLASSIC with zero hidden subgroups
    with netCDF4.Dataset(out, "r") as nc:
        assert nc.data_model == "NETCDF4_CLASSIC"
        assert nc.groups == {}
        np.testing.assert_array_equal(nc["v"][:], np.arange(3, dtype=np.float32))


def test_exclusive_mode_non_atomic_permissions_not_executable(tmp_path: Path) -> None:
    import os
    import stat

    payload = {"dims": {"x": 3}, "vars": {"v": (("x",), np.arange(3, dtype=np.float32))}}
    out_non_atomic = tmp_path / "excl_non_atomic.nc"
    out_atomic = tmp_path / "excl_atomic.nc"

    ncr.to_netcdf(payload, out_non_atomic, mode="x", atomic=False)
    ncr.to_netcdf(payload, out_atomic, mode="x", atomic=True)

    mode_non_atomic = stat.S_IMODE(os.stat(out_non_atomic).st_mode)
    mode_atomic = stat.S_IMODE(os.stat(out_atomic).st_mode)
    assert mode_non_atomic & 0o111 == 0, f"expected non-executable mode, got {oct(mode_non_atomic)}"
    assert mode_atomic & 0o111 == 0, f"expected non-executable mode, got {oct(mode_atomic)}"


def test_to_bytes_honors_dataset_encoding_unlimited_dims() -> None:
    xr = pytest.importorskip("xarray")
    ds = xr.Dataset({"v": (("t", "x"), np.arange(6, dtype=np.float32).reshape(2, 3))})
    ds.encoding["unlimited_dims"] = {"t"}
    raw = ncr.to_bytes(ds)
    with ncr.Dataset("inmem.nc", "r", memory=raw) as nc:
        assert nc.dimensions["t"].isunlimited() is True
        assert nc.dimensions["x"].isunlimited() is False


@pytest.mark.parametrize("fmt", ["NETCDF4", "NETCDF4_CLASSIC"])
def test_libnetcdf4_hidden_unlimited_dim_append_parity(tmp_path: Path, fmt: str) -> None:
    xr = pytest.importorskip("xarray")
    da = pytest.importorskip("dask.array")
    netCDF4 = pytest.importorskip("netCDF4")
    from netcdfrust import compat_h5netcdf
    from netcdfrust._netcdfrust_rs import Nc4Editor

    path = tmp_path / f"libnc4_hidden_unlim_{fmt.lower()}.nc"
    with netCDF4.Dataset(path, "w", format=fmt) as ds:
        ds.createDimension("t", None)
        ds.createDimension("x", 3)
        v1 = ds.createVariable("a", "f4", ("t",))
        v2 = ds.createVariable("b", "f4", ("t", "x"))
        v1[:] = [1.0, 2.0]
        v2[:] = [[10.0, 11.0, 12.0], [20.0, 21.0, 22.0]]

    editor = Nc4Editor.open(str(path))
    try:
        assert editor.dimension_size("t") == 2
        assert editor.dimension_size("x") == 3
    finally:
        editor.close()

    # Step 1: eager append_dim via to_netcdf.
    step1 = xr.Dataset(
        {
            "a": ("t", np.array([3.0], dtype=np.float32)),
            "b": (("t", "x"), np.array([[30.0, 31.0, 32.0]], dtype=np.float32)),
        }
    )
    rep1 = ncr.to_netcdf(step1, path, mode="a", append_dim="t")
    assert rep1["appended_count"] == 1

    expected_a_3 = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    expected_b_3 = np.array(
        [[10.0, 11.0, 12.0], [20.0, 21.0, 22.0], [30.0, 31.0, 32.0]],
        dtype=np.float32,
    )
    with netCDF4.Dataset(path, "r") as chk:
        assert chk.data_model == fmt
        assert len(chk.dimensions["t"]) == 3
        np.testing.assert_array_equal(np.asarray(chk["a"][:]), expected_a_3)
        np.testing.assert_array_equal(np.asarray(chk["b"][:]), expected_b_3)

    with _open_xr_dataset(path) as xr_ds:
        assert xr_ds.sizes["t"] == 3
        np.testing.assert_array_equal(xr_ds["a"].values, expected_a_3)
        np.testing.assert_array_equal(xr_ds["b"].values, expected_b_3)

    with ncr.Dataset(path, "r") as cds:
        assert len(cds.dimensions["t"]) == 3
        np.testing.assert_array_equal(np.asarray(cds["a"][:]), expected_a_3)

    with compat_h5netcdf.File(path, "r") as hds:
        assert len(hds.dimensions["t"]) == 3
        np.testing.assert_array_equal(np.asarray(hds["a"][:]), expected_a_3)

    # Step 2: alternating netCDF4 append at index 3.
    with netCDF4.Dataset(path, "a") as nc_a:
        assert len(nc_a.dimensions["t"]) == 3
        nc_a["a"][3] = 4.0
        nc_a["b"][3, :] = [40.0, 41.0, 42.0]

    # Step 3: Dask streaming append_dim (2 records, including NaN parity).
    step3 = xr.Dataset(
        {
            "a": ("t", da.from_array(np.array([5.0, np.nan], dtype=np.float32), chunks=(1,))),
            "b": (
                ("t", "x"),
                da.from_array(
                    np.array([[50.0, 51.0, 52.0], [60.0, np.nan, 62.0]], dtype=np.float32),
                    chunks=(1, 3),
                ),
            ),
        }
    )
    rep3 = ncr.to_netcdf(step3, path, mode="a", append_dim="t")
    assert rep3["appended_count"] == 2

    # Step 4: second eager append_dim via to_netcdf.
    step4 = xr.Dataset(
        {
            "a": ("t", np.array([7.0], dtype=np.float32)),
            "b": (("t", "x"), np.array([[70.0, 71.0, 72.0]], dtype=np.float32)),
        }
    )
    ncr.to_netcdf(step4, path, mode="a", append_dim="t")

    # Step 5: compat.Dataset("r+") append + new variable creation along reconciled dim.
    with ncr.Dataset(path, "r+") as cds:
        assert len(cds.dimensions["t"]) == 7
        cds["a"][7] = 8.0
        cds["b"][7, :] = [80.0, 81.0, 82.0]
        extra = cds.createVariable("extra", "f4", ("t",))
        assert extra.shape == (8,)
        extra[:] = np.arange(8, dtype=np.float32) * 100.0

    # Step 6: compat_h5netcdf.File("a") append at index 8.
    with compat_h5netcdf.File(path, "a") as hds:
        assert len(hds.dimensions["t"]) == 8
        hds["a"][8] = 9.0
        hds["b"][8, :] = [90.0, 91.0, 92.0]
        hds["extra"][8] = 800.0

    expected_a = np.array([1.0, 2.0, 3.0, 4.0, 5.0, np.nan, 7.0, 8.0, 9.0], dtype=np.float32)
    expected_b = np.array(
        [
            [10.0, 11.0, 12.0],
            [20.0, 21.0, 22.0],
            [30.0, 31.0, 32.0],
            [40.0, 41.0, 42.0],
            [50.0, 51.0, 52.0],
            [60.0, np.nan, 62.0],
            [70.0, 71.0, 72.0],
            [80.0, 81.0, 82.0],
            [90.0, 91.0, 92.0],
        ],
        dtype=np.float32,
    )
    expected_extra = np.arange(9, dtype=np.float32) * 100.0

    with netCDF4.Dataset(path, "r") as chk:
        assert chk.data_model == fmt
        assert len(chk.dimensions["t"]) == 9
        np.testing.assert_allclose(np.asarray(chk["a"][:]), expected_a, equal_nan=True)
        np.testing.assert_allclose(np.asarray(chk["b"][:]), expected_b, equal_nan=True)
        np.testing.assert_array_equal(np.asarray(chk["extra"][:]), expected_extra)

    with _open_xr_dataset(path) as xr_ds:
        assert xr_ds.sizes["t"] == 9
        np.testing.assert_allclose(xr_ds["a"].values, expected_a, equal_nan=True)
        np.testing.assert_allclose(xr_ds["b"].values, expected_b, equal_nan=True)
        np.testing.assert_array_equal(xr_ds["extra"].values, expected_extra)


def test_libnetcdf4_subgroup_and_string_hidden_unlimited_append_parity(tmp_path: Path) -> None:
    xr = pytest.importorskip("xarray")
    da = pytest.importorskip("dask.array")
    netCDF4 = pytest.importorskip("netCDF4")

    path = tmp_path / "libnc4_subgroup_unlim.nc"
    with netCDF4.Dataset(path, "w", format="NETCDF4") as ds:
        ds.createDimension("t", None)
        rs = ds.createVariable("lbl", str, ("t",))
        rs[0] = "r0"
        rs[1] = "r1"
        rv = ds.createVariable("val", "f4", ("t",))
        rv[:] = [1.0, 2.0]

        grp = ds.createGroup("grp")
        grp.createDimension("u", None)
        gv = grp.createVariable("y", "f4", ("u",))
        gv[:] = [10.0, 20.0]
        gs = grp.createVariable("tag", str, ("u",))
        gs[0] = "g0"
        gs[1] = "g1"

    # Root eager append with NC_STRING + numeric (exercises _append_via_nc4_editor).
    ncr.to_netcdf(
        xr.Dataset(
            {
                "lbl": ("t", np.array(["r2"], dtype=object)),
                "val": ("t", np.array([3.0], dtype=np.float32)),
            }
        ),
        path,
        mode="a",
        append_dim="t",
    )

    # Subgroup eager append -> alternating netCDF4 append -> Dask streaming append.
    ncr.to_netcdf(
        xr.Dataset(
            {
                "y": ("u", np.array([30.0], dtype=np.float32)),
                "tag": ("u", np.array(["g2"], dtype=object)),
            }
        ),
        path,
        mode="a",
        group="/grp",
        append_dim="u",
    )
    with netCDF4.Dataset(path, "a") as ds:
        assert len(ds.groups["grp"].dimensions["u"]) == 3
        ds.groups["grp"]["y"][3] = 40.0
        ds.groups["grp"]["tag"][3] = "g3"

    ncr.to_netcdf(
        xr.Dataset(
            {
                "y": ("u", da.from_array(np.array([50.0, 60.0], dtype=np.float32), chunks=(1,))),
                "tag": ("u", da.from_array(np.array(["g4", "g5"], dtype=object), chunks=(1,))),
            }
        ),
        path,
        mode="a",
        group="/grp",
        append_dim="u",
    )

    with netCDF4.Dataset(path, "r") as chk:
        assert len(chk.dimensions["t"]) == 3
        assert list(chk["lbl"][:]) == ["r0", "r1", "r2"]
        np.testing.assert_array_equal(np.asarray(chk["val"][:]), np.array([1.0, 2.0, 3.0], dtype=np.float32))
        gchk = chk.groups["grp"]
        assert len(gchk.dimensions["u"]) == 6
        np.testing.assert_array_equal(
            np.asarray(gchk["y"][:]),
            np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0], dtype=np.float32),
        )
        assert list(gchk["tag"][:]) == ["g0", "g1", "g2", "g3", "g4", "g5"]

    with _open_xr_dataset(path) as xr_root:
        assert xr_root.sizes["t"] == 3
        assert list(xr_root["lbl"].values) == ["r0", "r1", "r2"]
        np.testing.assert_array_equal(xr_root["val"].values, np.array([1.0, 2.0, 3.0], dtype=np.float32))

    with _open_xr_dataset(path, group="/grp") as xr_grp:
        assert xr_grp.sizes["u"] == 6
        np.testing.assert_array_equal(
            xr_grp["y"].values,
            np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0], dtype=np.float32),
        )
        assert list(xr_grp["tag"].values) == ["g0", "g1", "g2", "g3", "g4", "g5"]


def test_subgroup_append_inherited_root_hidden_and_coord_dim_parity(tmp_path: Path) -> None:
    xr = pytest.importorskip("xarray")
    da = pytest.importorskip("dask.array")
    netCDF4 = pytest.importorskip("netCDF4")

    # Part A: root unlimited non-coordinate hidden dimension scale 't' inherited by /grp/z.
    hidden_path = tmp_path / "subgroup_inherited_hidden_root_dim.nc"
    with netCDF4.Dataset(hidden_path, "w", format="NETCDF4") as ds:
        ds.createDimension("t", None)
        g = ds.createGroup("grp")
        vz = g.createVariable("z", "f4", ("t",))
        vz[:] = [10.0, 20.0]

    rep_eager = ncr.to_netcdf(
        xr.Dataset({"z": ("t", np.array([30.0], dtype=np.float32))}),
        hidden_path,
        mode="a",
        group="grp",
        append_dim="t",
    )
    assert rep_eager["appended_dim"] == "t"
    assert rep_eager["appended_count"] == 1

    # Alternating netCDF4 write on the same inherited root unlimited dimension.
    with netCDF4.Dataset(hidden_path, "a") as ds:
        assert len(ds.dimensions["t"]) == 3
        ds.groups["grp"]["z"][3] = 40.0

    # Tight-budget Dask streaming append proving multi-slab execution.
    rep_stream = ncr.to_netcdf(
        xr.Dataset(
            {
                "z": (
                    "t",
                    da.from_array(np.array([50.0, 60.0, 70.0], dtype=np.float32), chunks=(1,)),
                )
            }
        ),
        hidden_path,
        mode="a",
        group="grp",
        append_dim="t",
        max_mem_bytes=16,
    )
    assert rep_stream["appended_dim"] == "t"
    assert rep_stream["appended_count"] == 3
    assert rep_stream["windows_written"] > 1

    expected_hidden_z = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0], dtype=np.float32)
    with netCDF4.Dataset(hidden_path, "r") as chk:
        assert len(chk.dimensions["t"]) == 7
        assert "t" not in chk.groups["grp"].dimensions
        np.testing.assert_allclose(np.asarray(chk.groups["grp"]["z"][:]), expected_hidden_z, rtol=0, atol=0)
    with _open_xr_dataset(hidden_path, group="/grp") as xr_grp:
        assert xr_grp.sizes["t"] == 7
        np.testing.assert_allclose(xr_grp["z"].values, expected_hidden_z, rtol=0, atol=0)
    with ncr.Dataset(hidden_path, "r") as cds:
        assert len(cds.dimensions["t"]) == 7
        np.testing.assert_allclose(np.asarray(cds.groups["grp"]["z"][:]), expected_hidden_z, rtol=0, atol=0)

    # Part B: root coordinate unlimited dim t(t) + root sibling /x(t) + subgroup /grp/z(t).
    coord_path = tmp_path / "subgroup_inherited_coord_root_dim.nc"
    with netCDF4.Dataset(coord_path, "w", format="NETCDF4") as ds:
        ds.createDimension("t", None)
        vt = ds.createVariable("t", "f8", ("t",))
        vt[:] = [0.0, 1.0]
        vx = ds.createVariable("x", "f4", ("t",))
        vx[:] = [1.0, 2.0]
        g = ds.createGroup("grp")
        vz = g.createVariable("z", "f4", ("t",))
        vz[:] = [10.0, 20.0]

    rep_c1 = ncr.to_netcdf(
        xr.Dataset({"z": ("t", np.array([30.0], dtype=np.float32))}),
        coord_path,
        mode="a",
        group="/grp",
        append_dim="t",
    )
    assert rep_c1["appended_dim"] == "t"
    assert rep_c1["appended_count"] == 1

    # Alternating netCDF4 write filling the newly synced index 2 and adding index 3.
    with netCDF4.Dataset(coord_path, "a") as ds:
        assert len(ds.dimensions["t"]) == 3
        assert len(ds["t"]) == 3
        assert len(ds["x"]) == 3
        assert bool(np.ma.getmaskarray(ds["t"][:])[2]) is True
        assert bool(np.ma.getmaskarray(ds["x"][:])[2]) is True
        ds["t"][2] = 2.0
        ds["x"][2] = 3.0
        ds["t"][3] = 3.0
        ds["x"][3] = 4.0
        ds.groups["grp"]["z"][3] = 40.0

    # Forced tight-budget streaming append along inherited coordinate dim t.
    rep_c2 = ncr.to_netcdf(
        xr.Dataset(
            {
                "z": (
                    "t",
                    da.from_array(np.array([50.0, 60.0, 70.0], dtype=np.float32), chunks=(1,)),
                )
            }
        ),
        coord_path,
        mode="a",
        group="grp",
        append_dim="t",
        max_mem_bytes=16,
    )
    assert rep_c2["appended_dim"] == "t"
    assert rep_c2["appended_count"] == 3
    assert rep_c2["windows_written"] > 1

    expected_coord_z = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0], dtype=np.float32)
    with netCDF4.Dataset(coord_path, "r") as chk:
        assert len(chk.dimensions["t"]) == 7
        t_arr = chk["t"][:]
        x_arr = chk["x"][:]
        np.testing.assert_allclose(np.asarray(t_arr[:4]), np.array([0.0, 1.0, 2.0, 3.0]), rtol=0, atol=0)
        np.testing.assert_allclose(
            np.asarray(x_arr[:4]), np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32), rtol=0, atol=0
        )
        assert np.all(np.ma.getmaskarray(t_arr)[4:])
        assert np.all(np.ma.getmaskarray(x_arr)[4:])
        np.testing.assert_allclose(np.asarray(chk.groups["grp"]["z"][:]), expected_coord_z, rtol=0, atol=0)

    with _open_xr_dataset(coord_path) as xr_root, xr.open_dataset(coord_path, engine="netcdf4") as ref_root:
        assert xr_root.sizes["t"] == 7
        np.testing.assert_allclose(xr_root["t"].values, ref_root["t"].values, rtol=0, atol=0, equal_nan=True)
        np.testing.assert_allclose(xr_root["x"].values, ref_root["x"].values, rtol=0, atol=0, equal_nan=True)
        np.testing.assert_allclose(
            xr_root["t"].values[:4], np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64), rtol=0, atol=0
        )
        np.testing.assert_allclose(
            xr_root["x"].values[:4], np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32), rtol=0, atol=0
        )

    with ncr.Dataset(coord_path, "r") as cds:
        assert len(cds.dimensions["t"]) == 7
        assert np.all(np.ma.getmaskarray(cds["t"][:])[4:])
        assert np.all(np.ma.getmaskarray(cds["x"][:])[4:])

    with _open_xr_dataset(coord_path, group="/grp") as xr_grp:
        assert xr_grp.sizes["t"] == 7
        np.testing.assert_allclose(xr_grp["z"].values, expected_coord_z, rtol=0, atol=0)


def test_subgroup_append_nested_inherited_dims_and_region_parity(tmp_path: Path) -> None:
    xr = pytest.importorskip("xarray")
    da = pytest.importorskip("dask.array")
    netCDF4 = pytest.importorskip("netCDF4")

    path = tmp_path / "nested_inherited_dims.nc"
    with netCDF4.Dataset(path, "w", format="NETCDF4") as ds:
        ds.createDimension("t", None)
        vx = ds.createVariable("x", "f4", ("t",))
        vx[:] = [1.0, 2.0]
        ga = ds.createGroup("a")
        ga.createDimension("u", None)
        va = ga.createVariable("a_var", "f4", ("u",))
        va[:] = [100.0, 200.0]
        gb = ga.createGroup("b")
        vw = gb.createVariable("w", "f4", ("t", "u"))
        vw[:] = [[1.0, 2.0], [3.0, 4.0]]

    # Eager append along inherited root /t from /a/b.
    rep_t = ncr.to_netcdf(
        xr.Dataset({"w": (("t", "u"), np.array([[5.0, 6.0]], dtype=np.float32))}),
        path,
        mode="a",
        group="/a/b",
        append_dim="t",
    )
    assert rep_t["appended_dim"] == "t"
    assert rep_t["appended_count"] == 1

    # Eager append along inherited intermediate /a/u from /a/b (unqualified 'u').
    rep_u = ncr.to_netcdf(
        xr.Dataset({"w": (("t", "u"), np.array([[10.0], [20.0], [30.0]], dtype=np.float32))}),
        path,
        mode="a",
        group="/a/b",
        append_dim="u",
    )
    assert rep_u["appended_dim"] == "a/u"
    assert rep_u["appended_count"] == 1

    # Explicit absolute path '/a/u' and relative slash path 'a/u' from /a/b (streaming with tight budget).
    rep_u_abs = ncr.to_netcdf(
        xr.Dataset(
            {
                "w": (
                    ("t", "u"),
                    da.from_array(
                        np.array([[11.0, 12.0], [21.0, 22.0], [31.0, 32.0]], dtype=np.float32),
                        chunks=(3, 1),
                    ),
                )
            }
        ),
        path,
        mode="a",
        group="/a/b",
        append_dim="/a/u",
        max_mem_bytes=16,
    )
    assert rep_u_abs["appended_dim"] == "a/u"
    assert rep_u_abs["appended_count"] == 2
    assert rep_u_abs["windows_written"] > 1

    rep_u_rel = ncr.to_netcdf(
        xr.Dataset({"w": (("t", "u"), np.array([[13.0], [23.0], [33.0]], dtype=np.float32))}),
        path,
        mode="a",
        group="/a/b",
        append_dim="a/u",
    )
    assert rep_u_rel["appended_dim"] == "a/u"
    assert rep_u_rel["appended_count"] == 1

    # Tight-budget Dask streaming append along explicit root '/t' from /a/b.
    rep_t_stream = ncr.to_netcdf(
        xr.Dataset(
            {
                "w": (
                    ("t", "u"),
                    da.from_array(
                        np.array(
                            [
                                [40.0, 41.0, 42.0, 43.0, 44.0, 45.0],
                                [50.0, 51.0, 52.0, 53.0, 54.0, 55.0],
                            ],
                            dtype=np.float32,
                        ),
                        chunks=(1, 6),
                    ),
                )
            }
        ),
        path,
        mode="a",
        group="/a/b",
        append_dim="/t",
        max_mem_bytes=16,
    )
    assert rep_t_stream["appended_dim"] == "t"
    assert rep_t_stream["appended_count"] == 2
    assert rep_t_stream["windows_written"] > 1

    # Qualified ancestor region key update on /a/b/w.
    ncr.to_netcdf(
        xr.Dataset({"w": (("t", "u"), np.array([[99.0]], dtype=np.float32))}),
        path,
        mode="a",
        group="/a/b",
        region={"/t": slice(1, 2), "/a/u": slice(2, 3)},
    )

    expected_w = np.array(
        [
            [1.0, 2.0, 10.0, 11.0, 12.0, 13.0],
            [3.0, 4.0, 99.0, 21.0, 22.0, 23.0],
            [5.0, 6.0, 30.0, 31.0, 32.0, 33.0],
            [40.0, 41.0, 42.0, 43.0, 44.0, 45.0],
            [50.0, 51.0, 52.0, 53.0, 54.0, 55.0],
        ],
        dtype=np.float32,
    )
    with netCDF4.Dataset(path, "r") as chk:
        assert len(chk.dimensions["t"]) == 5
        assert len(chk["x"]) == 5
        assert len(chk.groups["a"].dimensions["u"]) == 6
        assert len(chk.groups["a"]["a_var"]) == 6
        np.testing.assert_allclose(
            np.asarray(chk.groups["a"].groups["b"]["w"][:]), expected_w, rtol=0, atol=0
        )

    with _open_xr_dataset(path, group="/a/b") as xr_ab:
        assert xr_ab.sizes["t"] == 5
        assert xr_ab.sizes["u"] == 6
        np.testing.assert_allclose(xr_ab["w"].values, expected_w, rtol=0, atol=0)


def test_subgroup_append_shadowed_dim_and_root_override_parity(tmp_path: Path) -> None:
    xr = pytest.importorskip("xarray")
    da = pytest.importorskip("dask.array")
    netCDF4 = pytest.importorskip("netCDF4")

    path = tmp_path / "shadowed_dim_override.nc"
    with netCDF4.Dataset(path, "w", format="NETCDF4") as ds:
        ds.createDimension("u", None)
        rv = ds.createVariable("root_v", "f4", ("u",))
        rv[:] = [1.0, 2.0]
        g = ds.createGroup("grp")
        # Create variables bound to inherited root /u before defining shadowing /grp/u.
        v_root = g.createVariable("from_root", "f4", ("u",))
        v_root[:] = [10.0, 20.0]
        s_root = g.createVariable("tag_root", str, ("u",))
        s_root[0] = "r0"
        s_root[1] = "r1"
        # Define local shadowing unlimited dimension /grp/u with distinct length.
        g.createDimension("u", None)
        v_local = g.createVariable("from_local", "f4", ("u",))
        v_local[:] = [100.0, 200.0, 300.0]
        s_local = g.createVariable("tag_local", str, ("u",))
        s_local[0] = "l0"
        s_local[1] = "l1"
        s_local[2] = "l2"

    # Unqualified append_dim='u' in group='grp' resolves to local shadowing /grp/u.
    rep_local = ncr.to_netcdf(
        xr.Dataset(
            {
                "from_local": ("u", np.array([400.0], dtype=np.float32)),
                "tag_local": ("u", np.array(["l3"], dtype=object)),
            }
        ),
        path,
        mode="a",
        group="grp",
        append_dim="u",
    )
    assert rep_local["appended_dim"] == "grp/u"
    assert rep_local["appended_count"] == 1

    # Explicit leading-slash append_dim='/u' overrides local /grp/u and targets root /u.
    rep_root = ncr.to_netcdf(
        xr.Dataset(
            {
                "from_root": ("u", np.array([30.0], dtype=np.float32)),
                "tag_root": ("u", np.array(["r2"], dtype=object)),
            }
        ),
        path,
        mode="a",
        group="grp",
        append_dim="/u",
    )
    assert rep_root["appended_dim"] == "u"
    assert rep_root["appended_count"] == 1

    # Tight-budget Dask streaming on both shadowed local 'u' and explicit root '/u'.
    rep_local_stream = ncr.to_netcdf(
        xr.Dataset(
            {
                "from_local": (
                    "u",
                    da.from_array(np.array([500.0, 600.0], dtype=np.float32), chunks=(1,)),
                ),
                "tag_local": (
                    "u",
                    da.from_array(np.array(["l4", "l5"], dtype=object), chunks=(1,)),
                ),
            }
        ),
        path,
        mode="a",
        group="grp",
        append_dim="u",
        max_mem_bytes=16,
    )
    assert rep_local_stream["appended_dim"] == "grp/u"
    assert rep_local_stream["appended_count"] == 2
    assert rep_local_stream["windows_written"] > 1

    rep_root_stream = ncr.to_netcdf(
        xr.Dataset(
            {
                "from_root": (
                    "u",
                    da.from_array(np.array([40.0, 50.0], dtype=np.float32), chunks=(1,)),
                ),
                "tag_root": (
                    "u",
                    da.from_array(np.array(["r3", "r4"], dtype=object), chunks=(1,)),
                ),
            }
        ),
        path,
        mode="a",
        group="grp",
        append_dim="/u",
        max_mem_bytes=16,
    )
    assert rep_root_stream["appended_dim"] == "u"
    assert rep_root_stream["appended_count"] == 2
    assert rep_root_stream["windows_written"] > 1

    # Mismatched target dim must fail cleanly without mutating either numeric or NC_STRING variables.
    with pytest.raises(ValueError, match="does not span dimension"):
        ncr.to_netcdf(
            xr.Dataset({"from_local": ("u", np.array([999.0], dtype=np.float32))}),
            path,
            mode="a",
            group="grp",
            append_dim="/u",
        )
    with pytest.raises(ValueError, match="does not span dimension"):
        ncr.to_netcdf(
            xr.Dataset({"tag_local": ("u", np.array(["bad"], dtype=object))}),
            path,
            mode="a",
            group="grp",
            append_dim="/u",
        )
    with pytest.raises(ValueError, match="does not span dimension"):
        ncr.to_netcdf(
            xr.Dataset({"tag_root": ("u", np.array(["bad"], dtype=object))}),
            path,
            mode="a",
            group="grp",
            append_dim="u",
        )
    for bad_dim in ("", "/", "../u"):
        with pytest.raises(ValueError, match="invalid append_dim"):
            ncr.to_netcdf(
                xr.Dataset({"from_local": ("u", np.array([1.0], dtype=np.float32))}),
                path,
                mode="a",
                group="grp",
                append_dim=bad_dim,
            )

    expected_local = np.array([100.0, 200.0, 300.0, 400.0, 500.0, 600.0], dtype=np.float32)
    expected_root = np.array([10.0, 20.0, 30.0, 40.0, 50.0], dtype=np.float32)
    with netCDF4.Dataset(path, "r") as chk:
        root_u_len = len(chk.dimensions["u"])
        assert root_u_len == 5
        assert len(chk["root_v"]) == 5
        np.testing.assert_allclose(
            np.asarray(chk["root_v"][:2]), np.array([1.0, 2.0], dtype=np.float32), rtol=0, atol=0
        )
        gchk = chk.groups["grp"]
        assert len(gchk.dimensions["u"]) == 6
        np.testing.assert_allclose(np.asarray(gchk["from_local"][:]), expected_local, rtol=0, atol=0)
        assert list(gchk["tag_local"][:]) == ["l0", "l1", "l2", "l3", "l4", "l5"]
        # Bound netCDF4 slice to root dim length because netCDF4-python resolves shape by local dim name.
        np.testing.assert_allclose(np.asarray(gchk["from_root"][:root_u_len]), expected_root, rtol=0, atol=0)
        assert list(gchk["tag_root"][:root_u_len]) == ["r0", "r1", "r2", "r3", "r4"]

    with ncr.Dataset(path, "r") as cds:
        assert len(cds.dimensions["u"]) == 5
        gcds = cds.groups["grp"]
        assert len(gcds.dimensions["u"]) == 6
        np.testing.assert_allclose(np.asarray(gcds["from_local"][:]), expected_local, rtol=0, atol=0)
        assert list(gcds["tag_local"][:]) == ["l0", "l1", "l2", "l3", "l4", "l5"]
        np.testing.assert_allclose(np.asarray(gcds["from_root"][:]), expected_root, rtol=0, atol=0)
        assert list(gcds["tag_root"][:]) == ["r0", "r1", "r2", "r3", "r4"]

    # Explicit leading-slash '/v' must NOT fall back into child group /only_child/v.
    child_only_path = tmp_path / "child_only_dim.nc"
    with netCDF4.Dataset(child_only_path, "w", format="NETCDF4") as ds:
        g = ds.createGroup("only_child")
        g.createDimension("v", None)
        vv = g.createVariable("y", "f4", ("v",))
        vv[:] = [1.0, 2.0]

    with pytest.raises(ValueError, match="dimension 'v' not found"):
        ncr.to_netcdf(
            xr.Dataset({"y": ("v", np.array([3.0], dtype=np.float32))}),
            child_only_path,
            mode="a",
            group="only_child",
            append_dim="/v",
        )

    # mode='a' without append_dim still creates a local shadowing dimension in a new subgroup.
    ncr.to_netcdf(
        xr.Dataset({"local_new": ("u", np.array([7.0, 8.0, 9.0, 10.0], dtype=np.float32))}),
        path,
        mode="a",
        group="/other_shadow",
    )
    with netCDF4.Dataset(path, "r") as chk:
        assert len(chk.dimensions["u"]) == 5
        assert len(chk.groups["other_shadow"].dimensions["u"]) == 4
        np.testing.assert_allclose(
            np.asarray(chk.groups["other_shadow"]["local_new"][:]),
            np.array([7.0, 8.0, 9.0, 10.0], dtype=np.float32),
            rtol=0,
            atol=0,
        )


def test_subgroup_append_inherited_dim_nc_string_and_streaming_parity(tmp_path: Path) -> None:
    xr = pytest.importorskip("xarray")
    da = pytest.importorskip("dask.array")
    netCDF4 = pytest.importorskip("netCDF4")

    path = tmp_path / "subgroup_inherited_string.nc"
    with netCDF4.Dataset(path, "w", format="NETCDF4") as ds:
        ds.createDimension("t", None)
        ds.createDimension("fixed_x", 2)
        rx = ds.createVariable("rx", "f4", ("t",))
        rx[:] = [1.0, 2.0]
        g = ds.createGroup("grp")
        gs = g.createVariable("msg", str, ("t",))
        gs[0] = "s0"
        gs[1] = "s1"
        gfix = g.createVariable("fixed_msg", str, ("fixed_x",))
        gfix[0] = "f0"
        gfix[1] = "f1"

    # Fixed-size inherited dimension must be rejected for string-only append_dim.
    with pytest.raises(ValueError, match="fixed-size"):
        ncr.to_netcdf(
            xr.Dataset({"fixed_msg": ("fixed_x", np.array(["f2"], dtype=object))}),
            path,
            mode="a",
            group="grp",
            append_dim="fixed_x",
        )

    # Eager string-only append along inherited root unlimited dim 't'.
    rep_eager = ncr.to_netcdf(
        xr.Dataset({"msg": ("t", np.array(["s2"], dtype=object))}),
        path,
        mode="a",
        group="grp",
        append_dim="t",
    )
    assert rep_eager["appended_dim"] == "t"
    assert rep_eager["appended_count"] == 1

    # Alternating netCDF4 append on /grp/msg and root /rx.
    with netCDF4.Dataset(path, "a") as ds:
        assert len(ds.dimensions["t"]) == 3
        assert len(ds["rx"]) == 3
        ds["rx"][2] = 3.0
        ds["rx"][3] = 4.0
        ds.groups["grp"]["msg"][3] = "s3"

    # Forced tight-budget Dask streaming string-only append proving multi-slab execution.
    rep_stream = ncr.to_netcdf(
        xr.Dataset(
            {
                "msg": (
                    "t",
                    da.from_array(np.array(["s4", "s5", "s6"], dtype=object), chunks=(1,)),
                )
            }
        ),
        path,
        mode="a",
        group="grp",
        append_dim="t",
        max_mem_bytes=16,
    )
    assert rep_stream["appended_dim"] == "t"
    assert rep_stream["appended_count"] == 3
    assert rep_stream["windows_written"] > 1

    expected_msgs = ["s0", "s1", "s2", "s3", "s4", "s5", "s6"]
    with netCDF4.Dataset(path, "r") as chk:
        assert len(chk.dimensions["t"]) == 7
        assert len(chk["rx"]) == 7
        np.testing.assert_allclose(
            np.asarray(chk["rx"][:4]), np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32), rtol=0, atol=0
        )
        assert np.all(np.ma.getmaskarray(chk["rx"][:])[4:])
        assert list(chk.groups["grp"]["msg"][:]) == expected_msgs

    with _open_xr_dataset(path, group="/grp") as xr_grp:
        assert xr_grp.sizes["t"] == 7
        assert list(xr_grp["msg"].values) == expected_msgs

    with _open_xr_dataset(path) as xr_root, xr.open_dataset(path, engine="netcdf4") as ref_root:
        assert xr_root.sizes["t"] == 7
        np.testing.assert_allclose(
            xr_root["rx"].values, ref_root["rx"].values, rtol=0, atol=0, equal_nan=True
        )
        np.testing.assert_allclose(
            xr_root["rx"].values[:4], np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32), rtol=0, atol=0
        )

    with ncr.Dataset(path, "r") as cds:
        assert len(cds.dimensions["t"]) == 7
        assert np.all(np.ma.getmaskarray(cds["rx"][:])[4:])


def test_subgroup_append_2d_nc_string_shape_and_dtype_validation_parity(tmp_path: Path) -> None:
    xr = pytest.importorskip("xarray")
    da = pytest.importorskip("dask.array")
    netCDF4 = pytest.importorskip("netCDF4")

    path = tmp_path / "subgroup_2d_string_validation.nc"
    with netCDF4.Dataset(path, "w", format="NETCDF4") as ds:
        ds.createDimension("t", None)
        ds.createDimension("k", 2)
        rx = ds.createVariable("rx", "f4", ("t",))
        rx[:] = [1.0, 2.0]
        g = ds.createGroup("grp")
        gv = g.createVariable("num", "f4", ("t",))
        gv[:] = [10.0, 20.0]
        gs = g.createVariable("s_tk", str, ("t", "k"))
        gs[0, 0] = "a0"
        gs[0, 1] = "b0"
        gs[1, 0] = "a1"
        gs[1, 1] = "b1"

    # Smaller and larger non-append axis extents must fail before any disk mutation (eager & streaming).
    for bad_k in (1, 3):
        bad_arr = np.array([["bad"] * bad_k], dtype=object)
        with pytest.raises(ValueError, match="non-append extent"):
            ncr.to_netcdf(
                xr.Dataset(
                    {
                        "num": ("t", np.array([99.0], dtype=np.float32)),
                        "s_tk": (("t", "k"), bad_arr),
                    }
                ),
                path,
                mode="a",
                group="grp",
                append_dim="t",
            )
        with pytest.raises(ValueError, match="non-append extent"):
            ncr.to_netcdf(
                xr.Dataset(
                    {
                        "num": ("t", da.from_array(np.array([99.0], dtype=np.float32), chunks=(1,))),
                        "s_tk": (("t", "k"), da.from_array(bad_arr, chunks=(1, bad_k))),
                    }
                ),
                path,
                mode="a",
                group="grp",
                append_dim="t",
                max_mem_bytes=16,
            )

    # On-disk dtype mismatch on a string input must fail before mutating sibling numeric vars.
    with pytest.raises(TypeError, match="expected 'string'"):
        ncr.to_netcdf(
            xr.Dataset({"num": ("t", np.array(["not_a_float"], dtype=object))}),
            path,
            mode="a",
            group="grp",
            append_dim="t",
        )

    # Verify zero mutation occurred after all rejected calls.
    with netCDF4.Dataset(path, "r") as chk:
        assert len(chk.dimensions["t"]) == 2
        np.testing.assert_allclose(
            np.asarray(chk.groups["grp"]["num"][:]), np.array([10.0, 20.0], dtype=np.float32), rtol=0, atol=0
        )
        assert chk.groups["grp"]["s_tk"][:].tolist() == [["a0", "b0"], ["a1", "b1"]]

    # Valid eager + tight-budget multi-slab streaming appends on 2D NC_STRING along inherited root 't'.
    rep_eager = ncr.to_netcdf(
        xr.Dataset(
            {
                "num": ("t", np.array([30.0], dtype=np.float32)),
                "s_tk": (("t", "k"), np.array([["a2", "b2"]], dtype=object)),
            }
        ),
        path,
        mode="a",
        group="grp",
        append_dim="t",
    )
    assert rep_eager["appended_dim"] == "t"
    assert rep_eager["appended_count"] == 1

    rep_stream = ncr.to_netcdf(
        xr.Dataset(
            {
                "num": ("t", da.from_array(np.array([40.0, 50.0], dtype=np.float32), chunks=(1,))),
                "s_tk": (
                    ("t", "k"),
                    da.from_array(np.array([["a3", "b3"], ["a4", "b4"]], dtype=object), chunks=(1, 2)),
                ),
            }
        ),
        path,
        mode="a",
        group="grp",
        append_dim="t",
        max_mem_bytes=16,
    )
    assert rep_stream["appended_dim"] == "t"
    assert rep_stream["appended_count"] == 2
    assert rep_stream["windows_written"] > 1

    expected_num = np.array([10.0, 20.0, 30.0, 40.0, 50.0], dtype=np.float32)
    expected_s = [["a0", "b0"], ["a1", "b1"], ["a2", "b2"], ["a3", "b3"], ["a4", "b4"]]
    with netCDF4.Dataset(path, "r") as chk:
        assert len(chk.dimensions["t"]) == 5
        assert len(chk["rx"]) == 5
        np.testing.assert_allclose(np.asarray(chk.groups["grp"]["num"][:]), expected_num, rtol=0, atol=0)
        assert chk.groups["grp"]["s_tk"][:].tolist() == expected_s

    with _open_xr_dataset(path, group="/grp") as xr_grp:
        assert xr_grp.sizes["t"] == 5
        assert xr_grp.sizes["k"] == 2
        np.testing.assert_allclose(xr_grp["num"].values, expected_num, rtol=0, atol=0)
        assert xr_grp["s_tk"].values.tolist() == expected_s


def test_mode_x_non_atomic_avoids_placeholder_reopen_and_preserves_existing_across_writers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os

    xr = pytest.importorskip("xarray")
    da = pytest.importorskip("dask.array")
    from netcdfrust import compat_h5py
    from netcdfrust.xarray_plugin import open_writable_store

    opened_excl_paths: list[str] = []
    orig_os_open = os.open

    def _spy_os_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        if flags & os.O_EXCL:
            opened_excl_paths.append(os.fspath(path))
        return orig_os_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", _spy_os_open)

    sentinel = b"existing-sentinel-bytes"
    ds_plain = xr.Dataset({"v": ("x", np.arange(4, dtype=np.float32))})
    ds_stream = xr.Dataset({"v": ("x", da.from_array(np.arange(4, dtype=np.float32), chunks=(2,)))})
    ds_mixed_stream = xr.Dataset(
        {
            "v": ("x", da.from_array(np.arange(4, dtype=np.float32), chunks=(2,))),
            "s": ("x", np.array(["a", "b", "c", "d"], dtype=object)),
        }
    )
    dt_plain = xr.DataTree.from_dict({"/": ds_plain})
    dt_stream = xr.DataTree.from_dict({"/": ds_stream})
    dt_mixed = xr.DataTree.from_dict({"/": ds_mixed_stream})
    cdl_path = tmp_path / "sample.cdl"
    cdl_path.write_text("netcdf sample { dimensions: x = 2; variables: int v(x); data: v = 7, 8; }\n")

    def _write_compat_classic(p: Path) -> None:
        with ncr.Dataset(p, "x", format="NETCDF3_CLASSIC") as ds:
            ds.createDimension("x", 2)
            v = ds.createVariable("v", "i4", ("x",))
            v[:] = [1, 2]

    def _write_compat_h5py(p: Path) -> None:
        with compat_h5py.File(p, "x") as hf:
            hf.create_dataset("v", data=np.array([1, 2], dtype=np.int32))

    def _write_writable_store(p: Path) -> None:
        store = open_writable_store(p, mode="x", format="NETCDF4")
        try:
            ds_plain.dump_to_store(store)
        finally:
            store.close()

    cases: list[tuple[str, Any]] = [
        ("to_netcdf_plain", lambda p: ncr.to_netcdf(ds_plain, p, mode="x", atomic=False)),
        ("to_netcdf_group", lambda p: ncr.to_netcdf(ds_plain, p, mode="x", group="/g", atomic=False)),
        ("to_netcdf_stream", lambda p: ncr.to_netcdf(ds_stream, p, mode="x", atomic=False)),
        ("to_netcdf_stream_mixed", lambda p: ncr.to_netcdf(ds_mixed_stream, p, mode="x", atomic=False)),
        ("datatree_plain", lambda p: ncr.datatree_to_netcdf(dt_plain, p, mode="x", atomic=False)),
        ("datatree_stream", lambda p: ncr.datatree_to_netcdf(dt_stream, p, mode="x", atomic=False)),
        ("datatree_mixed", lambda p: ncr.datatree_to_netcdf(dt_mixed, p, mode="x", atomic=False)),
        ("writable_store", _write_writable_store),
        ("compat_classic", _write_compat_classic),
        (
            "compat_fromcdl",
            lambda p: ncr.Dataset.fromcdl(cdl_path, p, mode="x", format="NETCDF3_CLASSIC").close(),
        ),
        ("compat_h5py", _write_compat_h5py),
    ]

    for label, writer_fn in cases:
        fresh = tmp_path / f"{label}_fresh.nc"
        writer_fn(fresh)
        assert fresh.exists(), label

        existing = tmp_path / f"{label}_existing.nc"
        existing.write_bytes(sentinel)
        with pytest.raises(FileExistsError):
            writer_fn(existing)
        assert existing.read_bytes() == sentinel, label

    # Verify zero Python os.open(..., O_EXCL) placeholder calls occurred.
    assert opened_excl_paths == []

    # Simulate a TOCTOU race where the target appears after Python os.path.exists checks.
    orig_exists = os.path.exists
    for label, writer_fn in cases:
        raced = tmp_path / f"{label}_raced.nc"
        raced.write_bytes(sentinel)
        monkeypatch.setattr(
            os.path,
            "exists",
            lambda p, _target=str(raced), _orig=orig_exists: False if os.fspath(p) == _target else _orig(p),
        )
        try:
            with pytest.raises(FileExistsError):
                writer_fn(raced)
        finally:
            monkeypatch.setattr(os.path, "exists", orig_exists)
        assert raced.read_bytes() == sentinel, f"raced {label} overwrote existing file"

    # Direct Rust write_netcdf_dataset(mode='x', atomic=False) raises FileExistsError (not RuntimeError).
    from netcdfrust._netcdfrust_rs import write_netcdf_dataset

    direct_existing = tmp_path / "direct_write_dataset_existing.nc"
    direct_existing.write_bytes(sentinel)
    raw_payload = np.arange(4, dtype=np.float32).tobytes()
    with pytest.raises(FileExistsError):
        write_netcdf_dataset(
            str(direct_existing),
            [("x", 4)],
            [{"name": "v", "dims": ["x"], "dtype": "f4", "shape": [4], "data": raw_payload}],
            mode="x",
            atomic=False,
        )
    assert direct_existing.read_bytes() == sentinel

    # Mixed Nc4Editor streaming path with mode='x', atomic=True preserves existing files.
    mixed_atomic_target = tmp_path / "mixed_atomic.nc"
    ncr.to_netcdf(ds_mixed_stream, mixed_atomic_target, mode="x", atomic=True)
    assert mixed_atomic_target.exists()
    mixed_existing = tmp_path / "mixed_atomic_existing.nc"
    mixed_existing.write_bytes(sentinel)
    with pytest.raises(FileExistsError):
        ncr.to_netcdf(ds_mixed_stream, mixed_existing, mode="x", atomic=True)
    assert mixed_existing.read_bytes() == sentinel
