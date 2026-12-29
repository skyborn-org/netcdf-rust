"""Tests for Issue #257: Nc4Editor/compat in-place gaps, _NCProperties, and datatree_to_netcdf."""

from __future__ import annotations

import io
import pathlib
import sys
from typing import Any

import numpy as np
import pytest
import xarray as xr

import netcdfrust
from netcdfrust import compat
from netcdfrust.mfdatatree import datatree_to_netcdf

netCDF4 = pytest.importorskip("netCDF4")

try:
    import h5py  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional runtime dependency
    h5py = None

try:
    import h5netcdf
except ImportError:  # pragma: no cover - optional runtime dependency
    h5netcdf = None

# h5netcdf.File() defaults to the h5py backend; skip optional cross-checks if absent.
if h5netcdf is not None and h5py is None:
    h5netcdf = None


def _non_native_endian() -> str:
    return "big" if sys.byteorder == "little" else "little"


def _read_nc_properties(path: pathlib.Path) -> str | None:
    if h5py is not None:
        with h5py.File(path, "r") as f:
            raw = f.attrs.get("_NCProperties")
            if raw is None:
                return None
            return raw.decode("utf-8") if isinstance(raw, (bytes, np.bytes_)) else str(raw)
    return None


def _assert_nc_properties_valid(path: pathlib.Path) -> None:
    with netcdfrust.Dataset(path, "r") as rs, netCDF4.Dataset(path, "r") as nc:
        assert "_NCProperties" not in rs.ncattrs()
        assert "_NCProperties" not in nc.ncattrs()
    props = _read_nc_properties(path)
    if props is not None:
        assert props.startswith("version=2,"), f"unexpected _NCProperties: {props!r}"
        assert "netcdf=" in props and "hdf5=" in props


def test_inplace_renames_dimension_variable_group_and_validation(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "renames.nc"
    base_data = np.arange(16, dtype=np.float32).reshape(4, 4)
    child_data = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    shadow_data = np.array([100, 200], dtype=np.int32)
    with netCDF4.Dataset(path, "w", format="NETCDF4") as nc:
        nc.createDimension("x", 4)
        nc.createDimension("y", 4)
        nc.createDimension("z", 3)
        v = nc.createVariable("temp", "f4", ("y", "x"), chunksizes=(2, 2), zlib=True)
        v[:] = base_data
        zc = nc.createVariable("z", "f8", ("z",))
        zc[:] = np.array([0.0, 1.0, 2.0], dtype=np.float64)
        stay = nc.createVariable("untouched", "i4", ("y", "x"), chunksizes=(2, 2), zlib=True)
        stay[:] = np.arange(16, dtype=np.int32).reshape(4, 4)

        g = nc.createGroup("grp")
        g.note = "orig"
        gv = g.createVariable("inherited", "f8", ("x",))
        gv[:] = child_data
        sub = g.createGroup("deep")
        sub.createDimension("k", 2)
        sv = sub.createVariable("leaf", "i4", ("k",))
        sv[:] = np.array([7, 8], dtype=np.int32)

        sh = nc.createGroup("shadow")
        sh.createDimension("x", 2)
        shv = sh.createVariable("local", "i4", ("x",))
        shv[:] = shadow_data

    before_manifest = netcdfrust.NcFileHandle.open(str(path)).variable_manifest("untouched")
    before_bytes = path.read_bytes()

    with compat.Dataset(path, "r") as ro:
        with pytest.raises(RuntimeError, match="read-only"):
            ro.renameVariable("temp", "t2")
        with pytest.raises(RuntimeError, match="read-only"):
            ro.renameDimension("y", "lat")
        with pytest.raises(RuntimeError, match="read-only"):
            ro.renameGroup("grp", "g2")

    with compat.Dataset(path, "r+") as ds:
        with pytest.raises(KeyError):
            ds.renameVariable("missing_var", "x2")
        with pytest.raises(KeyError):
            ds.renameDimension("missing_dim", "d2")
        with pytest.raises(KeyError):
            ds.renameGroup("missing_grp", "g2")
        with pytest.raises(RuntimeError, match="already in use|name in use"):
            ds.renameVariable("temp", "untouched")
        with pytest.raises(RuntimeError, match="already in use|name in use"):
            ds.renameDimension("y", "x")
        with pytest.raises(RuntimeError, match="already in use|name in use"):
            ds.renameGroup("grp", "shadow")

        # Rename non-coord dimension, coord var, its detached dimension, data var (longer name), and nested group.
        ds.renameDimension("y", "latitude_index")
        ds.renameVariable("temp", "temperature_2m_long")
        ds.renameVariable("z", "z_coord_orig")
        ds.renameDimension("z", "zeta")
        ds.renameGroup("grp", "renamed_group")
        assert ds.groups["renamed_group"].groups["deep"].path == "/renamed_group/deep"
        assert ds["temperature_2m_long"].dimensions == ("latitude_index", "x")
        assert ds.groups["shadow"]["local"].dimensions == ("x",)

        # Rename dimension whose coordinate variable is not shadowed.
        ds.renameDimension("x", "lon")
        assert ds["temperature_2m_long"].dimensions == ("latitude_index", "lon")
        assert ds.groups["renamed_group"]["inherited"].dimensions == ("lon",)
        assert ds.groups["shadow"]["local"].dimensions == ("x",)

        # Coordinate variable demotion + subsequent dimension rename preserve both cleanly.
        assert "z_coord_orig" in ds.variables
        assert "z" not in ds.variables
        assert "zeta" in ds.dimensions
        assert "z" not in ds.dimensions
        assert ds.variables["z_coord_orig"].dimensions == ("zeta",)

        # Mutate variable inside renamed nested group after rename.
        ds["/renamed_group/deep/leaf"][:] = np.array([11, 22], dtype=np.int32)

    after_manifest = netcdfrust.NcFileHandle.open(str(path)).variable_manifest("untouched")
    after_bytes = path.read_bytes()
    np.testing.assert_array_equal(before_manifest["offsets"], after_manifest["offsets"])
    for off, length in zip(before_manifest["offsets"], before_manifest["lengths"], strict=True):
        assert (
            before_bytes[int(off) : int(off) + int(length)] == after_bytes[int(off) : int(off) + int(length)]
        )

    with compat.Dataset(path, "r") as check_rs:
        assert "zeta" in check_rs.dimensions and check_rs.dimensions["zeta"].size == 3
        assert "z" not in check_rs.dimensions
        assert "z_coord_orig" in check_rs.variables
        assert check_rs.variables["z_coord_orig"].dimensions == ("zeta",)
        np.testing.assert_array_equal(check_rs.variables["z_coord_orig"][:], np.array([0.0, 1.0, 2.0]))

    with netCDF4.Dataset(path, "r") as check:
        assert "temperature_2m_long" in check.variables
        assert "temp" not in check.variables
        assert "latitude_index" in check.dimensions and "y" not in check.dimensions
        assert "lon" in check.dimensions and "x" not in check.dimensions
        assert "zeta" in check.dimensions and check.dimensions["zeta"].size == 3
        assert "z" not in check.dimensions
        assert "z_coord_orig" in check.variables
        assert check["z_coord_orig"].dimensions == ("zeta",)
        np.testing.assert_array_equal(check["z_coord_orig"][:], np.array([0.0, 1.0, 2.0]))
        assert "renamed_group" in check.groups and "grp" not in check.groups
        assert check["temperature_2m_long"].dimensions == ("latitude_index", "lon")
        np.testing.assert_array_equal(check["temperature_2m_long"][:], base_data)
        np.testing.assert_array_equal(check["/renamed_group/inherited"][:], child_data)
        np.testing.assert_array_equal(check["/renamed_group/deep/leaf"][:], np.array([11, 22]))
        np.testing.assert_array_equal(check["/shadow/local"][:], shadow_data)
        assert check.groups["renamed_group"].note == "orig"

    if h5netcdf is not None:
        with h5netcdf.File(path, "r") as hf:
            np.testing.assert_array_equal(hf["temperature_2m_long"][:], base_data)
            np.testing.assert_array_equal(hf["/renamed_group/deep/leaf"][:], np.array([11, 22]))
    _assert_nc_properties_valid(path)


def test_inplace_rename_coord_dimension_and_quantized_var(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "coord_and_q.nc"
    with compat.Dataset(path, "w", format="NETCDF4") as ds:
        ds.createDimension("t", 4)
        tv = ds.createVariable("t", "f8", ("t",))
        tv[:] = np.array([0.0, 1.0, 2.0, 3.0])
        qv = ds.createVariable("q", "f4", ("t",), chunksizes=(2,), zlib=True, significant_digits=3)
        qv[:] = np.array([1.23456, 2.34567, 3.45678, 4.56789], dtype=np.float32)

    with compat.Dataset(path, "r+") as ds:
        ds.renameDimension("t", "time")
        assert "time" in ds.dimensions
        ds["q"][0] = np.float32(9.87654)

    with compat.Dataset(path, "r") as rs, netCDF4.Dataset(path, "r") as nc:
        assert "time" in rs.dimensions and "time" in nc.dimensions
        np.testing.assert_array_equal(rs["time"][:], np.array([0.0, 1.0, 2.0, 3.0]))
        np.testing.assert_array_equal(rs["q"][:], nc["q"][:])
        assert abs(float(rs["q"][0]) - 9.87654) < 0.05


@pytest.mark.parametrize(
    "compression",
    [
        "zstd",
        "bzip2",
        "lz4",
        "blosc_lz4",
        "blosc_zstd",
        "blosc2_zstd",
        "bitshuffle",
        "bitshuffle_lz4",
        "bitshuffle_zstd",
    ],
)
def test_non_zlib_filters_write_and_inplace_partial_updates(
    tmp_path: pathlib.Path,
    compression: str,
) -> None:
    data = np.linspace(0.0, 63.0, 64, dtype=np.float32).reshape(8, 8)
    path_w = tmp_path / f"w_{compression}.nc"
    with compat.Dataset(path_w, "w", format="NETCDF4") as ds:
        ds.createDimension("y", 8)
        ds.createDimension("x", 8)
        v = ds.createVariable(
            "field",
            "f4",
            ("y", "x"),
            chunksizes=(4, 4),
            compression=compression,
            complevel=3,
        )
        flt_info = v.filters()
        assert flt_info is not None
        if compression == "zstd":
            assert flt_info["zstd"] is True
        elif compression == "bzip2":
            assert flt_info["bzip2"] is True
        elif compression.startswith("blosc"):
            assert flt_info["blosc"] is True
        v[:] = data

    # Open in r+ mode: partial-chunk write + brand-new non-zlib variable.
    expected = data.copy()
    expected[1:3, 1:3] = -42.0
    extra_data = np.arange(16, dtype=np.int32).reshape(4, 4)
    with compat.Dataset(path_w, "r+") as ds:
        ds["field"][1:3, 1:3] = -42.0
        # Default chunksizes=None triggers auto-chunking for filtered variables.
        ev = ds.createVariable(
            "extra",
            "i4",
            ("y", "x"),
            compression=compression,
            complevel=2,
        )
        ev[0:4, 0:4] = extra_data

    with compat.Dataset(path_w, "r") as rs:
        np.testing.assert_array_equal(rs["field"][:], expected)
        np.testing.assert_array_equal(rs["extra"][0:4, 0:4], extra_data)

    # Confirm netCDF4 can decode when the host libhdf5 ships the plugin.
    try:
        with netCDF4.Dataset(path_w, "r") as nc:
            np.testing.assert_array_equal(nc["field"][:], expected)
    except (OSError, RuntimeError):
        pass
    _assert_nc_properties_valid(path_w)


@pytest.mark.parametrize("dtype_str", ["i2", "i4", "i8", "f4", "f8"])
def test_non_native_endianness_write_and_inplace_edits(
    tmp_path: pathlib.Path,
    dtype_str: str,
) -> None:
    alt_endian = _non_native_endian()
    path = tmp_path / f"endian_{dtype_str}.nc"
    np_dt = np.dtype(dtype_str)
    vals = np.arange(1, 13, dtype=np_dt).reshape(3, 4)
    fv = np_dt.type(-99)

    with compat.Dataset(path, "w", format="NETCDF4") as ds:
        ds.createDimension("t", None)
        ds.createDimension("x", 4)
        v = ds.createVariable(
            "arr",
            dtype_str,
            ("t", "x"),
            endian=alt_endian,
            chunksizes=(2, 4),
            fill_value=fv,
        )
        assert v.endian() == alt_endian
        v[:] = vals

    # Append & create a second non-native variable in place.
    new_row = np.array([[100, 101, 102, 103]], dtype=np_dt)
    with compat.Dataset(path, "r+") as ds:
        ds["arr"][1, 2] = np_dt.type(77)
        ds["arr"][3:4, :] = new_row
        v2 = ds.createVariable("added", dtype_str, ("x",), endian=alt_endian, contiguous=True)
        assert v2.endian() == alt_endian
        v2[:] = np.array([5, 6, 7, 8], dtype=np_dt)

    expected = vals.copy()
    expected[1, 2] = np_dt.type(77)
    expected = np.concatenate([expected, new_row], axis=0)

    with compat.Dataset(path, "r") as rs, netCDF4.Dataset(path, "r") as nc:
        assert rs["arr"].endian() == alt_endian
        assert nc["arr"].endian() == alt_endian
        assert rs["added"].endian() == alt_endian
        assert nc["added"].endian() == alt_endian
        np.testing.assert_array_equal(rs["arr"][:], expected)
        np.testing.assert_array_equal(nc["arr"][:], expected)
        np.testing.assert_array_equal(rs["added"][:], np.array([5, 6, 7, 8], dtype=np_dt))
        np.testing.assert_array_equal(nc["added"][:], np.array([5, 6, 7, 8], dtype=np_dt))

    if h5netcdf is not None:
        with h5netcdf.File(path, "r") as hf:
            np.testing.assert_array_equal(hf["arr"][:], expected)
            np.testing.assert_array_equal(hf["added"][:], np.array([5, 6, 7, 8], dtype=np_dt))

    # Open a non-native file authored by netCDF4 itself and edit in place.
    nc_path = tmp_path / f"nc_endian_{dtype_str}.nc"
    with netCDF4.Dataset(nc_path, "w", format="NETCDF4") as nc:
        nc.createDimension("t", None)
        nc.createDimension("x", 4)
        v = nc.createVariable("v", dtype_str, ("t", "x"), endian=alt_endian, chunksizes=(2, 4))
        v[:] = vals
    with compat.Dataset(nc_path, "r+") as ds:
        ds["v"][0, 1] = np_dt.type(55)
        ds["v"][3, :] = new_row[0]
    expected_nc = vals.copy()
    expected_nc[0, 1] = np_dt.type(55)
    expected_nc = np.concatenate([expected_nc, new_row], axis=0)
    with netCDF4.Dataset(nc_path, "r") as nc:
        assert nc["v"].endian() == alt_endian
        np.testing.assert_array_equal(nc["v"][:], expected_nc)


def test_inplace_vlen_string_and_vltype_updates(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "vlen_inplace.nc"
    with netCDF4.Dataset(path, "w", format="NETCDF4") as nc:
        nc.createDimension("n", 6)
        sv = nc.createVariable("labels", str, ("n",), chunksizes=(3,), zlib=True)
        sv[:] = np.array(["zero", "one", "two", "three", "four", "five"], dtype=object)

        vt = nc.createVLType(np.int32, "vlen_i32")
        vv = nc.createVariable("seqs", vt, ("n",), chunksizes=(3,))
        vv[0] = np.array([1, 2], dtype=np.int32)
        vv[1] = np.array([], dtype=np.int32)
        vv[2] = np.array([3, 4, 5], dtype=np.int32)
        vv[3] = np.array([6], dtype=np.int32)
        vv[4] = np.array([7, 8], dtype=np.int32)
        vv[5] = np.array([9, 10, 11, 12], dtype=np.int32)

    with compat.Dataset(path, "r+") as ds:
        # Scalar, strided, fancy, empty string, and UTF-8 updates on existing NC_STRING.
        ds["labels"][1] = "café 世界"
        ds["labels"][2:6:2] = ["TWO", ""]
        ds["labels"][[0, 5]] = ["ZERO", "FIVE"]

        # Scalar, empty sequence, strided, fancy, and boolean-mask ragged updates on NC_VLEN / NC_STRING.
        ds["seqs"][0] = np.array([10, 20, 30], dtype=np.int32)
        ds["seqs"][2:6:2] = [np.array([], dtype=np.int32), np.array([70, 80], dtype=np.int32)]
        ds["seqs"][[1, 5]] = [np.array([11], dtype=np.int32), np.array([99, 100], dtype=np.int32)]
        bool_mask = np.array([False, True, False, True, False, False])
        ds["labels"][bool_mask] = ["café 世界", "BOOL_THREE"]
        ds["seqs"][bool_mask] = [
            np.array([41, 42], dtype=np.int32),
            np.array([61], dtype=np.int32),
        ]

        # Create brand-new contiguous string and chunked big-endian vlen in r+ mode.
        new_s = ds.createVariable("new_s", str, ("n",), contiguous=True)
        new_s[0] = "alpha"
        new_s[3] = "beta"
        be_vt = ds.createVLType(np.float32, "vlen_f32")
        new_v = ds.createVariable("new_v", be_vt, ("n",), chunksizes=(3,), endian=_non_native_endian())
        new_v[0] = np.array([1.5, 2.5], dtype=np.float32)
        new_v[4] = np.array([3.5], dtype=np.float32)

    with netCDF4.Dataset(path, "r") as nc, compat.Dataset(path, "r") as rs:
        expected_labels = ["ZERO", "café 世界", "TWO", "BOOL_THREE", "", "FIVE"]
        assert list(nc["labels"][:]) == expected_labels
        assert list(rs["labels"][:]) == expected_labels
        expected_seqs = [
            np.array([10, 20, 30], dtype=np.int32),
            np.array([41, 42], dtype=np.int32),
            np.array([], dtype=np.int32),
            np.array([61], dtype=np.int32),
            np.array([70, 80], dtype=np.int32),
            np.array([99, 100], dtype=np.int32),
        ]
        for i, exp in enumerate(expected_seqs):
            np.testing.assert_array_equal(nc["seqs"][i], exp)
            np.testing.assert_array_equal(rs["seqs"][i], exp)

        assert list(nc["new_s"][:]) == ["alpha", "", "", "beta", "", ""]
        assert list(rs["new_s"][:]) == ["alpha", "", "", "beta", "", ""]
        np.testing.assert_array_equal(nc["new_v"][0], np.array([1.5, 2.5], dtype=np.float32))
        np.testing.assert_array_equal(nc["new_v"][4], np.array([3.5], dtype=np.float32))
        assert len(nc["new_v"][1]) == 0
        np.testing.assert_array_equal(rs["new_v"][0], np.array([1.5, 2.5], dtype=np.float32))
        np.testing.assert_array_equal(rs["new_v"][4], np.array([3.5], dtype=np.float32))

    if h5netcdf is not None:
        with h5netcdf.File(path, "r") as hf:
            vals = [v.decode("utf-8") if isinstance(v, bytes) else v for v in hf["labels"][:]]
            assert vals == ["ZERO", "café 世界", "TWO", "BOOL_THREE", "", "FIVE"]


def test_inplace_strided_fancy_bool_and_reopened_udt(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "indexing_inplace.nc"
    base3d = np.arange(3 * 4 * 6, dtype=np.int32).reshape(3, 4, 6)
    with compat.Dataset(path, "w", format="NETCDF4") as ds:
        ds.createDimension("t", 3)
        ds.createDimension("y", 4)
        ds.createDimension("x", 6)
        ds.createDimension("u", None)
        v = ds.createVariable("cube", "i4", ("t", "y", "x"), chunksizes=(2, 2, 3), zlib=True)
        v[:] = base3d
        uv = ds.createVariable("grow", "f4", ("u",), chunksizes=(4,))
        uv[:] = np.array([0.0, 1.0], dtype=np.float32)

        ct_dt = np.dtype([("id", "<i4"), ("val", "<f4")])
        ct = ds.createCompoundType(ct_dt, "rec")
        cv = ds.createVariable("records", ct, ("y",))
        cv[:] = np.array([(i, float(i) * 0.5) for i in range(4)], dtype=ct_dt)

    expected = base3d.copy()
    with compat.Dataset(path, "r+") as ds:
        # Positive step strided slice.
        ds["cube"][0, 0:4:2, 1:6:2] = 100
        expected[0, 0:4:2, 1:6:2] = 100

        # Negative step strided slice.
        ds["cube"][2, 3:0:-2, ::-2] = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int32)
        expected[2, 3:0:-2, ::-2] = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int32)

        # Orthogonal/outer 2-D fancy selection (no NumPy axis hoisting!).
        outer_vals = np.array([[200, 201], [202, 203]], dtype=np.int32)
        ds["cube"][1, [0, 3], [1, 4]] = outer_vals
        expected[np.ix_([1], [0, 3], [1, 4])] = outer_vals.reshape(1, 2, 2)

        # Mixed strided + int + fancy separated by scalar int axis.
        mixed_vals = np.array([[300, 301], [302, 303]], dtype=np.int32)
        ds["cube"][0:3:2, 2, [0, 5]] = mixed_vals
        expected[np.ix_([0, 2], [2], [0, 5])] = mixed_vals.reshape(2, 1, 2)

        # 1-D boolean mask & empty no-op & out-of-bounds validation.
        ds["cube"][1, np.array([False, True, False, False]), 0:2] = 400
        expected[1, 1, 0:2] = 400
        ds["cube"][0, [], 0:2] = 999
        ds["cube"][0, 2:2:2, :] = 999
        with pytest.raises(IndexError):
            ds["cube"][0, [0, 99], 0] = 1

        # Unlimited dimension strided extension.
        ds["grow"][0:6:2] = np.array([10.0, 20.0, 30.0], dtype=np.float32)

        # Reopened compound variable updated via Mapping (full + partial) on fancy indices.
        ds["records"][[1, 3]] = [{"id": 10, "val": 10.5}, {"id": 30, "val": 30.5}]
        ds["records"][[1, 3]] = {"id": [11, 31], "val": [11.5, 31.5]}
        ds["records"][[1, 3]] = {"val": [99.0, 88.0]}

    with netCDF4.Dataset(path, "r") as nc, compat.Dataset(path, "r") as rs:
        np.testing.assert_array_equal(nc["cube"][:], expected)
        np.testing.assert_array_equal(rs["cube"][:], expected)
        expected_grow = np.array([10.0, 1.0, 20.0, compat.default_fillvals["f4"], 30.0], dtype=np.float32)
        rs["grow"].set_auto_mask(False)
        nc["grow"].set_auto_mask(False)
        np.testing.assert_array_equal(rs["grow"][:], expected_grow)
        np.testing.assert_array_equal(nc["grow"][:], expected_grow)
        for recs in (rs["records"][:], nc["records"][:]):
            assert int(recs[0]["id"]) == 0 and float(recs[0]["val"]) == pytest.approx(0.0)
            assert int(recs[1]["id"]) == 11 and float(recs[1]["val"]) == pytest.approx(99.0)
            assert int(recs[2]["id"]) == 2 and float(recs[2]["val"]) == pytest.approx(1.0)
            assert int(recs[3]["id"]) == 31 and float(recs[3]["val"]) == pytest.approx(88.0)


def test_datatree_to_netcdf_nested_shared_dims_encoding_and_modes(tmp_path: pathlib.Path) -> None:
    times = np.array(["2024-01-01", "2024-01-02", "2024-01-03"], dtype="datetime64[ns]")
    root_ds = xr.Dataset(
        data_vars={"flag": ("x", np.array([True, False, True, False]))},
        coords={"x": np.arange(4, dtype=np.float64), "time": times},
        attrs={"title": "dt root", "version": np.int32(2)},
    )
    obs_ds = xr.Dataset(
        data_vars={
            "temp": (
                ("time", "x"),
                np.array(
                    [
                        [280.0, np.nan, 282.0, 283.0],
                        [284.0, 285.0, 286.0, 287.0],
                        [288.0, 289.0, 290.0, 291.0],
                    ],
                    dtype=np.float64,
                ),
            ),
            "label": ("x", np.array(["a", "bb", "ccc", ""], dtype="U3")),
        },
        attrs={"sensor": "radiometer"},
    )
    # Nested subgroup defines its own local dimension `k`.
    sub_ds = xr.Dataset(
        data_vars={"val": ("k", np.array([1.5, 2.5], dtype=np.float32))},
        coords={"k": np.array([10.0, 20.0], dtype=np.float64)},
    )
    model_ds = xr.Dataset(
        data_vars={"score": ("m", np.array([0.1, 0.2, 0.3], dtype=np.float64))},
    )
    dt = xr.DataTree.from_dict(
        {
            "/": root_ds,
            "/obs": obs_ds,
            "/obs/sub": sub_ds,
            "/model": model_ds,
            "/empty_grp": xr.Dataset(attrs={"note": "empty"}),
        }
    )

    out_path = tmp_path / "tree.nc"
    enc: dict[str, Any] = {
        "/": {"x": {"zlib": True, "complevel": 3}},
        "/obs": {
            "temp": {
                "chunksizes": (2, 2),
                "zlib": True,
                "complevel": 4,
                "_FillValue": -9999.0,
                "endian": _non_native_endian(),
            },
        },
        "/model": {"score": {"chunksizes": (2,), "compression": "zstd", "complevel": 3}},
    }
    ret = datatree_to_netcdf(dt, out_path, encoding=enc, unlimited_dims=["time"])
    assert ret == str(out_path)
    _assert_nc_properties_valid(out_path)

    # Exclusive mode refuses overwrite.
    with pytest.raises(FileExistsError):
        datatree_to_netcdf(dt, out_path, mode="x")

    # Shared root dimensions reused in /obs; local k defined in /obs/sub.
    with netCDF4.Dataset(out_path, "r") as nc:
        assert "time" in nc.dimensions and nc.dimensions["time"].isunlimited()
        assert "x" in nc.dimensions and len(nc.dimensions["x"]) == 4
        assert "x" not in nc.groups["obs"].dimensions
        assert "k" in nc.groups["obs"].groups["sub"].dimensions
        assert len(nc.groups["obs"].groups["sub"].dimensions["k"]) == 2
        assert nc.groups["obs"].variables["temp"].endian() == _non_native_endian()
        assert nc.groups["empty_grp"].note == "empty"
        assert list(nc.groups["obs"].variables["label"][:]) == ["a", "bb", "ccc", ""]
        np.testing.assert_array_equal(nc.variables["flag"][:], np.array([1, 0, 1, 0], dtype=np.int8))

    # Full xarray DataTree round-trip parity (skip /model zstd on netCDF4 if plugin missing).
    with xr.open_datatree(out_path, engine="netcdf-rust") as got_rs:
        assert set(got_rs.groups) == {"/", "/obs", "/obs/sub", "/model", "/empty_grp"}
        assert got_rs.attrs["title"] == "dt root"
        assert got_rs["obs"].attrs["sensor"] == "radiometer"
        assert got_rs["empty_grp"].attrs["note"] == "empty"
        np.testing.assert_array_equal(got_rs["time"].values, times)
        np.testing.assert_allclose(got_rs["obs"]["temp"].values, obs_ds["temp"].values, equal_nan=True)
        np.testing.assert_array_equal(got_rs["obs/sub"]["val"].values, sub_ds["val"].values)
        np.testing.assert_array_equal(got_rs["model"]["score"].values, model_ds["score"].values)

    try:
        with xr.open_datatree(out_path, engine="netcdf4") as ref_nc:
            assert ref_nc["obs"].attrs["sensor"] == "radiometer"
            np.testing.assert_allclose(ref_nc["obs"]["temp"].values, obs_ds["temp"].values, equal_nan=True)
            np.testing.assert_array_equal(ref_nc["obs/sub"]["val"].values, sub_ds["val"].values)
    except (OSError, RuntimeError):
        pass

    if h5netcdf is not None:
        try:
            with xr.open_datatree(out_path, engine="h5netcdf") as ref_h5:
                np.testing.assert_allclose(
                    ref_h5["obs"]["temp"].values, obs_ds["temp"].values, equal_nan=True
                )
                np.testing.assert_array_equal(ref_h5["obs/sub"]["val"].values, sub_ds["val"].values)
        except (OSError, RuntimeError, ValueError):
            pass

    # Append mode adds a new subtree in place without losing existing groups.
    extra_dt = xr.DataTree.from_dict({"/": xr.Dataset({"k": ("z", np.array([42, 43], dtype=np.int32))})})
    datatree_to_netcdf(extra_dt, out_path, mode="a", group="/appended")
    with netCDF4.Dataset(out_path, "r") as nc:
        np.testing.assert_array_equal(nc["/appended/k"][:], np.array([42, 43], dtype=np.int32))
        np.testing.assert_array_equal(nc["/obs/sub/val"][:], sub_ds["val"].values)

    # Flat root-node encoding accepting scale_factor/add_offset/units/calendar/_Unsigned/missing_value/byte_order.
    from netcdfrust.mfdatatree import _resolve_node_var_encoding

    for flat_key, flat_val in (
        ("units", "days since 2024-01-01"),
        ("calendar", "360_day"),
        ("_Unsigned", True),
        ("missing_value", -999.0),
    ):
        assert _resolve_node_var_encoding("/", "/", "v", {}, {"v": {flat_key: flat_val}}) == {
            flat_key: flat_val
        }

    flat_path = tmp_path / "flat_root_enc.nc"
    flat_vals = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    t_vals = np.array(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"], dtype="datetime64[ns]")
    flat_dt = xr.DataTree.from_dict(
        {
            "/": xr.Dataset(
                {
                    "s": ("x", flat_vals),
                    "t": ("x", t_vals),
                }
            )
        }
    )
    alt_bo = _non_native_endian()
    datatree_to_netcdf(
        flat_dt,
        flat_path,
        encoding={
            "s": {
                "scale_factor": 0.5,
                "add_offset": 1.0,
                "missing_value": -999.0,
                "byte_order": alt_bo,
            },
            "t": {
                "units": "days since 2024-01-01",
                "calendar": "360_day",
            },
        },
    )
    with netCDF4.Dataset(flat_path, "r") as nc:
        assert float(nc["s"].scale_factor) == pytest.approx(0.5)
        assert float(nc["s"].add_offset) == pytest.approx(1.0)
        assert float(nc["s"].missing_value) == pytest.approx(-999.0)
        assert nc["s"].endian() == alt_bo
        assert nc["t"].units == "days since 2024-01-01"
        assert nc["t"].calendar == "360_day"
        np.testing.assert_allclose(nc["s"][:], flat_vals)
    with xr.open_datatree(flat_path, engine="netcdf-rust") as got_flat:
        np.testing.assert_allclose(got_flat["s"].values, flat_vals)

    # In-memory bytes and BytesIO stream targets.
    raw = datatree_to_netcdf(dt, None)
    assert isinstance(raw, bytes) and len(raw) > 0
    buf = io.BytesIO()
    assert datatree_to_netcdf(dt, buf) is None
    assert buf.getvalue() == raw
    with netcdfrust.open_datatree(io.BytesIO(raw)) as mem_dt:
        np.testing.assert_allclose(mem_dt["obs"]["temp"].values, obs_ds["temp"].values, equal_nan=True)
        np.testing.assert_array_equal(mem_dt["model"]["score"].values, model_ds["score"].values)


def test_nc4_classic_emits_ncproperties(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "classic4.nc"
    with compat.Dataset(path, "w", format="NETCDF4_CLASSIC") as ds:
        ds.createDimension("x", 3)
        v = ds.createVariable("a", "f4", ("x",))
        v[:] = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    _assert_nc_properties_valid(path)


def test_inplace_quantize_reopen_sync_and_ncattrs(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "quantize_reopen.nc"
    raw0 = np.array([1.2345679, 2.3456789, 3.4567891], dtype=np.float32)
    raw1 = np.array([4.5678912, 5.6789123, 6.7891234], dtype=np.float32)
    raw2 = np.array([7.8912345, 8.9123456], dtype=np.float64)

    with compat.Dataset(path, "w", format="NETCDF4") as ds:
        ds.createDimension("t", None)
        ds.createDimension("x", 3)
        q_bg = ds.createVariable(
            "q_bg", "f4", ("t", "x"), chunksizes=(2, 3), significant_digits=2, quantize_mode="bitgroom"
        )
        assert "_QuantizeBitGroomNumberOfSignificantDigits" in q_bg.ncattrs()
        assert int(q_bg.getncattr("_QuantizeBitGroomNumberOfSignificantDigits")) == 2
        q_bg[0, :] = raw0
        q_br = ds.createVariable(
            "q_br", "f4", ("x",), chunksizes=(3,), significant_digits=8, quantize_mode="bitround"
        )
        assert "_QuantizeBitRoundNumberOfSignificantBits" in q_br.ncattrs()
        q_br[:] = raw0
        grp = ds.createGroup("nested")
        ds.createDimension("m", 2)
        q_gbr = grp.createVariable(
            "q_gbr",
            "f8",
            ("m",),
            chunksizes=(2,),
            significant_digits=3,
            quantize_mode="granular_bitround",
        )
        assert "_QuantizeGranularBitRoundNumberOfSignificantDigits" in q_gbr.ncattrs()
        q_gbr[:] = raw2

    # Reference quantized output from fresh monolithic writes (1D offset 0 + 2D row-major parity).
    ref_path = tmp_path / "quantize_ref.nc"
    with compat.Dataset(ref_path, "w", format="NETCDF4") as rds:
        rds.createDimension("t", 4)
        rds.createDimension("x", 3)
        rq_1d = rds.createVariable(
            "q_bg_1d", "f4", ("x",), chunksizes=(3,), significant_digits=2, quantize_mode="bitgroom"
        )
        rq_1d[:] = raw1
        rq_2d = rds.createVariable(
            "q_bg", "f4", ("t", "x"), chunksizes=(2, 3), significant_digits=2, quantize_mode="bitgroom"
        )
        rq_2d[:] = np.stack([raw0, raw1, raw1, raw1], axis=0)
    with compat.Dataset(ref_path, "r") as rds:
        expected_bg_1 = np.asarray(rds.variables["q_bg_1d"][:])
        expected_bg_2d = np.asarray(rds.variables["q_bg"][:])

    with compat.Dataset(path, "r+") as ds:
        ds.variables["q_bg"][1, :] = raw1
        ds.sync()
        ds.variables["q_bg"][2, :] = raw1
        ds.variables["q_br"][:] = raw1
        ds.groups["nested"].variables["q_gbr"][:] = np.array(
            [1.234567890123, 9.876543210987], dtype=np.float64
        )

        v_new = ds.createVariable("v_lsd", "f4", ("x",), chunksizes=(3,), least_significant_digit=2)
        assert "_QuantizeBitGroomNumberOfSignificantDigits" in v_new.ncattrs()
        assert int(v_new.getncattr("_QuantizeBitGroomNumberOfSignificantDigits")) == 2
        v_new[:] = raw1

        v_gbr = ds.createVariable(
            "v_gbr_new",
            "f4",
            ("x",),
            chunksizes=(3,),
            significant_digits=2,
            quantize_mode="granular_bitround",
        )
        assert "_QuantizeGranularBitRoundNumberOfSignificantDigits" in v_gbr.ncattrs()
        v_gbr[:] = raw1

    with compat.Dataset(path, "a") as ds:
        ds.variables["q_bg"][3, :] = raw1

    with compat.Dataset(path, "r") as ds:
        got_bg = np.asarray(ds.variables["q_bg"][:])
        np.testing.assert_allclose(got_bg[1], expected_bg_2d[1], rtol=0.0, atol=0.0)
        np.testing.assert_allclose(got_bg[2], expected_bg_2d[2], rtol=0.0, atol=0.0)
        np.testing.assert_allclose(got_bg[3], expected_bg_2d[3], rtol=0.0, atol=0.0)
        assert not np.array_equal(got_bg[1], raw1)
        assert not np.array_equal(np.asarray(ds.variables["q_br"][:]), raw1)
        assert not np.array_equal(
            np.asarray(ds.groups["nested"].variables["q_gbr"][:]),
            np.array([1.234567890123, 9.876543210987], dtype=np.float64),
        )
        np.testing.assert_allclose(np.asarray(ds.variables["v_lsd"][:]), expected_bg_1, rtol=0.0, atol=0.0)
        assert "_QuantizeBitGroomNumberOfSignificantDigits" in ds.variables["v_lsd"].ncattrs()
        assert not np.array_equal(np.asarray(ds.variables["v_gbr_new"][:]), raw1)


def test_compat_closed_metadata_unwritten_reads_and_0d_bounds(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "closed_and_0d.nc"
    with compat.Dataset(path, "w", format="NETCDF4") as ds:
        ds.createDimension("n", 4)
        v = ds.createVariable("v", "f4", ("n",), chunksizes=(2,), zlib=True, fill_value=-999.0)
        # Unwritten newly-created variable in staged "w" mode returns fill-initialized data.
        init_read = v[:]
        assert np.ma.isMaskedArray(init_read)
        assert init_read.shape == (4,)
        assert bool(np.all(np.ma.getmaskarray(init_read)))

        s = ds.createVariable("s", str, ("n",))
        assert list(s[:]) == ["", "", "", ""]
        s[:] = np.array(["a", "b", "c", "d"], dtype=object)

        # 0-D integer np.ndarray out-of-bounds writes raise IndexError (not OverflowError/ValueError).
        with pytest.raises(IndexError):
            v[np.array(-99)] = 1.0
        with pytest.raises(IndexError):
            v[np.array(99)] = 1.0
        v[:] = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32)
        v[np.array(-1)] = 77.0
        assert float(v[3]) == 77.0

        # Unlimited-dim growth when 0-D integer np.ndarray appears alongside an unlimited slice.
        ds.createDimension("u", None)
        ds.createDimension("c", 2)
        vu = ds.createVariable("vu", "f4", ("u", "c"))
        vu[:, np.array(0)] = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        assert vu.shape == (3, 2)
        np.testing.assert_array_equal(np.asarray(vu[:, 0]), np.array([1.0, 2.0, 3.0], dtype=np.float32))
        ds.createGroup("grp").setncattr("note", "ok")

    # Staged "x" and classic "a" unwritten reads also return fill-initialized data.
    xpath = tmp_path / "x_unwritten.nc"
    with compat.Dataset(xpath, "x", format="NETCDF4") as ds:
        ds.createDimension("n", 3)
        vx = ds.createVariable("vx", "i4", ("n",), fill_value=-7)
        arr_x = vx[:]
        assert arr_x.shape == (3,)
        assert bool(np.all(np.ma.getmaskarray(arr_x)))
        vx.set_auto_mask(False)
        np.testing.assert_array_equal(vx[:], np.array([-7, -7, -7], dtype=np.int32))

    apath = tmp_path / "a_unwritten.nc"
    with compat.Dataset(apath, "a", format="NETCDF4") as ds:
        ds.createDimension("n", 2)
        va = ds.createVariable("va", "f4", ("n",))
        assert va[:].shape == (2,)
        assert bool(np.all(np.ma.getmaskarray(va[:])))
        va[:] = np.array([1.0, 2.0], dtype=np.float32)

    # Reopen in "r+" and check 0-D integer ndarray bounds validation on inplace writes.
    with compat.Dataset(path, "r+") as ds:
        v = ds.variables["v"]
        with pytest.raises(IndexError):
            v[np.array(-99)] = 1.0
        with pytest.raises(IndexError):
            v[np.array(99)] = 1.0
        v[np.array(-1)] = 88.0

    # Accessing lazy or materialized metadata after Dataset.close() raises RuntimeError.
    ds_r = compat.Dataset(path, "r")
    v_lazy = ds_r.variables["v"]
    ds_r.close()
    for fn in (v_lazy.ncattrs, v_lazy.chunking, v_lazy.filters, v_lazy.endian):
        with pytest.raises(RuntimeError, match="closed"):
            fn()
    with pytest.raises(RuntimeError, match="closed"):
        v_lazy.getncattr("_FillValue")

    ds_r2 = compat.Dataset(path, "r")
    v_mat = ds_r2.variables["v"]
    grp_r = ds_r2.groups["grp"]
    assert "_FillValue" in v_mat.ncattrs()
    assert v_mat.chunking() == [2]
    ds_r2.close()
    for fn in (v_mat.ncattrs, v_mat.chunking, v_mat.filters, v_mat.endian, ds_r2.ncattrs, grp_r.ncattrs):
        with pytest.raises(RuntimeError, match="closed"):
            fn()
    with pytest.raises(RuntimeError, match="closed"):
        ds_r2.createDimension("z", 2)
    with pytest.raises(RuntimeError, match="closed"):
        ds_r2.createGroup("g2")
    with pytest.raises(RuntimeError, match="closed"):
        ds_r2.createVariable("vz", "f4", ("n",))
    with pytest.raises(RuntimeError, match="closed"):
        grp_r.setncattr("x", 1)
