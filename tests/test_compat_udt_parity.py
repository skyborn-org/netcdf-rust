"""Parity tests for compat.Dataset UDT/NC_STRING dtypes, Group registries, and selection-aware slicing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

import netcdfrust
from netcdfrust import NcFileHandle
from netcdfrust import compat
from netcdfrust.compat import CompoundType, EnumType, VLType


class _SpyHandle:
    """Proxy over NcFileHandle that tracks read_variable vs read_outer/read_slice calls."""

    def __init__(self, inner: NcFileHandle) -> None:
        self._inner = inner
        self.read_variable_calls: list[str] = []
        self.read_outer_calls: list[str] = []
        self.read_slice_calls: list[str] = []

    def read_variable(self, name: str, *args: Any, **kwargs: Any) -> Any:
        self.read_variable_calls.append(name)
        return self._inner.read_variable(name, *args, **kwargs)

    def read_outer(self, name: str, *args: Any, **kwargs: Any) -> Any:
        self.read_outer_calls.append(name)
        return self._inner.read_outer(name, *args, **kwargs)

    def read_slice(self, name: str, *args: Any, **kwargs: Any) -> Any:
        self.read_slice_calls.append(name)
        return self._inner.read_slice(name, *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def test_compat_udt_parity_against_netcdf4(tmp_path: Path) -> None:
    netCDF4 = pytest.importorskip("netCDF4")
    path = tmp_path / "udt_parity.nc"

    pt_dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("id", "<i4")])
    ri_dt = np.dtype([("r", "<f4"), ("i", "<f4")])
    char_cmp_dt = np.dtype([("id", "<i4"), ("flag", "S1"), ("vec", "<f4", (2,))])
    inner_dt = np.dtype([("a", "<f4"), ("b", "<i4")])
    nested_dt = np.dtype([("pt", inner_dt), ("tag", "<i2")])

    with netCDF4.Dataset(path, "w", format="NETCDF4") as nc:
        nc.createDimension("n", 4)
        nc.createDimension("m", 2)

        # Enum types (with fill_value, without explicit fill_value, 0-D scalar, unused type)
        et_u8 = nc.createEnumType(np.uint8, "qc_t", {"GOOD": 0, "BAD": 1, "MISSING": 255})
        nc.createEnumType(np.int64, "unused_e", {"NEG": -5, "POS": 5})
        vq = nc.createVariable("qc", et_u8, ("n",), fill_value=255)
        vq[:] = np.array([0, 1, 255, 0], dtype=np.uint8)
        vq_nf = nc.createVariable("qc_nf", et_u8, ("n",))
        vq_nf[:] = np.array([0, 1, 0, 1], dtype=np.uint8)
        vq0 = nc.createVariable("qc0", et_u8, ())
        vq0[()] = 1

        # Compound types (standard, {r, i} complex-like, char+subarray, nested, 0-D scalar)
        ct_pt = nc.createCompoundType(pt_dt, "pt_t")
        vp = nc.createVariable("points", ct_pt, ("n",))
        vp[:] = np.array(
            [(1.0, 2.0, 10), (3.0, 4.0, 20), (5.0, 6.0, 30), (7.0, 8.0, 40)],
            dtype=pt_dt,
        )
        vp0 = nc.createVariable("pt0", ct_pt, ())
        vp0[()] = np.array((9.0, 10.0, 99), dtype=pt_dt)

        ct_ri = nc.createCompoundType(ri_dt, "ri_t")
        vri = nc.createVariable("ri", ct_ri, ("n",))
        vri[:] = np.array([(1.0, 2.0), (3.0, 4.0), (5.0, 6.0), (7.0, 8.0)], dtype=ri_dt)

        ct_ch = nc.createCompoundType(char_cmp_dt, "char_rec_t")
        vch = nc.createVariable("char_recs", ct_ch, ("n",))
        vch[:] = np.array(
            [
                (1, b"A", [1.0, 2.0]),
                (2, b"B", [3.0, 4.0]),
                (3, b"C", [5.0, 6.0]),
                (4, b"D", [7.0, 8.0]),
            ],
            dtype=char_cmp_dt,
        )

        nc.createCompoundType(inner_dt, "inner_t")
        ct_nested = nc.createCompoundType(nested_dt, "nested_t")
        vnest = nc.createVariable("nested", ct_nested, ("m",))
        vnest[:] = np.array([((1.5, 25), 7), ((3.5, 45), 8)], dtype=nested_dt)

        # VLen types (1-D with empty element and 0-D scalar)
        vt_i32 = nc.createVLType(np.int32, "ivlen")
        vv = nc.createVariable("seqs", vt_i32, ("n",))
        vv[0] = np.array([], dtype=np.int32)
        vv[1] = np.array([10], dtype=np.int32)
        vv[2] = np.array([20, 21], dtype=np.int32)
        vv[3] = np.array([30, 31, 32], dtype=np.int32)
        vv0 = nc.createVariable("seq0", vt_i32, ())
        vv0[()] = np.array([7, 8], dtype=np.int32)

        # NC_STRING (0-D, 1-D, 2-D)
        vs0 = nc.createVariable("s0", str, ())
        vs0[()] = "station_a"
        vs1 = nc.createVariable("s1", str, ("n",))
        vs1[:] = np.array(["alpha", "beta", "gamma", "delta"], dtype=object)
        vs2 = nc.createVariable("s2", str, ("m", "m"))
        vs2[:] = np.array([["p", "q"], ["r", "s"]], dtype=object)

        # Subgroup with its own EnumType and a variable referencing parent's EnumType
        sub = nc.createGroup("sub")
        et_sub = sub.createEnumType(np.int16, "sub_e", {"LOW": -10, "HIGH": 10})
        vsub = sub.createVariable("sub_flag", et_sub, ("m",))
        vsub[:] = np.array([-10, 10], dtype=np.int16)
        vinh = sub.createVariable("inherited_qc", et_u8, ("m",))
        vinh[:] = np.array([0, 1], dtype=np.uint8)

    with netCDF4.Dataset(path, "r") as nc, compat.Dataset(path, "r") as rs:
        # 1. Group UDT registries match netCDF4-python
        assert set(rs.enumtypes.keys()) == set(nc.enumtypes.keys()) == {"qc_t", "unused_e"}
        assert rs.enumtypes["qc_t"].dtype == np.dtype(np.uint8)
        assert rs.enumtypes["qc_t"].enum_dict == nc.enumtypes["qc_t"].enum_dict
        assert rs.enumtypes["unused_e"].dtype == np.dtype(np.int64)
        assert rs.enumtypes["unused_e"].enum_dict == {"NEG": -5, "POS": 5}

        assert set(rs.cmptypes.keys()) == set(nc.cmptypes.keys())
        for cname in nc.cmptypes:
            assert rs.cmptypes[cname].dtype.names == nc.cmptypes[cname].dtype.names
            assert rs.cmptypes[cname].dtype.itemsize == nc.cmptypes[cname].dtype.itemsize

        assert set(rs.vltypes.keys()) == set(nc.vltypes.keys()) == {"ivlen"}
        assert rs.vltypes["ivlen"].dtype == nc.vltypes["ivlen"].dtype == np.dtype(np.int32)

        assert set(rs.groups["sub"].enumtypes.keys()) == {"sub_e"}
        assert rs.groups["sub"].enumtypes["sub_e"].dtype == np.dtype(np.int16)
        assert rs.groups["sub"].enumtypes["sub_e"].enum_dict == {"LOW": -10, "HIGH": 10}

        # 2. Variable.dtype & Variable.datatype parity
        assert rs["qc"].dtype == nc["qc"].dtype == np.dtype(np.uint8)
        assert isinstance(rs["qc"].datatype, EnumType)
        assert rs["qc"].datatype is rs.enumtypes["qc_t"]
        assert rs["/sub/sub_flag"].datatype is rs.groups["sub"].enumtypes["sub_e"]
        assert rs["/sub/inherited_qc"].datatype is rs.enumtypes["qc_t"]

        assert rs["points"].dtype.names == nc["points"].dtype.names == ("x", "y", "id")
        assert isinstance(rs["points"].datatype, CompoundType)
        assert rs["points"].datatype is rs.cmptypes["pt_t"]

        assert rs["ri"].dtype.names == ("r", "i")
        assert isinstance(rs["ri"].datatype, CompoundType)
        assert rs["ri"].datatype is rs.cmptypes["ri_t"]

        assert rs["seqs"].dtype == nc["seqs"].dtype == np.dtype(np.int32)
        assert isinstance(rs["seqs"].datatype, VLType)
        assert rs["seqs"].datatype is rs.vltypes["ivlen"]

        assert rs["s0"].dtype is str and rs["s0"].datatype is str
        assert rs["s1"].dtype is str and rs["s1"].datatype is str

        # 3. Enum reads, masking, 0-D scalars, slices, empty slices
        qc_rs = rs["qc"][:]
        qc_nc = nc["qc"][:]
        assert qc_rs.dtype == np.dtype(np.uint8)
        assert np.ma.isMaskedArray(qc_rs)
        np.testing.assert_array_equal(qc_rs.mask, qc_nc.mask)
        np.testing.assert_array_equal(qc_rs.compressed(), qc_nc.compressed())
        assert rs["qc"][2] is np.ma.masked
        assert int(rs["qc0"][()]) == 1
        assert np.asarray(rs["qc0"][()]).dtype == np.dtype(np.uint8)
        assert rs["qc"][0:0].shape == (0,)
        assert rs["qc"][0:0].dtype == np.dtype(np.uint8)

        rs["qc"].set_auto_mask(False)
        nc["qc"].set_auto_mask(False)
        np.testing.assert_array_equal(rs["qc"][:], nc["qc"][:])
        assert rs["qc"][:].dtype == np.dtype(np.uint8)
        np.testing.assert_array_equal(rs["qc"][::-1], nc["qc"][::-1])
        np.testing.assert_array_equal(rs["qc"][[3, 1, 3]], nc["qc"][[3, 1, 3]])
        mask1d = np.array([True, False, True, False])
        np.testing.assert_array_equal(rs["qc"][mask1d], nc["qc"][mask1d])
        np.testing.assert_array_equal(rs["/sub/sub_flag"][:], np.array([-10, 10], dtype=np.int16))
        assert rs["/sub/sub_flag"][:].dtype == np.dtype(np.int16)

        # 4. Compound reads (structured dtype, field access, {r, i}, char+subarray, nested, 0-D)
        pts_rs = rs["points"][:]
        pts_nc = nc["points"][:]
        assert pts_rs.dtype.names == pts_nc.dtype.names
        for fname in pts_nc.dtype.names:
            np.testing.assert_array_equal(pts_rs[fname], pts_nc[fname])
        assert float(pts_rs[0]["x"]) == pytest.approx(1.0)
        assert int(rs["points"][2]["id"]) == 30
        assert isinstance(rs["points"][2], np.void)
        assert rs["points"][0:0].shape == (0,)
        assert rs["points"][0:0].dtype.names == ("x", "y", "id")
        np.testing.assert_array_equal(rs["points"][::-1]["id"], nc["points"][::-1]["id"])
        np.testing.assert_array_equal(rs["points"][[3, 0]]["x"], nc["points"][[3, 0]]["x"])
        assert rs["pt0"][()].shape == ()
        assert int(rs["pt0"][()]["id"]) == 99

        ri_rs = rs["ri"][:]
        assert ri_rs.dtype.names == ("r", "i")
        np.testing.assert_array_equal(ri_rs["r"], nc["ri"][:]["r"])
        np.testing.assert_array_equal(ri_rs["i"], nc["ri"][:]["i"])

        ch_slice = rs["char_recs"][1:3]
        assert ch_slice.dtype.names == ("id", "flag", "vec")
        np.testing.assert_array_equal(ch_slice["id"], np.array([2, 3], dtype=np.int32))
        assert ch_slice["flag"][0] == b"B"
        assert ch_slice["flag"][1] == b"C"
        np.testing.assert_array_equal(ch_slice["vec"], np.array([[3.0, 4.0], [5.0, 6.0]], dtype=np.float32))

        nest_rs = rs["nested"][:]
        nest_nc = nc["nested"][:]
        assert nest_rs.dtype.names == nest_nc.dtype.names == ("pt", "tag")
        assert nest_rs["pt"].dtype.names == nest_nc["pt"].dtype.names == ("a", "b")
        np.testing.assert_array_equal(nest_rs["tag"], np.array([7, 8], dtype=np.int16))
        np.testing.assert_allclose(nest_rs["pt"]["a"], np.array([1.5, 3.5], dtype=np.float32))
        np.testing.assert_array_equal(nest_rs["pt"]["b"], np.array([25, 45], dtype=np.int32))

        # 5. VLen reads (1-D, scalar element, empty slice, 0-D scalar)
        seqs_rs = rs["seqs"][:]
        assert seqs_rs.dtype == np.dtype(object)
        for i in range(4):
            np.testing.assert_array_equal(seqs_rs[i], nc["seqs"][i])
            np.testing.assert_array_equal(rs["seqs"][i], nc["seqs"][i])
        assert rs["seqs"][0:0].shape == (0,)
        assert rs["seqs"][0:0].dtype == np.dtype(object)
        np.testing.assert_array_equal(rs["seq0"][()], nc["seq0"][()])
        np.testing.assert_array_equal(rs["seq0"][...], nc["seq0"][...])

        # 6. NC_STRING reads (0-D scalar, 1-D, 2-D, slices, negative step, fancy, bool mask)
        assert rs["s0"][()] == "station_a" and isinstance(rs["s0"][()], str)
        assert rs["s0"][...] == "station_a" and isinstance(rs["s0"][...], str)
        assert rs["s1"][0] == "alpha" and isinstance(rs["s1"][0], str)
        assert list(rs["s1"][:]) == list(nc["s1"][:])
        assert list(rs["s1"][1:3]) == ["beta", "gamma"]
        assert list(rs["s1"][::-1]) == ["delta", "gamma", "beta", "alpha"]
        assert list(rs["s1"][[3, 0, 2]]) == ["delta", "alpha", "gamma"]
        assert list(rs["s1"][mask1d]) == ["alpha", "gamma"]
        assert rs["s1"][0:0].shape == (0,) and rs["s1"][0:0].dtype == np.dtype(object)
        assert rs["s2"][0, 1] == "q" and isinstance(rs["s2"][0, 1], str)
        assert list(rs["s2"][0]) == ["p", "q"]
        mask2d = np.array([[True, False], [False, True]])
        assert list(rs["s2"][mask2d]) == ["p", "s"]


def test_selection_aware_slicing_never_calls_read_variable(tmp_path: Path) -> None:
    netCDF4 = pytest.importorskip("netCDF4")
    path = tmp_path / "spy_slicing.nc"
    pt_dt = np.dtype([("x", "<f4"), ("id", "<i4")])

    with netCDF4.Dataset(path, "w", format="NETCDF4") as nc:
        nc.createDimension("n", 6)
        et = nc.createEnumType(np.uint8, "flag_t", {"OFF": 0, "ON": 1})
        ve = nc.createVariable("flags", et, ("n",), chunksizes=(2,))
        ve[:] = np.array([0, 1, 0, 1, 1, 0], dtype=np.uint8)

        ct = nc.createCompoundType(pt_dt, "pt_t")
        vc = nc.createVariable("pts", ct, ("n",), chunksizes=(2,))
        vc[:] = np.array([(float(i), i * 10) for i in range(6)], dtype=pt_dt)

        vt = nc.createVLType(np.int32, "vl_t")
        vv = nc.createVariable("seqs", vt, ("n",), chunksizes=(2,))
        for i in range(6):
            vv[i] = np.arange(i, dtype=np.int32)

        vs = nc.createVariable("labels", str, ("n",), chunksizes=(2,))
        vs[:] = np.array([f"s{i}" for i in range(6)], dtype=object)

    with compat.Dataset(path, "r") as ds:
        assert ds._handle is not None
        spy = _SpyHandle(ds._handle)
        object.__setattr__(ds, "_handle", spy)

        assert list(ds["labels"][1:3]) == ["s1", "s2"]
        assert list(ds["labels"][::-2]) == ["s5", "s3", "s1"]
        assert ds["labels"][4] == "s4" and isinstance(ds["labels"][4], str)

        pts_sub = ds["pts"][1:3]
        assert pts_sub.dtype.names == ("x", "id")
        np.testing.assert_array_equal(pts_sub["id"], np.array([10, 20], dtype=np.int32))
        np.testing.assert_array_equal(ds["pts"][[5, 2]]["id"], np.array([50, 20], dtype=np.int32))

        flags_sub = ds["flags"][1:4]
        assert flags_sub.dtype == np.dtype(np.uint8)
        np.testing.assert_array_equal(flags_sub, np.array([1, 0, 1], dtype=np.uint8))
        mask = np.array([False, True, False, False, True, False])
        np.testing.assert_array_equal(ds["flags"][mask], np.array([1, 1], dtype=np.uint8))
        assert ds["flags"][0:0].dtype == np.dtype(np.uint8)

        seqs_sub = ds["seqs"][2:4]
        np.testing.assert_array_equal(seqs_sub[0], np.array([0, 1], dtype=np.int32))
        np.testing.assert_array_equal(seqs_sub[1], np.array([0, 1, 2], dtype=np.int32))

        assert spy.read_variable_calls == []
        assert len(spy.read_outer_calls) >= 9

        # Full-selection [:] / [...] on Enum & Compound hits the native-bytes read_variable fast path.
        full_flags = ds["flags"][:]
        assert full_flags.dtype == np.dtype(np.uint8)
        np.testing.assert_array_equal(full_flags, np.array([0, 1, 0, 1, 1, 0], dtype=np.uint8))
        full_pts = ds["pts"][...]
        assert full_pts.dtype.names == ("x", "id")
        np.testing.assert_array_equal(full_pts["id"], np.array([0, 10, 20, 30, 40, 50], dtype=np.int32))
        assert spy.read_variable_calls == ["flags", "pts"]


def test_inline_netcdfrust_writer_udts_and_inplace_edit(tmp_path: Path) -> None:
    path = tmp_path / "inline_udt.nc"
    rec_dt = np.dtype([("id", "<i4"), ("val", "<f4")])

    with compat.Dataset(path, "w", format="NETCDF4") as ds:
        ds.createDimension("n", 3)
        et = ds.createEnumType(np.uint8, "qc_t", {"OK": 0, "BAD": 1, "MISS": 255})
        ve = ds.createVariable("qc", et, ("n",))
        assert ve.dtype == np.dtype(np.uint8)
        assert ve.datatype is et
        ve[:] = np.array([0, 1, 255], dtype=np.uint8)

        ct = ds.createCompoundType(rec_dt, "rec_t")
        vc = ds.createVariable("recs", ct, ("n",))
        assert vc.dtype == rec_dt
        assert vc.datatype is ct
        vc[:] = np.array([(1, 1.5), (2, 2.5), (3, 3.5)], dtype=rec_dt)

        vt = ds.createVLType(np.int32, "vl_t")
        vv = ds.createVariable("seqs", vt, ("n",))
        assert vv.dtype == np.dtype(np.int32)
        assert vv.datatype is vt
        vv[0] = np.array([1, 2], dtype=np.int32)
        vv[1] = np.array([], dtype=np.int32)
        vv[2] = np.array([3], dtype=np.int32)

        vs = ds.createVariable("title0", str, ())
        assert vs.dtype is str
        assert vs.datatype is str
        vs[()] = "inline_scalar"
        assert vs[()] == "inline_scalar" and isinstance(vs[()], str)

    # Reopen uncommitted inline UDT file: Variable.dtype & Variable.datatype reconstructed cleanly.
    with compat.Dataset(path, "r") as ds:
        assert ds["qc"].dtype == np.dtype(np.uint8)
        assert isinstance(ds["qc"].datatype, EnumType)
        assert ds["qc"].datatype.enum_dict == {"OK": 0, "BAD": 1, "MISS": 255}
        qc_arr = ds["qc"][:]
        assert qc_arr.dtype == np.dtype(np.uint8)
        assert np.ma.isMaskedArray(qc_arr)
        assert bool(qc_arr.mask[2]) is True

        assert ds["recs"].dtype.names == ("id", "val")
        assert isinstance(ds["recs"].datatype, CompoundType)
        np.testing.assert_array_equal(ds["recs"][:]["id"], np.array([1, 2, 3], dtype=np.int32))

        assert ds["seqs"].dtype == np.dtype(np.int32)
        assert isinstance(ds["seqs"].datatype, VLType)
        np.testing.assert_array_equal(ds["seqs"][0], np.array([1, 2], dtype=np.int32))

        assert ds["title0"].dtype is str
        assert ds["title0"][()] == "inline_scalar"

    # Reopen in r+ mode and update enum + compound + scalar string in place.
    with compat.Dataset(path, "r+") as ds:
        ds["qc"][1] = 0
        ds["recs"][[0, 2]] = [{"id": 10, "val": 10.5}, {"id": 30, "val": 30.5}]
        ds["title0"][()] = "updated_scalar"

    with compat.Dataset(path, "r") as ds:
        ds["qc"].set_auto_mask(False)
        np.testing.assert_array_equal(ds["qc"][:], np.array([0, 0, 255], dtype=np.uint8))
        np.testing.assert_array_equal(ds["recs"][:]["id"], np.array([10, 2, 30], dtype=np.int32))
        assert ds["title0"][()] == "updated_scalar"


def test_open_backward_compat_and_pyo3_enum_mode_validation(tmp_path: Path) -> None:
    netCDF4 = pytest.importorskip("netCDF4")
    path = tmp_path / "open_compat.nc"
    ri_dt = np.dtype([("r", "<f4"), ("i", "<f4")])

    with netCDF4.Dataset(path, "w", format="NETCDF4") as nc:
        nc.createDimension("n", 3)
        et = nc.createEnumType(np.uint8, "flag_t", {"A": 0, "B": 1})
        ve = nc.createVariable("flag", et, ("n",))
        ve[:] = np.array([0, 1, 0], dtype=np.uint8)
        ct = nc.createCompoundType(ri_dt, "ri_t")
        vc = nc.createVariable("ri", ct, ("n",))
        vc[:] = np.array([(1.0, 2.0), (3.0, 4.0), (5.0, 6.0)], dtype=ri_dt)

    # netcdfrust.open() preserves backward-compatible object dtypes and complex decoding defaults.
    with netcdfrust.open(path) as ds:
        assert ds["flag"].dtype == np.dtype(object)
        assert ds["flag"][:].dtype == np.dtype(object)
        assert ds["flag"][0:0].dtype == np.dtype(object)
        assert ds["ri"][:].dtype == np.complex64

    # Direct NcFileHandle API supports enum_mode="int"/"object" and rejects invalid modes.
    h = NcFileHandle.open(str(path))
    assert h.has_committed_types is True
    assert h.read_variable("flag").dtype == np.dtype(object)
    arr_int = h.read_variable("flag", enum_mode="int")
    assert arr_int.dtype == np.dtype(np.uint8)
    np.testing.assert_array_equal(arr_int, np.array([0, 1, 0], dtype=np.uint8))

    sl_int = h.read_slice("flag", [(True, 0, 0, 1)], enum_mode="int")
    assert sl_int.shape == (0,) and sl_int.dtype == np.dtype(np.uint8)

    out_int = h.read_outer("flag", [("s", None, None, -1)], enum_mode="int")
    assert out_int.dtype == np.dtype(np.uint8)
    np.testing.assert_array_equal(out_int, np.array([0, 1, 0], dtype=np.uint8))

    out_cmp = h.read_outer("ri", [("s", 0, 2, 1)], decode_complex=False, compound_mode="structured")
    assert out_cmp.dtype.names == ("r", "i")

    with pytest.raises(ValueError, match="enum_mode"):
        h.read_variable("flag", enum_mode="bad")
    with pytest.raises(ValueError, match="enum_mode"):
        h.read_slice("flag", [(True, 0, 2, 1)], enum_mode="bad")
    with pytest.raises(ValueError, match="enum_mode"):
        h.read_outer("flag", [("s", 0, 2, 1)], enum_mode="bad")
    with pytest.raises(ValueError, match="compound_mode"):
        h.read_outer("ri", [("s", 0, 2, 1)], compound_mode="bad")

    # Classic and non-UDT NC4 files report has_committed_types == False and empty registries.
    classic_path = tmp_path / "classic.nc"
    with compat.Dataset(classic_path, "w", format="NETCDF3_CLASSIC") as cds:
        cds.createDimension("x", 2)
        v = cds.createVariable("v", "f4", ("x",))
        v[:] = np.array([1.0, 2.0], dtype=np.float32)
    ch = NcFileHandle.open(str(classic_path))
    assert ch.has_committed_types is False
    assert ch.group_udt_types() == {"enum": [], "compound": [], "vlen": []}

    plain_nc4 = tmp_path / "plain_nc4.nc"
    with compat.Dataset(plain_nc4, "w", format="NETCDF4") as nds:
        nds.createDimension("x", 2)
        v = nds.createVariable("v", "f4", ("x",))
        v[:] = np.array([1.0, 2.0], dtype=np.float32)
    ph = NcFileHandle.open(str(plain_nc4))
    assert ph.has_committed_types is False
    assert ph.group_udt_types() == {"enum": [], "compound": [], "vlen": []}


def test_netcdf_variable_object_dtype_1d_fancy_indexing(tmp_path: Path) -> None:
    netCDF4 = pytest.importorskip("netCDF4")
    path = tmp_path / "open_object_fancy.nc"
    ri_dt = np.dtype([("r", "<f4"), ("i", "<f4")])

    with netCDF4.Dataset(path, "w", format="NETCDF4") as nc:
        nc.createDimension("n", 4)
        vs = nc.createVariable("labels", str, ("n",))
        vs[:] = np.array(["zero", "one", "two", "three"], dtype=object)
        vt = nc.createVLType(np.int32, "vl_t")
        vv = nc.createVariable("seqs", vt, ("n",))
        for i in range(4):
            vv[i] = np.arange(i + 1, dtype=np.int32)
        ct = nc.createCompoundType(ri_dt, "ri_t")
        vc = nc.createVariable("ri", ct, ("n",))
        vc[:] = np.array([(float(i), float(i + 10)) for i in range(4)], dtype=ri_dt)
        et = nc.createEnumType(np.uint8, "flag_t", {"OFF": 0, "ON": 1})
        ve = nc.createVariable("flag", et, ("n",))
        ve[:] = np.array([0, 1, 0, 1], dtype=np.uint8)

    with netcdfrust.open(path) as ds:
        assert list(ds.variables["labels"][[0, 2]]) == ["zero", "two"]
        assert list(ds.variables["labels"][np.array([3, 1])]) == ["three", "one"]

        seqs_sel = ds.variables["seqs"][[2, 0]]
        assert len(seqs_sel) == 2
        np.testing.assert_array_equal(seqs_sel[0], np.array([0, 1, 2], dtype=np.int32))
        np.testing.assert_array_equal(seqs_sel[1], np.array([0], dtype=np.int32))

        ri_sel = ds.variables["ri"][[3, 1]]
        np.testing.assert_array_equal(ri_sel, np.array([3 + 13j, 1 + 11j], dtype=np.complex64))

        flag_sel = ds.variables["flag"][[1, 2]]
        assert flag_sel.dtype == np.dtype(object)
        assert list(flag_sel) == [1, 0]
