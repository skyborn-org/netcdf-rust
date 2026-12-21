"""Integration tests for Issue #293 fixes: filter overrides, empty subgroups, recovery, and NCZarr scalars."""

from __future__ import annotations

import pathlib

import numpy as np
import pytest

import netcdfrust
from netcdfrust import (
    NczarrWriterHandle,
    compat as nc_compat,
    concat_netcdf,
    convert_netcdf_kind,
    rechunk_netcdf,
    recover_file,
    subset_netcdf,
)


def test_convert_filter_overrides_on_classic_and_scalar(tmp_path: pathlib.Path) -> None:
    src = tmp_path / "src_classic.nc"
    dst = tmp_path / "dst_nc4.nc"

    arr = np.arange(200, dtype=np.float32).reshape(4, 50)
    with nc_compat.Dataset(src, "w", format="NETCDF3_CLASSIC") as nc:
        nc.createDimension("y", 4)
        nc.createDimension("x", 50)
        nc.createVariable("arr", "f4", ("y", "x"))[:] = arr
        nc.createVariable("scl", "f8", ())[()] = np.float64(3.5)

    convert_netcdf_kind(
        str(src),
        str(dst),
        "nc4",
        deflate_level=4,
        shuffle=True,
        fletcher32=True,
    )

    handle = netcdfrust.NcFileHandle.open(str(dst))
    arr_meta = handle.variable_storage_meta("arr")
    assert arr_meta["chunks"] == [4, 50]
    assert [f["name"] for f in arr_meta["filters"]] == ["shuffle", "deflate", "fletcher32"]
    scl_meta = handle.variable_storage_meta("scl")
    assert scl_meta["chunks"] is None
    assert scl_meta["filters"] == []
    np.testing.assert_allclose(handle.read_variable("arr"), arr)
    assert float(handle.read_variable("scl")) == 3.5

    with pytest.raises(Exception):
        convert_netcdf_kind(str(src), str(tmp_path / "bad_lvl.nc"), "nc4", deflate_level=12)

    with pytest.raises(Exception):
        convert_netcdf_kind(
            str(src),
            str(tmp_path / "bad_scl.nc"),
            "nc4",
            var_overrides={"scl": {"deflate_level": 4}},
        )


def test_empty_subgroups_preserved_across_ops_and_recovery(tmp_path: pathlib.Path) -> None:
    src1 = tmp_path / "src1.nc"
    src2 = tmp_path / "src2.nc"
    for p, base in [(src1, 0.0), (src2, 10.0)]:
        with nc_compat.Dataset(p, "w", format="NETCDF4") as nc:
            nc.createDimension("time", None)
            nc.createDimension("x", 4)
            v = nc.createVariable("tas", "f4", ("time", "x"), chunksizes=(1, 4))
            v[0, :] = np.arange(4, dtype=np.float32) + base
            g = nc.createGroup("empty_top")
            g.createGroup("empty_nested")

    cat_out = tmp_path / "cat.nc"
    sub_out = tmp_path / "sub.nc"
    conv_out = tmp_path / "conv.nc"
    rech_out = tmp_path / "rech.nc"
    rec_out = tmp_path / "rec.nc"

    concat_netcdf([str(src1), str(src2)], str(cat_out), dim="time", mode="record")
    subset_netcdf(str(src1), str(sub_out))
    convert_netcdf_kind(str(src1), str(conv_out), "nc4")
    rechunk_netcdf(str(src1), str(rech_out), variable_chunks={"tas": [1, 2]})
    recover_file(str(src1), str(rec_out))

    for out in (cat_out, sub_out, conv_out, rech_out, rec_out):
        h = netcdfrust.NcFileHandle.open(str(out))
        paths = h.group_paths()
        assert "/empty_top" in paths
        assert "/empty_top/empty_nested" in paths


def test_recover_classic_fixed_prefix_salvage(tmp_path: pathlib.Path) -> None:
    clean = tmp_path / "clean_classic.nc"
    trunc = tmp_path / "trunc_classic.nc"
    rec = tmp_path / "rec_classic.nc"

    vals = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0], dtype=np.float32)
    with nc_compat.Dataset(clean, "w", format="NETCDF3_CLASSIC") as nc:
        nc.createDimension("x", 6)
        nc.createVariable("obs", "f4", ("x",), fill_value=np.float32(-999.0))[:] = vals

    raw = clean.read_bytes()
    trunc.write_bytes(raw[:-10])  # leaves 3 intact f32s + 2 partial bytes
    rep = recover_file(str(trunc), str(rec))
    assert rep["filled_chunks"] == 1
    h = netcdfrust.NcFileHandle.open(str(rec))
    got = h.read_variable("obs")
    np.testing.assert_array_equal(got, np.array([10.0, 20.0, 30.0, -999.0, -999.0, -999.0], dtype=np.float32))


@pytest.mark.parametrize("fmt", ["nczarr_v2", "zarr_v2", "zarr_v3"])
def test_nczarr_scalar_roundtrip_all_formats(tmp_path: pathlib.Path, fmt: str) -> None:
    store_dir = tmp_path / f"store_{fmt}"
    w = NczarrWriterHandle.create(str(store_dir), format=fmt)
    w.define_variable("", "scalar", "<i4", [], is_scalar=True)
    w.write_variable("scalar", np.array(42, dtype=np.int32).tobytes())
    w.finish()

    with netcdfrust.open(store_dir) as ds:
        assert ds.variables["scalar"].shape == ()
        assert ds.variables["scalar"].dimensions == ()
        assert int(ds.variables["scalar"][()].item()) == 42
