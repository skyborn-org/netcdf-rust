"""Tests for open_mfdatatree and coalesced Dask High-Level Graph layer."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest

import netcdfrust as ncr


def _write_nested_granule(
    path: Path,
    t0: int,
    *,
    include_optional: bool = True,
) -> None:
    import netCDF4

    with netCDF4.Dataset(path, "w", format="NETCDF4") as ds:
        prod = ds.createGroup("PRODUCT")
        prod.createDimension("time", 2)
        prod.createDimension("x", 6)
        t = prod.createVariable("time", "f8", ("time",))
        t.units = "days since 2024-01-01"
        t[:] = np.array([t0, t0 + 1], dtype=np.float64)
        rad = prod.createVariable("radiance", "f4", ("time", "x"), chunksizes=(1, 3))
        rad[:] = np.arange(12, dtype=np.float32).reshape(2, 6) + float(t0 * 100)

        meta = prod.createGroup("SUPPORT_DATA")
        meta.createDimension("time", 2)
        meta.createDimension("x", 6)
        qa = meta.createVariable("qa", "i2", ("time", "x"), chunksizes=(1, 3))
        qa[:] = np.full((2, 6), t0, dtype=np.int16)

        if include_optional:
            opt = ds.createGroup("AUXILIARY")
            opt.createDimension("time", 2)
            aux = opt.createVariable("flag", "i1", ("time",))
            aux[:] = np.array([t0, t0 + 1], dtype=np.int8)


def test_open_mfdatatree_strict_and_union_policies(tmp_path: Path) -> None:
    xr = pytest.importorskip("xarray")

    p0 = tmp_path / "g0.nc"
    p1 = tmp_path / "g1.nc"
    p2 = tmp_path / "g2.nc"
    _write_nested_granule(p0, 0, include_optional=True)
    _write_nested_granule(p1, 2, include_optional=True)
    _write_nested_granule(p2, 4, include_optional=False)

    dt = ncr.open_mfdatatree(
        [p0, p1],
        concat_dim="time",
        group_policy="strict",
        max_open_files=1,
    )
    assert isinstance(dt, xr.DataTree)
    ref_rad = xr.concat(
        [
            ncr.open_dataset(p0, group="PRODUCT")["radiance"],
            ncr.open_dataset(p1, group="PRODUCT")["radiance"],
        ],
        dim="time",
    )
    np.testing.assert_array_equal(dt["/PRODUCT"]["radiance"].values, ref_rad.values)

    ref_qa = xr.concat(
        [
            ncr.open_dataset(p0, group="PRODUCT/SUPPORT_DATA")["qa"],
            ncr.open_dataset(p1, group="PRODUCT/SUPPORT_DATA")["qa"],
        ],
        dim="time",
    )
    np.testing.assert_array_equal(dt["/PRODUCT/SUPPORT_DATA"]["qa"].values, ref_qa.values)

    # Verify bounded shared handle cache stays <= max_open_files.
    store = dt["/PRODUCT"]["radiance"].variable._data.array._store
    assert store.peak_open_file_count() <= 1

    # Strict mode rejects mismatched group hierarchy.
    with pytest.raises(ValueError, match="group hierarchy mismatch"):
        ncr.open_mfdatatree([p0, p2], concat_dim="time", group_policy="strict")

    # Explicit missing concat_dim raises ValueError instead of silently dropping files.
    with pytest.raises(ValueError, match="missing from file"):
        ncr.open_mfdatatree([p0, p1], concat_dim="nonexistent_dim", group_policy="strict")

    # Union mode aligns common & optional subgroups and records missing_groups.
    dt_union = ncr.open_mfdatatree([p0, p2], concat_dim="time", group_policy="union")
    assert "/AUXILIARY" in dt_union.groups
    assert str(p2) in dt_union.encoding["missing_groups"]["/AUXILIARY"]


def test_mfgroup_backend_array_and_dask_layer_pickle_and_compute(tmp_path: Path) -> None:
    dask = pytest.importorskip("dask")

    p0 = tmp_path / "g0.nc"
    _write_nested_granule(p0, 0, include_optional=True)

    arr, layer = ncr.build_coalesced_dask_array(
        [p0],
        "PRODUCT",
        "radiance",
        (2, 6),
        "f4",
        (1, 2),
        fusion_group_size=3,
    )
    stats = layer.stats()
    assert stats["num_chunks"] == 6
    assert stats["coalesced_reads"] == 2
    assert stats["coalesced_reads"] < stats["num_chunks"]

    # Round-trip pickle on the Dask HLG layer.
    unpickled_layer = pickle.loads(pickle.dumps(layer))
    assert unpickled_layer.stats() == stats

    expected = np.arange(12, dtype=np.float32).reshape(2, 6)
    with dask.config.set(scheduler="threads"):
        got = arr.compute()
    np.testing.assert_array_equal(got, expected)

    # Verify negative-step / fancy indexing on computed array matches numpy.
    np.testing.assert_array_equal(arr[::-1, [5, 0, 2]].compute(), expected[::-1, [5, 0, 2]])

    # Verify pickle round-trip on MfGroupBackendArray.
    dt = ncr.open_mfdatatree([p0], concat_dim="time", max_open_files=1)
    import xarray as xr

    leaf_arr = dt["/PRODUCT"]["radiance"].variable._data.array
    reloaded = pickle.loads(pickle.dumps(leaf_arr))
    np.testing.assert_array_equal(
        reloaded[xr.core.indexing.BasicIndexer((slice(None), slice(None)))],
        expected,
    )


def test_mfdatatree_chunk_normalization_and_single_file_dask_fusion(tmp_path: Path) -> None:
    pytest.importorskip("dask")
    pytest.importorskip("xarray")
    import netCDF4

    from netcdfrust.mfdatatree import _normalize_chunks_tuple

    # -1 and None resolve to full axis length max(1, d); 0 and < -1 are rejected.
    assert _normalize_chunks_tuple((4, 6), -1) == (4, 6)
    assert _normalize_chunks_tuple((4, 6), None) == (4, 6)
    assert _normalize_chunks_tuple((4, 6), (-1, None)) == (4, 6)
    assert _normalize_chunks_tuple((4, 6), (None, 2)) == (4, 2)
    assert _normalize_chunks_tuple((0, 6), (-1, 2)) == (1, 2)
    for bad in (0, -2, (0, 2), (-2, 2)):
        with pytest.raises(ValueError, match="chunk size"):
            _normalize_chunks_tuple((4, 6), bad)

    p0 = tmp_path / "single_fusion.nc"
    _write_nested_granule(p0, 0, include_optional=True)
    with netCDF4.Dataset(p0, "a") as ds:
        sc = ds["PRODUCT"].createVariable("scalar_meta", "f4", ())
        sc[...] = np.float32(3.5)

    # Single-file dask_fusion=True builds coalesced Dask arrays for concat-dim vars too,
    # handles -1 / None chunk specs, and chunks remaining 0-D scalars cleanly.
    dt = ncr.open_mfdatatree(
        [p0],
        concat_dim="time",
        chunks={"time": -1, "x": None},
        dask_fusion=True,
    )
    rad_var = dt["/PRODUCT"]["radiance"]
    qa_var = dt["/PRODUCT/SUPPORT_DATA"]["qa"]
    flag_var = dt["/AUXILIARY"]["flag"]
    assert rad_var.chunks == ((2,), (6,))
    assert qa_var.chunks == ((2,), (6,))
    assert flag_var.chunks == ((2,),)
    assert "ncrust-" in next(iter(rad_var.data.__dask_graph__().layers))
    assert "ncrust-" in next(iter(qa_var.data.__dask_graph__().layers))
    assert "ncrust-" in next(iter(flag_var.data.__dask_graph__().layers))
    assert float(dt["/PRODUCT"]["scalar_meta"].values) == pytest.approx(3.5)

    # Tuple chunks with 0-D scalar in single-file dask_fusion also succeeds.
    dt_int = ncr.open_mfdatatree([p0], concat_dim="time", chunks=1, dask_fusion=True)
    assert dt_int["/PRODUCT"]["radiance"].chunks == ((1, 1), (1, 1, 1, 1, 1, 1))
    assert dt_int["/PRODUCT"]["scalar_meta"].chunks == ()

    for bad_spec in ({"x": 0}, {"x": -2}, 0, -2):
        with pytest.raises(ValueError, match="chunk size"):
            ncr.open_mfdatatree([p0], concat_dim="time", chunks=bad_spec, dask_fusion=True)


def test_open_mfdataset_by_coords_non_cf_time_and_mfdatatree_s1_fusion(tmp_path: Path) -> None:
    xr = pytest.importorskip("xarray")
    pytest.importorskip("dask")
    netCDF4 = pytest.importorskip("netCDF4")

    # 1. Equal fixed dim sizes with a non-CF-time 1-D coordinate varying across files.
    files = [tmp_path / "f0.nc", tmp_path / "f1.nc"]
    for idx, p in enumerate(files):
        with netCDF4.Dataset(p, "w") as ds:
            ds.createDimension("t", 2)
            ds.createDimension("s", 3)
            tm = ds.createVariable("t", "f8", ("t",))
            tm[:] = [10.0 - idx * 5.0, 11.0 - idx * 5.0]
            c = ds.createVariable("c", "S1", ("t", "s"))
            c[:] = np.array([list("abc"), list("def")], dtype="S1")

    with (
        xr.open_mfdataset(files, combine="by_coords", engine="netcdf4") as ref,
        ncr.open_mfdataset(files, combine="by_coords") as got,
    ):
        np.testing.assert_array_equal(got["t"].values, ref["t"].values)
        assert list(got["t"].values) == [5.0, 6.0, 10.0, 11.0]

    # Multi-coordinate variation now delegates to xarray.combine_by_coords parity.
    ambig = [tmp_path / "a0.nc", tmp_path / "a1.nc"]
    for idx, p in enumerate(ambig):
        with netCDF4.Dataset(p, "w") as ds:
            ds.createDimension("x", 2)
            ds.createDimension("y", 2)
            vx = ds.createVariable("x", "f8", ("x",))
            vy = ds.createVariable("y", "f8", ("y",))
            vx[:] = [idx * 2.0, idx * 2.0 + 1.0]
            vy[:] = [idx * 10.0, idx * 10.0 + 1.0]
            v = ds.createVariable("v", "f4", ("x", "y"))
            v[:] = np.ones((2, 2), dtype="f4")
    with (
        xr.open_mfdataset(ambig, combine="by_coords", engine="netcdf4") as ref_ambig,
        ncr.open_mfdataset(ambig, combine="by_coords") as got_ambig,
    ):
        assert dict(got_ambig.sizes) == dict(ref_ambig.sizes) == {"x": 4, "y": 4}
        np.testing.assert_array_equal(got_ambig["x"].values, ref_ambig["x"].values)
        np.testing.assert_array_equal(got_ambig["y"].values, ref_ambig["y"].values)
        np.testing.assert_allclose(
            got_ambig["v"].values, ref_ambig["v"].values, rtol=0, atol=0, equal_nan=True
        )

    # 2. open_mfdatatree(..., chunks="auto", dask_fusion=True) preserves trailing S1 char axis.
    char_nc = tmp_path / "char_fusion.nc"
    with netCDF4.Dataset(char_nc, "w") as ds:
        ds.createDimension("t", 4)
        ds.createDimension("s", 3)
        c = ds.createVariable("c", "S1", ("t", "s"))
        c[:] = np.array([list("abc"), list("def"), list("ghi"), list("jkl")], dtype="S1")

    for spec in ("auto", {"t": "auto", "s": "auto"}, 2):
        dt = ncr.open_mfdatatree([char_nc], chunks=spec, dask_fusion=True)
        got_vals = [
            x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else str(x)
            for x in dt["c"].compute().values
        ]
        assert got_vals == ["abc", "def", "ghi", "jkl"]


def test_open_mfdatatree_dask_fusion_skips_object_vars_with_parity(tmp_path: Path) -> None:
    pytest.importorskip("xarray")
    pytest.importorskip("dask")
    netCDF4 = pytest.importorskip("netCDF4")

    src = tmp_path / "fusion_obj.nc"
    with netCDF4.Dataset(src, "w", format="NETCDF4") as ds:
        prod = ds.createGroup("PRODUCT")
        prod.createDimension("t", 3)
        prod.createDimension("x", 4)
        rad = prod.createVariable("radiance", "f4", ("t", "x"), chunksizes=(1, 2))
        rad[:] = np.arange(12, dtype=np.float32).reshape(3, 4)

        labels = prod.createVariable("label", str, ("t",))
        labels[:] = np.array(["alpha", "beta", "gamma"], dtype=object)

        vlen_t = prod.createVLType(np.int32, "vl_i4")
        samples = prod.createVariable("samples", vlen_t, ("t",))
        for i in range(3):
            samples[i] = np.arange(i + 1, dtype=np.int32)

    for open_kw in ({"chunks": 2}, {"group_filter": ["/PRODUCT"], "chunks": {"t": 1}}):
        dt_fused = ncr.open_mfdatatree([src], dask_fusion=True, **open_kw)
        dt_plain = ncr.open_mfdatatree([src], dask_fusion=False, **open_kw)

        fused_ds = dt_fused["PRODUCT"].to_dataset()
        plain_ds = dt_plain["PRODUCT"].to_dataset()

        np.testing.assert_allclose(
            fused_ds["radiance"].compute().values, plain_ds["radiance"].compute().values
        )
        assert (
            list(fused_ds["label"].compute().values)
            == list(plain_ds["label"].compute().values)
            == ["alpha", "beta", "gamma"]
        )
        got_samples = fused_ds["samples"].compute().values
        exp_samples = plain_ds["samples"].compute().values
        assert len(got_samples) == len(exp_samples) == 3
        for a, b in zip(got_samples, exp_samples, strict=True):
            np.testing.assert_array_equal(a, b)
