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
