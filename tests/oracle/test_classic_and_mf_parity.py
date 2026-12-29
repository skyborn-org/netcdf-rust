"""Oracle parity tests for encoding['source'], drop_variables, Classic/scipy, and open_mfdataset."""

from __future__ import annotations

import io
import pathlib

import numpy as np
import pytest
import xarray as xr

from netcdfrust import xarray_plugin

netCDF4 = pytest.importorskip("netCDF4")
scipy_nc = pytest.importorskip("scipy.io.netcdf")


def test_source_encoding_and_drop_variables_skip_construction(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "source_drop.nc"
    with netCDF4.Dataset(path, "w", format="NETCDF4") as nc:
        nc.createDimension("x", 4)
        x = nc.createVariable("x", "f8", ("x",))
        x[:] = np.arange(4, dtype=np.float64)
        keep = nc.createVariable("keep", "f4", ("x",))
        keep[:] = np.arange(4, dtype=np.float32)
        skip = nc.createVariable("skip", "f4", ("x",))
        skip[:] = np.ones(4, dtype=np.float32) * 7.0

    with (
        xr.open_dataset(path, engine="netcdf4") as ref,
        xr.open_dataset(path, engine="netcdf-rust") as got,
    ):
        assert got.encoding["source"] == ref.encoding["source"] == str(path)

    with xr.open_dataset(io.BytesIO(path.read_bytes()), engine="netcdf-rust") as mem_ds:
        assert "source" not in mem_ds.encoding

    constructed: list[str] = []
    orig_init = xarray_plugin.NetcdfRustBackendArray.__init__

    def spy_init(self: object, datastore: object, var_name: str, *args: object, **kwargs: object) -> None:
        constructed.append(var_name)
        orig_init(self, datastore, var_name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(xarray_plugin.NetcdfRustBackendArray, "__init__", spy_init)
    with xr.open_dataset(path, engine="netcdf-rust", drop_variables=["skip"]) as ds:
        assert "skip" not in ds
        assert "skip" not in constructed
        assert "keep" in constructed


@pytest.mark.parametrize("fmt", ["NETCDF3_CLASSIC", "NETCDF3_64BIT_OFFSET", "NETCDF3_64BIT_DATA"])
def test_classic_formats_oracle_parity(tmp_path: pathlib.Path, fmt: str) -> None:
    path = tmp_path / f"{fmt.lower()}.nc"
    with netCDF4.Dataset(path, "w", format=fmt) as nc:
        nc.createDimension("rec", None)
        nc.createDimension("x", 3)
        nc.createDimension("strlen", 6)

        scalar = nc.createVariable("scalar_i4", "i4", ())
        scalar.assignValue(42)

        single_rec = nc.createVariable("rec_f4", "f4", ("rec",))
        single_rec[:] = np.array([1.5, 2.5, 3.5], dtype=np.float32)

        multi_rec = nc.createVariable("rec_i2", "i2", ("rec", "x"))
        multi_rec.missing_value = np.array([-99, -98], dtype=np.int16)
        multi_rec[:] = np.array([[1, -99, 3], [-98, 5, 6], [7, 8, 9]], dtype=np.int16)

        ch = nc.createVariable("tag", "S1", ("strlen",))
        ch[:] = np.frombuffer(b"ab\x00cd\x00", dtype="S1")

        if fmt == "NETCDF3_64BIT_DATA":
            for name, dtype in [("u1", "u1"), ("u2", "u2"), ("u4", "u4"), ("i8", "i8"), ("u8", "u8")]:
                v = nc.createVariable(f"v_{name}", dtype, ("x",))
                v[:] = np.array([1, 2, 3], dtype=dtype)
        else:
            u = nc.createVariable("u1_signed", "i1", ("x",))
            u._Unsigned = "true"
            u[:] = np.array([-1, 0, 127], dtype=np.int8)

    with (
        xr.open_dataset(path, engine="netcdf4", mask_and_scale=False) as ref,
        xr.open_dataset(path, engine="netcdf-rust", mask_and_scale=False) as got,
    ):
        assert set(got.variables) == set(ref.variables)
        for name in ref.variables:
            assert got[name].dtype == ref[name].dtype
            np.testing.assert_array_equal(got[name].values, ref[name].values)

    if fmt in {"NETCDF3_CLASSIC", "NETCDF3_64BIT_OFFSET"}:
        with (
            xr.open_dataset(path, engine="scipy", mask_and_scale=False) as sp_ref,
            xr.open_dataset(path, engine="netcdf-rust", mask_and_scale=False) as got,
        ):
            for name in ("scalar_i4", "rec_f4", "rec_i2", "tag"):
                np.testing.assert_array_equal(got[name].values, sp_ref[name].values)


def test_classic_zero_record_and_streaming_numrecs(tmp_path: pathlib.Path) -> None:
    empty_path = tmp_path / "zero_rec.nc"
    with netCDF4.Dataset(empty_path, "w", format="NETCDF3_CLASSIC") as nc:
        nc.createDimension("rec", None)
        nc.createDimension("x", 2)
        nc.createVariable("r", "f4", ("rec", "x"))

    with (
        xr.open_dataset(empty_path, engine="netcdf4") as ref,
        xr.open_dataset(empty_path, engine="netcdf-rust") as got,
    ):
        assert dict(got.sizes) == dict(ref.sizes) == {"rec": 0, "x": 2}
        assert got["r"].shape == (0, 2)

    stream_path = tmp_path / "streaming.nc"
    with netCDF4.Dataset(stream_path, "w", format="NETCDF3_CLASSIC") as nc:
        nc.createDimension("rec", None)
        v = nc.createVariable("r", "f4", ("rec",))
        v[:] = np.array([10.0, 20.0, 30.0], dtype=np.float32)
    raw = bytearray(stream_path.read_bytes())
    raw[4:8] = (0xFFFFFFFF).to_bytes(4, "big")
    stream_path.write_bytes(raw)

    with xr.open_dataset(stream_path, engine="netcdf-rust") as got:
        np.testing.assert_allclose(
            got["r"].values,
            np.array([10.0, 20.0, 30.0], dtype=np.float32),
            rtol=0,
            atol=0,
            equal_nan=True,
        )


def test_xarray_open_mfdataset_oracle_parity(tmp_path: pathlib.Path) -> None:
    files: list[pathlib.Path] = []
    for i in range(3):
        p = tmp_path / f"part_{i}.nc"
        files.append(p)
        with netCDF4.Dataset(p, "w", format="NETCDF4") as nc:
            nc.createDimension("time", 2)
            nc.createDimension("x", 4)
            t = nc.createVariable("time", "f8", ("time",))
            t.units = "days since 2024-01-01"
            t[:] = np.array([i * 2.0, i * 2.0 + 1.0])
            x = nc.createVariable("x", "f8", ("x",))
            x[:] = np.arange(4, dtype=np.float64)
            v = nc.createVariable("temp", "f4", ("time", "x"))
            v[:] = (np.arange(8, dtype=np.float32).reshape(2, 4) + i * 10.0)

    for combine_mode, extra in [
        ("by_coords", {}),
        ("nested", {"concat_dim": "time"}),
    ]:
        with (
            xr.open_mfdataset(files, engine="netcdf4", combine=combine_mode, **extra) as ref,
            xr.open_mfdataset(files, engine="netcdf-rust", combine=combine_mode, **extra) as got,
        ):
            for name in ref.variables:
                if ref[name].dtype.kind in {"f", "i", "u"}:
                    np.testing.assert_allclose(
                        got[name].values,
                        ref[name].values,
                        rtol=0,
                        atol=0,
                        equal_nan=True,
                    )
                else:
                    np.testing.assert_array_equal(got[name].values, ref[name].values)


def _assert_ds_oracle_parity(got: xr.Dataset, ref: xr.Dataset) -> None:
    assert dict(got.sizes) == dict(ref.sizes)
    assert set(got.variables) == set(ref.variables)
    assert set(got.coords) == set(ref.coords)
    assert dict(got.attrs) == dict(ref.attrs)
    for name in ref.variables:
        assert got[name].dims == ref[name].dims
        assert dict(got[name].attrs) == dict(ref[name].attrs)
        if ref[name].dtype.kind in {"f", "i", "u"}:
            np.testing.assert_allclose(
                got[name].values,
                ref[name].values,
                rtol=0,
                atol=0,
                equal_nan=True,
            )
        else:
            np.testing.assert_array_equal(got[name].values, ref[name].values)


def test_open_mfdataset_preprocess_and_source_encoding_parity(tmp_path: pathlib.Path) -> None:
    import netcdfrust as ncr

    pytest.importorskip("dask")
    files: list[pathlib.Path] = []
    for i in range(3):
        p = tmp_path / f"mon_{i}.nc"
        files.append(p)
        with netCDF4.Dataset(p, "w", format="NETCDF4") as nc:
            nc.institution = "skyborn"
            nc.run_id = f"run_{i}"
            nc.createDimension("t", 2)
            nc.createDimension("x", 3)
            t = nc.createVariable("t", "f8", ("t",))
            t.units = "days since 2024-01-01"
            t[:] = np.array([i * 2.0, i * 2.0 + 1.0])
            x = nc.createVariable("x", "f8", ("x",))
            x[:] = np.arange(3, dtype=np.float64)
            v = nc.createVariable("raw_temp", "f4", ("t", "x"))
            v.units = "K"
            v[:] = np.arange(6, dtype=np.float32).reshape(2, 3) + i * 10.0
            junk = nc.createVariable("junk", "f4", ("t",))
            junk[:] = np.zeros(2, dtype=np.float32)

    seen_sources: list[str] = []

    def _preprocess(ds: xr.Dataset) -> xr.Dataset:
        src = ds.encoding.get("source")
        assert isinstance(src, str) and src.endswith(".nc")
        seen_sources.append(src)
        return ds.drop_vars("junk").rename({"t": "time", "raw_temp": "temp"})

    with (
        xr.open_mfdataset(
            files,
            engine="netcdf4",
            combine="by_coords",
            preprocess=_preprocess,
            combine_attrs="drop_conflicts",
            chunks={"x": 2},
        ) as ref,
        ncr.open_mfdataset(
            files,
            combine="by_coords",
            preprocess=_preprocess,
            combine_attrs="drop_conflicts",
            chunks={"x": 2},
        ) as got,
    ):
        assert len(seen_sources) == 6
        assert seen_sources[3:] == [str(p) for p in files]
        assert got["temp"].chunks is not None
        _assert_ds_oracle_parity(got, ref)


def test_open_mfdataset_2d_by_coords_tiles_and_nested_multiaxis_parity(
    tmp_path: pathlib.Path,
) -> None:
    import netcdfrust as ncr

    # 2x2 spatial tile grid with both lat and lon varying (and a fixed time dim).
    grid_paths: list[list[pathlib.Path]] = []
    flat_paths: list[pathlib.Path] = []
    for iy in range(2):
        row: list[pathlib.Path] = []
        for ix in range(2):
            p = tmp_path / f"tile_y{iy}_x{ix}.nc"
            row.append(p)
            flat_paths.append(p)
            with netCDF4.Dataset(p, "w", format="NETCDF4") as nc:
                nc.createDimension("lat", 2)
                nc.createDimension("lon", 3)
                lat = nc.createVariable("lat", "f8", ("lat",))
                lat[:] = np.array([iy * 2.0, iy * 2.0 + 1.0])
                lon = nc.createVariable("lon", "f8", ("lon",))
                lon[:] = np.array([ix * 3.0, ix * 3.0 + 1.0, ix * 3.0 + 2.0])
                v = nc.createVariable("sst", "f4", ("lat", "lon"))
                v[:] = np.arange(6, dtype=np.float32).reshape(2, 3) + (iy * 100 + ix * 10)
        grid_paths.append(row)

    # 2-D combine="by_coords"
    with (
        xr.open_mfdataset(flat_paths, engine="netcdf4", combine="by_coords") as ref_bc,
        ncr.open_mfdataset(flat_paths, combine="by_coords") as got_bc,
    ):
        _assert_ds_oracle_parity(got_bc, ref_bc)

    # 2-D combine="nested" with nested path lists and sequence concat_dim
    with (
        xr.open_mfdataset(
            grid_paths, engine="netcdf4", combine="nested", concat_dim=["lat", "lon"]
        ) as ref_nst,
        ncr.open_mfdataset(grid_paths, combine="nested", concat_dim=["lat", "lon"]) as got_nst,
    ):
        _assert_ds_oracle_parity(got_nst, ref_nst)


def test_open_mfdataset_combine_attrs_attrs_file_join_and_fast_path_close(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import netcdfrust as ncr
    from netcdfrust import _netcdfrust_rs as ext

    # 1. Homogeneous 1-D series: fast path with combine_attrs, attrs_file, and close lifecycle.
    hom_files: list[pathlib.Path] = []
    for i in range(3):
        p = tmp_path / f"hom_{i}.nc"
        hom_files.append(p)
        with netCDF4.Dataset(p, "w", format="NETCDF4") as nc:
            nc.common = "shared"
            nc.part = f"p{i}"
            if i == 0:
                nc.only_first = "yes"
            if i == 2:
                nc.only_last = "yes"
            nc.createDimension("time", 2)
            nc.createDimension("x", 3)
            t = nc.createVariable("time", "f8", ("time",))
            t.units = "days since 2024-01-01"
            t[:] = np.array([i * 2.0, i * 2.0 + 1.0])
            x = nc.createVariable("x", "f8", ("x",))
            x[:] = np.arange(3, dtype=np.float64)
            v = nc.createVariable("temp", "f4", ("time", "x"))
            v.units = "K"
            v.tag = f"v{i}"
            v[:] = np.arange(6, dtype=np.float32).reshape(2, 3) + i * 10.0

    for mode in ("override", "drop", "drop_conflicts"):
        with (
            xr.open_mfdataset(hom_files, engine="netcdf4", combine_attrs=mode) as ref,
            ncr.open_mfdataset(hom_files, combine_attrs=mode) as got,
        ):
            assert isinstance(got["temp"].variable._data.array, ncr.MfNcBackendArray)
            _assert_ds_oracle_parity(got, ref)

    def _custom_attrs(attrs_list: list[dict[str, object]], context: object) -> dict[str, object]:
        _ = context
        seen: set[str] = set()
        for a in attrs_list:
            if "part" in a:
                seen.add(str(a["part"]))
            if "parts" in a and a["parts"]:
                seen.update(str(a["parts"]).split(","))
        return {"parts": ",".join(sorted(seen)), "common": attrs_list[0].get("common", "")}

    with (
        xr.open_mfdataset(hom_files, engine="netcdf4", combine_attrs=_custom_attrs) as ref_cb,
        ncr.open_mfdataset(hom_files, combine_attrs=_custom_attrs) as got_cb,
    ):
        assert isinstance(got_cb["temp"].variable._data.array, ncr.MfNcBackendArray)
        assert got_cb.attrs["parts"] == "p0,p1,p2"
        _assert_ds_oracle_parity(got_cb, ref_cb)

    with (
        xr.open_mfdataset(hom_files, engine="netcdf4", attrs_file=hom_files[2]) as ref_af,
        ncr.open_mfdataset(hom_files, attrs_file=hom_files[2]) as got_af,
    ):
        assert isinstance(got_af["temp"].variable._data.array, ncr.MfNcBackendArray)
        _assert_ds_oracle_parity(got_af, ref_af)

    with pytest.raises(xr.MergeError):
        ncr.open_mfdataset(hom_files, combine_attrs="identical")
    with pytest.raises(xr.MergeError):
        ncr.open_mfdataset(hom_files, combine_attrs="no_conflicts")

    # 2. join="outer" with shifted non-concat coordinates and different lengths.
    outer_files: list[pathlib.Path] = []
    for i, xvals in enumerate(([0.0, 1.0], [1.0, 2.0, 3.0])):
        p = tmp_path / f"outer_{i}.nc"
        outer_files.append(p)
        with netCDF4.Dataset(p, "w", format="NETCDF4") as nc:
            nc.createDimension("time", 2)
            nc.createDimension("x", len(xvals))
            t = nc.createVariable("time", "f8", ("time",))
            t.units = "days since 2024-01-01"
            t[:] = np.array([i * 2.0, i * 2.0 + 1.0])
            x = nc.createVariable("x", "f8", ("x",))
            x[:] = np.array(xvals, dtype=np.float64)
            v = nc.createVariable("val", "f4", ("time", "x"))
            v[:] = np.full((2, len(xvals)), float(i + 1), dtype=np.float32)

    for join_mode in ("outer", "inner"):
        with (
            xr.open_mfdataset(outer_files, engine="netcdf4", join=join_mode) as ref_j,
            ncr.open_mfdataset(outer_files, join=join_mode) as got_j,
        ):
            _assert_ds_oracle_parity(got_j, ref_j)

    # 3. Context-manager / ds.close() drops MfNcStore.open_file_count to zero (fast + fallback).
    opened_stores: list[ext.MfNcStore] = []
    orig_open = ext.MfNcStore.open

    def _spy_open(*args: object, **kwargs: object) -> ext.MfNcStore:
        st = orig_open(*args, **kwargs)  # type: ignore[arg-type]
        opened_stores.append(st)
        return st

    monkeypatch.setattr(ext.MfNcStore, "open", _spy_open)

    # Fast path
    with ncr.open_mfdataset(hom_files, combine="by_coords") as ds_fast:
        _ = ds_fast["temp"].values
        assert opened_stores[-1].open_file_count > 0
    assert opened_stores[-1].open_file_count == 0
    # Idempotent repeated close
    opened_stores[-1].close()
    assert opened_stores[-1].open_file_count == 0

    # Fallback path
    with ncr.open_mfdataset(
        hom_files,
        combine="by_coords",
        preprocess=lambda d: d,
    ) as ds_fb:
        _ = ds_fb["temp"].values
        assert opened_stores[-1].open_file_count > 0
    assert opened_stores[-1].open_file_count == 0


def test_open_mfdataset_data_vars_coords_compat_and_timed_tiles_parity(
    tmp_path: pathlib.Path,
) -> None:
    import netcdfrust as ncr

    # 1. data_vars, coords, and compat parity
    files: list[pathlib.Path] = []
    for i in range(2):
        p = tmp_path / f"opts_{i}.nc"
        files.append(p)
        with netCDF4.Dataset(p, "w", format="NETCDF4") as nc:
            nc.createDimension("time", 2)
            nc.createDimension("x", 3)
            t = nc.createVariable("time", "f8", ("time",))
            t.units = "days since 2024-01-01"
            t[:] = np.array([i * 2.0, i * 2.0 + 1.0])
            x = nc.createVariable("x", "f8", ("x",))
            x[:] = np.arange(3, dtype=np.float64)
            temp = nc.createVariable("temp", "f4", ("time", "x"))
            temp[:] = np.full((2, 3), float(i + 1), dtype=np.float32)
            mask = nc.createVariable("mask", "f4", ("x",))
            mask[:] = np.array([1.0, 0.0, 1.0], dtype=np.float32)

    for kwargs in (
        {"data_vars": "minimal", "coords": "minimal", "compat": "identical"},
        {"data_vars": "different", "coords": "all", "compat": "no_conflicts"},
        {"data_vars": "minimal", "coords": "minimal", "compat": "override"},
        {"data_vars": ["temp"], "coords": "different", "compat": "no_conflicts"},
    ):
        with (
            xr.open_mfdataset(files, engine="netcdf4", combine="by_coords", **kwargs) as ref,
            ncr.open_mfdataset(files, combine="by_coords", **kwargs) as got,
        ):
            _assert_ds_oracle_parity(got, ref)

    # 2. 2-D spatial tiles that ALSO share a fixed CF time coordinate
    tile_files: list[pathlib.Path] = []
    for iy in range(2):
        for ix in range(2):
            p = tmp_path / f"timed_tile_{iy}_{ix}.nc"
            tile_files.append(p)
            with netCDF4.Dataset(p, "w", format="NETCDF4") as nc:
                nc.createDimension("time", 2)
                nc.createDimension("lat", 2)
                nc.createDimension("lon", 2)
                t = nc.createVariable("time", "f8", ("time",))
                t.units = "days since 2024-01-01"
                t[:] = np.array([0.0, 1.0])
                lat = nc.createVariable("lat", "f8", ("lat",))
                lat[:] = np.array([iy * 2.0, iy * 2.0 + 1.0])
                lon = nc.createVariable("lon", "f8", ("lon",))
                lon[:] = np.array([ix * 2.0, ix * 2.0 + 1.0])
                v = nc.createVariable("sst", "f4", ("time", "lat", "lon"))
                v[:] = np.full((2, 2, 2), float(iy * 10 + ix), dtype=np.float32)

    with (
        xr.open_mfdataset(tile_files, engine="netcdf4", combine="by_coords") as ref_t,
        ncr.open_mfdataset(tile_files, combine="by_coords") as got_t,
    ):
        _assert_ds_oracle_parity(got_t, ref_t)


def test_open_mfdataset_invariant_data_vars_aux_coords_and_conflict_parity(
    tmp_path: pathlib.Path,
) -> None:
    import netcdfrust as ncr

    # 1. Invariant data var under data_vars="all" (default) must concatenate like xarray,
    #    while data_vars="minimal" keeps it un-concatenated and checks compat="no_conflicts".
    inv_files: list[pathlib.Path] = []
    for i in range(2):
        p = tmp_path / f"inv_{i}.nc"
        inv_files.append(p)
        with netCDF4.Dataset(p, "w", format="NETCDF4") as nc:
            nc.createDimension("time", 2)
            nc.createDimension("x", 3)
            t = nc.createVariable("time", "f8", ("time",))
            t.units = "days since 2024-01-01"
            t[:] = np.array([i * 2.0, i * 2.0 + 1.0])
            x = nc.createVariable("x", "f8", ("x",))
            x[:] = np.arange(3, dtype=np.float64)
            temp = nc.createVariable("temp", "f4", ("time", "x"))
            temp[:] = np.full((2, 3), float(i + 1), dtype=np.float32)
            mask = nc.createVariable("mask", "f4", ("x",))
            mask[:] = np.array([1.0, 0.0, 1.0], dtype=np.float32)

    with (
        xr.open_mfdataset(inv_files, engine="netcdf4", combine="by_coords", data_vars="all") as ref_all,
        ncr.open_mfdataset(inv_files, combine="by_coords", data_vars="all") as got_all,
    ):
        _assert_ds_oracle_parity(got_all, ref_all)
        assert got_all["mask"].dims == ("time", "x")

    with (
        xr.open_mfdataset(inv_files, engine="netcdf4", combine="by_coords", data_vars="minimal") as ref_min,
        ncr.open_mfdataset(inv_files, combine="by_coords", data_vars="minimal") as got_min,
    ):
        _assert_ds_oracle_parity(got_min, ref_min)
        assert got_min["mask"].dims == ("x",)

    # Conflicting invariant data variable under data_vars="minimal" + compat="no_conflicts"
    conflict_files: list[pathlib.Path] = []
    for i in range(2):
        p = tmp_path / f"conflict_{i}.nc"
        conflict_files.append(p)
        with netCDF4.Dataset(p, "w", format="NETCDF4") as nc:
            nc.createDimension("time", 2)
            nc.createDimension("x", 3)
            t = nc.createVariable("time", "f8", ("time",))
            t.units = "days since 2024-01-01"
            t[:] = np.array([i * 2.0, i * 2.0 + 1.0])
            x = nc.createVariable("x", "f8", ("x",))
            x[:] = np.arange(3, dtype=np.float64)
            temp = nc.createVariable("temp", "f4", ("time", "x"))
            temp[:] = np.full((2, 3), float(i + 1), dtype=np.float32)
            mask = nc.createVariable("mask", "f4", ("x",))
            mask[:] = np.full(3, float(i), dtype=np.float32)

    with pytest.raises(xr.MergeError):
        ncr.open_mfdataset(
            conflict_files,
            combine="by_coords",
            data_vars="minimal",
            compat="no_conflicts",
        )
    with (
        xr.open_mfdataset(
            conflict_files,
            engine="netcdf4",
            combine="by_coords",
            data_vars="minimal",
            coords="minimal",
            compat="override",
        ) as ref_ov,
        ncr.open_mfdataset(
            conflict_files,
            combine="by_coords",
            data_vars="minimal",
            coords="minimal",
            compat="override",
        ) as got_ov,
    ):
        _assert_ds_oracle_parity(got_ov, ref_ov)

    # 2. Non-1D and scalar auxiliary coordinates must fall back to xarray combine parity.
    aux_files: list[pathlib.Path] = []
    for i in range(2):
        p = tmp_path / f"aux_{i}.nc"
        aux_files.append(p)
        with netCDF4.Dataset(p, "w", format="NETCDF4") as nc:
            nc.createDimension("time", 1)
            nc.createDimension("y", 2)
            nc.createDimension("x", 2)
            t = nc.createVariable("time", "f8", ("time",))
            t.units = "days since 2024-01-01"
            t[:] = np.array([float(i)])
            lat2d = nc.createVariable("lat_2d", "f4", ("y", "x"))
            lat2d[:] = np.array([[10.0, 10.0], [20.0, 20.0]], dtype=np.float32) + float(i)
            sensor_h = nc.createVariable("sensor_height", "f4", ())
            sensor_h.assignValue(float(100 + i))
            field = nc.createVariable("field", "f4", ("time", "y", "x"))
            field.coordinates = "lat_2d sensor_height"
            field[:] = np.full((1, 2, 2), float(i + 5), dtype=np.float32)

    with (
        xr.open_mfdataset(aux_files, engine="netcdf4", combine="by_coords") as ref_aux,
        ncr.open_mfdataset(aux_files, combine="by_coords") as got_aux,
    ):
        _assert_ds_oracle_parity(got_aux, ref_aux)


def test_mfdataset_and_open_mfdatatree_close_releases_store_handles(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import netcdfrust as ncr
    from netcdfrust import _netcdfrust_rs as ext

    files: list[pathlib.Path] = []
    for i in range(2):
        p = tmp_path / f"tree_{i}.nc"
        files.append(p)
        with netCDF4.Dataset(p, "w", format="NETCDF4") as nc:
            nc.createDimension("time", 2)
            nc.createDimension("x", 3)
            t = nc.createVariable("time", "f8", ("time",))
            t.units = "days since 2024-01-01"
            t[:] = np.array([i * 2.0, i * 2.0 + 1.0])
            grp = nc.createGroup("sub")
            grp.createDimension("time", 2)
            grp.createDimension("x", 3)
            gt = grp.createVariable("time", "f8", ("time",))
            gt.units = "days since 2024-01-01"
            gt[:] = np.array([i * 2.0, i * 2.0 + 1.0])
            gv = grp.createVariable("val", "f4", ("time", "x"))
            gv[:] = np.full((2, 3), float(i + 1), dtype=np.float32)

    opened_stores: list[ext.MfNcStore] = []
    orig_open = ext.MfNcStore.open

    def _spy_open(*args: object, **kwargs: object) -> ext.MfNcStore:
        st = orig_open(*args, **kwargs)  # type: ignore[arg-type]
        opened_stores.append(st)
        return st

    monkeypatch.setattr(ext.MfNcStore, "open", _spy_open)

    # 1. compat.MFDataset.close() closes underlying MfNcStore
    with ncr.MFDataset(files, aggdim="time") as mf:
        _ = mf.variables["time"][:]
        assert opened_stores[-1].open_file_count > 0
    assert opened_stores[-1].open_file_count == 0

    with pytest.raises(ValueError, match="aggregation dimension"):
        ncr.MFDataset(files, aggdim="missing_dim")
    assert opened_stores[-1].open_file_count == 0

    # 2. open_mfdatatree().close() closes underlying MfNcStore
    with ncr.open_mfdatatree(files, combine="by_coords") as dt:
        _ = dt["sub"]["val"].values
        assert opened_stores[-1].open_file_count > 0
    assert opened_stores[-1].open_file_count == 0

    with pytest.raises(ValueError, match="concat_dim"):
        ncr.open_mfdatatree(files, combine="nested", concat_dim="missing_dim")
    assert opened_stores[-1].open_file_count == 0



