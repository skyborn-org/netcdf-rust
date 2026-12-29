"""Compatibility, encoding parity, phony_dims, zero-copy buffer, and filter bridge tests."""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys

import netCDF4
import numpy as np
import pytest
import xarray as xr

import netcdfrust

TESTDATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "testdata"


def _fixture(subdir: str, name: str) -> pathlib.Path:
    path = TESTDATA_DIR / subdir / name
    if not path.exists():
        pytest.skip(f"fixture {subdir}/{name} not found")
    return path


def test_lazy_import_skips_heavy_numerical_deps() -> None:
    code = (
        "import sys, netcdfrust; "
        "assert 'numpy' not in sys.modules; "
        "assert 'xarray' not in sys.modules; "
        "assert 'dask' not in sys.modules"
    )
    subprocess.run([sys.executable, "-B", "-c", code], check=True)


def test_from_bytes_zero_copy_readonly_and_writable_fallback() -> None:
    nc4_path = _fixture("netcdf4", "nc4_compressed.nc")
    raw_bytes = nc4_path.read_bytes()
    base_refs = sys.getrefcount(raw_bytes)
    handle = netcdfrust.NcFileHandle.from_bytes(raw_bytes)
    assert sys.getrefcount(raw_bytes) >= base_refs + 1
    dims, vars_v2, _attrs, _children = handle.group_metadata(schema_version=2)
    assert dims and vars_v2
    first = vars_v2[0]["name"]
    expected = np.asarray(handle.read_variable(first))
    del handle
    assert sys.getrefcount(raw_bytes) == base_refs

    ro_view = memoryview(raw_bytes)
    with netcdfrust.open(ro_view) as ds_mv:
        np.testing.assert_array_equal(ds_mv[first][:], expected)

    mutable = bytearray(raw_bytes)
    with netcdfrust.open(mutable) as ds_ba:
        mutable[:] = b"\x00" * len(mutable)
        np.testing.assert_array_equal(ds_ba[first][:], expected)


def test_user_defined_attributes_return_structured_python_objects() -> None:
    path = _fixture("netcdf4", "nc4_user_attribute_values.nc")
    with netcdfrust.open(path) as ds:
        attrs = ds.attrs
        assert attrs
        for key, value in attrs.items():
            assert not (isinstance(value, str) and value.startswith("UserDefined {")), (
                f"attribute {key!r} should be structured, got {value!r}"
            )
            assert isinstance(value, (dict, list, bytes, np.ndarray, np.generic, str, int, float))


def test_filter_registry_bridge_and_custom_decoder() -> None:
    reg = netcdfrust.FilterRegistry()
    ids = reg.supported_filter_ids()
    assert 1 in ids and 2 in ids and 3 in ids
    assert reg.has_filter(1)
    assert reg.filter_name(1) == "deflate"
    assert not reg.legacy_fletcher32_fallback
    reg2 = reg.with_legacy_fletcher32_fallback(True)
    assert reg2.legacy_fletcher32_fallback
    assert not reg.legacy_fletcher32_fallback

    called: list[dict[str, object]] = []

    def passthrough_shuffle(meta: dict[str, object], data: bytes, elem_size: int) -> bytes:
        called.append({"meta": meta, "elem_size": elem_size})
        arr = np.frombuffer(data, dtype=np.uint8)
        n_items = len(data) // elem_size
        return arr.reshape(elem_size, n_items).T.tobytes()

    reg.register(2, passthrough_shuffle)
    path = _fixture("hdf5", "chunked_shuffle_deflate.h5")
    with netcdfrust.open(path, filter_registry=reg) as ds:
        vname = next(iter(ds.variables))
        got = ds[vname][:]
    with netcdfrust.open(path) as ds_ref:
        ref = ds_ref[vname][:]
    assert called, "custom registered filter callback was not invoked"
    np.testing.assert_array_equal(got, ref)


def test_group_metadata_schema_v2_and_xarray_encoding_parity(tmp_path: pathlib.Path) -> None:
    data = np.arange(8 * 10 * 12, dtype=np.float32).reshape(8, 10, 12)
    cases = [
        ("classic.nc", "NETCDF3_CLASSIC", False, False, False, None),
        ("nc4_classic.nc", "NETCDF4_CLASSIC", True, True, True, (4, 5, 6)),
        ("nc4_full.nc", "NETCDF4", True, True, False, (4, 5, 6)),
    ]
    for fname, fmt, zlib, shuffle, fletcher32, chunks in cases:
        src = tmp_path / fname
        with netCDF4.Dataset(src, "w", format=fmt) as nc:
            nc.createDimension("time", None if fmt != "NETCDF3_CLASSIC" else 8)
            nc.createDimension("lat", 10)
            nc.createDimension("lon", 12)
            kwargs: dict[str, object] = {}
            if fmt != "NETCDF3_CLASSIC":
                kwargs = {
                    "zlib": zlib,
                    "complevel": 5,
                    "shuffle": shuffle,
                    "fletcher32": fletcher32,
                    "chunksizes": chunks,
                }
            var = nc.createVariable("tas", "f4", ("time", "lat", "lon"), **kwargs)
            var[:] = data
            flat = nc.createVariable("flat", "f4", ("lon",))
            flat[:] = np.arange(12, dtype=np.float32)

        handle = netcdfrust.NcFileHandle.open(str(src))
        _d1, v1, _a1, _c1 = handle.group_metadata(schema_version=1)
        assert isinstance(v1[0], tuple) and len(v1[0]) == 6
        _d2, v2, _a2, _c2 = handle.group_metadata(schema_version=2)
        assert isinstance(v2[0], dict) and v2[0]["version"] == 2
        assert "storage" in v2[0]

        with (
            xr.open_dataset(src, engine="netcdf-rust") as ds_rs,
            xr.open_dataset(src, engine="netcdf4") as ds_nc,
        ):
            if fmt != "NETCDF3_CLASSIC":
                assert "time" in ds_rs.encoding["unlimited_dims"]
            for vname in ("tas", "flat"):
                rs_enc = ds_rs[vname].encoding
                nc_enc = ds_nc[vname].encoding
                for key in (
                    "contiguous",
                    "chunksizes",
                    "zlib",
                    "szip",
                    "zstd",
                    "bzip2",
                    "blosc",
                    "complevel",
                    "shuffle",
                    "fletcher32",
                    "endian",
                ):
                    if key in nc_enc:
                        assert rs_enc.get(key) == nc_enc[key], f"{fname}/{vname}/{key}: {rs_enc} != {nc_enc}"
                if fmt == "NETCDF3_CLASSIC":
                    for hdf_key in (
                        "zlib",
                        "shuffle",
                        "fletcher32",
                        "complevel",
                        "contiguous",
                        "chunksizes",
                        "endian",
                    ):
                        assert hdf_key not in rs_enc, (
                            f"{fname}/{vname} unexpectedly emitted {hdf_key}: {rs_enc}"
                        )
            out_path = tmp_path / f"roundtrip_{fname}"
            ds_rs.to_netcdf(out_path, engine="netcdf4")

        with xr.open_dataset(tmp_path / f"roundtrip_{fname}", engine="netcdf4") as ds_rt:
            np.testing.assert_array_equal(ds_rt["tas"].values, data)
            if fmt != "NETCDF3_CLASSIC":
                assert ds_rt["tas"].encoding["zlib"] is True
                assert ds_rt["tas"].encoding["complevel"] == 5
                assert ds_rt["tas"].encoding["shuffle"] is True
                assert ds_rt["tas"].encoding["fletcher32"] is fletcher32
                assert ds_rt["tas"].encoding["chunksizes"] == chunks


def test_phony_dims_on_existing_hdf5_fixture() -> None:
    h5_path = _fixture("hdf5", "multi_dim_4d.h5")
    entry = netcdfrust.NetcdfRustBackendEntrypoint()
    assert entry.guess_can_open(h5_path)
    with (
        xr.open_dataset(h5_path, engine="netcdf-rust", phony_dims="sort") as ds_sort,
        xr.open_dataset(h5_path, engine="netcdf-rust", phony_dims="access") as ds_acc,
    ):
        assert all(name.startswith("phony_dim_") for name in ds_sort.sizes)
        assert all(name.startswith("phony_dim_") for name in ds_acc.sizes)
        assert len(ds_sort.data_vars) == len(ds_acc.data_vars) >= 1
        for vname in ds_sort.data_vars:
            np.testing.assert_array_equal(ds_sort[vname].values, ds_acc[vname].values)
    # Invalid phony_dims raises ValueError
    with pytest.raises(ValueError, match="phony_dims"):
        xr.open_dataset(h5_path, engine="netcdf-rust", phony_dims="invalid")


def test_phony_dims_and_h5_extension_parity_with_h5netcdf(tmp_path: pathlib.Path) -> None:
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("h5netcdf")

    h5_path = tmp_path / "raw_sat.h5"
    with h5py.File(h5_path, "w") as hf:
        hf.create_dataset("rad", data=np.arange(12, dtype=np.float32).reshape(3, 4))
        hf.create_dataset("lat", data=np.arange(4, dtype=np.float32))
        grp = hf.create_group("swath")
        grp.create_dataset("tb", data=np.arange(30, dtype=np.float32).reshape(5, 3, 2))

    entry = netcdfrust.NetcdfRustBackendEntrypoint()
    assert entry.guess_can_open(h5_path)
    assert entry.guess_can_open(str(h5_path).replace(".h5", ".hdf5"))

    for mode in ("sort", "access"):
        with (
            xr.open_dataset(h5_path, engine="netcdf-rust", phony_dims=mode) as ds_rs,
            xr.open_dataset(h5_path, engine="h5netcdf", phony_dims=mode) as ds_h5,
        ):
            assert dict(ds_rs.sizes) == dict(ds_h5.sizes), f"mode={mode}: {ds_rs.sizes} != {ds_h5.sizes}"
            for vname in ds_h5.data_vars:
                assert ds_rs[vname].dims == ds_h5[vname].dims
                np.testing.assert_array_equal(ds_rs[vname].values, ds_h5[vname].values)

        with (
            xr.open_dataset(h5_path, engine="netcdf-rust", group="swath", phony_dims=mode) as sub_rs,
            xr.open_dataset(h5_path, engine="h5netcdf", group="swath", phony_dims=mode) as sub_h5,
        ):
            assert sub_rs["tb"].dims == sub_h5["tb"].dims
            np.testing.assert_array_equal(sub_rs["tb"].values, sub_h5["tb"].values)


def test_inplace_append_and_metadata_edits_preserve_existing_chunk_bytes(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "inplace.nc"
    orig_data = np.arange(16 * 16, dtype=np.float32).reshape(16, 16)
    with netCDF4.Dataset(path, "w", format="NETCDF4") as nc:
        nc.createDimension("y", 16)
        nc.createDimension("x", 16)
        v = nc.createVariable("base", "f4", ("y", "x"), chunksizes=(8, 8), zlib=True, complevel=4)
        v[:] = orig_data
        nc.title = "initial"

    before_manifest = netcdfrust.NcFileHandle.open(str(path)).variable_manifest("base")
    before_bytes = path.read_bytes()

    with netcdfrust.Dataset(path, "r+") as ds:
        ds.title = "updated"
        ds.setncattr("note", "in-place edit")
        ds.createDimension("z", 3)
        grp = ds.createGroup("diag")
        grp.units = "K"
        nv = grp.createVariable("extra", "f4", ("z",), contiguous=True)
        nv[:] = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        np.testing.assert_array_equal(ds["base"][:], orig_data)
        np.testing.assert_array_equal(ds["/diag/extra"][:], np.array([1.0, 2.0, 3.0], dtype=np.float32))

    after_manifest = netcdfrust.NcFileHandle.open(str(path)).variable_manifest("base")
    after_bytes = path.read_bytes()

    assert before_manifest["chunk_count"] == after_manifest["chunk_count"] >= 1
    np.testing.assert_array_equal(before_manifest["offsets"], after_manifest["offsets"])
    np.testing.assert_array_equal(before_manifest["lengths"], after_manifest["lengths"])
    for offset, stored_len in zip(before_manifest["offsets"], before_manifest["lengths"], strict=True):
        start = int(offset)
        end = start + int(stored_len)
        assert before_bytes[start:end] == after_bytes[start:end]

    with netCDF4.Dataset(path, "r") as check:
        assert check.title == "updated"
        assert check.note == "in-place edit"
        assert check.groups["diag"].units == "K"
        np.testing.assert_array_equal(check["base"][:], orig_data)
        np.testing.assert_array_equal(check["/diag/extra"][:], np.array([1.0, 2.0, 3.0], dtype=np.float32))


def test_dropin_dataset_parity_with_netcdf4(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "compat.nc"
    raw_i2 = np.array([[-9999, 10, 20], [30, 40, -9999]], dtype=np.int16)
    with netcdfrust.Dataset(path, "w", format="NETCDF4") as ds:
        ds.set_fill_on()
        ds.title = "drop-in parity"
        ds.setncatts({"institution": "test", "version": 2})
        t_dim = ds.createDimension("time", None)
        x_dim = ds.createDimension("x", 3)
        assert t_dim.isunlimited() and not x_dim.isunlimited()
        assert len(x_dim) == 3

        tv = ds.createVariable("time", "f8", ("time",))
        tv.units = "days since 2020-01-01 00:00:00"
        tv.calendar = "standard"
        tv[:] = np.array([0.0, 1.0], dtype=np.float64)

        pv = ds.createVariable(
            "temp",
            "i2",
            ("time", "x"),
            zlib=True,
            complevel=3,
            chunksizes=(1, 3),
            fill_value=np.int16(-9999),
        )
        pv.scale_factor = np.float32(0.1)
        pv.add_offset = np.float32(273.15)
        pv.units = "K"
        pv.set_auto_scale(False)
        pv[:] = raw_i2
        pv.set_auto_scale(True)

        sub = ds.createGroup("nested")
        sv = sub.createVariable("flag", "i4", ("x",))
        sv[:] = np.array([1, 2, 3], dtype=np.int32)
        ds.setncattr("temp_attr", "drop_me")
        ds.renameAttribute("temp_attr", "renamed_attr")
        ds.delncattr("renamed_attr")

        et = ds.createEnumType(np.int8, "quality", {"bad": 0, "good": 1})
        ev = ds.createVariable("qc", et, ("x",))
        ev[:] = np.array([0, 1, 1], dtype=np.int8)
        ct_dtype = np.dtype([("id", "<i4"), ("val", "<f4")])
        ct = ds.createCompoundType(ct_dtype, "obs")
        cv = ds.createVariable("obs_var", ct, ("x",))
        cv[:] = np.array([(1, 1.5), (2, 2.5), (3, 3.5)], dtype=ct_dtype)
        vt = ds.createVLType(np.int32, "vlen_i32")
        assert "quality" in ds.enumtypes and "obs" in ds.cmptypes and "vlen_i32" in ds.vltypes
        _ = vt

        assert ds.isopen()
        ds.sync()

    with (
        netcdfrust.Dataset(path, "r") as ds_rs,
        netCDF4.Dataset(path, "r") as ds_nc,
    ):
        assert ds_rs.data_model == ds_nc.data_model
        assert ds_rs.filepath() == os.fspath(path)
        assert ds_rs.ncattrs() == ds_nc.ncattrs()
        assert ds_rs.title == ds_nc.title
        assert ds_rs.dimensions["time"].isunlimited()
        assert len(ds_rs.dimensions["time"]) == len(ds_nc.dimensions["time"]) == 2
        assert ds_rs["/nested/flag"].shape == (3,)
        np.testing.assert_array_equal(ds_rs["/nested/flag"][:], np.array([1, 2, 3], dtype=np.int32))
        assert ds_rs["temp"].chunking() == ds_nc["temp"].chunking()
        assert ds_rs["temp"].filters() == ds_nc["temp"].filters()
        assert ds_rs["temp"].endian() == ds_nc["temp"].endian()

        masked_rs = ds_rs["temp"][:]
        masked_nc = ds_nc["temp"][:]
        assert np.ma.isMaskedArray(masked_rs)
        np.testing.assert_array_equal(masked_rs.mask, masked_nc.mask)
        np.testing.assert_allclose(masked_rs.compressed(), masked_nc.compressed(), rtol=1e-6, atol=1e-6)

        ds_rs["temp"].set_auto_maskandscale(False)
        ds_nc["temp"].set_auto_maskandscale(False)
        np.testing.assert_array_equal(ds_rs["temp"][:], ds_nc["temp"][:])

        # Fancy outer indexing & boolean indexing
        ds_rs["temp"].set_auto_maskandscale(False)
        np.testing.assert_array_equal(ds_rs["temp"][[0, 1], [0, 2]], raw_i2[[0, 1], :][:, [0, 2]])
        np.testing.assert_array_equal(
            ds_rs["temp"][np.array([True, False])],
            raw_i2[[0], :],
        )

        # Time helpers parity
        dates_rs = netcdfrust.num2date(ds_rs["time"][:], ds_rs["time"].units, ds_rs["time"].calendar)
        dates_nc = netCDF4.num2date(ds_nc["time"][:], ds_nc["time"].units, ds_nc["time"].calendar)
        assert [str(d) for d in dates_rs] == [str(d) for d in dates_nc]
        np.testing.assert_allclose(
            netcdfrust.date2num(dates_rs, ds_rs["time"].units, ds_rs["time"].calendar),
            netCDF4.date2num(dates_nc, ds_nc["time"].units, ds_nc["time"].calendar),
        )
        assert netcdfrust.date2index(dates_rs[1], ds_rs["time"]) == 1

    # Char helpers & default_fillvals parity
    for k in ("S1", "i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", "f4", "f8"):
        assert netcdfrust.default_fillvals[k] == netCDF4.default_fillvals[k]
    chars = netcdfrust.stringtochar(np.array(["abc", "d"], dtype="S3"))
    np.testing.assert_array_equal(chars, netCDF4.stringtochar(np.array(["abc", "d"], dtype="S3")))
    np.testing.assert_array_equal(netcdfrust.chartostring(chars), netCDF4.chartostring(chars))
    np.testing.assert_array_equal(
        netcdfrust.stringtoarr("hi", 5),
        netCDF4.stringtoarr("hi", 5),
    )

    # Diskless non-persistent dataset
    with netcdfrust.Dataset("mem.nc", "w", diskless=True, persist=False) as mem_ds:
        mem_ds.createDimension("x", 2)
        mv = mem_ds.createVariable("v", "f4", ("x",))
        mv[:] = np.array([3.0, 4.0], dtype=np.float32)
        mem_buf = mem_ds.close()
    assert mem_buf is not None
    with netcdfrust.Dataset("ignored", "r", memory=mem_buf) as mem_ro:
        np.testing.assert_array_equal(mem_ro["v"][:], np.array([3.0, 4.0], dtype=np.float32))

    # MFDataset parity
    mf_files = []
    for idx in range(2):
        fp = tmp_path / f"mf_{idx}.nc"
        with netCDF4.Dataset(fp, "w", format="NETCDF4_CLASSIC") as nc:
            nc.createDimension("time", None)
            nc.createDimension("x", 2)
            v = nc.createVariable("val", "f4", ("time", "x"))
            v[:] = np.full((2, 2), float(idx + 1), dtype=np.float32)
        mf_files.append(fp)
    with (
        netcdfrust.MFDataset(mf_files) as mf_rs,
        netCDF4.MFDataset([str(p) for p in mf_files]) as mf_nc,
    ):
        assert len(mf_rs.dimensions["time"]) == len(mf_nc.dimensions["time"]) == 4
        np.testing.assert_array_equal(mf_rs.variables["val"][:], mf_nc.variables["val"][:])


def test_compat_edge_validation_and_atomic_writes(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import netcdfrust.compat as compat_mod

    # 1. Rank-lowering unlimited-axis growth on 2-D variable
    grow_path = tmp_path / "grow_second_dim.nc"
    with netcdfrust.Dataset(grow_path, "w", format="NETCDF4") as ds:
        ds.createDimension("row", 2)
        ds.createDimension("col", None)
        v = ds.createVariable("mat", "f4", ("row", "col"))
        v[0, :] = np.arange(5, dtype=np.float32)
        v[1, :3] = np.array([10.0, 20.0, 30.0], dtype=np.float32)
        assert v.shape == (2, 5)
    with netCDF4.Dataset(grow_path, "r") as check:
        assert check["mat"].shape == (2, 5)
        np.testing.assert_array_equal(check["mat"][0, :], np.arange(5, dtype=np.float32))
        np.testing.assert_array_equal(check["mat"][1, :3], np.array([10.0, 20.0, 30.0], dtype=np.float32))

    # 2. chartostring preserves multi-byte S>1 strings instead of truncating to S1
    np.testing.assert_array_equal(
        netcdfrust.chartostring(np.array([b"hello", b"world"])),
        np.array(["hello", "world"]),
    )
    assert netcdfrust.chartostring(np.bytes_(b"hello")) == "hello"

    # 3. createVariable supports non-zlib compression= and non-native endian=, rejects invalid values
    with netcdfrust.Dataset(tmp_path / "supported_enc.nc", "w", format="NETCDF4", diskless=True) as ds:
        ds.createDimension("x", 4)
        zv = ds.createVariable("z", "f4", ("x",), compression="zstd", chunksizes=(4,))
        zv[:] = np.arange(4, dtype=np.float32)
        ev = ds.createVariable("e", "f4", ("x",), endian="big")
        ev[:] = np.arange(4, dtype=np.float32)
        assert (zv.filters() or {}).get("zstd") is True
        assert ev.endian() == "big"
        with pytest.raises(ValueError, match="endian"):
            ds.createVariable("eb", "f4", ("x",), endian="middle")

    # 4. date2num / num2date / date2index edge cases
    empty_num = netcdfrust.date2num([], "days since 2020-01-01")
    assert empty_num.shape == (0,) and empty_num.dtype == np.float64

    unsorted_path = tmp_path / "unsorted_time.nc"
    with netCDF4.Dataset(unsorted_path, "w", format="NETCDF4") as nc:
        nc.createDimension("time", 3)
        tv = nc.createVariable("time", "f8", ("time",))
        tv.units = "days since 2020-01-01 00:00:00"
        tv.calendar = "standard"
        tv[:] = np.array([0.0, 2.0, 1.0], dtype=np.float64)
    with netcdfrust.Dataset(unsorted_path, "r") as ds:
        target_dt = netcdfrust.num2date(1.0, ds["time"].units, ds["time"].calendar)
        with pytest.raises(ValueError, match="monotonic"):
            netcdfrust.date2index(target_dt, ds["time"])

    monkeypatch.setattr(compat_mod, "_load_cftime_optional", lambda: None)
    with pytest.raises(ImportError, match="cftime"):
        netcdfrust.num2date([0.0], "days since 2020-01-01", calendar="360_day")
    with pytest.raises(ImportError, match="cftime"):
        netcdfrust.num2date([0.0], "days since 2020-01-01", has_year_zero=True)
    monkeypatch.undo()

    # 5. MFDataset rejects empty list and files missing aggdim
    with pytest.raises(OSError, match="no files"):
        netcdfrust.MFDataset([])
    f_ok = tmp_path / "mf_ok.nc"
    f_bad = tmp_path / "mf_bad.nc"
    with netCDF4.Dataset(f_ok, "w", format="NETCDF4_CLASSIC") as nc:
        nc.createDimension("time", None)
        v = nc.createVariable("a", "f4", ("time",))
        v[:] = [1.0, 2.0]
    with netCDF4.Dataset(f_bad, "w", format="NETCDF4_CLASSIC") as nc:
        nc.createDimension("x", 2)
        v = nc.createVariable("a", "f4", ("x",))
        v[:] = [3.0, 4.0]
    with pytest.raises(ValueError, match="aggregation dimension"):
        netcdfrust.MFDataset([f_ok, f_bad], aggdim="time")

    # 6. Atomic write_nc_dataset_spec preserves existing file on failure
    sentinel_path = tmp_path / "sentinel.nc"
    sentinel_bytes = b"keep-existing-file-intact"
    sentinel_path.write_bytes(sentinel_bytes)
    with pytest.raises(ValueError):
        netcdfrust._netcdfrust_rs.write_nc_dataset_spec(
            str(sentinel_path),
            {
                "format": "NETCDF4",
                "dims": [("x", 2, False)],
                "vars": [
                    {
                        "name": "bad",
                        "dims": ["missing_dim"],
                        "dtype": "f4",
                        "data": np.zeros(2, dtype="<f4").tobytes(),
                    }
                ],
                "attrs": [],
                "groups": [],
            },
            diskless_bytes=False,
        )
    assert sentinel_path.read_bytes() == sentinel_bytes

    # 7. Malformed _Quantize* attr does not break xarray open_dataset
    q_path = tmp_path / "malformed_quantize.nc"
    with netCDF4.Dataset(q_path, "w", format="NETCDF4") as nc:
        nc.createDimension("x", 3)
        qv = nc.createVariable("val", "f4", ("x",))
        qv[:] = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        qv.setncattr("_QuantizeBitGroomNumberOfSignificantDigits", "not-an-int")
    with xr.open_dataset(q_path, engine="netcdf-rust") as qds:
        np.testing.assert_array_equal(qds["val"].values, np.array([1.0, 2.0, 3.0], dtype=np.float32))
        assert "quantize_mode" not in qds["val"].encoding

    # 8. _with_read_handle does not mask the original reader exception
    err_path = tmp_path / "err_mask.nc"
    with netCDF4.Dataset(err_path, "w", format="NETCDF4") as nc:
        nc.createDimension("x", 2)
        nc.createVariable("v", "f4", ("x",))[:] = [1.0, 2.0]
    ds_rw = netcdfrust.Dataset(err_path, "r+")

    class _BoomEditor:
        @staticmethod
        def open(_path: str) -> object:
            raise RuntimeError("reopen failed")

    def _raise_original(_h: object) -> object:
        raise ZeroDivisionError("original")

    # 9. S1 (NC_CHAR) variable with explicit fill_value round-trips cleanly
    s1_path = tmp_path / "char_fill.nc"
    with netcdfrust.Dataset(s1_path, "w", format="NETCDF4") as ds:
        ds.createDimension("x", 3)
        cv = ds.createVariable("flag", "S1", ("x",), fill_value=b" ")
        cv[:] = np.array([b"a", b" ", b"z"], dtype="S1")
    with (
        netcdfrust.Dataset(s1_path, "r") as ds_rs,
        netCDF4.Dataset(s1_path, "r") as ds_nc,
    ):
        assert ds_nc["flag"].getncattr("_FillValue") == b" "
        np.testing.assert_array_equal(
            ds_rs["flag"]._read_raw(slice(None)), np.array([b"a", b" ", b"z"], dtype="S1")
        )

    # 10. date2index rejects NaN time values and num2date raises ValueError when cftime is disabled
    nan_path = tmp_path / "nan_time.nc"
    with netCDF4.Dataset(nan_path, "w", format="NETCDF4") as nc:
        nc.createDimension("time", 3)
        tv = nc.createVariable("time", "f8", ("time",))
        tv.units = "days since 2020-01-01 00:00:00"
        tv.calendar = "standard"
        tv[:] = np.array([0.0, np.nan, 2.0], dtype=np.float64)
    with netcdfrust.Dataset(nan_path, "r") as ds:
        with pytest.raises(ValueError, match="monotonic"):
            netcdfrust.date2index(
                netcdfrust.num2date(0.0, ds["time"].units, ds["time"].calendar),
                ds["time"],
            )
    with pytest.raises(ValueError, match="Python datetime"):
        netcdfrust.num2date(
            [0.0], "days since 2020-01-01", calendar="360_day", only_use_cftime_datetimes=False
        )

    monkeypatch.setattr(compat_mod, "Nc4Editor", _BoomEditor)
    with pytest.raises(ZeroDivisionError, match="original"):
        ds_rw._with_read_handle(_raise_original)
    monkeypatch.undo()
    ds_rw.close()


def test_compat_autoscale_write_and_staged_outer_indexing(tmp_path: pathlib.Path) -> None:
    p_nc4 = tmp_path / "autoscale_nc4.nc"
    p_ncr = tmp_path / "autoscale_ncr.nc"
    vals = np.ma.masked_array(
        [273.15, 274.15, 1e20, 275.15],
        mask=[False, False, True, False],
        fill_value=1e20,
    )
    for mod, p in ((netCDF4, p_nc4), (netcdfrust, p_ncr)):
        with mod.Dataset(p, "w", format="NETCDF4") as ds:
            ds.createDimension("n", 4)
            v = ds.createVariable("t", "i2", ("n",), fill_value=-32767)
            v.scale_factor = 0.01
            v.add_offset = 273.15
            v[:] = vals

            s = ds.createVariable("sc", "i2", (), fill_value=-32767)
            s.scale_factor = 0.1
            s.add_offset = 10.0
            s[...] = 12.3

            u = ds.createVariable("raw_bypass", "i2", ("n",), fill_value=-32767)
            u.scale_factor = 0.01
            u.add_offset = 273.15
            u.set_auto_scale(False)
            u[:] = [10, 20, 30, 40]

    with netCDF4.Dataset(p_nc4, "r") as r4, netcdfrust.Dataset(p_ncr, "r") as rr:
        r4.set_auto_maskandscale(False)
        rr.set_auto_maskandscale(False)
        np.testing.assert_array_equal(rr["t"][:], r4["t"][:])
        assert int(rr["sc"][()]) == int(r4["sc"][()])
        np.testing.assert_array_equal(rr["raw_bypass"][:], r4["raw_bypass"][:])

    # In-place r+ write applies inverse auto_scale as well.
    with netCDF4.Dataset(p_nc4, "r+") as ds4, netcdfrust.Dataset(p_ncr, "r+") as dsr:
        ds4["t"][0] = 280.0
        dsr["t"][0] = 280.0
        ds4["t"][2:4] = np.ma.masked_array([281.0, 1e20], mask=[False, True])
        dsr["t"][2:4] = np.ma.masked_array([281.0, 1e20], mask=[False, True])

    with netCDF4.Dataset(p_nc4, "r") as r4, netcdfrust.Dataset(p_ncr, "r") as rr:
        r4.set_auto_maskandscale(False)
        rr.set_auto_maskandscale(False)
        np.testing.assert_array_equal(rr["t"][:], r4["t"][:])

    # Staged mode="w" before close() uses NetCDF outer/orthogonal fancy indexing.
    p_staged = tmp_path / "staged_outer.nc"
    with netcdfrust.Dataset(p_staged, "w", format="NETCDF4") as ds:
        ds.createDimension("y", 4)
        ds.createDimension("x", 4)
        ds.createDimension("z", 3)
        a = ds.createVariable("a", "i4", ("y", "x"))
        a[:] = np.arange(16, dtype="i4").reshape(4, 4)
        sub = a[[0, 2], [1, 3]]
        assert sub.shape == (2, 2)
        np.testing.assert_array_equal(sub, np.array([[1, 3], [9, 11]], dtype="i4"))
        a[[0, 2], [1, 3]] = np.array([[100, 101], [102, 103]], dtype="i4")
        np.testing.assert_array_equal(a[[0, 2], [1, 3]], np.array([[100, 101], [102, 103]], dtype="i4"))

        cube = ds.createVariable("cube", "i4", ("y", "x", "z"))
        cube[:] = np.arange(48, dtype="i4").reshape(4, 4, 3)
        cube_sub = cube[[0, 3], 1:3, [2, 0]]
        assert cube_sub.shape == (2, 2, 2)
        np.testing.assert_array_equal(
            cube_sub,
            np.arange(48, dtype="i4").reshape(4, 4, 3)[[0, 3]][:, 1:3][:, :, [2, 0]],
        )


def test_compat_underscore_attrs_and_char_byte_fill_masking(tmp_path: pathlib.Path) -> None:
    p_attrs = tmp_path / "underscore_attrs.nc"
    with netcdfrust.Dataset(p_attrs, "w", format="NETCDF4") as ds:
        ds.createDimension("n", 3)
        ds._custom_meta = "root_underscore"
        v = ds.createVariable("u", "i1", ("n",), fill_value=-1)
        v._Unsigned = "true"
        v[:] = [0, 127, -1]
        assert v._FillValue == np.int8(-1)
        assert v._Unsigned == "true"

    with netCDF4.Dataset(p_attrs, "r") as r4, netcdfrust.Dataset(p_attrs, "r") as rr:
        assert "u" in rr.variables
        assert "_Unsigned" in r4["u"].ncattrs()
        assert rr["u"]._FillValue == r4["u"]._FillValue
        assert rr["u"]._Unsigned == r4["u"]._Unsigned
        assert rr._custom_meta == r4._custom_meta == "root_underscore"

    # Deleting underscore NetCDF attribute removes it from disk too.
    with netcdfrust.Dataset(p_attrs, "r+") as ds:
        del ds["u"]._Unsigned
        assert "_Unsigned" not in ds["u"].ncattrs()
    with netCDF4.Dataset(p_attrs, "r") as r4:
        assert "_Unsigned" not in r4["u"].ncattrs()

    # S1 _FillValue / missing_value and i1 implicit default fill (-127) parity.
    p_mask = tmp_path / "s1_i1_mask.nc"
    with netCDF4.Dataset(p_mask, "w", format="NETCDF4") as ds:
        ds.createDimension("n", 4)
        c = ds.createVariable("c", "S1", ("n",), fill_value="X")
        c[0] = b"A"
        b = ds.createVariable("b", "i1", ("n",))
        b[:] = [1, -127, 2, 3]
        sc = ds.createVariable("sc", "i2", ())
        sc[...] = np.ma.masked

    with netCDF4.Dataset(p_mask, "r") as r4, netcdfrust.Dataset(p_mask, "r") as rr:
        c_got = rr["c"][:]
        c_ref = r4["c"][:]
        assert np.ma.isMaskedArray(c_got)
        np.testing.assert_array_equal(c_got.mask, c_ref.mask)
        np.testing.assert_array_equal(c_got.compressed(), c_ref.compressed())
        assert c_got.fill_value == c_ref.fill_value

        b_got = rr["b"][:]
        assert np.ma.isMaskedArray(b_got)
        np.testing.assert_array_equal(b_got.mask, [False, True, False, False])
        np.testing.assert_array_equal(b_got.compressed(), [1, 2, 3])
        assert b_got.fill_value == np.int8(-127)
        b_ref = r4["b"][:]
        if np.ma.isMaskedArray(b_ref) and bool(np.any(np.ma.getmaskarray(b_ref))):
            np.testing.assert_array_equal(b_got.mask, b_ref.mask)
            assert b_got.fill_value == b_ref.fill_value

        assert rr["sc"][()] is np.ma.masked
        assert rr["sc"][:] is np.ma.masked
        assert r4["sc"][:] is np.ma.masked

    p_s1_mv = tmp_path / "s1_missing.nc"
    with netcdfrust.Dataset(p_s1_mv, "w", format="NETCDF4") as ds:
        ds.createDimension("n", 4)
        cm = ds.createVariable("cm", "S1", ("n",))
        cm.missing_value = "Z"
        cm[:] = np.array([b"A", b"Z", b"B", b"Z"], dtype="S1")
    with netcdfrust.Dataset(p_s1_mv, "r") as rr:
        cm_got = rr["cm"][:]
        assert np.ma.isMaskedArray(cm_got)
        np.testing.assert_array_equal(cm_got.mask, [False, True, False, True])
        np.testing.assert_array_equal(cm_got.compressed(), np.array([b"A", b"B"], dtype="S1"))


def test_mfdataset_indexing_and_mask_scale_setters(tmp_path: pathlib.Path) -> None:
    mf_files = []
    for idx in range(2):
        fp = tmp_path / f"mf_idx_{idx}.nc"
        with netCDF4.Dataset(fp, "w", format="NETCDF4_CLASSIC") as nc:
            nc.createDimension("time", None)
            nc.createDimension("lat", 4)
            nc.createDimension("lon", 4)
            v = nc.createVariable("temp", "i2", ("time", "lat", "lon"), fill_value=-999)
            v.scale_factor = 0.5
            v.add_offset = 10.0
            v.set_auto_maskandscale(False)
            arr = np.full((2, 4, 4), (idx + 1) * 2, dtype=np.int16)
            if idx == 0:
                arr[0, 0, 0] = -999
            v[:] = arr
            s = nc.createVariable("static", "f4", ("lat",))
            s[:] = np.arange(4, dtype=np.float32) + float(idx * 10)
        mf_files.append(fp)

    with (
        netcdfrust.MFDataset(mf_files) as mf_rs,
        netCDF4.MFDataset([str(p) for p in mf_files]) as mf_nc,
    ):
        assert "temp" in mf_rs
        assert "/temp" in mf_rs
        assert "temp/" in mf_rs
        assert "/temp/" in mf_rs
        assert "static" in mf_rs
        assert "/static" in mf_rs
        assert "missing" not in mf_rs
        assert "/missing" not in mf_rs
        assert "/" not in mf_rs
        assert "" not in mf_rs
        assert 123 not in mf_rs

        # Direct indexing & Quick Start slice pattern + leading slash handling
        sub_rs = mf_rs["temp"][0:4, ::2, ::2]
        sub_nc = mf_nc["temp"][0:4, ::2, ::2]
        np.testing.assert_array_equal(np.ma.getmaskarray(sub_rs), np.ma.getmaskarray(sub_nc))
        np.testing.assert_allclose(sub_rs.compressed(), sub_nc.compressed())
        np.testing.assert_allclose(mf_rs["/temp"][:].compressed(), mf_nc["/temp"][:].compressed())
        np.testing.assert_allclose(mf_rs["temp/"][:].compressed(), mf_nc["temp/"][:].compressed())

        with pytest.raises(IndexError):
            _ = mf_rs["missing"]
        with pytest.raises(IndexError):
            _ = mf_nc["missing"]
        with pytest.raises(KeyError):
            _ = mf_rs[123]  # type: ignore[index]

        # Per-variable mask/scale overrides match netCDF4.MFDataset and do not affect siblings
        v_temp_rs = mf_rs["temp"]
        v_temp_nc = mf_nc["temp"]
        v_static_rs = mf_rs["static"]
        for setter_name in (
            "set_auto_mask",
            "set_auto_scale",
            "set_auto_maskandscale",
            "set_always_mask",
        ):
            assert callable(getattr(v_temp_rs, setter_name))
            assert callable(getattr(v_temp_nc, setter_name))

        v_temp_rs.set_auto_mask(False)
        v_temp_nc.set_auto_mask(False)
        assert not np.ma.isMaskedArray(mf_rs["temp"][:])
        assert not np.ma.isMaskedArray(mf_nc["temp"][:])
        # Dataset-level propagation overrides the per-variable setting
        mf_rs.set_auto_mask(True)
        mf_nc.set_auto_mask(True)
        assert np.ma.isMaskedArray(mf_rs["temp"][:])
        assert np.ma.isMaskedArray(mf_nc["temp"][:])

        v_temp_rs.set_auto_scale(False)
        v_temp_nc.set_auto_scale(False)
        assert mf_rs["temp"][:].dtype == np.int16
        assert mf_nc["temp"][:].dtype == np.int16
        mf_rs.set_auto_scale(True)
        mf_nc.set_auto_scale(True)
        assert mf_rs["temp"][:].dtype == np.float64

        v_temp_rs.set_auto_maskandscale(False)
        v_temp_nc.set_auto_maskandscale(False)
        raw_var_rs = mf_rs["temp"][:]
        raw_var_nc = mf_nc["temp"][:]
        assert not np.ma.isMaskedArray(raw_var_rs)
        assert not np.ma.isMaskedArray(raw_var_nc)
        assert raw_var_rs.dtype == np.int16
        assert int(raw_var_rs[0, 0, 0]) == -999
        # Sibling variable remains unaffected by per-variable always_mask override
        v_static_rs.set_always_mask(True)
        assert np.ma.isMaskedArray(mf_rs["static"][:])
        assert not np.ma.isMaskedArray(mf_rs["temp"][:])
        mf_rs.set_always_mask(False)
        mf_rs.set_auto_maskandscale(True)
        mf_nc.set_auto_maskandscale(True)
        assert not np.ma.isMaskedArray(mf_rs["static"][:])
        assert np.ma.isMaskedArray(mf_rs["temp"][:])

        # set_auto_mask(False) + set_auto_scale(True): unmasked, scaled
        mf_rs.set_auto_mask(False)
        mf_rs.set_auto_scale(True)
        mf_nc.set_auto_mask(False)
        mf_nc.set_auto_scale(True)
        got_ms = mf_rs["temp"][:]
        assert not np.ma.isMaskedArray(got_ms)
        assert got_ms[0, 0, 0] == pytest.approx(-999 * 0.5 + 10.0)
        assert got_ms[0, 0, 1] == pytest.approx(2 * 0.5 + 10.0)

        # set_auto_mask(True) + set_auto_scale(False): masked, unscaled int16
        mf_rs.set_auto_mask(True)
        mf_rs.set_auto_scale(False)
        got_m_only = mf_rs["temp"][:]
        assert np.ma.isMaskedArray(got_m_only)
        assert got_m_only.dtype == np.int16
        assert bool(got_m_only.mask[0, 0, 0]) is True
        assert int(got_m_only.data[0, 0, 1]) == 2

        # set_always_mask(True) forces MaskedArray even without fill values
        mf_rs.set_always_mask(True)
        static_masked = mf_rs["static"][:]
        assert np.ma.isMaskedArray(static_masked)
        assert not bool(np.any(static_masked.mask))

        mf_rs.set_always_mask(False)
        static_plain = mf_rs["static"][:]
        assert not np.ma.isMaskedArray(static_plain)

        # set_auto_maskandscale toggles both flags together
        mf_rs.set_auto_maskandscale(False)
        raw = mf_rs["temp"][:]
        assert not np.ma.isMaskedArray(raw)
        assert raw.dtype == np.int16
        assert int(raw[0, 0, 0]) == -999

        mf_rs.set_auto_maskandscale(True)
        restored = mf_rs["temp"][:]
        assert np.ma.isMaskedArray(restored)
        assert bool(restored.mask[0, 0, 0]) is True
        assert float(restored[0, 0, 1]) == pytest.approx(11.0)


def test_mfdataset_master_file_and_check_validation(tmp_path: pathlib.Path) -> None:
    f0 = tmp_path / "m0.nc"
    f1 = tmp_path / "m1.nc"
    f_ext = tmp_path / "m_ext.nc"

    for idx, (fp, tlen) in enumerate([(f0, 2), (f1, 3)]):
        with netCDF4.Dataset(fp, "w", format="NETCDF4_CLASSIC") as nc:
            nc.title = f"file_{idx}"
            nc.createDimension("time", None)
            nc.createDimension("x", 3)
            v = nc.createVariable("temp", "f4", ("time", "x"))
            v.units = f"K_{idx}"
            v[:] = np.full((tlen, 3), float(idx + 1), dtype=np.float32)
            s = nc.createVariable("static", "f4", ("x",))
            s[:] = np.full(3, float(idx + 100), dtype=np.float32)

    with netCDF4.Dataset(f_ext, "w", format="NETCDF4_CLASSIC") as nc:
        nc.title = "external_master"
        nc.createDimension("time", None)
        nc.createDimension("x", 3)
        v = nc.createVariable("temp", "f4", ("time", "x"))
        v.units = "K_ext"
        v[:] = np.zeros((1, 3), dtype=np.float32)
        s = nc.createVariable("static", "f4", ("x",))
        s[:] = np.full(3, 999.0, dtype=np.float32)

    # master_file inside paths (Path and str) matches netCDF4.MFDataset
    for master_arg in (f1, str(f1)):
        with (
            netcdfrust.MFDataset([f0, f1], master_file=master_arg, check=True) as mf_rs,
            netCDF4.MFDataset([str(f0), str(f1)], master_file=str(f1), check=True) as mf_nc,
        ):
            assert mf_rs.title == mf_nc.title == "file_1"
            assert mf_rs["temp"].units == mf_nc["temp"].units == "K_1"
            assert mf_rs["temp"].shape == mf_nc["temp"].shape == (5, 3)
            np.testing.assert_array_equal(mf_rs["static"][:], mf_nc["static"][:])
            np.testing.assert_array_equal(mf_rs["static"][:], np.full(3, 101.0, dtype=np.float32))

    # master_file outside paths reads metadata from external file and falls back to file 0 for static reads
    with netcdfrust.MFDataset([f0, f1], master_file=f_ext, check=True) as mf_ext:
        assert mf_ext.title == "external_master"
        assert mf_ext["temp"].units == "K_ext"
        assert mf_ext["temp"].shape == (5, 3)
        np.testing.assert_array_equal(mf_ext["static"][:], np.full(3, 100.0, dtype=np.float32))

    # Unreadable master_file raises OSError
    with pytest.raises(OSError):
        netcdfrust.MFDataset([f0, f1], master_file=tmp_path / "does_not_exist.nc")

    # check=True detects non-aggregation dimension size mismatch
    f_bad_dim = tmp_path / "bad_dim.nc"
    with netCDF4.Dataset(f_bad_dim, "w", format="NETCDF4_CLASSIC") as nc:
        nc.createDimension("time", None)
        nc.createDimension("x", 4)
        v = nc.createVariable("temp", "f4", ("time", "x"))
        v[:] = np.ones((2, 4), dtype=np.float32)
        s = nc.createVariable("static", "f4", ("x",))
        s[:] = np.ones(4, dtype=np.float32)
    with pytest.raises(ValueError, match="dimension 'x' size mismatch"):
        netcdfrust.MFDataset([f0, f_bad_dim], check=True)
    # check=False skips schema validation
    with netcdfrust.MFDataset([f0, f_bad_dim], check=False) as mf_unchecked:
        assert mf_unchecked.dimensions["x"].size == 3

    # check=True detects variable dtype mismatch
    f_bad_dtype = tmp_path / "bad_dtype.nc"
    with netCDF4.Dataset(f_bad_dtype, "w", format="NETCDF4_CLASSIC") as nc:
        nc.createDimension("time", None)
        nc.createDimension("x", 3)
        v = nc.createVariable("temp", "f8", ("time", "x"))
        v[:] = np.ones((2, 3), dtype=np.float64)
        s = nc.createVariable("static", "f4", ("x",))
        s[:] = np.ones(3, dtype=np.float32)
    with pytest.raises(ValueError, match="dtype mismatch"):
        netcdfrust.MFDataset([f0, f_bad_dtype], check=True)

    # check=True detects variable dimensions mismatch
    f_bad_vdims = tmp_path / "bad_vdims.nc"
    with netCDF4.Dataset(f_bad_vdims, "w", format="NETCDF4_CLASSIC") as nc:
        nc.createDimension("time", None)
        nc.createDimension("x", 3)
        v = nc.createVariable("temp", "f4", ("x", "time"))
        v[:] = np.ones((3, 2), dtype=np.float32)
        s = nc.createVariable("static", "f4", ("x",))
        s[:] = np.ones(3, dtype=np.float32)
    with pytest.raises(ValueError, match="dimensions mismatch"):
        netcdfrust.MFDataset([f0, f_bad_vdims], check=True)

    # check=True detects missing variable, unless excluded
    f_missing_var = tmp_path / "missing_var.nc"
    with netCDF4.Dataset(f_missing_var, "w", format="NETCDF4_CLASSIC") as nc:
        nc.createDimension("time", None)
        nc.createDimension("x", 3)
        v = nc.createVariable("temp", "f4", ("time", "x"))
        v[:] = np.ones((2, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="variable 'static' not found"):
        netcdfrust.MFDataset([f0, f_missing_var], check=True)
    with netcdfrust.MFDataset([f0, f_missing_var], check=True, exclude=("static",)) as mf_excl:
        assert "temp" in mf_excl
        assert "static" not in mf_excl
