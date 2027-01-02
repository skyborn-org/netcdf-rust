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


def test_compat_variable_len_and_array_protocol(tmp_path: pathlib.Path) -> None:
    nc_path = tmp_path / "var_protocol.nc"
    with netcdfrust.Dataset(nc_path, "w", format="NETCDF4") as ds:
        ds.createDimension("time", None)
        ds.createDimension("x", 4)
        ds.createDimension("y", 3)

        v2d = ds.createVariable("grid", "f4", ("x", "y"))
        v2d[:] = np.arange(12, dtype=np.float32).reshape(4, 3)

        vunlim = ds.createVariable("series", "i4", ("time", "y"))
        assert len(vunlim) == 0
        vunlim[0:2, :] = np.arange(6, dtype=np.int32).reshape(2, 3)
        assert len(vunlim) == 2

        vscalar = ds.createVariable("scalar", "f8", ())
        vscalar[...] = 42.5

        vscaled = ds.createVariable("scaled", "i2", ("x",), fill_value=np.int16(-999))
        vscaled.scale_factor = 0.5
        vscaled.add_offset = 10.0
        vscaled.set_auto_maskandscale(False)
        vscaled[:] = np.array([2, 4, 6, 8], dtype=np.int16)
        vscaled.set_auto_maskandscale(True)

        assert len(v2d) == 4
        with pytest.raises(TypeError, match="unsized"):
            len(vscalar)

        arr2d = np.asarray(v2d)
        assert isinstance(arr2d, np.ndarray)
        assert arr2d.dtype == np.float32
        np.testing.assert_array_equal(arr2d, np.arange(12, dtype=np.float32).reshape(4, 3))

        arr_f64 = np.asarray(v2d, dtype=np.float64)
        assert arr_f64.dtype == np.float64
        np.testing.assert_array_equal(arr_f64, np.arange(12, dtype=np.float64).reshape(4, 3))

        arr_copy = np.array(v2d, copy=True)
        arr_nocopy = np.array(v2d, copy=False)
        np.testing.assert_array_equal(arr_copy, arr2d)
        np.testing.assert_array_equal(arr_nocopy, arr2d)

        arr_scalar = np.asarray(vscalar)
        assert isinstance(arr_scalar, np.ndarray)
        assert arr_scalar.ndim == 0
        assert float(arr_scalar) == pytest.approx(42.5)

        arr_scaled = np.asarray(vscaled)
        np.testing.assert_allclose(arr_scaled, np.array([11.0, 12.0, 13.0, 14.0]))

    with netcdfrust.Dataset(nc_path, "r") as ds:
        assert len(ds["grid"]) == 4
        assert len(ds["series"]) == 2
        with pytest.raises(TypeError, match="unsized"):
            len(ds["scalar"])
        np.testing.assert_array_equal(np.asarray(ds["grid"]), np.arange(12, dtype=np.float32).reshape(4, 3))
        assert np.asarray(ds["grid"], dtype=np.float64).dtype == np.float64
        assert np.asarray(ds["scalar"]).ndim == 0
        assert float(np.asarray(ds["scalar"])) == pytest.approx(42.5)

    # Multi-file _MFVariable __len__ and __array__
    mf0 = tmp_path / "mf_proto_0.nc"
    mf1 = tmp_path / "mf_proto_1.nc"
    for fp, vals in [(mf0, [1.0, 2.0]), (mf1, [3.0, 4.0, 5.0])]:
        with netcdfrust.Dataset(fp, "w", format="NETCDF4_CLASSIC") as ds:
            ds.createDimension("time", None)
            ds.createDimension("x", 2)
            vt = ds.createVariable("temp", "f4", ("time", "x"))
            vt[:] = np.broadcast_to(np.array(vals, dtype=np.float32)[:, None], (len(vals), 2))
            vs = ds.createVariable("static", "f4", ("x",))
            vs[:] = np.array([10.0, 20.0], dtype=np.float32)
            v0 = ds.createVariable("flag", "i4", ())
            v0[...] = 7

    with netcdfrust.MFDataset([mf0, mf1]) as mf:
        assert len(mf["temp"]) == 5
        assert len(mf["static"]) == 2
        with pytest.raises(TypeError, match="unsized"):
            len(mf["flag"])
        got_temp = np.asarray(mf["temp"])
        assert got_temp.shape == (5, 2)
        np.testing.assert_array_equal(got_temp[:, 0], np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32))
        assert np.asarray(mf["temp"], dtype=np.float64).dtype == np.float64
        np.testing.assert_array_equal(
            np.array(mf["static"], copy=True), np.array([10.0, 20.0], dtype=np.float32)
        )
        assert np.asarray(mf["flag"]).ndim == 0
        assert int(np.asarray(mf["flag"])) == 7


def test_compat_variable_get_dims_fill_value_and_quantization(tmp_path: pathlib.Path) -> None:
    rs_path = tmp_path / "var_meta_rs.nc"
    nc_path = tmp_path / "var_meta_nc.nc"

    with netcdfrust.Dataset(rs_path, "w", format="NETCDF4") as ds:
        dx = ds.createDimension("x", 4)
        dy = ds.createDimension("y", 3)
        sub = ds.createGroup("sub")
        dz = sub.createDimension("z", 2)

        v_bg = ds.createVariable("bg", "f4", ("x", "y"), significant_digits=3, quantize_mode="BitGroom")
        v_bg[:] = np.linspace(1.0, 2.0, 12, dtype=np.float32).reshape(4, 3)

        v_gbr = ds.createVariable(
            "gbr", "f8", ("x",), significant_digits=5, quantize_mode="granular_bitround"
        )
        v_gbr[:] = np.linspace(1.0, 2.0, 4, dtype=np.float64)

        v_br = ds.createVariable("br", "f4", ("x",), significant_digits=7, quantize_mode="BitRound")
        v_br[:] = np.linspace(1.0, 2.0, 4, dtype=np.float32)

        v_defq = ds.createVariable("defq", "f4", ("x",), significant_digits=4)
        v_defq[:] = np.linspace(1.0, 2.0, 4, dtype=np.float32)

        v_fill = ds.createVariable("explicit_fill", "i4", ("x",), fill_value=-99)
        v_fill[:] = np.array([1, 2, 3, 4], dtype=np.int32)

        v_str = ds.createVariable("labels", str, ("x",))
        v_str[:] = ["a", "b", "c", "d"]

        v_scalar = ds.createVariable("scalar", "f8", ())
        v_scalar[...] = 3.14

        v_sub = sub.createVariable("nested", "f4", ("x", "z"))
        v_sub[:] = np.ones((4, 2), dtype=np.float32)

        assert v_bg.get_dims() == (dx, dy)
        assert v_scalar.get_dims() == ()
        assert v_sub.get_dims() == (dx, dz)

        assert int(v_fill.get_fill_value()) == -99
        assert v_bg.get_fill_value() == netcdfrust.default_fillvals["f4"]
        assert v_str.get_fill_value() == ""

        assert v_bg.quantization() == (3, "BitGroom")
        assert v_gbr.quantization() == (5, "GranularBitRound")
        assert v_br.quantization() == (7, "BitRound")
        assert v_defq.quantization() == (4, "BitGroom")
        assert v_fill.quantization() is None

    # Compare reopened metadata with netCDF4-python
    with netCDF4.Dataset(nc_path, "w", format="NETCDF4") as nc:
        nc.createDimension("x", 4)
        nc.createDimension("y", 3)
        nc.createVariable("bg", "f4", ("x", "y"), significant_digits=3, quantize_mode="BitGroom")[:] = (
            np.linspace(1.0, 2.0, 12, dtype=np.float32).reshape(4, 3)
        )
        nc.createVariable("gbr", "f8", ("x",), significant_digits=5, quantize_mode="GranularBitRound")[:] = (
            np.linspace(1.0, 2.0, 4, dtype=np.float64)
        )
        nc.createVariable("br", "f4", ("x",), significant_digits=7, quantize_mode="BitRound")[:] = (
            np.linspace(1.0, 2.0, 4, dtype=np.float32)
        )
        nc.createVariable("explicit_fill", "i4", ("x",), fill_value=-99)[:] = np.array(
            [1, 2, 3, 4], dtype=np.int32
        )

    with netcdfrust.Dataset(rs_path, "r") as ds_rs, netCDF4.Dataset(nc_path, "r") as ds_nc:
        assert tuple(d.name for d in ds_rs["bg"].get_dims()) == ("x", "y")
        assert tuple(d.size for d in ds_rs["bg"].get_dims()) == (4, 3)
        assert ds_rs["scalar"].get_dims() == ()
        assert tuple(d.name for d in ds_rs.groups["sub"]["nested"].get_dims()) == ("x", "z")

        assert (
            int(ds_rs["explicit_fill"].get_fill_value())
            == int(ds_nc["explicit_fill"].get_fill_value())
            == -99
        )
        assert ds_rs["bg"].get_fill_value() == ds_nc["bg"].get_fill_value()
        assert ds_rs["labels"].get_fill_value() == ""

        assert ds_rs["bg"].quantization() == ds_nc["bg"].quantization() == (3, "BitGroom")
        assert ds_rs["gbr"].quantization() == ds_nc["gbr"].quantization() == (5, "GranularBitRound")
        assert ds_rs["br"].quantization() == ds_nc["br"].quantization() == (7, "BitRound")
        assert ds_rs["defq"].quantization() == (4, "BitGroom")
        assert ds_rs["explicit_fill"].quantization() is None

        closed_var = ds_rs["bg"]
    with pytest.raises(RuntimeError, match="closed"):
        closed_var.get_dims()
    with pytest.raises(RuntimeError, match="closed"):
        closed_var.quantization()


def test_compat_dataset_disk_format_tocdl_and_fromcdl(tmp_path: pathlib.Path) -> None:
    format_expectations = [
        ("NETCDF4", "HDF5"),
        ("NETCDF4_CLASSIC", "HDF5"),
        ("NETCDF3_CLASSIC", "NETCDF3"),
        ("NETCDF3_64BIT_OFFSET", "NETCDF3"),
        ("NETCDF3_64BIT_DATA", "NETCDF3"),
    ]
    for fmt, expected_disk in format_expectations:
        fp = tmp_path / f"fmt_{fmt.lower()}.nc"
        with netcdfrust.Dataset(fp, "w", format=fmt) as ds:
            assert ds.disk_format == expected_disk
            ds.createDimension("x", 3)
            vx = ds.createVariable("x", "f4", ("x",))
            vx[:] = np.array([1.0, 2.0, 3.0], dtype=np.float32)
            v = ds.createVariable("temp", "f4", ("x",))
            v.units = "K"
            v[:] = np.array([280.0, 285.0, 290.0], dtype=np.float32)

            # Dirty writable dataset flushes before tocdl
            cdl_dirty = ds.tocdl(data=True)
            assert isinstance(cdl_dirty, str)
            assert "temp =" in cdl_dirty
            assert "285" in cdl_dirty

        with netcdfrust.Dataset(fp, "r") as ds_rs, netCDF4.Dataset(fp, "r") as ds_nc:
            assert ds_rs.disk_format == ds_nc.disk_format == expected_disk

    # tocdl modes: header-only, coordvars, full data, and outfile
    src_nc = tmp_path / "cdl_source.nc"
    with netcdfrust.Dataset(src_nc, "w", format="NETCDF4") as ds:
        ds.title = "cdl roundtrip"
        ds.createDimension("x", 3)
        vx = ds.createVariable("x", "f4", ("x",))
        vx[:] = np.array([10.0, 20.0, 30.0], dtype=np.float32)
        vt = ds.createVariable("temp", "f4", ("x",))
        vt.units = "K"
        vt[:] = np.array([273.5, 274.5, 275.5], dtype=np.float32)

    with netcdfrust.Dataset(src_nc, "r") as ds:
        cdl_hdr = ds.tocdl()
        assert isinstance(cdl_hdr, str)
        assert "float temp(x)" in cdl_hdr
        assert "data:" not in cdl_hdr

        cdl_coords = ds.tocdl(coordvars=True)
        assert isinstance(cdl_coords, str)
        assert "data:" in cdl_coords
        assert "x = 10.f, 20.f, 30.f" in cdl_coords
        assert "temp =" not in cdl_coords

        cdl_full = ds.tocdl(data=True)
        assert isinstance(cdl_full, str)
        assert "temp = 273.5f, 274.5f, 275.5f" in cdl_full

        cdl_file = tmp_path / "dumped.cdl"
        out_res = ds.tocdl(data=True, outfile=cdl_file)
        assert out_res is None
        assert cdl_file.exists()
        assert cdl_file.read_text(encoding="utf-8") == cdl_full

    with pytest.raises(RuntimeError, match="closed"):
        ds.tocdl()

    # Diskless non-persistent dataset tocdl
    with netcdfrust.Dataset("inmem.nc", "w", format="NETCDF4", diskless=True, persist=False) as dmem:
        dmem.createDimension("x", 2)
        vm = dmem.createVariable("v", "i4", ("x",))
        vm[:] = np.array([11, 22], dtype=np.int32)
        cdl_mem = dmem.tocdl(data=True)
        assert isinstance(cdl_mem, str)
        assert "v = 11, 22" in cdl_mem

    # Dataset.fromcdl with default ncfilename (None)
    cdl_default = tmp_path / "auto_target.cdl"
    cdl_default.write_text(cdl_full, encoding="utf-8")
    with netcdfrust.Dataset.fromcdl(cdl_default, mode="r", format="NETCDF4") as ds_auto:
        assert pathlib.Path(ds_auto.filepath()) == tmp_path / "auto_target.nc"
        assert ds_auto.data_model == "NETCDF4"
        assert ds_auto.disk_format == "HDF5"
        np.testing.assert_allclose(
            np.asarray(ds_auto["temp"]), np.array([273.5, 274.5, 275.5], dtype=np.float32)
        )

    # Dataset.fromcdl across all netCDF4-python format names
    for fmt, expected_disk in format_expectations:
        out_nc = tmp_path / f"fromcdl_{fmt.lower()}.nc"
        with netcdfrust.Dataset.fromcdl(cdl_default, out_nc, mode="r", format=fmt) as ds_fmt:
            assert ds_fmt.data_model == fmt
            assert ds_fmt.disk_format == expected_disk
            assert ds_fmt.title == "cdl roundtrip"
            np.testing.assert_allclose(
                np.asarray(ds_fmt["temp"]), np.array([273.5, 274.5, 275.5], dtype=np.float32)
            )

    with pytest.raises(ValueError, match="unsupported NetCDF format"):
        netcdfrust.Dataset.fromcdl(cdl_default, tmp_path / "bad.nc", format="INVALID_FMT")


def test_compat_fromcdl_write_exclusive_modes_and_readonly_memory_tocdl(tmp_path: pathlib.Path) -> None:
    src_nc = tmp_path / "mem_cdl_src.nc"
    with netcdfrust.Dataset(src_nc, "w", format="NETCDF4") as ds:
        ds.title = "memory tocdl"
        ds.createDimension("x", 3)
        vx = ds.createVariable("x", "f4", ("x",))
        vx[:] = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        vt = ds.createVariable("temp", "f4", ("x",))
        vt.units = "K"
        vt[:] = np.array([280.0, 285.0, 290.0], dtype=np.float32)

    raw_bytes = src_nc.read_bytes()
    with netcdfrust.Dataset("mem.nc", mode="r", memory=raw_bytes) as ds_mem:
        cdl_hdr = ds_mem.tocdl()
        assert isinstance(cdl_hdr, str)
        assert "float temp(x)" in cdl_hdr
        assert "data:" not in cdl_hdr

        cdl_coords = ds_mem.tocdl(coordvars=True)
        assert isinstance(cdl_coords, str)
        assert "x = 1.f, 2.f, 3.f" in cdl_coords
        assert "temp =" not in cdl_coords

        cdl_full = ds_mem.tocdl(data=True)
        assert isinstance(cdl_full, str)
        assert cdl_full.startswith("netcdf mem {")
        assert "temp = 280.f, 285.f, 290.f" in cdl_full

        out_cdl = tmp_path / "from_mem.cdl"
        assert ds_mem.tocdl(data=True, outfile=out_cdl) is None
        assert out_cdl.read_text(encoding="utf-8") == cdl_full

    # Closing read-only in-memory dataset rejects subsequent tocdl()
    assert ds_mem._memory_bytes is None
    with pytest.raises(RuntimeError, match="closed"):
        ds_mem.tocdl()

    # Mutated bytearray after open keeps original Rust snapshot parity in tocdl()
    ba = bytearray(raw_bytes)
    with netcdfrust.Dataset(ba, mode="r") as ds_ba:
        assert ds_ba._memory_bytes is None
        ba[:] = b"\x00" * len(ba)
        ba.clear()
        cdl_ba = ds_ba.tocdl(data=True)
        assert isinstance(cdl_ba, str)
        assert "temp = 280.f, 285.f, 290.f" in cdl_ba

    # Released memoryview while open still supports tocdl()
    ba_rel = bytearray(raw_bytes)
    mv_rel = memoryview(ba_rel)
    with netcdfrust.Dataset(mv_rel, mode="r") as ds_rel:
        assert ds_rel._memory_bytes is None
        mv_rel.release()
        ba_rel.clear()
        cdl_rel = ds_rel.tocdl(data=True)
        assert isinstance(cdl_rel, str)
        assert "temp = 280.f, 285.f, 290.f" in cdl_rel

    # Non-contiguous memoryview supports tocdl() without BufferError
    interleaved = bytearray(len(raw_bytes) * 2)
    interleaved[::2] = raw_bytes
    mv_nc = memoryview(interleaved)[::2]
    assert not mv_nc.c_contiguous
    with netcdfrust.Dataset(mv_nc, mode="r") as ds_nc:
        assert ds_nc._memory_bytes is None
        cdl_nc = ds_nc.tocdl(data=True)
        assert isinstance(cdl_nc, str)
        assert "temp = 280.f, 285.f, 290.f" in cdl_nc

    # Memory dataset must dump its own bytes even if a file with the same label exists
    other_nc = tmp_path / "shadow.nc"
    with netcdfrust.Dataset(other_nc, "w", format="NETCDF4") as ds_other:
        ds_other.createDimension("y", 2)
        ds_other.createVariable("other", "i4", ("y",))[:] = np.array([7, 8], dtype=np.int32)
    with netcdfrust.Dataset(other_nc, mode="r", memory=raw_bytes) as ds_shadow:
        cdl_shadow = ds_shadow.tocdl(data=True)
        assert isinstance(cdl_shadow, str)
        assert "temp = 280.f, 285.f, 290.f" in cdl_shadow
        assert "other" not in cdl_shadow

    # Invalid mode fails before writing output file
    bad_out = tmp_path / "bad_mode.nc"
    with pytest.raises(ValueError, match="unsupported NetCDF open mode"):
        netcdfrust.Dataset.fromcdl(out_cdl, bad_out, mode="z")
    assert not bad_out.exists()

    # fromcdl(..., mode="w") preserves compiled contents and remains writable
    out_w = tmp_path / "fromcdl_w.nc"
    with netcdfrust.Dataset.fromcdl(out_cdl, out_w, mode="w") as ds_w:
        assert "temp" in ds_w.variables
        assert ds_w.title == "memory tocdl"
        np.testing.assert_allclose(ds_w["temp"][:], np.array([280.0, 285.0, 290.0], dtype=np.float32))
        ds_w.extra_attr = "kept"
    with netcdfrust.Dataset(out_w, "r") as ds_check:
        assert ds_check.extra_attr == "kept"
        np.testing.assert_allclose(ds_check["temp"][:], np.array([280.0, 285.0, 290.0], dtype=np.float32))

    # fromcdl(..., mode="x") succeeds for a new file and rejects an existing file before compiling
    out_x = tmp_path / "fromcdl_x.nc"
    with netcdfrust.Dataset.fromcdl(out_cdl, out_x, mode="x") as ds_x:
        assert "temp" in ds_x.variables
        assert ds_x.title == "memory tocdl"
        np.testing.assert_allclose(ds_x["temp"][:], np.array([280.0, 285.0, 290.0], dtype=np.float32))
    existing_bytes = out_x.read_bytes()
    with pytest.raises(FileExistsError):
        netcdfrust.Dataset.fromcdl(out_cdl, out_x, mode="x")
    assert out_x.read_bytes() == existing_bytes


def test_compat_variable_and_mfvariable_array_protocol_preserves_mask_and_avoids_double_copy(
    tmp_path: pathlib.Path,
) -> None:
    fv = np.float32(9.96921e36)
    p1 = tmp_path / "masked_part1.nc"
    p2 = tmp_path / "masked_part2.nc"
    with netcdfrust.Dataset(p1, "w", format="NETCDF4") as ds:
        ds.createDimension("t", None)
        ds.createDimension("x", 3)
        v = ds.createVariable("temp", "f4", ("t", "x"), fill_value=fv)
        v.set_auto_mask(False)
        v[:] = np.array([[1.0, fv, 3.0]], dtype=np.float32)
    with netcdfrust.Dataset(p2, "w", format="NETCDF4") as ds:
        ds.createDimension("t", None)
        ds.createDimension("x", 3)
        v = ds.createVariable("temp", "f4", ("t", "x"), fill_value=fv)
        v.set_auto_mask(False)
        v[:] = np.array([[4.0, 5.0, fv]], dtype=np.float32)

    expected_mask_1 = np.array([[False, True, False]])
    expected_mask_mf = np.array([[False, True, False], [False, False, True]])

    with netcdfrust.Dataset(p1, "r") as ds:
        var = ds.variables["temp"]
        via_asany = np.asanyarray(var)
        via_ma_asany = np.ma.asanyarray(var)
        via_ma_asarray = np.ma.asarray(var)
        via_ufunc = np.add(via_asany, 1.0)
        assert np.ma.isMaskedArray(via_asany)
        assert np.ma.isMaskedArray(via_ma_asany)
        assert np.ma.isMaskedArray(via_ma_asarray)
        assert np.ma.isMaskedArray(via_ufunc)
        np.testing.assert_array_equal(via_asany.mask, expected_mask_1)
        np.testing.assert_array_equal(via_ma_asany.mask, expected_mask_1)
        np.testing.assert_array_equal(via_ma_asarray.mask, expected_mask_1)
        np.testing.assert_array_equal(via_ufunc.mask, expected_mask_1)
        np.testing.assert_allclose(via_asany.compressed(), np.array([1.0, 3.0], dtype=np.float32))

        via_dtype = var.__array__(dtype=np.float64, copy=True)
        assert np.ma.isMaskedArray(via_dtype)
        assert via_dtype.dtype == np.dtype(np.float64)
        np.testing.assert_array_equal(via_dtype.mask, expected_mask_1)

        # Avoid redundant copy on fresh handle-backed reads when copy=True
        fresh = var[...]
        orig_getitem = type(var).__getitem__
        try:
            type(var).__getitem__ = lambda self, key: fresh  # type: ignore[method-assign]
            returned = var.__array__(copy=True)
            assert returned is fresh
        finally:
            type(var).__getitem__ = orig_getitem  # type: ignore[method-assign]

    # Staged diskless array must still copy on copy=True to avoid aliasing _staged_data
    with netcdfrust.Dataset("staged.nc", "w", format="NETCDF4", diskless=True, persist=False) as dmem:
        dmem.createDimension("x", 3)
        sv = dmem.createVariable("vals", "f4", ("x",))
        sv.set_auto_mask(False)
        sv[:] = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        copied = sv.__array__(copy=True)
        copied[0] = 99.0
        np.testing.assert_array_equal(sv[:], np.array([1.0, 2.0, 3.0], dtype=np.float32))

    # _MFVariable.__array__ preserves mask and avoids redundant double-copy
    with netcdfrust.MFDataset([p1, p2], aggdim="t") as mf:
        mf_var = mf.variables["temp"]
        mf_asany = np.asanyarray(mf_var)
        mf_ma = np.ma.asanyarray(mf_var)
        assert np.ma.isMaskedArray(mf_asany)
        assert np.ma.isMaskedArray(mf_ma)
        np.testing.assert_array_equal(mf_asany.mask, expected_mask_mf)
        np.testing.assert_array_equal(mf_ma.mask, expected_mask_mf)
        np.testing.assert_allclose(mf_asany.compressed(), np.array([1.0, 3.0, 4.0, 5.0], dtype=np.float32))

        fresh_mf = mf_var[...]
        orig_mf_getitem = type(mf_var).__getitem__
        try:
            type(mf_var).__getitem__ = lambda self, key: fresh_mf  # type: ignore[method-assign]
            returned_mf = mf_var.__array__(copy=True)
            assert returned_mf is fresh_mf
        finally:
            type(mf_var).__getitem__ = orig_mf_getitem  # type: ignore[method-assign]


def test_compat_get_variables_by_attributes_parity(tmp_path: pathlib.Path) -> None:
    netCDF4 = pytest.importorskip("netCDF4")

    path = tmp_path / "attr_query.nc"
    with netCDF4.Dataset(path, "w", format="NETCDF4") as nc:
        nc.createDimension("x", 3)
        v_temp = nc.createVariable("temp", "f4", ("x",), fill_value=np.float32(-999.0))
        v_temp.standard_name = "air_temperature"
        v_temp.axis = "X"
        v_temp.valid_range = np.array([200.0, 350.0], dtype=np.float32)

        v_pres = nc.createVariable("pres", "f4", ("x",))
        v_pres.standard_name = "air_pressure"
        v_pres.valid_range = np.array([900.0, 1100.0], dtype=np.float32)

        v_plain = nc.createVariable("plain", "i4", ("x",))
        v_plain.axis = "Y"

        sub = nc.createGroup("nested")
        sub.createDimension("x", 3)
        v_sub = sub.createVariable("sub_temp", "f4", ("x",))
        v_sub.standard_name = "air_temperature"

    with netcdfrust.Dataset(path, "r") as ds_rs, netCDF4.Dataset(path, "r") as ds_nc:
        assert [v.name for v in ds_rs.get_variables_by_attributes()] == [
            v.name for v in ds_nc.get_variables_by_attributes()
        ]
        assert [v.name for v in ds_rs.get_variables_by_attributes(standard_name="air_temperature")] == [
            v.name for v in ds_nc.get_variables_by_attributes(standard_name="air_temperature")
        ]
        # Single-group semantics: subgroup variable is excluded from root query
        assert [v.name for v in ds_rs.get_variables_by_attributes(standard_name="air_temperature")] == [
            "temp"
        ]
        assert [
            v.name
            for v in ds_rs.groups["nested"].get_variables_by_attributes(standard_name="air_temperature")
        ] == ["sub_temp"]

        # None absence filter (matches variables where the attribute is absent)
        assert [v.name for v in ds_rs.get_variables_by_attributes(axis=None)] == ["pres"]
        assert [v.name for v in ds_rs.get_variables_by_attributes(_FillValue=None)] == ["pres", "plain"]

        # Callable predicate (receives attribute value if present, None if absent)
        assert [v.name for v in ds_rs.get_variables_by_attributes(axis=lambda x: x in {"X", "Y"})] == [
            v.name for v in ds_nc.get_variables_by_attributes(axis=lambda x: x in {"X", "Y"})
        ]
        assert [v.name for v in ds_rs.get_variables_by_attributes(axis=lambda x: x is None)] == [
            v.name for v in ds_nc.get_variables_by_attributes(axis=lambda x: x is None)
        ]

        # Combined filters
        assert [
            v.name
            for v in ds_rs.get_variables_by_attributes(
                standard_name=lambda s: isinstance(s, str) and s.startswith("air_"),
                axis=None,
            )
        ] == ["pres"]

        # NumPy array attribute matching (shape and values)
        assert [
            v.name
            for v in ds_rs.get_variables_by_attributes(valid_range=np.array([200.0, 350.0], dtype=np.float32))
        ] == ["temp"]
        assert (
            ds_rs.get_variables_by_attributes(valid_range=np.array([200.0, 350.0, 400.0], dtype=np.float32))
            == []
        )

    # Closed Dataset raises RuntimeError
    with pytest.raises(RuntimeError):
        ds_rs.get_variables_by_attributes(standard_name="air_temperature")

    # MFDataset.get_variables_by_attributes parity and closed-dataset guard
    mf_paths = []
    for idx in range(2):
        fp = tmp_path / f"mf_attr_{idx}.nc"
        with netCDF4.Dataset(fp, "w", format="NETCDF4_CLASSIC") as nc:
            nc.createDimension("t", None)
            v1 = nc.createVariable("temp", "f4", ("t",))
            v1.standard_name = "air_temperature"
            v1.bounds = np.array([0.0, 100.0], dtype=np.float32)
            v1[:] = np.array([float(idx)], dtype=np.float32)
            v2 = nc.createVariable("flag", "i4", ("t",))
            v2.axis = "T"
            v2[:] = np.array([idx], dtype=np.int32)
        mf_paths.append(fp)

    with (
        netcdfrust.MFDataset(mf_paths, aggdim="t") as mf_rs,
        netCDF4.MFDataset([str(p) for p in mf_paths], aggdim="t") as mf_nc,
    ):
        assert [v.name for v in mf_rs.get_variables_by_attributes(standard_name="air_temperature")] == [
            v.name for v in mf_nc.get_variables_by_attributes(standard_name="air_temperature")
        ]
        assert [v.name for v in mf_rs.get_variables_by_attributes(axis=None)] == ["temp"]
        assert [v.name for v in mf_rs.get_variables_by_attributes(axis=lambda a: a == "T")] == [
            v.name for v in mf_nc.get_variables_by_attributes(axis=lambda a: a == "T")
        ]
        assert [
            v.name for v in mf_rs.get_variables_by_attributes(bounds=np.array([0.0, 100.0], dtype=np.float32))
        ] == ["temp"]

    with pytest.raises(RuntimeError):
        mf_rs.get_variables_by_attributes(standard_name="air_temperature")


def test_compat_auto_chartostring_toggle_and_s1_roundtrip_parity(tmp_path: pathlib.Path) -> None:
    netCDF4 = pytest.importorskip("netCDF4")

    # 1. Staged (w) write + read parity with netCDF4-python, including unlimited dim, masked array, and non-encoded S1
    p_rs = tmp_path / "chartostr_rs.nc"
    p_nc = tmp_path / "chartostr_nc.nc"
    for fp, mod in ((p_rs, netcdfrust), (p_nc, netCDF4)):
        with mod.Dataset(fp, "w", format="NETCDF4") as ds:
            ds.createDimension("t", None)
            ds.createDimension("n", 3)
            ds.createDimension("strlen", 5)

            v2d = ds.createVariable("labels", "S1", ("n", "strlen"))
            assert v2d.chartostring is True
            v2d._Encoding = "utf-8"
            v2d[:] = np.array(["hi", "café", "abcde"], dtype="U")

            v1d = ds.createVariable("single", "S1", ("strlen",))
            v1d._Encoding = "utf-8"
            v1d[:] = "abc"

            vu = ds.createVariable("unlim", "S1", ("t", "strlen"))
            vu._Encoding = "utf-8"
            vu[:] = np.array(["one", "two"], dtype="U")
            vu[2] = "three"

            vraw = ds.createVariable("raw_s1", "S1", ("strlen",))
            vraw[:] = np.array([b"a", b"b", b"c", b"\x00", b"\x00"], dtype="S1")

            # Propagation to subgroups and newly created children
            ds.set_auto_chartostring(False)
            assert v2d.chartostring is False
            g = ds.createGroup("sub")
            g.createDimension("k", 2)
            gv = g.createVariable("gv", "S1", ("k",))
            if mod is netcdfrust:
                assert gv.chartostring is False
            ds.set_auto_chartostring(False)
            assert gv.chartostring is False
            ds.set_auto_chartostring(True)
            assert v2d.chartostring is True
            assert gv.chartostring is True

    with netcdfrust.Dataset(p_rs, "r") as ds_rs, netCDF4.Dataset(p_nc, "r") as ds_nc:
        # Decoded Unicode reads match netCDF4-python
        np.testing.assert_array_equal(ds_rs["labels"][:], ds_nc["labels"][:])
        assert str(ds_rs["labels"][0]) == str(ds_nc["labels"][0]) == "hi"
        assert str(ds_rs["single"][:]) == str(ds_nc["single"][:]) == "abc"
        np.testing.assert_array_equal(ds_rs["unlim"][:], ds_nc["unlim"][:])

        # Partial or scalar trailing-axis slices remain raw S1
        assert ds_rs["labels"][:, 0].dtype == np.dtype("S1")
        assert ds_rs["labels"][:, 0:2].dtype == np.dtype("S1")
        assert ds_rs["single"][0].dtype == np.dtype("S1")

        # Raw S1 bytes stored on disk match netCDF4-python (NUL-padded)
        ds_rs["labels"].set_auto_chartostring(False)
        ds_nc["labels"].set_auto_chartostring(False)
        assert ds_rs["labels"].chartostring is False
        ds_rs["labels"].set_auto_mask(False)
        ds_nc["labels"].set_auto_mask(False)
        np.testing.assert_array_equal(ds_rs["labels"][:], ds_nc["labels"][:])
        assert ds_rs["labels"][:].dtype == np.dtype("S1")

        # auto_mask=False + chartostring=True still decodes
        ds_rs["labels"].set_auto_chartostring(True)
        np.testing.assert_array_equal(ds_rs["labels"][:], np.array(["hi", "café", "abcde"], dtype="U"))

        # S1 variable without _Encoding stays raw S1 regardless of chartostring
        assert ds_rs["raw_s1"].chartostring is True
        raw_got = ds_rs["raw_s1"][:]
        assert raw_got.dtype == np.dtype("S1")
        np.testing.assert_array_equal(raw_got, np.array([b"a", b"b", b"c", b"\x00", b"\x00"], dtype="S1"))

    # 2. Masked Unicode array write + read with _FillValue and in-place r+ mode
    p_masked = tmp_path / "chartostr_masked.nc"
    with netcdfrust.Dataset(p_masked, "w", format="NETCDF4") as ds:
        ds.createDimension("n", 3)
        ds.createDimension("strlen", 5)
        vm = ds.createVariable("vm", "S1", ("n", "strlen"), fill_value=b"?")
        vm._Encoding = "utf-8"
        ma = np.ma.masked_array(np.array(["ab", "cd", "ef"], dtype="U"), mask=[False, True, False])
        vm[:] = ma

    with netcdfrust.Dataset(p_masked, "r") as ds:
        got = ds["vm"][:]
        assert np.ma.isMaskedArray(got)
        np.testing.assert_array_equal(got.mask, np.array([False, True, False]))
        assert list(got.compressed()) == ["ab", "ef"]

        ds["vm"].set_auto_chartostring(False)
        ds["vm"].set_auto_mask(False)
        raw_vm = ds["vm"][:]
        np.testing.assert_array_equal(raw_vm[1], np.full((5,), b"?", dtype="S1"))

    # In-place (r+) Unicode write and read-back
    with netcdfrust.Dataset(p_masked, "r+") as ds:
        ds["vm"][0] = "zz"
        ds["vm"][1:3] = np.array(["café", "xy"], dtype="U")

    with netcdfrust.Dataset(p_masked, "r") as ds:
        np.testing.assert_array_equal(ds["vm"][:], np.array(["zz", "café", "xy"], dtype="U"))

    # 3. MFDataset & _MFVariable chartostring toggle and decoding
    mf_files = []
    for idx in range(2):
        fp = tmp_path / f"mf_str_{idx}.nc"
        with netcdfrust.Dataset(fp, "w", format="NETCDF4_CLASSIC") as ds:
            ds.createDimension("t", None)
            ds.createDimension("strlen", 5)
            v = ds.createVariable("lbl", "S1", ("t", "strlen"))
            v._Encoding = "utf-8"
            v[:] = np.array([f"a{idx}", f"b{idx}"], dtype="U")
        mf_files.append(fp)

    with netcdfrust.MFDataset(mf_files, aggdim="t") as mf:
        v_mf = mf["lbl"]
        assert v_mf.chartostring is True
        np.testing.assert_array_equal(v_mf[:], np.array(["a0", "b0", "a1", "b1"], dtype="U"))

        mf.set_auto_chartostring(False)
        assert v_mf.chartostring is False
        raw_mf = v_mf[:]
        assert raw_mf.dtype == np.dtype("S1")
        assert raw_mf.shape == (4, 5)

        v_mf.set_auto_chartostring(True)
        assert v_mf.chartostring is True
        np.testing.assert_array_equal(v_mf[1], "b0")


def test_compat_chartostring_edge_cases_and_partial_s1_writes(tmp_path: pathlib.Path) -> None:
    # 1. Zero-width and empty-shape chartostring conversion must not raise ValueError.
    empty_2d = netcdfrust.chartostring(np.empty((0, 0), dtype="S1"))
    assert empty_2d.shape == (0,)
    assert empty_2d.dtype.kind == "U"

    zero_width_rows = netcdfrust.chartostring(np.empty((3, 0), dtype="S1"))
    np.testing.assert_array_equal(zero_width_rows, np.array(["", "", ""], dtype="U1"))

    empty_masked = netcdfrust.chartostring(np.ma.masked_array(np.empty((0, 0), dtype="S1"), mask=False))
    assert empty_masked.shape == (0,)

    zero_width_masked = netcdfrust.chartostring(
        np.ma.masked_array(np.empty((3, 0), dtype="S1"), mask=np.zeros((3, 0), dtype=bool))
    )
    assert not np.ma.isMaskedArray(zero_width_masked)
    np.testing.assert_array_equal(zero_width_masked, np.array(["", "", ""], dtype="U1"))

    # 2. Unlimited trailing char dim grows across subsequent longer writes; fixed dim rejects overflow.
    p_edges = tmp_path / "chartostr_edges.nc"
    with netcdfrust.Dataset(p_edges, "w", format="NETCDF4") as ds:
        ds.createDimension("t", None)
        ds.createDimension("n", 3)
        ds.createDimension("ustr", None)
        ds.createDimension("fstr", 4)

        vu = ds.createVariable("unlim_grow", "S1", ("t", "ustr"))
        vu._Encoding = "utf-8"
        vu[0] = "abc"
        vu[1] = "abcdefgh"
        vu[2] = "xy"

        # Python list/tuple of str writes match stringtochar semantics.
        vl = ds.createVariable("list_labels", "S1", ("n", "fstr"))
        vl._Encoding = "utf-8"
        vl[:] = ["hi", "ok", "z"]
        vl[:] = ("one", "two", "four")

        # Partial and scalar trailing-axis writes do not crash or misbroadcast.
        vl[0, 0] = "X"
        vl[1, 0:2] = "AB"
        vl[2, 0:2] = ["C", "D"]
        vl[:, 3] = ["1", "2", "3"]

        # Fixed trailing char dim rejects multi-byte UTF-8 or wider strings instead of silently truncating.
        with pytest.raises(ValueError, match="exceeds fixed dimension size"):
            vl[0] = "café"
        with pytest.raises(ValueError, match="exceeds fixed dimension size"):
            vl[0] = "12345"

    with netcdfrust.Dataset(p_edges, "r") as ds:
        np.testing.assert_array_equal(ds["unlim_grow"][:], np.array(["abc", "abcdefgh", "xy"], dtype="U"))
        assert ds["list_labels"].shape == (3, 4)
        np.testing.assert_array_equal(ds["list_labels"][:], np.array(["Xne1", "ABo2", "CDu3"], dtype="U"))

        # Reversed and reordered full-length trailing-axis slices must stay raw S1 (not decoded).
        rev = ds["list_labels"][:, ::-1]
        assert rev.dtype == np.dtype("S1")
        assert rev.shape == (3, 4)
        np.testing.assert_array_equal(rev[0], np.array([b"1", b"e", b"n", b"X"], dtype="S1"))

        fancy = ds["list_labels"][:, [3, 2, 1, 0]]
        assert fancy.dtype == np.dtype("S1")
        assert fancy.shape == (3, 4)

    # 3. In-place (r+) partial S1 writes and unlimited trailing char growth.
    with netcdfrust.Dataset(p_edges, "r+") as ds:
        ds["list_labels"][0, 0:2] = "YZ"
        ds["unlim_grow"][3] = "0123456789"
        with pytest.raises(ValueError, match="exceeds fixed dimension size"):
            ds["list_labels"][0] = "café"

    with netcdfrust.Dataset(p_edges, "r") as ds:
        assert str(ds["list_labels"][0]) == "YZe1"
        assert str(ds["unlim_grow"][3]) == "0123456789"


def test_netcdf4_enum_roundtrip_and_validation(tmp_path: pathlib.Path) -> None:
    h5py = pytest.importorskip("h5py")
    h5netcdf = pytest.importorskip("h5netcdf")
    from netcdfrust.xarray_plugin import open_writable_store

    enum_dict = {"bad": 0, "good": 1, "missing": -1}
    enum_dt = np.dtype(np.int8, metadata={"enum": enum_dict, "enum_name": "quality"})

    ds = xr.Dataset(
        {
            "flag1": ("x", np.array([0, 1, -1, 1], dtype=np.int8)),
            "flag2": ("x", np.array([1, 0, 1, 0], dtype=np.int8)),
        }
    )
    ds["flag1"].encoding["dtype"] = enum_dt
    ds["flag1"].encoding["_FillValue"] = np.int8(-1)
    ds["flag2"].encoding["dtype"] = enum_dt

    # 1. Write via netcdfrust.to_netcdf, NetcdfRustWritableDataStore, Dask streaming, and to_bytes.
    p_ncr = tmp_path / "enum_ncr.nc"
    netcdfrust.to_netcdf(ds, p_ncr)

    p_ws = tmp_path / "enum_ws.nc"
    store = open_writable_store(p_ws, mode="w", format="NETCDF4")
    try:
        ds.dump_to_store(store)
    finally:
        store.close()

    p_dask = tmp_path / "enum_dask.nc"
    netcdfrust.to_netcdf(ds.chunk({"x": 2}), p_dask)

    raw_bytes = netcdfrust.to_bytes(ds)
    with xr.open_dataset(raw_bytes, engine="netcdf-rust", mask_and_scale=False) as d_mem:
        assert d_mem["flag1"].encoding["dtype"].metadata == {"enum": enum_dict, "enum_name": "quality"}
        np.testing.assert_array_equal(d_mem["flag1"].values, np.array([0, 1, -1, 1], dtype=np.int8))

    for out_path in (p_ncr, p_ws, p_dask):
        with netCDF4.Dataset(out_path, "r") as nc:
            assert "quality" in nc.enumtypes
            assert nc.enumtypes["quality"].enum_dict == enum_dict
            assert nc.variables["flag1"].datatype.name == "quality"
            assert nc.variables["flag2"].datatype.name == "quality"
            assert int(nc.variables["flag1"]._FillValue) == -1
            assert np.ma.is_masked(nc.variables["flag1"][2])
        with h5netcdf.File(out_path, "r") as hf:
            assert "quality" in hf.enumtypes
        with h5py.File(out_path, "r") as h5f:
            assert h5py.h5o.get_info(h5f["quality"].id).rc == 1
        with xr.open_dataset(out_path, engine="netcdf-rust", mask_and_scale=False) as d_rt:
            assert d_rt["flag1"].encoding["dtype"].metadata == {"enum": enum_dict, "enum_name": "quality"}
            assert d_rt["flag2"].encoding["dtype"].metadata == {"enum": enum_dict, "enum_name": "quality"}
            np.testing.assert_array_equal(d_rt["flag1"].values, np.array([0, 1, -1, 1], dtype=np.int8))
            np.testing.assert_array_equal(d_rt["flag2"].values, np.array([1, 0, 1, 0], dtype=np.int8))

    # 2. Default mask_and_scale=True roundtrip preserves _FillValue masking and enum metadata.
    with xr.open_dataset(p_ncr, engine="netcdf-rust") as d_ms:
        assert np.isnan(d_ms["flag1"].values[2])
        assert d_ms["flag1"].encoding["dtype"].metadata == {"enum": enum_dict, "enum_name": "quality"}
        p_ms_rt = tmp_path / "enum_ms_rt.nc"
        netcdfrust.to_netcdf(d_ms, p_ms_rt)
    with netCDF4.Dataset(p_ms_rt, "r") as nc:
        assert "quality" in nc.enumtypes
        assert int(nc.variables["flag1"]._FillValue) == -1
        assert np.ma.is_masked(nc.variables["flag1"][2])

    # 3. Append mode reuses existing committed enum and rejects conflicting definitions.
    ds_add = xr.Dataset({"flag3": ("x", np.array([0, 0, 1, 1], dtype=np.int8))})
    ds_add["flag3"].encoding["dtype"] = enum_dt
    netcdfrust.to_netcdf(ds_add, p_ncr, mode="a")
    with h5py.File(p_ncr, "r") as h5f:
        assert h5py.h5o.get_info(h5f["quality"].id).rc == 1
    with netCDF4.Dataset(p_ncr, "r") as nc:
        assert nc.variables["flag3"].datatype.name == "quality"

    conflicting_dt = np.dtype(np.int8, metadata={"enum": {"bad": 0, "good": 2}, "enum_name": "quality"})
    ds_conflict_append = xr.Dataset({"flag4": ("x", np.array([0, 2, 0, 2], dtype=np.int8))})
    ds_conflict_append["flag4"].encoding["dtype"] = conflicting_dt
    with pytest.raises(ValueError):
        netcdfrust.to_netcdf(ds_conflict_append, p_ncr, mode="a")

    # 4. Conflicting enum definitions in the same write raise ValueError (members and base dtype).
    ds_conflict = xr.Dataset(
        {
            "a": ("x", np.array([0, 1, 0, 1], dtype=np.int8)),
            "b": ("x", np.array([0, 2, 0, 2], dtype=np.int8)),
        }
    )
    ds_conflict["a"].encoding["dtype"] = enum_dt
    ds_conflict["b"].encoding["dtype"] = conflicting_dt
    with pytest.raises(ValueError):
        netcdfrust.to_netcdf(ds_conflict, tmp_path / "conflict_members.nc")

    diff_base_dt = np.dtype(np.int16, metadata={"enum": enum_dict, "enum_name": "quality"})
    ds_conflict["b"].encoding["dtype"] = diff_base_dt
    with pytest.raises(ValueError):
        netcdfrust.to_netcdf(ds_conflict, tmp_path / "conflict_base.nc")

    # 5. Missing enum_name raises ValueError.
    anon_dt = np.dtype(np.int8, metadata={"enum": enum_dict})
    ds_anon = xr.Dataset({"a": ("x", np.array([0, 1, 0, 1], dtype=np.int8))})
    ds_anon["a"].encoding["dtype"] = anon_dt
    with pytest.raises(ValueError, match="enum_name"):
        netcdfrust.to_netcdf(ds_anon, tmp_path / "missing_name.nc")

    # 6. Non-NETCDF4 formats reject enum dtypes with ValueError.
    for fmt in ("NETCDF4_CLASSIC", "NETCDF3_CLASSIC", "NETCDF3_64BIT", "NETCDF3_64BIT_DATA"):
        with pytest.raises(ValueError, match="NETCDF4"):
            netcdfrust.to_netcdf(ds, tmp_path / f"reject_{fmt.lower()}.nc", format=fmt)

    # 7. Streaming append_dim preserves committed enum type and values across Dask chunks.
    p_stream_app = tmp_path / "enum_stream_append.nc"
    ds_init = xr.Dataset(
        {"flag": (("t", "x"), np.array([[0, 1], [-1, 1]], dtype=np.int8))},
        coords={"t": np.array([0, 1], dtype=np.int64)},
    ).chunk({"t": 1, "x": 2})
    ds_init["flag"].encoding["dtype"] = enum_dt
    ds_init["flag"].encoding["_FillValue"] = np.int8(-1)
    netcdfrust.to_netcdf(ds_init, p_stream_app, unlimited_dims=("t",))

    ds_more = xr.Dataset(
        {"flag": (("t", "x"), np.array([[1, -1], [0, 0]], dtype=np.int8))},
        coords={"t": np.array([2, 3], dtype=np.int64)},
    ).chunk({"t": 1, "x": 2})
    ds_more["flag"].encoding["dtype"] = enum_dt
    ds_more["flag"].encoding["_FillValue"] = np.int8(-1)
    netcdfrust.to_netcdf(ds_more, p_stream_app, mode="a", append_dim="t")

    with h5py.File(p_stream_app, "r") as h5f:
        assert h5py.h5o.get_info(h5f["quality"].id).rc == 1
    with netCDF4.Dataset(p_stream_app, "r") as nc:
        assert nc.variables["flag"].datatype.name == "quality"
        assert nc.variables["flag"].shape == (4, 2)
    with xr.open_dataset(p_stream_app, engine="netcdf-rust", mask_and_scale=False) as d_app:
        assert d_app["flag"].encoding["dtype"].metadata == {"enum": enum_dict, "enum_name": "quality"}
        np.testing.assert_array_equal(
            d_app["flag"].values,
            np.array([[0, 1], [-1, 1], [1, -1], [0, 0]], dtype=np.int8),
        )

    # 8. Streaming append into an existing NETCDF4_CLASSIC file rejects enum dtypes.
    p_nc4_classic = tmp_path / "base_nc4_classic.nc"
    netcdfrust.to_netcdf(
        xr.Dataset({"base": ("x", np.arange(4, dtype=np.float32))}),
        p_nc4_classic,
        format="NETCDF4_CLASSIC",
    )
    ds_stream_enum = xr.Dataset({"flag_new": ("x", np.array([0, 1, 0, 1], dtype=np.int8))}).chunk({"x": 2})
    ds_stream_enum["flag_new"].encoding["dtype"] = enum_dt
    with pytest.raises(ValueError, match="NETCDF4_CLASSIC"):
        netcdfrust.to_netcdf(ds_stream_enum, p_nc4_classic, mode="a")
