"""Tests and oracle parity checks for ``netcdfrust.compat_h5netcdf`` and xarray h5netcdf kwargs."""

from __future__ import annotations

import pathlib
import pickle
import subprocess
import sys

import numpy as np
import pytest
import xarray as xr

import netcdfrust
from netcdfrust import compat_h5netcdf
from netcdfrust.compat import h5netcdf as compat_h5netcdf_alias
from netcdfrust.xarray_plugin import NetcdfRustBackendArray, NetcdfRustBackendEntrypoint

try:
    import h5netcdf as ref_h5netcdf
    import h5py as ref_h5py
except ImportError:  # pragma: no cover - optional reference runtime
    ref_h5netcdf = None
    ref_h5py = None


def test_lazy_h5netcdf_submodule_import() -> None:
    code_root = (
        "import sys\n"
        "import netcdfrust, netcdfrust.cli\n"
        "assert 'netcdfrust.compat_h5netcdf' not in sys.modules\n"
        "assert 'numpy' not in sys.modules\n"
        "assert 'xarray' not in sys.modules\n"
    )
    res_root = subprocess.run(
        [sys.executable, "-B", "-c", code_root], capture_output=True, text=True, check=False
    )
    assert res_root.returncode == 0, res_root.stderr

    code_resolve = (
        "import sys\n"
        "import netcdfrust, netcdfx\n"
        "from netcdfrust import compat_h5netcdf\n"
        "from netcdfrust.compat import h5netcdf\n"
        "assert compat_h5netcdf is h5netcdf\n"
        "assert netcdfx.compat_h5netcdf is compat_h5netcdf\n"
        "for sym in ('File', 'Group', 'Variable', 'Dimension', 'Dimensions', 'Attributes', 'legacyapi'):\n"
        "    assert hasattr(compat_h5netcdf, sym), sym\n"
    )
    res_resolve = subprocess.run(
        [sys.executable, "-B", "-c", code_resolve], capture_output=True, text=True, check=False
    )
    assert res_resolve.returncode == 0, res_resolve.stderr

    assert compat_h5netcdf is compat_h5netcdf_alias
    assert "compat_h5netcdf" in netcdfrust.__all__


def test_h5netcdf_file_lifecycle_groups_attrs_and_resize(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "modern_h5netcdf.nc"
    with compat_h5netcdf.File(path, "w") as f:
        assert bool(f) is True
        assert f.isopen is True
        assert f.name == "/"
        assert f.parent is None
        assert f.mode == "w"

        f.dimensions = {"x": 4, "t": None}
        f.dimensions["y"] = 3
        f.dimensions.add("z", 2)
        assert f.dimensions["x"].size == 4
        assert len(f.dimensions["x"]) == 4
        assert f.dimensions["x"].isunlimited() is False
        assert f.dimensions["x"].group() is f
        assert f.dimensions["t"].size == 0
        assert f.dimensions["t"].isunlimited() is True
        assert set(f.dims.keys()) == {"x", "t", "y", "z"}

        f.attrs["title"] = "Atmospheric Forecast"
        f.attrs["step"] = np.int32(6)
        f.attrs["obsolete"] = "remove-me"
        del f.attrs["obsolete"]
        assert "obsolete" not in f.attrs
        assert f.attrs["title"] == "Atmospheric Forecast"
        with pytest.raises(KeyError):
            _ = f.attrs["missing"]

        temp = f.create_variable(
            "temp",
            ("t", "x", "y"),
            dtype="f4",
            chunks=(1, 4, 3),
            compression="gzip",
            compression_opts=4,
            shuffle=True,
            fletcher32=True,
            fillvalue=np.float32(-999.0),
        )
        temp.attrs["units"] = "K"
        f.resize_dimension("t", 2)
        assert f.dimensions["t"].size == 2
        assert temp.shape == (2, 4, 3)

        plane0 = np.arange(12, dtype=np.float32).reshape(4, 3)
        plane1 = np.arange(12, 24, dtype=np.float32).reshape(4, 3)
        temp[0, :, :] = plane0
        temp[1, :, :] = plane1

        # Auto-create dimension from data.shape
        auto_var = f.create_variable("auto_v", ("auto_d",), data=np.array([10, 20, 30], dtype=np.int32))
        assert f.dimensions["auto_d"].size == 3
        assert auto_var.shape == (3,)

        # Subgroup creation and nested lookup
        sub = f.create_group("nested/sub")
        assert sub.name == "/nested/sub"
        sub.attrs["note"] = "deep-group"
        gv = sub.create_variable("gvar", ("x", "z"), data=np.ones((4, 2), dtype=np.int16))
        assert gv.name == "/nested/sub/gvar"
        assert "/nested/sub/gvar" in f

        with pytest.raises(ValueError, match="not unlimited"):
            f.resize_dimension("x", 8)

        f.flush()
        f.sync()

    assert bool(f) is False
    assert f.isopen is False

    with pytest.raises(FileExistsError):
        compat_h5netcdf.File(path, "w-")

    # Reopen in r+ mode and resize unlimited dimension in place
    with compat_h5netcdf.File(path, "r+") as rw:
        rw.resize_dimension("t", 3)
        assert rw.dimensions["t"].size == 3
        assert rw["temp"].shape == (3, 4, 3)
        plane2 = np.arange(24, 36, dtype=np.float32).reshape(4, 3)
        rw["temp"][2, :, :] = plane2
        rw.attrs["updated"] = "yes"
        rw.flush()

    # Reopen read-only and verify everything
    with compat_h5netcdf.File(path, "r") as r:
        assert r.attrs["title"] == "Atmospheric Forecast"
        assert r.attrs["updated"] == "yes"
        assert set(r.groups.keys()) == {"nested"}
        assert {"temp", "auto_v"} <= set(r.variables.keys())
        v = r["temp"]
        assert isinstance(v, compat_h5netcdf.Variable)
        assert v.dimensions == ("t", "x", "y")
        assert v.shape == (3, 4, 3)
        assert v.dtype == np.dtype(np.float32)
        assert v.chunks == (1, 4, 3)
        assert v.compression == "gzip"
        assert v.compression_opts == 4
        assert v.shuffle is True
        assert v.fletcher32 is True
        assert v.attrs["units"] == "K"
        np.testing.assert_array_equal(v[0], plane0)
        np.testing.assert_array_equal(v[1], plane1)
        np.testing.assert_array_equal(v[2], plane2)
        np.testing.assert_array_equal(r["/nested/sub/gvar"][:], np.ones((4, 2), dtype=np.int16))
        assert r["nested/sub"].attrs["note"] == "deep-group"


def test_h5netcdf_invalid_netcdf_and_vlen_strings(tmp_path: pathlib.Path) -> None:
    strict_path = tmp_path / "strict.nc"
    with compat_h5netcdf.File(strict_path, "w", invalid_netcdf=False) as f:
        f.dimensions = {"x": 3}
        with pytest.raises(compat_h5netcdf.CompatibilityError):
            f.create_variable("flag", ("x",), data=np.array([True, False, True], dtype=bool))
        with pytest.raises(compat_h5netcdf.CompatibilityError):
            f.create_variable("cplx", ("x",), data=np.array([1 + 2j, 3 + 4j, 5 + 6j], dtype=np.complex64))
        with pytest.raises(compat_h5netcdf.CompatibilityError):
            f.create_variable("so", ("x",), dtype="f4", scaleoffset=2)

    inv_path = tmp_path / "invalid_ok.nc"
    b_data = np.array([True, False, True], dtype=bool)
    c64_data = np.array([1 + 2j, -3.5 + 0.5j, 0 - 4j], dtype=np.complex64)
    c128_data = np.array([1.25 + 2.5j, -3.0 + 4.0j, 5.5 - 6.5j], dtype=np.complex128)
    s_data = np.array(["alpha", "beta", "café"], dtype=object)

    with compat_h5netcdf.File(inv_path, "w", invalid_netcdf=True) as f:
        f.dimensions = {"x": 3}
        f.create_variable("flag", ("x",), data=b_data)
        f.create_variable("c64", ("x",), data=c64_data)
        f.create_variable("c128", ("x",), data=c128_data)
        f.create_variable("labels", ("x",), dtype=str, data=s_data)
        f.create_variable("scalar_s", (), dtype=str, data="hello")

    with compat_h5netcdf.File(inv_path, "r", decode_vlen_strings=True) as r:
        assert r["flag"].dtype == np.dtype(np.bool_)
        np.testing.assert_array_equal(r["flag"][:], b_data)
        assert r["c64"].dtype == np.dtype(np.complex64)
        np.testing.assert_array_equal(r["c64"][:], c64_data)
        assert r["c128"].dtype == np.dtype(np.complex128)
        np.testing.assert_array_equal(r["c128"][:], c128_data)
        arr_s = r["labels"][:]
        assert list(arr_s) == ["alpha", "beta", "café"]
        assert all(isinstance(x, str) for x in arr_s)
        assert r["scalar_s"][()] == "hello"

    with compat_h5netcdf.File(inv_path, "r", decode_vlen_strings=False) as r:
        arr_b = r["labels"][:]
        assert list(arr_b) == [b"alpha", b"beta", "café".encode()]
        assert all(isinstance(x, bytes) for x in arr_b)
        assert r["scalar_s"][()] == b"hello"


def test_h5netcdf_legacyapi_roundtrip(tmp_path: pathlib.Path) -> None:
    legacy = compat_h5netcdf.legacyapi
    assert hasattr(legacy, "Dataset")
    assert hasattr(legacy, "Group")
    assert hasattr(legacy, "Variable")
    assert hasattr(legacy, "Dimension")

    path = tmp_path / "legacy.nc"
    with legacy.Dataset(path, "w") as ds:
        ds.createDimension("x", 4)
        v = ds.createVariable("val", "f8", ("x",))
        v[:] = np.array([1.0, 2.0, 3.0, 4.0])
        g = ds.createGroup("child")
        gv = g.createVariable("gval", "i4", ("x",))
        gv[:] = np.arange(4, dtype=np.int32)

    with legacy.Dataset(path, "r") as ds:
        assert isinstance(ds.dimensions["x"], legacy.Dimension)
        assert isinstance(ds.groups["child"], legacy.Group)
        assert isinstance(ds.variables["val"], legacy.Variable)
        np.testing.assert_array_equal(ds.variables["val"][:], np.array([1.0, 2.0, 3.0, 4.0]))
        np.testing.assert_array_equal(ds.groups["child"].variables["gval"][:], np.arange(4, dtype=np.int32))


@pytest.mark.skipif(ref_h5netcdf is None or ref_h5py is None, reason="upstream h5netcdf/h5py not installed")
def test_h5netcdf_oracle_parity_bidirectional(tmp_path: pathlib.Path) -> None:
    # 1. Write with compat_h5netcdf, read with upstream h5netcdf
    p_nr = tmp_path / "written_by_netcdfrust.nc"
    arr = np.arange(12, dtype=np.float32).reshape(3, 4)
    with compat_h5netcdf.File(p_nr, "w") as f:
        f.dimensions = {"x": 3, "y": 4}
        f.attrs["source"] = "compat_h5netcdf"
        v = f.create_variable(
            "data", ("x", "y"), data=arr, chunks=(2, 2), compression="gzip", compression_opts=3
        )
        v.attrs["units"] = "m/s"
        g = f.create_group("sub")
        g.attrs["level"] = np.int32(2)
        g.create_variable("vec", ("x",), data=np.array([10, 20, 30], dtype=np.int64))

    with ref_h5netcdf.File(p_nr, "r") as ref:
        assert ref.attrs["source"] == "compat_h5netcdf"
        assert ref.dimensions["x"].size == 3
        assert ref.dimensions["y"].size == 4
        np.testing.assert_array_equal(ref["data"][:], arr)
        assert ref["data"].attrs["units"] == "m/s"
        assert ref["data"].chunks == (2, 2)
        assert ref["data"].compression == "gzip"
        assert ref["data"].compression_opts == 3
        np.testing.assert_array_equal(ref["sub"]["vec"][:], np.array([10, 20, 30], dtype=np.int64))

    # 2. Write with upstream h5netcdf, read with compat_h5netcdf
    p_ref = tmp_path / "written_by_upstream.nc"
    c64 = np.array([1 + 2j, 3 - 4j, -5 + 0.5j], dtype=np.complex64)
    with ref_h5netcdf.File(p_ref, "w", invalid_netcdf=True) as ref:
        ref.dimensions = {"x": 3, "t": None}
        ref.attrs["origin"] = "upstream"
        v = ref.create_variable("v", ("t", "x"), dtype="f8")
        ref.resize_dimension("t", 2)
        v[0, :] = [1.0, 2.0, 3.0]
        v[1, :] = [4.0, 5.0, 6.0]
        ref.create_variable("c64", ("x",), data=c64)
        ref.create_variable(
            "s",
            ("x",),
            dtype=ref_h5py.string_dtype("utf-8"),
            data=np.array(["one", "two", "café"], dtype=object),
        )

    with compat_h5netcdf.File(p_ref, "r", decode_vlen_strings=True) as f:
        assert f.attrs["origin"] == "upstream"
        assert f.dimensions["t"].size == 2
        assert f.dimensions["t"].isunlimited() is True
        np.testing.assert_array_equal(f["v"][:], np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))
        assert f["c64"].dtype == np.dtype(np.complex64)
        np.testing.assert_array_equal(f["c64"][:], c64)
        assert list(f["s"][:]) == ["one", "two", "café"]

    with compat_h5netcdf.File(p_ref, "r", decode_vlen_strings=False) as f:
        assert list(f["s"][:]) == [b"one", b"two", "café".encode()]


@pytest.mark.skipif(ref_h5netcdf is None or ref_h5py is None, reason="upstream h5netcdf/h5py not installed")
def test_xarray_h5netcdf_kwargs_and_oracle_parity(tmp_path: pathlib.Path) -> None:
    params = NetcdfRustBackendEntrypoint.open_dataset_parameters
    assert "decode_vlen_strings" in params
    assert "invalid_netcdf" in params
    assert "auto_complex" in params

    path = tmp_path / "xarray_h5nc.nc"
    c64 = np.array([1.0 + 2.0j, 3.0 - 4.0j, -5.0 + 6.0j], dtype=np.complex64)
    c128 = np.array([1.5 + 2.5j, -3.5 + 4.5j, 5.5 - 6.5j], dtype=np.complex128)
    strs = np.array(["hello", "world", "café"], dtype=object)

    with ref_h5netcdf.File(path, "w", invalid_netcdf=True) as f:
        f.dimensions = {"x": 3}
        f.create_variable("c64", ("x",), data=c64)
        f.create_variable("c128", ("x",), data=c128)
        f.create_variable("s", ("x",), dtype=ref_h5py.string_dtype("utf-8"), data=strs)
        s0 = f.create_variable("s0", (), dtype=ref_h5py.string_dtype("utf-8"))
        s0[()] = "scalar"
        g = f.create_group("sub")
        g.create_variable("gs", ("x",), dtype=ref_h5py.string_dtype("utf-8"), data=strs)
        g.create_variable("gc", ("x",), data=c64)

    # 1. decode_vlen_strings=True vs False + invalid_netcdf + auto_complex=True
    with xr.open_dataset(
        path,
        engine="netcdf-rust",
        decode_vlen_strings=True,
        invalid_netcdf=False,
        auto_complex=True,
    ) as ds_true:
        assert ds_true["c64"].dtype == np.dtype(np.complex64)
        assert ds_true["c128"].dtype == np.dtype(np.complex128)
        np.testing.assert_array_equal(ds_true["c64"].values, c64)
        np.testing.assert_array_equal(ds_true["c128"].values, c128)
        assert list(ds_true["s"].values) == ["hello", "world", "café"]
        assert all(isinstance(v, str) for v in ds_true["s"].values)
        assert ds_true["s0"].values.item() == "scalar"

    with xr.open_dataset(
        path,
        engine="netcdf-rust",
        decode_vlen_strings=False,
        invalid_netcdf=True,
        auto_complex=True,
    ) as ds_bytes:
        vals = ds_bytes["s"].values
        assert list(vals) == [b"hello", b"world", "café".encode()]
        assert all(isinstance(v, bytes) for v in vals)
        assert ds_bytes["s0"].values.item() == b"scalar"

    # Compare against upstream h5netcdf oracle for complex and vlen strings
    with xr.open_dataset(path, engine="h5netcdf", invalid_netcdf=True, decode_vlen_strings=True) as ref_ds:
        with xr.open_dataset(
            path,
            engine="netcdf-rust",
            invalid_netcdf=True,
            decode_vlen_strings=True,
            auto_complex=True,
        ) as nr_ds:
            assert nr_ds["c64"].dtype == ref_ds["c64"].dtype
            assert nr_ds["c128"].dtype == ref_ds["c128"].dtype
            np.testing.assert_array_equal(nr_ds["c64"].values, ref_ds["c64"].values)
            np.testing.assert_array_equal(nr_ds["c128"].values, ref_ds["c128"].values)
            assert list(nr_ds["s"].values) == list(ref_ds["s"].values)

    # 2. auto_complex=False returns raw compound records
    with xr.open_dataset(
        path,
        engine="netcdf-rust",
        auto_complex=False,
        decode_vlen_strings=False,
        invalid_netcdf=False,
    ) as ds_raw:
        assert ds_raw["c64"].dtype == np.dtype(object)
        raw_vals = ds_raw["c64"].values
        assert isinstance(raw_vals[0], dict)
        assert raw_vals[0]["r"] == pytest.approx(1.0)
        assert raw_vals[0]["i"] == pytest.approx(2.0)
        # Vectorized indexing also respects auto_complex=False
        idx = xr.DataArray([2, 0], dims=("p",))
        vec_vals = ds_raw["c64"].isel(x=idx).values
        assert isinstance(vec_vals[0], dict)
        assert vec_vals[0]["r"] == pytest.approx(-5.0)
        assert vec_vals[1]["i"] == pytest.approx(2.0)

    # 3. open_groups and open_datatree accept all three kwargs
    groups = xr.open_groups(
        path,
        engine="netcdf-rust",
        decode_vlen_strings=False,
        invalid_netcdf=True,
        auto_complex=True,
    )
    try:
        assert "/sub" in groups
        assert list(groups["/sub"]["gs"].values) == [b"hello", b"world", "café".encode()]
        assert groups["/sub"]["gc"].dtype == np.dtype(np.complex64)
        np.testing.assert_array_equal(groups["/sub"]["gc"].values, c64)
    finally:
        for gds in groups.values():
            gds.close()

    with xr.open_datatree(
        path,
        engine="netcdf-rust",
        decode_vlen_strings=False,
        invalid_netcdf=False,
        auto_complex=False,
    ) as dt:
        assert list(dt["/sub"]["gs"].values) == [b"hello", b"world", "café".encode()]
        assert isinstance(dt["/sub"]["gc"].values[0], dict)

    # 4. Invalid types for kwargs raise TypeError
    with pytest.raises(TypeError, match="decode_vlen_strings"):
        xr.open_dataset(path, engine="netcdf-rust", decode_vlen_strings="yes")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="invalid_netcdf"):
        xr.open_dataset(path, engine="netcdf-rust", invalid_netcdf="yes")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="auto_complex"):
        xr.open_dataset(path, engine="netcdf-rust", auto_complex="yes")  # type: ignore[arg-type]


def test_backend_array_pickle_and_dask_with_h5netcdf_kwargs(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "pickle_h5nc.nc"
    c64 = np.array([1.0 + 2.0j, 3.0 + 4.0j, 5.0 + 6.0j, 7.0 + 8.0j], dtype=np.complex64)
    labels = np.array(["a", "b", "c", "café"], dtype=object)

    with compat_h5netcdf.File(path, "w", invalid_netcdf=True) as f:
        f.dimensions = {"x": 4}
        f.create_variable("c64", ("x",), data=c64)
        f.create_variable("labels", ("x",), dtype=str, data=labels)

    # Pickle round-trip of NetcdfRustBackendArray preserving decode_vlen_strings=False & auto_complex=False
    with xr.open_dataset(
        path,
        engine="netcdf-rust",
        decode_vlen_strings=False,
        invalid_netcdf=True,
        auto_complex=False,
    ) as ds:
        for var_name in ("labels", "c64"):
            backend_arr = ds[var_name]._variable._data
            while hasattr(backend_arr, "array"):
                backend_arr = backend_arr.array
            assert isinstance(backend_arr, NetcdfRustBackendArray)
            restored = pickle.loads(pickle.dumps(backend_arr))
            assert restored.datastore._decode_vlen_strings is False
            assert restored.datastore._invalid_netcdf is True
            assert restored.datastore._auto_complex is False
            idx = xr.core.indexing.BasicIndexer((slice(None),))
            out = restored[idx]
            if var_name == "labels":
                assert list(out) == [b"a", b"b", b"c", "café".encode()]
            else:
                assert isinstance(out[0], dict)
                assert out[0]["r"] == pytest.approx(1.0)

        # Legacy 25-element state tuple still unpickles cleanly with defaults
        raw_arr = ds["labels"]._variable._data
        while hasattr(raw_arr, "array"):
            raw_arr = raw_arr.array
        assert isinstance(raw_arr, NetcdfRustBackendArray)
        legacy_state = raw_arr.__getstate__()[:25]
        legacy_obj = NetcdfRustBackendArray.__new__(NetcdfRustBackendArray)
        legacy_obj.__setstate__(legacy_state)
        assert legacy_obj.datastore._decode_vlen_strings is True
        assert legacy_obj.datastore._auto_complex is None
        assert legacy_obj.datastore._invalid_netcdf is None

    # Dask chunked workload with decode_vlen_strings=False and auto_complex=True
    with xr.open_dataset(
        path,
        engine="netcdf-rust",
        chunks={"x": 2},
        decode_vlen_strings=False,
        auto_complex=True,
        invalid_netcdf=True,
    ) as ds_dask:
        computed_c64 = ds_dask["c64"].compute()
        computed_labels = ds_dask["labels"].compute()
        assert computed_c64.dtype == np.dtype(np.complex64)
        np.testing.assert_array_equal(computed_c64.values, c64)
        assert list(computed_labels.values) == [b"a", b"b", b"c", "café".encode()]


def test_h5netcdf_bytes_object_arrays_and_vlen_string_roundtrip(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "bytes_obj.nc"
    raw_bytes = np.array([b"foo", b"bar", "café".encode()], dtype=object)
    with compat_h5netcdf.File(path, "w") as f:
        f.dimensions = {"x": 3}
        f.create_variable("b_inferred", ("x",), data=raw_bytes)
        v_explicit = f.create_variable("b_explicit", ("x",), dtype=str)
        v_explicit[:] = [b"alpha", b"beta", b"gamma"]
        f.create_variable("b_scalar", (), dtype=str, data=b"single")
        s_fv = f.create_variable("s_fill_str", ("x",), dtype=str, fillvalue="missing")
        s_fv[0] = "present"
        s_fv_bytes = f.create_variable("s_fill_bytes", ("x",), dtype=str, fillvalue=b"missing", chunks=(2,))
        s_fv_bytes[1] = b"ok"
        assert s_fv.attrs["_FillValue"] == "missing"
        assert s_fv_bytes.attrs["_FillValue"] == "missing"

    with compat_h5netcdf.File(path, "r+", decode_vlen_strings=True) as rw:
        s_rw = rw.create_variable("s_fill_rplus", ("x",), dtype=str, fillvalue=b"na")
        assert s_rw.attrs["_FillValue"] == "na"

    with compat_h5netcdf.File(path, "r", decode_vlen_strings=True) as r:
        assert list(r["b_inferred"][:]) == ["foo", "bar", "café"]
        assert list(r["b_explicit"][:]) == ["alpha", "beta", "gamma"]
        assert r["b_scalar"][()] == "single"
        assert r["s_fill_str"].attrs["_FillValue"] == "missing"
        assert list(r["s_fill_str"][:]) == ["present", "missing", "missing"]
        assert r["s_fill_bytes"].attrs["_FillValue"] == "missing"
        assert list(r["s_fill_bytes"][:]) == ["missing", "ok", "missing"]
        assert r["s_fill_rplus"].attrs["_FillValue"] == "na"
        assert list(r["s_fill_rplus"][:]) == ["na", "na", "na"]

    with compat_h5netcdf.File(path, "r", decode_vlen_strings=False) as r:
        assert list(r["b_inferred"][:]) == [b"foo", b"bar", "café".encode()]
        assert list(r["b_explicit"][:]) == [b"alpha", b"beta", b"gamma"]
        assert r["b_scalar"][()] == b"single"
        assert list(r["s_fill_str"][:]) == [b"present", b"missing", b"missing"]
        assert list(r["s_fill_bytes"][:]) == [b"missing", b"ok", b"missing"]


def test_h5netcdf_resize_unused_unlimited_dimension_and_fixed_zero_dim(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "unused_and_zero_dims.nc"
    with compat_h5netcdf.File(path, "w") as f:
        f.dimensions["z0"] = 0
        f.dimensions["u0"] = None
        f.dimensions["unused_t"] = None
        sub = f.create_group("sub")
        sub.dimensions["sub_unused_t"] = None
        assert f.dimensions["z0"].size == 0
        assert f.dimensions["z0"].isunlimited() is False
        assert f.dimensions["u0"].size == 0
        assert f.dimensions["u0"].isunlimited() is True
        with pytest.raises(ValueError, match="not unlimited"):
            f.resize_dimension("z0", 3)

    # Reopen in r+ and resize unreferenced unlimited dimensions on disk
    with compat_h5netcdf.File(path, "r+") as rw:
        assert rw.dimensions["z0"].size == 0
        assert rw.dimensions["z0"].isunlimited() is False
        rw.resize_dimension("unused_t", 5)
        rw["sub"].resize_dimension("sub_unused_t", 4)
        assert rw.dimensions["unused_t"].size == 5
        assert rw["sub"].dimensions["sub_unused_t"].size == 4

    # Reopen read-only and verify sizes and unlimited flags persisted on disk
    with compat_h5netcdf.File(path, "r") as r:
        assert r.dimensions["z0"].size == 0
        assert r.dimensions["z0"].isunlimited() is False
        assert r.dimensions["unused_t"].size == 5
        assert r.dimensions["unused_t"].isunlimited() is True
        assert r["sub"].dimensions["sub_unused_t"].size == 4
        assert r["sub"].dimensions["sub_unused_t"].isunlimited() is True


def test_h5netcdf_bool_complex_fillvalue_compound_order_and_bool_attrs(tmp_path: pathlib.Path) -> None:
    # Field-name lookup in _compound_to_complex must not swap real/imag on key order
    c_dict = compat_h5netcdf._compound_to_complex({"i": 2.0, "r": 1.0}, np.dtype(np.complex64))
    assert c_dict == np.complex64(1.0 + 2.0j)
    c_dict_long = compat_h5netcdf._compound_to_complex(
        np.array([{"imag": -3.5, "real": 4.25}], dtype=object),
        np.dtype(np.complex128),
    )
    np.testing.assert_array_equal(c_dict_long, np.array([4.25 - 3.5j], dtype=np.complex128))
    rev_dt = np.dtype([("i", "<f4"), ("r", "<f4")])
    rev_arr = np.empty(2, dtype=rev_dt)
    rev_arr["r"] = [1.0, 3.0]
    rev_arr["i"] = [2.0, 4.0]
    np.testing.assert_array_equal(
        compat_h5netcdf._compound_to_complex(rev_arr, np.dtype(np.complex64)),
        np.array([1.0 + 2.0j, 3.0 + 4.0j], dtype=np.complex64),
    )

    # Boolean attributes rejected under invalid_netcdf=False
    strict_path = tmp_path / "strict_attrs.nc"
    with compat_h5netcdf.File(strict_path, "w", invalid_netcdf=False) as f:
        f.dimensions = {"x": 2}
        v = f.create_variable("val", ("x",), dtype="f4")
        with pytest.raises(compat_h5netcdf.CompatibilityError):
            f.attrs["flag"] = True
        with pytest.raises(compat_h5netcdf.CompatibilityError):
            v.attrs["mask_flags"] = np.array([True, False], dtype=bool)
        with pytest.raises(compat_h5netcdf.CompatibilityError):
            v.attrs["flag_list"] = [False, True]

    # Boolean and complex fillvalue round-trip under invalid_netcdf=True
    fv_path = tmp_path / "bool_complex_fillvalues.nc"
    with compat_h5netcdf.File(fv_path, "w", invalid_netcdf=True) as f:
        f.dimensions = {"x": 3}
        f.attrs["flag"] = True
        f.attrs["flag_arr"] = np.array([True, False], dtype=bool)
        b_false = f.create_variable("b_false", ("x",), dtype=bool, fillvalue=False)
        b_true = f.create_variable("b_true", ("x",), dtype=bool, fillvalue=True)
        b_none = f.create_variable("b_none", ("x",), dtype=bool)
        c64_fv = f.create_variable("c64_fv", ("x",), dtype=np.complex64, fillvalue=np.complex64(1.0 + 2.0j))
        c128_fv = f.create_variable(
            "c128_fv", ("x",), dtype=np.complex128, fillvalue=np.complex128(1.5 - 2.5j)
        )
        c64_none = f.create_variable("c64_none", ("x",), dtype=np.complex64)

        assert "_FillValue" in b_false.attrs
        assert b_false.attrs["_FillValue"] == np.bool_(False)
        assert "_FillValue" in b_true.attrs
        assert b_true.attrs["_FillValue"] == np.bool_(True)
        assert "_FillValue" not in b_none.attrs
        assert "_FillValue" in c64_fv.attrs
        assert c64_fv.attrs["_FillValue"] == np.complex64(1.0 + 2.0j)
        assert "_FillValue" in c128_fv.attrs
        assert c128_fv.attrs["_FillValue"] == np.complex128(1.5 - 2.5j)
        assert "_FillValue" not in c64_none.attrs

    with compat_h5netcdf.File(fv_path, "r") as r:
        assert "_FillValue" in r["b_false"].attrs
        assert r["b_false"].attrs["_FillValue"] == np.bool_(False)
        np.testing.assert_array_equal(r["b_false"][:], np.array([False, False, False], dtype=bool))
        assert "_FillValue" in r["b_true"].attrs
        assert r["b_true"].attrs["_FillValue"] == np.bool_(True)
        np.testing.assert_array_equal(r["b_true"][:], np.array([True, True, True], dtype=bool))
        assert "_FillValue" not in r["b_none"].attrs
        assert "_FillValue" in r["c64_fv"].attrs
        assert r["c64_fv"].attrs["_FillValue"] == np.complex64(1.0 + 2.0j)
        np.testing.assert_array_equal(
            r["c64_fv"][:], np.full(3, np.complex64(1.0 + 2.0j), dtype=np.complex64)
        )
        assert "_FillValue" in r["c128_fv"].attrs
        assert r["c128_fv"].attrs["_FillValue"] == np.complex128(1.5 - 2.5j)
        np.testing.assert_array_equal(
            r["c128_fv"][:], np.full(3, np.complex128(1.5 - 2.5j), dtype=np.complex128)
        )
        assert "_FillValue" not in r["c64_none"].attrs
