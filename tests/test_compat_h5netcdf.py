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


def test_h5netcdf_variable_parent_property(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "var_parent.nc"
    with compat_h5netcdf.File(path, "w") as f:
        f.dimensions = {"x": 3}
        root_var = f.create_variable("root_v", ("x",), data=np.arange(3, dtype=np.float32))
        assert root_var.parent is f

        sub = f.create_group("nested/sub")
        sub_var = sub.create_variable("sub_v", ("x",), data=np.arange(3, dtype=np.int32))
        assert sub_var.parent is sub
        assert sub_var.parent.name == "/nested/sub"

    with compat_h5netcdf.File(path, "r") as r:
        rv = r["root_v"]
        assert isinstance(rv, compat_h5netcdf.Variable)
        assert rv.parent is r

        sv = r["/nested/sub/sub_v"]
        assert isinstance(sv, compat_h5netcdf.Variable)
        assert isinstance(sv.parent, compat_h5netcdf.Group)
        assert sv.parent.name == "/nested/sub"
        assert sv.parent.parent is not None
        assert sv.parent.parent.name == "/nested"
        assert sv.parent.parent.parent is r

    legacy = compat_h5netcdf.legacyapi
    with legacy.Dataset(path, "r") as ds:
        lrv = ds.variables["root_v"]
        assert isinstance(lrv, legacy.Variable)
        assert lrv.parent is ds

        lsv = ds["/nested/sub/sub_v"]
        assert isinstance(lsv, legacy.Variable)
        assert isinstance(lsv.parent, legacy.Group)
        assert lsv.parent.name == "/nested/sub"


def test_h5netcdf_file_hdf5_kwargs_translation_and_validation(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "hdf5_kwargs.nc"
    with compat_h5netcdf.File(
        path,
        "w",
        locking=False,
        track_order=True,
        driver="sec2",
        rdcc_nbytes=1048576,
        rdcc_nslots=1009,
        rdcc_w0=0.75,
        swmr=False,
        libver="latest",
        userblock_size=0,
        auto_complex=True,
    ) as f:
        assert f._ds._chunk_cache_bytes == 1048576
        assert f._ds._chunk_cache_slots == 1009
        assert f.auto_complex is True
        f.dimensions = {"x": 4}
        f.create_variable("vals", ("x",), data=np.arange(4, dtype=np.float64))

    with compat_h5netcdf.File(
        path,
        "r",
        locking="best-effort",
        track_order=False,
        driver="sec2",
        rdcc_nbytes=2 * 1024 * 1024,
        rdcc_nslots=2003,
        rdcc_w0=0.5,
        swmr=False,
        libver=("earliest", "latest"),
    ) as r:
        assert r._ds._chunk_cache_bytes == 2 * 1024 * 1024
        assert r._ds._chunk_cache_slots == 2003
        np.testing.assert_array_equal(r["vals"][:], np.arange(4, dtype=np.float64))

    # driver="core" maps to diskless=True; backing_store maps to persist
    mem_only = tmp_path / "core_memory_only.nc"
    with compat_h5netcdf.File(mem_only, "w", driver="core", backing_store=False) as f:
        assert f._ds._diskless is True
        assert f._ds._persist is False
        f.dimensions = {"x": 2}
        f.create_variable("v", ("x",), data=np.array([1.0, 2.0]))
    assert not mem_only.exists()

    core_persisted = tmp_path / "core_persisted.nc"
    with compat_h5netcdf.File(core_persisted, "w", driver="core", backing_store=True) as f:
        assert f._ds._diskless is True
        assert f._ds._persist is True
        f.dimensions = {"x": 2}
        f.create_variable("v", ("x",), data=np.array([3.0, 4.0]))
    assert core_persisted.exists()
    with compat_h5netcdf.File(core_persisted, "r", driver="core") as r:
        np.testing.assert_array_equal(r["v"][:], np.array([3.0, 4.0]))

    # Unknown kwargs must still raise TypeError
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        compat_h5netcdf.File(path, "r", unknown_hdf5_kwarg=123)

    # Unsupported driver raises ValueError
    with pytest.raises(ValueError, match="Unsupported HDF5 driver"):
        compat_h5netcdf.File(path, "r", driver="mpio")

    # Invalid kwarg types/values raise TypeError/ValueError
    with pytest.raises(TypeError, match="rdcc_nbytes"):
        compat_h5netcdf.File(path, "r", rdcc_nbytes=True)
    with pytest.raises(ValueError, match="rdcc_nbytes"):
        compat_h5netcdf.File(path, "r", rdcc_nbytes=-1)
    with pytest.raises(TypeError, match="rdcc_nslots"):
        compat_h5netcdf.File(path, "r", rdcc_nslots="100")
    with pytest.raises(TypeError, match="rdcc_w0"):
        compat_h5netcdf.File(path, "r", rdcc_w0=True)
    with pytest.raises(ValueError, match="rdcc_w0"):
        compat_h5netcdf.File(path, "r", rdcc_w0=1.5)
    with pytest.raises(TypeError, match="locking"):
        compat_h5netcdf.File(path, "r", locking=123)
    with pytest.raises(TypeError, match="track_order"):
        compat_h5netcdf.File(path, "r", track_order="yes")
    with pytest.raises(TypeError, match="swmr"):
        compat_h5netcdf.File(path, "r", swmr="no")
    with pytest.raises(TypeError, match="libver"):
        compat_h5netcdf.File(path, "r", libver=42)
    with pytest.raises(TypeError, match="auto_complex"):
        compat_h5netcdf.File(path, "r", auto_complex="no")
    with pytest.raises(TypeError, match="backing_store"):
        compat_h5netcdf.File(path, "r", driver="core", backing_store="yes")


def test_h5netcdf_file_auto_complex_option(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "auto_complex_file.nc"
    c64 = np.array([1.0 + 2.0j, -3.5 + 0.5j, 0.0 - 4.0j], dtype=np.complex64)
    with compat_h5netcdf.File(path, "w", invalid_netcdf=True) as f:
        f.dimensions = {"x": 3}
        f.create_variable("c64", ("x",), data=c64)

    with compat_h5netcdf.File(path, "r", auto_complex=True) as f_auto:
        assert f_auto["c64"].dtype == np.dtype(np.complex64)
        np.testing.assert_array_equal(f_auto["c64"][:], c64)

    with compat_h5netcdf.File(path, "r", auto_complex=False) as f_raw:
        assert not np.issubdtype(f_raw["c64"].dtype, np.complexfloating)
        assert f_raw["c64"].dtype == np.dtype([("r", "<f4"), ("i", "<f4")])
        raw_vals = f_raw["c64"][:]
        assert not np.issubdtype(np.asarray(raw_vals).dtype, np.complexfloating)
        assert raw_vals[0]["r"] == pytest.approx(1.0)
        assert raw_vals[0]["i"] == pytest.approx(2.0)
        assert raw_vals[1]["r"] == pytest.approx(-3.5)
        assert raw_vals[1]["i"] == pytest.approx(0.5)


def test_h5netcdf_legacyapi_subclass_hierarchy_and_mixed_workflows(tmp_path: pathlib.Path) -> None:
    legacy = compat_h5netcdf.legacyapi
    assert issubclass(legacy.Dataset, compat_h5netcdf.File)
    assert issubclass(legacy.Dataset, legacy.Group)
    assert issubclass(legacy.Group, compat_h5netcdf.Group)
    assert issubclass(legacy.Variable, compat_h5netcdf.Variable)
    assert issubclass(legacy.Dimension, compat_h5netcdf.Dimension)

    path = tmp_path / "legacy_mixed.nc"
    with legacy.Dataset(
        path,
        "w",
        invalid_netcdf=True,
        decode_vlen_strings=True,
        backend="netcdf-rust",
        locking=False,
        rdcc_nbytes=524288,
        rdcc_nslots=521,
    ) as ds:
        assert isinstance(ds, compat_h5netcdf.File)
        assert isinstance(ds, legacy.Group)
        assert ds.filepath() == str(path)

        # Mix modern dimensions setter and legacy createDimension (including unlimited 0 / None)
        ds.dimensions = {"x": 4}
        t_dim = ds.createDimension("t", 0)
        assert isinstance(t_dim, legacy.Dimension)
        assert t_dim.isunlimited() is True
        assert ds.dimensions["t"].isunlimited() is True

        # Attributes via HasAttributesMixin (dot access + netCDF4 methods + modern attrs)
        ds.title = "Mixed Legacy Dataset"
        ds.setncattr("version", np.int32(2))
        assert ds.title == "Mixed Legacy Dataset"
        assert ds.getncattr("version") == np.int32(2)
        assert ds.attrs["title"] == "Mixed Legacy Dataset"
        assert set(ds.ncattrs()) >= {"title", "version"}
        ds.temp_attr = "remove"
        ds.delncattr("temp_attr")
        assert "temp_attr" not in ds.ncattrs()
        with pytest.raises(AttributeError):
            _ = ds.nonexistent_attr
        with pytest.raises(AttributeError):
            _ = ds._nonexistent_internal

        # Legacy createVariable + modern create_variable + resize_dimension + flush
        v_leg = ds.createVariable(
            "temp",
            "f4",
            ("t", "x"),
            zlib=True,
            complevel=4,
            shuffle=True,
            fletcher32=True,
            chunksizes=(1, 4),
            fill_value=np.float32(-999.0),
        )
        assert isinstance(v_leg, legacy.Variable)
        assert v_leg.parent is ds
        v_leg.units = "K"
        assert v_leg.getncattr("units") == "K"
        assert v_leg._FillValue == np.float32(-999.0)

        ds.resize_dimension("t", 2)
        v_leg[0, :] = [1.0, 2.0, 3.0, 4.0]
        v_leg[1, :] = [5.0, 6.0, 7.0, 8.0]

        v_mod = ds.create_variable("flag", ("x",), data=np.array([True, False, True, False], dtype=bool))
        assert isinstance(v_mod, legacy.Variable)
        assert v_mod.parent is ds

        # Subgroups and UDT creators
        g = ds.createGroup("child")
        assert isinstance(g, legacy.Group)
        g.note = "subgroup-note"
        enum_t = g.createEnumType(np.int8, "status_enum", {"OFF": 0, "ON": 1})
        cmp_t = g.createCompoundType(np.dtype([("a", "<i4"), ("b", "<f4")]), "pair_t")
        vl_t = g.createVLType(np.int32, "vlen_i4")
        assert enum_t is g.enumtypes["status_enum"]
        assert cmp_t is g.cmptypes["pair_t"]
        assert vl_t is g.vltypes["vlen_i4"]

        gv = g.createVariable("gval", "i4", ("x",))
        assert isinstance(gv, legacy.Variable)
        assert gv.parent is g
        gv[:] = np.arange(4, dtype=np.int32)
        gv.long_name = "child value"

        ds.flush()
        ds.sync()

    # clobber=False with mode="w" translates to exclusive creation ("w-")
    with pytest.raises(FileExistsError):
        legacy.Dataset(path, "w", clobber=False)
    with pytest.raises(FileExistsError):
        legacy.Dataset(path, "w-")
    with pytest.raises(TypeError, match="clobber"):
        legacy.Dataset(path, "w", clobber="no")  # type: ignore[arg-type]

    # Reopen and verify all returned objects are legacyapi subclasses
    with legacy.Dataset(path, "r") as ds:
        assert isinstance(ds, compat_h5netcdf.File)
        assert ds.title == "Mixed Legacy Dataset"
        assert isinstance(ds.dimensions["x"], legacy.Dimension)
        assert isinstance(ds.groups["child"], legacy.Group)
        assert isinstance(ds.variables["temp"], legacy.Variable)
        assert isinstance(ds["child"], legacy.Group)
        assert isinstance(ds["child/gval"], legacy.Variable)
        assert isinstance(ds["child/gval"].parent, legacy.Group)
        assert ds["child"].note == "subgroup-note"
        assert ds["child/gval"].long_name == "child value"
        assert ds["temp"].units == "K"
        assert ds["temp"].compression == "gzip"
        assert ds["temp"].chunks == (1, 4)
        np.testing.assert_array_equal(ds["temp"][:], np.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=np.float32))
        np.testing.assert_array_equal(ds["flag"][:], np.array([True, False, True, False], dtype=bool))
        np.testing.assert_array_equal(ds["child/gval"][:], np.arange(4, dtype=np.int32))


def test_legacyapi_endian_and_quantization_forwarding(tmp_path: pathlib.Path) -> None:
    from netcdfrust import compat

    legacy = compat_h5netcdf.legacyapi
    path = tmp_path / "legacy_endian_quantize.nc"
    values = np.linspace(0.123456, 9.876543, 8, dtype=np.float32)
    with legacy.Dataset(path, "w") as ds:
        ds.createDimension("x", 8)
        v_big = ds.createVariable("v_big", "f4", ("x",), endian="big")
        v_big[:] = values
        v_sig = ds.createVariable(
            "v_sig",
            "f4",
            ("x",),
            endian="big",
            significant_digits=3,
            quantize_mode="BitGroom",
        )
        v_sig[:] = values
        v_lsd = ds.createVariable("v_lsd", "f4", ("x",), least_significant_digit=2)
        v_lsd[:] = values
        v_nested = ds.createVariable(
            "nested/v_sub",
            "f4",
            ("x",),
            endian="big",
            significant_digits=4,
            quantize_mode="BitGroom",
        )
        v_nested[:] = values
        with pytest.raises(ValueError, match="endian"):
            ds.createVariable("v_bad", "f4", ("x",), endian="middle")

    with compat.Dataset(path, "r") as ds:
        assert ds.variables["v_big"].endian() == "big"
        np.testing.assert_array_equal(ds.variables["v_big"][:], values)

        assert ds.variables["v_sig"].endian() == "big"
        assert ds.variables["v_sig"].quantization() == (3, "BitGroom")
        assert np.allclose(ds.variables["v_sig"][:], values, rtol=1e-2)
        assert not np.array_equal(ds.variables["v_sig"][:], values)

        assert ds.variables["v_lsd"].quantization() == (2, "BitGroom")

        v_sub = ds.groups["nested"].variables["v_sub"]
        assert v_sub.endian() == "big"
        assert v_sub.quantization() == (4, "BitGroom")


def test_h5netcdf_contiguous_and_chunks_false_forwarding(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from netcdfrust import compat

    legacy = compat_h5netcdf.legacyapi
    recorded: dict[str, dict[str, object]] = {}
    orig_create = compat.Group._create_variable

    def spy_create(self, varname, datatype, dimensions=(), **kwargs):
        recorded[varname] = dict(kwargs)
        return orig_create(self, varname, datatype, dimensions, **kwargs)

    monkeypatch.setattr(compat.Group, "_create_variable", spy_create)

    path = tmp_path / "contiguous_forwarding.nc"
    with legacy.Dataset(path, "w") as ds:
        ds.createDimension("x", 8)
        ds.create_variable("vc_false", ("x",), dtype="f4", chunks=False, data=np.arange(8, dtype=np.float32))
        ds.create_variable("vc_none", ("x",), dtype="f4", chunks=None, data=np.arange(8, dtype=np.float32))
        v_leg = ds.createVariable("vc_legacy", "f4", ("x",), contiguous=True)
        v_leg[:] = np.arange(8, dtype=np.float32)

    assert recorded["vc_false"]["contiguous"] is True
    assert recorded["vc_none"]["contiguous"] is False
    assert recorded["vc_legacy"]["contiguous"] is True

    with compat.Dataset(path, "r") as ds:
        assert ds.variables["vc_false"].chunking() == "contiguous"
        assert ds.variables["vc_legacy"].chunking() == "contiguous"


def test_legacyapi_fillvalue_setattr_and_delattr_roundtrip(tmp_path: pathlib.Path) -> None:
    legacy = compat_h5netcdf.legacyapi
    path = tmp_path / "fillvalue_attrs.nc"

    with legacy.Dataset(path, "w") as ds:
        ds.createDimension("x", 4)
        v = ds.createVariable("temp", "f4", ("x",))
        v._FillValue = np.float32(-999.0)
        assert "_FillValue" not in v.__dict__
        assert v.attrs["_FillValue"] == np.float32(-999.0)
        assert v._FillValue == np.float32(-999.0)
        v[:] = np.array([1.0, 2.0, -999.0, 4.0], dtype=np.float32)

    with legacy.Dataset(path, "r") as ds:
        v = ds.variables["temp"]
        assert "_FillValue" in v.attrs
        assert v._FillValue == np.float32(-999.0)

    with legacy.Dataset(path, "r+") as ds:
        v = ds.variables["temp"]
        del v._FillValue
        assert "_FillValue" not in v.attrs
        with pytest.raises(AttributeError):
            del v._FillValue

    with legacy.Dataset(path, "r") as ds:
        assert "_FillValue" not in ds.variables["temp"].attrs
        assert not hasattr(ds.variables["temp"], "_FillValue")


def test_legacyapi_compression_opts_and_lzf_no_default_complevel(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from netcdfrust import compat

    legacy = compat_h5netcdf.legacyapi
    recorded: dict[str, dict[str, object]] = {}
    orig_create = compat.Group._create_variable

    def spy_create(self, varname, datatype, dimensions=(), **kwargs):
        recorded[varname] = dict(kwargs)
        return orig_create(self, varname, datatype, dimensions, **kwargs)

    monkeypatch.setattr(compat.Group, "_create_variable", spy_create)

    path = tmp_path / "legacy_compression.nc"
    data = np.linspace(0.0, 1.0, 16, dtype=np.float32)
    with legacy.Dataset(path, "w") as ds:
        ds.createDimension("x", 16)
        v_gzip = ds.createVariable("v_gzip", "f4", ("x",), compression="gzip", compression_opts=9)
        v_gzip[:] = data
        v_override = ds.createVariable("v_override", "f4", ("x",), zlib=True, complevel=2, compression_opts=7)
        v_override[:] = data
        v_lzf = ds.createVariable("v_lzf", "f4", ("x",), compression="lzf")
        v_lzf[:] = data
        v_none = ds.createVariable("v_none", "f4", ("x",), zlib=True, compression="none")
        v_none[:] = data
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            ds.createVariable("v_bad", "f4", ("x",), unknown_opt=1)
        with pytest.raises(compat_h5netcdf.CompatibilityError):
            ds.createVariable("v_so", "f4", ("x",), scaleoffset=2)

    assert recorded["v_gzip"]["zlib"] is True
    assert recorded["v_gzip"]["complevel"] == 9
    assert recorded["v_override"]["complevel"] == 7
    assert recorded["v_lzf"]["compression"] == "lzf"
    assert recorded["v_lzf"]["complevel"] is None
    assert recorded["v_none"]["zlib"] is False

    with legacy.Dataset(path, "r") as ds:
        assert ds["v_gzip"].compression == "gzip"
        assert ds["v_gzip"].compression_opts == 9
        assert ds["v_override"].compression_opts == 7
        assert ds["v_lzf"].compression == "lzf"
        assert ds["v_lzf"].compression_opts is None
        assert ds["v_none"].compression is None
        np.testing.assert_array_equal(ds["v_gzip"][:], data)
        np.testing.assert_array_equal(ds["v_lzf"][:], data)
        np.testing.assert_array_equal(ds["v_none"][:], data)


def test_h5netcdf_userblock_and_hdf5_kwarg_forwarding(tmp_path: pathlib.Path) -> None:
    sig = b"\x89HDF\r\n\x1a\n"
    ub_path = tmp_path / "with_userblock.nc"
    with compat_h5netcdf.File(
        ub_path,
        "w",
        userblock_size=512,
        rdcc_w0=0.25,
        locking=False,
    ) as f:
        assert f._ds._chunk_cache_preemption == 0.25
        assert f._ds._file_locking == "none"
        assert f._ds._userblock_size == 512
        f.dimensions = {"x": 4}
        f.create_variable("vals", ("x",), data=np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))

    raw = ub_path.read_bytes()
    assert raw[:8] != sig
    assert raw[512:520] == sig

    with compat_h5netcdf.File(ub_path, "r", userblock_size=512, rdcc_w0=0.5, locking="shared") as r:
        assert r._ds._chunk_cache_preemption == 0.5
        assert r._ds._file_locking == "shared"
        np.testing.assert_array_equal(r["vals"][:], np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))

    with compat_h5netcdf.File(ub_path, "r+", userblock_size=512) as rw:
        rw["vals"][0] = 9.0

    assert ub_path.read_bytes()[512:520] == sig
    with compat_h5netcdf.File(ub_path, "r") as r:
        assert float(r["vals"][0]) == 9.0

    with pytest.raises(ValueError, match="userblock_size"):
        compat_h5netcdf.File(ub_path, "r", userblock_size=0)
    with pytest.raises(ValueError, match="userblock_size"):
        compat_h5netcdf.File(ub_path, "r", userblock_size=1024)
    with pytest.raises(ValueError, match="power of 2"):
        compat_h5netcdf.File(tmp_path / "bad_ub.nc", "w", userblock_size=100)
    with pytest.raises(TypeError, match="userblock_size"):
        compat_h5netcdf.File(tmp_path / "bad_ub_bool.nc", "w", userblock_size=True)
    with pytest.raises(ValueError, match="rdcc_w0"):
        compat_h5netcdf.File(ub_path, "r", rdcc_w0=float("nan"))
    with pytest.raises(ValueError, match="locking"):
        compat_h5netcdf.File(ub_path, "r", locking="bogus")
    with pytest.raises(ValueError, match="SWMR"):
        compat_h5netcdf.File(tmp_path / "swmr_ub.nc", "w", swmr=True, userblock_size=512)
    with pytest.raises(ValueError, match="SWMR"):
        compat_h5netcdf.File(ub_path, "w", swmr=True, userblock_size=512)
    with pytest.raises(FileNotFoundError):
        compat_h5netcdf.File(tmp_path / "missing_ub.nc", "r", userblock_size=512)
    with pytest.raises(ValueError, match="SWMR"):
        compat_h5netcdf.File(tmp_path / "swmr_core.nc", "w", swmr=True, driver="core", backing_store=False)

    legacy = compat_h5netcdf.legacyapi
    ub_leg = tmp_path / "legacy_userblock.nc"
    with legacy.Dataset(ub_leg, "w", userblock_size=1024) as ds:
        ds.createDimension("x", 4)
    assert ub_leg.read_bytes()[1024:1032] == sig

    swmr_path = tmp_path / "swmr_rw.nc"
    with compat_h5netcdf.File(swmr_path, "w", swmr=True) as f:
        assert f._ds._swmr is True
        assert f._ds._file_locking == "none"
        assert f._ds._consistency_policy == "ignore"
        f.dimensions = {"t": None, "x": 2}
        v = f.create_variable("series", ("t", "x"), dtype="f4", chunks=(1, 2))
        f.resize_dimension("t", 1)
        v[0, :] = [1.0, 2.0]
    with compat_h5netcdf.File(swmr_path, "r", swmr=True) as r:
        assert r._ds._file_locking == "none"
        assert r._ds._consistency_policy == "ignore"
        np.testing.assert_array_equal(r["series"][:], np.array([[1.0, 2.0]], dtype=np.float32))


def test_xarray_vectorized_and_mfdataset_complex_decoding(tmp_path: pathlib.Path) -> None:
    from netcdfrust import compat

    xr = pytest.importorskip("xarray")

    c64_a = np.array(
        [[1.0 + 2.0j, -3.5 + 0.5j, 0.0 - 4.0j], [2.5 - 1.5j, 4.0 + 0.0j, -1.0 + 3.0j]], dtype=np.complex64
    )
    c64_b = np.array([[7.0 - 2.0j, -1.5 + 6.5j, 3.0 + 1.0j]], dtype=np.complex64)
    c128_a = c64_a.astype(np.complex128) * 1.25
    c128_b = c64_b.astype(np.complex128) * 1.25
    static_c64 = np.array([9.0 - 1.0j, -2.0 + 5.0j, 3.5 + 0.25j], dtype=np.complex64)

    paths = []
    for fname, arr64, arr128 in (("mf_c_0.nc", c64_a, c128_a), ("mf_c_1.nc", c64_b, c128_b)):
        p = tmp_path / fname
        with compat_h5netcdf.File(p, "w", invalid_netcdf=True) as f:
            f.dimensions = {"y": None, "x": 3}
            f.resize_dimension("y", arr64.shape[0])
            v64 = f.create_variable("c64", ("y", "x"), dtype=np.complex64)
            v64[:] = arr64
            v128 = f.create_variable("c128", ("y", "x"), dtype=np.complex128)
            v128[:] = arr128
            vs = f.create_variable("c_static", ("x",), dtype=np.complex64)
            vs[:] = static_c64
        paths.append(p)

    # 1. Xarray VectorizedIndexer (2-D shared-dim DataArray indexers) honors auto_complex.
    y_idx = xr.DataArray([1, 0, 1], dims=("p",))
    x_idx = xr.DataArray([2, 0, 1], dims=("p",))
    empty_idx = xr.DataArray(np.array([], dtype=np.int64), dims=("p",))

    for auto_c in (None, True):
        open_kw = {} if auto_c is None else {"auto_complex": auto_c}
        with xr.open_dataset(paths[0], engine="netcdf-rust", **open_kw) as ds:
            sel64 = ds["c64"].isel(y=y_idx, x=x_idx)
            assert sel64.dtype == np.dtype(np.complex64)
            np.testing.assert_array_equal(sel64.values, c64_a[[1, 0, 1], [2, 0, 1]])

            sel128 = ds["c128"].isel(y=y_idx, x=x_idx)
            assert sel128.dtype == np.dtype(np.complex128)
            np.testing.assert_array_equal(sel128.values, c128_a[[1, 0, 1], [2, 0, 1]])

            empty64 = ds["c64"].isel(y=empty_idx, x=empty_idx)
            assert empty64.dtype == np.dtype(np.complex64)
            assert empty64.shape == (0,)

    with xr.open_dataset(paths[0], engine="netcdf-rust", auto_complex=False) as ds_raw:
        raw_vec = ds_raw["c64"].isel(y=y_idx, x=x_idx).values
        assert raw_vec.dtype == np.dtype(object)
        assert isinstance(raw_vec[0], dict)
        assert raw_vec[0]["r"] == pytest.approx(float(c64_a[1, 2].real))
        assert raw_vec[0]["i"] == pytest.approx(float(c64_a[1, 2].imag))

    # 2. compat.MFDataset honors decode_complex=True (default) vs decode_complex=False,
    # including .dtype metadata parity before indexing.
    expected_c64 = np.concatenate([c64_a, c64_b], axis=0)
    expected_c128 = np.concatenate([c128_a, c128_b], axis=0)
    with compat.MFDataset(paths, aggdim="y") as mf:
        assert mf.variables["c64"].dtype == np.dtype(np.complex64)
        assert mf.variables["c128"].dtype == np.dtype(np.complex128)
        assert mf.variables["c_static"].dtype == np.dtype(np.complex64)

        got64 = mf.variables["c64"][:]
        assert got64.dtype == np.dtype(np.complex64)
        np.testing.assert_array_equal(got64, expected_c64)

        got128 = mf.variables["c128"][1:3, ::2]
        assert got128.dtype == np.dtype(np.complex128)
        np.testing.assert_array_equal(got128, expected_c128[1:3, ::2])

        # Drop concat axis (single-index slice) and zero-length concat slice
        got_drop = mf.variables["c64"][2]
        assert got_drop.dtype == np.dtype(np.complex64)
        np.testing.assert_array_equal(got_drop, expected_c64[2])

        got_empty = mf.variables["c64"][0:0]
        assert got_empty.dtype == np.dtype(np.complex64)
        assert got_empty.shape == (0, 3)

        got_static = mf.variables["c_static"][:]
        assert got_static.dtype == np.dtype(np.complex64)
        np.testing.assert_array_equal(got_static, static_c64)

    with compat.MFDataset(paths, aggdim="y", decode_complex=False) as mf_raw:
        assert mf_raw.variables["c64"].dtype == np.dtype(object)
        assert mf_raw.variables["c_static"].dtype == np.dtype(object)

        raw_concat = mf_raw.variables["c64"][:]
        assert raw_concat.dtype == np.dtype(object)
        assert isinstance(raw_concat[2, 1], dict)
        assert raw_concat[2, 1]["r"] == pytest.approx(float(expected_c64[2, 1].real))
        assert raw_concat[2, 1]["i"] == pytest.approx(float(expected_c64[2, 1].imag))

        raw_static = mf_raw.variables["c_static"][:]
        assert raw_static.dtype == np.dtype(object)
        assert isinstance(raw_static[0], dict)
        assert raw_static[0]["r"] == pytest.approx(float(static_c64[0].real))
        assert raw_static[0]["i"] == pytest.approx(float(static_c64[0].imag))

    # 3. netcdfrust.open_mfdataset exposes complex64/complex128 BackendArray.dtype and preserves across pickle.
    with netcdfrust.open_mfdataset(
        paths,
        concat_dim="y",
        combine="nested",
        data_vars="minimal",
    ) as ds_mf:
        assert ds_mf["c64"].dtype == np.dtype(np.complex64)
        assert ds_mf["c128"].dtype == np.dtype(np.complex128)
        assert ds_mf["c_static"].dtype == np.dtype(np.complex64)
        np.testing.assert_array_equal(ds_mf["c64"].values, expected_c64)
        np.testing.assert_array_equal(ds_mf["c128"].values, expected_c128)
        np.testing.assert_array_equal(ds_mf["c_static"].values, static_c64)

        restored_arr = pickle.loads(pickle.dumps(ds_mf["c64"]._variable._data.array))
        assert restored_arr.dtype == np.dtype(np.complex64)
        np.testing.assert_array_equal(
            restored_arr[xr.core.indexing.BasicIndexer((slice(None),) * restored_arr.ndim)],
            expected_c64,
        )
        restored_static = pickle.loads(pickle.dumps(ds_mf["c_static"]._variable._data.array))
        assert restored_static.dtype == np.dtype(np.complex64)
        np.testing.assert_array_equal(
            restored_static[xr.core.indexing.BasicIndexer((slice(None),) * restored_static.ndim)],
            static_c64,
        )

    # Default data_vars="all" fallback path also preserves complex64/complex128 dtypes.
    with netcdfrust.open_mfdataset(paths, concat_dim="y", combine="nested") as ds_mf_all:
        assert ds_mf_all["c64"].dtype == np.dtype(np.complex64)
        assert ds_mf_all["c_static"].dtype == np.dtype(np.complex64)
        np.testing.assert_array_equal(ds_mf_all["c64"].values, expected_c64)
        np.testing.assert_array_equal(ds_mf_all["c_static"].values, np.broadcast_to(static_c64, (3, 3)))

    with netcdfrust.open_mfdataset(
        paths,
        concat_dim="y",
        combine="nested",
        data_vars="minimal",
        auto_complex=False,
    ) as ds_mf_raw:
        assert ds_mf_raw["c64"].dtype == np.dtype(object)
        assert isinstance(ds_mf_raw["c64"].values[0, 0], dict)
        restored_raw = pickle.loads(pickle.dumps(ds_mf_raw["c64"]._variable._data.array))
        assert restored_raw.dtype == np.dtype(object)
        raw_restored_vals = restored_raw[xr.core.indexing.BasicIndexer((slice(None),) * restored_raw.ndim)]
        assert isinstance(raw_restored_vals[0, 0], dict)


def test_legacyapi_variable_chunking_dtype_and_scalar_writes(tmp_path: pathlib.Path) -> None:
    legacy = compat_h5netcdf.legacyapi
    path = tmp_path / "legacy_variable_compat.nc"

    with legacy.Dataset(path, "w", invalid_netcdf=True) as ds:
        ds.createDimension("x", 4)

        # chunking(): contiguous, chunked, and 0-D
        v_contig = ds.createVariable("v_contig", "f4", ("x",), contiguous=True)
        v_chunked = ds.createVariable("v_chunked", "f4", ("x",), chunksizes=(2,))
        v_scalar = ds.createVariable("v_scalar", "i4", ())

        assert v_contig.chunking() == "contiguous"
        assert v_chunked.chunking() == (2,)
        assert v_scalar.chunking() == "contiguous"

        v_contig[:] = np.arange(4, dtype=np.float32)
        v_chunked[:] = np.arange(4, dtype=np.float32) * 2.0

        # dtype: Python str for vlen strings vs numpy dtypes for numeric / fixed-length / UDTs
        v_vlen = ds.createVariable("v_vlen", str, ("x",))
        v_vlen_scalar = ds.createVariable("v_vlen_scalar", str, ())
        v_fixed = ds.createVariable("v_fixed", "S1", ("x",))
        v_bool = ds.createVariable("v_bool", np.bool_, ())
        v_cplx = ds.createVariable("v_cplx", np.complex64, ())

        assert v_vlen.dtype is str
        assert v_vlen_scalar.dtype is str
        assert v_contig.dtype == np.dtype(np.float32)
        assert v_scalar.dtype == np.dtype(np.int32)
        assert v_fixed.dtype == np.dtype("S1")
        assert v_bool.dtype == np.dtype(np.bool_)
        assert v_cplx.dtype == np.dtype(np.complex64)

        # repr / HTML repr continue working when dtype returns Python str
        assert "v_vlen" in repr(v_vlen)
        assert "v_vlen" in v_vlen._repr_html_()

        # HasAttributesMixin remains intact
        v_scalar.units = "1"
        assert v_scalar.units == "1"
        assert v_scalar.getncattr("units") == "1"

        v_vlen[:] = ["alpha", "beta", "gamma", "delta"]
        v_fixed[:] = np.array([b"a", b"b", b"c", b"d"], dtype="S1")

        # 0-D scalar writes via [:], [()], [...], [(...,)], and [(slice(None),)]
        v_scalar[:] = 10
        assert int(v_scalar[()]) == 10
        v_scalar[()] = 20
        assert int(v_scalar[()]) == 20
        v_scalar[...] = 30
        assert int(v_scalar[()]) == 30
        v_scalar[(...,)] = 40
        assert int(v_scalar[()]) == 40
        v_scalar[(slice(None),)] = 42
        assert int(v_scalar[()]) == 42

        # 0-D scalar writes preserve vlen string, bool, and complex conversions
        v_vlen_scalar[:] = b"hello"
        v_bool[:] = True
        v_cplx[:] = np.complex64(1.5 - 2.5j)

        # Invalid 0-D keys raise IndexError
        for bad_key in (
            0,
            np.int64(0),
            (0,),
            (np.int32(0),),
            slice(0, 1),
            np.array([0]),
            (slice(None), slice(None)),
        ):
            with pytest.raises(IndexError):
                v_scalar[bad_key] = 99

    # Reopen via legacyapi and verify persisted values, chunking(), and dtype
    with legacy.Dataset(path, "r") as ds:
        assert ds["v_contig"].chunking() == "contiguous"
        assert ds["v_chunked"].chunking() == (2,)
        assert ds["v_scalar"].chunking() == "contiguous"

        assert ds["v_vlen"].dtype is str
        assert ds["v_vlen_scalar"].dtype is str
        assert ds["v_contig"].dtype == np.dtype(np.float32)
        assert ds["v_scalar"].dtype == np.dtype(np.int32)
        assert ds["v_fixed"].dtype == np.dtype("S1")
        assert ds["v_bool"].dtype == np.dtype(np.bool_)
        assert ds["v_cplx"].dtype == np.dtype(np.complex64)

        assert int(ds["v_scalar"][()]) == 42
        assert ds["v_vlen_scalar"][()] == "hello"
        assert bool(ds["v_bool"][()]) is True
        assert complex(ds["v_cplx"][()]) == pytest.approx(1.5 - 2.5j)
        assert list(ds["v_vlen"][:]) == ["alpha", "beta", "gamma", "delta"]

    # In-place r+ 0-D scalar write via [:] and invalid key rejection
    with legacy.Dataset(path, "r+") as ds:
        ds["v_scalar"][:] = 77
        with pytest.raises(IndexError):
            ds["v_scalar"][0] = 88

    with legacy.Dataset(path, "r") as ds:
        assert int(ds["v_scalar"][()]) == 77

    # Modern compat_h5netcdf.Variable.dtype remains a numpy dtype (not Python str)
    with compat_h5netcdf.File(path, "r") as f:
        assert isinstance(f["v_vlen"].dtype, np.dtype)
        assert f["v_vlen"].dtype is not str
        assert isinstance(f["v_vlen_scalar"].dtype, np.dtype)
        assert f["v_vlen_scalar"].dtype is not str
        assert not hasattr(f["v_chunked"], "chunking")
