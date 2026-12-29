"""Tests and parity checks for ``netcdfrust.compat.h5py``."""

from __future__ import annotations

import io
import pathlib
import shutil
import subprocess
import sys
import threading

import numpy as np
import pytest

import netcdfrust
from netcdfrust import ResourceLimitError, SecurityLimits
from netcdfrust.compat import h5py

try:
    import h5py as ref_h5py  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional reference runtime
    ref_h5py = None

netCDF4 = pytest.importorskip("netCDF4")


def test_lazy_h5py_submodule_import() -> None:
    code_root = (
        "import sys\n"
        "import netcdfrust, netcdfrust.cli\n"
        "assert 'netcdfrust.compat_h5py' not in sys.modules\n"
        "assert 'numpy' not in sys.modules\n"
    )
    res_root = subprocess.run(
        [sys.executable, "-B", "-c", code_root], capture_output=True, text=True, check=False
    )
    assert res_root.returncode == 0, res_root.stderr

    code_compat = (
        "import sys\n"
        "import netcdfrust.compat\n"
        "assert 'netcdfrust.compat_h5py' not in sys.modules\n"
        "from netcdfrust.compat import h5py\n"
        "assert hasattr(h5py, 'File')\n"
        "assert 'netcdfrust.compat_h5py' in sys.modules\n"
    )
    res_compat = subprocess.run(
        [sys.executable, "-B", "-c", code_compat], capture_output=True, text=True, check=False
    )
    assert res_compat.returncode == 0, res_compat.stderr


def test_h5py_file_groups_datasets_attrs_and_traversal(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "sat_l1.h5"
    lat = np.linspace(-45.0, 45.0, 12, dtype=np.float32).reshape(3, 4)
    flags = np.array([[True, False, True, False], [False, True, False, True]], dtype=bool)
    cplx = np.array([1.0 + 2.0j, -3.5 + 0.25j], dtype=np.complex64)
    ct_dt = np.dtype([("id", "<i4"), ("temp", "<f8")])
    records = np.array([(1, 290.5), (2, 295.25), (3, 300.0)], dtype=ct_dt)
    labels = np.array(["alpha", "beta", "gamma"], dtype=object)

    with h5py.File(path, "w") as f:
        assert bool(f) is True
        f.attrs["title"] = "L1 Swath"
        f.attrs["version"] = np.int32(2)
        f.attrs["coeffs"] = np.array([0.5, 1.5], dtype=np.float64)

        geo = f.create_group("geolocation")
        geo.attrs["crs"] = "EPSG:4326"
        d_lat = geo.create_dataset(
            "latitude",
            data=lat,
            chunks=(2, 2),
            compression="gzip",
            compression_opts=4,
            shuffle=True,
            fletcher32=True,
            fillvalue=np.float32(-999.0),
        )
        d_lat.attrs["units"] = "degrees_north"

        deep = f.require_group("/geolocation/nested")
        deep.create_dataset("flags", data=flags)
        deep.create_dataset("cplx", data=cplx)
        deep.create_dataset("records", data=records)
        deep.create_dataset("labels", data=labels, dtype=h5py.string_dtype("utf-8"))
        f.create_dataset("scalar", data=np.float64(42.5))

        # Staged reads before close work accurately.
        np.testing.assert_array_equal(f["/geolocation/latitude"][:], lat)
        assert f["scalar"][()] == 42.5

    assert bool(f) is False
    assert h5py.is_hdf5(path) is True

    with pytest.raises(FileExistsError):
        h5py.File(path, "w-")

    with h5py.File(path, "r") as r:
        assert r.attrs["title"] == "L1 Swath"
        assert int(r.attrs["version"]) == 2
        np.testing.assert_allclose(r.attrs["coeffs"], np.array([0.5, 1.5]))
        assert "/geolocation/latitude" in r
        assert "geolocation" in r
        assert set(r.keys()) == {"geolocation", "scalar"}
        assert r["/geolocation"].parent is r
        assert r.parent is r

        d = r["/geolocation/latitude"]
        assert d.shape == (3, 4)
        assert d.ndim == 2
        assert d.size == 12
        assert d.dtype == np.dtype(np.float32)
        assert d.chunks == (2, 2)
        assert d.compression == "gzip"
        assert d.compression_opts == 4
        assert d.shuffle is True
        assert d.fletcher32 is True
        assert float(d.fillvalue) == -999.0

        # Slicing modes: full, step, negative step, fancy, boolean mask, 0-D.
        np.testing.assert_array_equal(d[...], lat)
        np.testing.assert_array_equal(d[()], lat)
        np.testing.assert_array_equal(d[0:3:2, ::-2], lat[0:3:2, ::-2])
        np.testing.assert_array_equal(d[[0, 2], 1:3], lat[[0, 2], 1:3])
        np.testing.assert_array_equal(d[np.array([True, False, True]), :], lat[[0, 2], :])
        np.testing.assert_array_equal(d[lat > 0.0], lat[lat > 0.0])
        assert len(d) == 3

        assert r["scalar"][()] == 42.5
        assert isinstance(r["scalar"][...], np.ndarray)
        assert r["scalar"][...].shape == ()
        with pytest.raises(TypeError):
            _ = len(r["scalar"])

        # Extended dtypes round-trip cleanly.
        np.testing.assert_array_equal(r["/geolocation/nested/flags"][:], flags)
        assert r["/geolocation/nested/flags"].dtype == np.dtype(bool)
        np.testing.assert_array_equal(r["/geolocation/nested/cplx"][:], cplx)
        got_rec = r["/geolocation/nested/records"][:]
        assert got_rec.dtype.names == ("id", "temp")
        np.testing.assert_array_equal(got_rec["id"], records["id"])
        np.testing.assert_array_equal(got_rec["temp"], records["temp"])
        assert list(r["/geolocation/nested/labels"].asstr()[:]) == ["alpha", "beta", "gamma"]

        # Direct buffer read & astype view.
        buf = np.empty((2, 2), dtype=np.float32)
        d.read_direct(buf, source_sel=np.s_[0:2, 0:2])
        np.testing.assert_array_equal(buf, lat[0:2, 0:2])
        np.testing.assert_array_equal(d.astype(np.float64)[0, :], lat[0, :].astype(np.float64))

        # Traversal with visit and visititems (full and early stop).
        visited_names: list[str] = []
        r.visit(visited_names.append)
        assert "geolocation" in visited_names
        assert "geolocation/latitude" in visited_names
        assert "geolocation/nested/flags" in visited_names

        items_seen: dict[str, object] = {}
        r.visititems(lambda k, obj: items_seen.__setitem__(k, obj) and None)
        assert isinstance(items_seen["geolocation"], h5py.Group)
        assert isinstance(items_seen["geolocation/latitude"], h5py.Dataset)

        stopped = r.visit(lambda k: k if k.endswith("latitude") else None)
        assert stopped == "geolocation/latitude"

        with pytest.raises(KeyError):
            _ = r["missing_path"]
        with pytest.raises(KeyError):
            _ = r.attrs["missing_attr"]
        with pytest.raises(OSError):
            r.attrs["bad"] = 1
        with pytest.raises(OSError):
            r.create_group("ro_grp")

    with pytest.raises(ValueError, match="closed"):
        _ = r["scalar"]


def test_h5py_incremental_writes_resize_and_in_memory_streams(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "incremental.h5"
    with h5py.File(path, "w") as f:
        d = f.create_dataset(
            "stream",
            shape=(2, 3),
            maxshape=(None, 3),
            chunks=(2, 3),
            dtype="f4",
            fillvalue=np.float32(-1.0),
        )
        d[0:2, :] = np.arange(6, dtype=np.float32).reshape(2, 3)
        f.flush()

        # Incremental resize + write after flush via Nc4Editor.
        d.resize((4, 3))
        d[2:4, :] = np.arange(10, 16, dtype=np.float32).reshape(2, 3)

    with h5py.File(path, "a") as fa:
        fa["stream"][1, 1] = np.float32(99.0)
        fa.attrs["updated"] = "yes"
        fa.create_dataset(
            "extra", data=np.array([7, 8, 9], dtype=np.int32), compression="zstd", compression_opts=3
        )
        fa["extra"].attrs["note"] = "appended"

    expected = np.array(
        [[0, 1, 2], [3, 99, 5], [10, 11, 12], [13, 14, 15]],
        dtype=np.float32,
    )
    with h5py.File(path, "r") as r:
        assert r["stream"].shape == (4, 3)
        assert r["stream"].maxshape == (None, 3)
        np.testing.assert_array_equal(r["stream"][:], expected)
        np.testing.assert_array_equal(r["extra"][:], np.array([7, 8, 9], dtype=np.int32))
        assert r.attrs["updated"] == "yes"
        assert r["extra"].attrs["note"] == "appended"

    # BytesIO / raw bytes read + core driver write.
    raw = path.read_bytes()
    with h5py.File(io.BytesIO(raw), "r") as bio_f:
        np.testing.assert_array_equal(bio_f["stream"][:], expected)
    with h5py.File("", "w", driver="core") as mem_f:
        mem_f.create_dataset("x", data=np.array([1, 2, 3], dtype=np.int64))
        mem_f.flush()
        assert mem_f._memory_bytes is not None
        with h5py.File(mem_f._memory_bytes, "r") as mem_r:
            np.testing.assert_array_equal(mem_r["x"][:], np.array([1, 2, 3], dtype=np.int64))


def test_h5py_security_limits_and_vlen_enum_codecs(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "udt_and_limits.h5"
    with h5py.File(path, "w") as f:
        g1 = f.create_group("g1")
        g2 = g1.create_group("g2")
        g2.create_dataset(
            "arr",
            data=np.arange(64, dtype=np.float64).reshape(8, 8),
            chunks=(4, 4),
            compression="blosc_zstd",
            compression_opts=2,
        )
        vt = h5py.vlen_dtype(np.int32)
        vd = f.create_dataset("ragged", shape=(3,), dtype=vt)
        vd[0] = np.array([1, 2], dtype=np.int32)
        vd[1] = np.array([], dtype=np.int32)
        vd[2] = np.array([3, 4, 5], dtype=np.int32)

        et = h5py.enum_dtype({"LOW": 0, "HIGH": 1}, basetype=np.int16)
        f.create_dataset("level", data=np.array([0, 1, 0], dtype=np.int16), dtype=et)

    with h5py.File(path, "r") as r:
        np.testing.assert_array_equal(
            r["/g1/g2/arr"][:],
            np.arange(64, dtype=np.float64).reshape(8, 8),
        )
        np.testing.assert_array_equal(r["ragged"][0], np.array([1, 2], dtype=np.int32))
        assert len(r["ragged"][1]) == 0
        np.testing.assert_array_equal(r["ragged"][2], np.array([3, 4, 5], dtype=np.int32))
        np.testing.assert_array_equal(r["level"][:], np.array([0, 1, 0], dtype=np.int16))

    with pytest.raises(ResourceLimitError):
        h5py.File(path, "r", security=SecurityLimits(max_groups=1))
    with pytest.raises(ResourceLimitError):
        with h5py.File(path, "r", security=SecurityLimits(max_chunk_bytes=8)) as lim_f:
            _ = lim_f["/g1/g2/arr"][:]


def test_h5py_concurrent_and_free_threaded_reads(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "concurrent.h5"
    arr = np.arange(8 * 6, dtype=np.float32).reshape(8, 6)
    with h5py.File(path, "w") as f:
        f.attrs["tag"] = "concurrent"
        grp = f.create_group("obs")
        d = grp.create_dataset("temp", data=arr, chunks=(4, 3), compression="gzip", compression_opts=2)
        d.attrs["units"] = "K"

    with h5py.File(path, "r") as shared:
        errors: list[BaseException] = []
        barrier = threading.Barrier(8)

        def worker(tid: int) -> None:
            try:
                barrier.wait()
                for step in range(10):
                    mode = (tid + step) % 4
                    if mode == 0:
                        np.testing.assert_array_equal(shared["/obs/temp"][:], arr)
                    elif mode == 1:
                        np.testing.assert_array_equal(shared["obs"]["temp"][1:7:2, ::-2], arr[1:7:2, ::-2])
                    elif mode == 2:
                        assert shared.attrs["tag"] == "concurrent"
                        assert shared["/obs/temp"].attrs["units"] == "K"
                    else:
                        names: list[str] = []
                        shared.visititems(lambda k, _v: names.append(k) and None)
                        assert "obs/temp" in names
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors, f"concurrent h5py read errors: {errors!r}"


def test_h5py_upstream_parity_when_installed(tmp_path: pathlib.Path) -> None:
    if ref_h5py is None:
        pytest.skip("upstream h5py is not installed in this environment")

    ref_path = tmp_path / "upstream.h5"
    arr = np.arange(24, dtype=np.float32).reshape(4, 6)
    ct_dt = np.dtype([("id", "<i4"), ("val", "<f8")])
    recs = np.array([(i, float(i) * 1.5) for i in range(4)], dtype=ct_dt)
    with ref_h5py.File(ref_path, "w") as rf:
        rf.attrs["origin"] = "upstream_h5py"
        g = rf.create_group("l1b")
        d = g.create_dataset(
            "rad", data=arr, chunks=(2, 3), compression="gzip", compression_opts=3, shuffle=True
        )
        d.attrs["scale"] = np.float64(0.25)
        g.create_dataset("meta", data=recs)
        g.create_dataset("flags", data=np.array([True, False, True, False], dtype=bool))
        g.create_dataset(
            "names", data=np.array(["a", "b"], dtype=object), dtype=ref_h5py.string_dtype("utf-8")
        )

    # Read upstream-authored file (no NetCDF dimension scales!) with compat.h5py.
    with h5py.File(ref_path, "r") as cf, ref_h5py.File(ref_path, "r") as rf:
        assert cf.attrs["origin"] == "upstream_h5py"
        assert set(cf["l1b"].keys()) == set(rf["l1b"].keys())
        np.testing.assert_array_equal(cf["/l1b/rad"][:], rf["/l1b/rad"][:])
        np.testing.assert_array_equal(cf["/l1b/rad"][1:4:2, [0, 3, 5]], arr[1:4:2, [0, 3, 5]])
        assert cf["/l1b/rad"].chunks == rf["/l1b/rad"].chunks
        assert cf["/l1b/rad"].compression == rf["/l1b/rad"].compression
        np.testing.assert_array_equal(cf["/l1b/flags"][:], rf["/l1b/flags"][:])
        np.testing.assert_array_equal(cf["/l1b/meta"][:]["id"], rf["/l1b/meta"][:]["id"])
        assert list(cf["/l1b/names"].asstr()[:]) == list(rf["/l1b/names"].asstr()[:])


def test_h5py_rplus_resize_validation_and_unlimited_append(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "resize_rplus.h5"
    init = np.arange(6, dtype=np.int32).reshape(2, 3)

    with h5py.File(path, "w") as f:
        f.create_dataset("series", data=init, maxshape=(None, 3), chunks=(2, 3))

    with h5py.File(path, "r+") as f:
        dset = f["series"]
        # Exceeding maxshape on any axis must reject before mutating disk state.
        with pytest.raises(ValueError, match="exceeds maxshape"):
            dset.resize((5, 4))
        assert dset.shape == (2, 3)

        dset.resize((4, 3))
        assert dset.shape == (4, 3)
        mid = np.arange(100, 106, dtype=np.int32).reshape(2, 3)
        dset[2:4, :] = mid

        # Direct unlimited-axis slice extension updates Dataset.shape.
        tail = np.arange(200, 206, dtype=np.int32).reshape(2, 3)
        dset[4:6, :] = tail
        assert dset.shape == (6, 3)

    with h5py.File(path, "r") as f:
        got = f["series"][:]
        assert got.shape == (6, 3)
        np.testing.assert_array_equal(got[0:2, :], init)
        np.testing.assert_array_equal(got[2:4, :], mid)
        np.testing.assert_array_equal(got[4:6, :], tail)


def test_h5py_rplus_concurrent_reads_and_udt_creation(tmp_path: pathlib.Path) -> None:
    from netcdfrust.compat import CompoundType, EnumType, VLType

    path = tmp_path / "rplus_concurrent_udt.h5"
    base_arr = np.arange(24, dtype=np.float64).reshape(6, 4)

    with h5py.File(path, "w") as f:
        f.create_dataset("grid", data=base_arr, chunks=(3, 4))
        ct_dt = np.dtype([("id", "<i4"), ("val", "<f8")])
        f.create_dataset("records", data=np.array([(1, 1.5), (2, 2.5)], dtype=ct_dt))
        f.create_dataset("cplx", data=np.array([1.0 + 2.0j, -3.0 + 0.5j], dtype=np.complex64))
        f.create_dataset("flags", data=np.array([True, False, True], dtype=bool))

    with h5py.File(path, "r+") as f:
        # Exercise direct read_slice fast paths on primitive and object/UDT datasets.
        np.testing.assert_array_equal(f["grid"][1:5:2, 1:4], base_arr[1:5:2, 1:4])
        np.testing.assert_array_equal(f["records"][0:2]["id"], np.array([1, 2], dtype=np.int32))
        np.testing.assert_array_equal(f["cplx"][:2], np.array([1.0 + 2.0j, -3.0 + 0.5j], dtype=np.complex64))
        np.testing.assert_array_equal(f["flags"][1:3], np.array([False, True], dtype=bool))

        # Concurrent multi-threaded reads sharing a single r+ File handle stay safe.
        errors: list[BaseException] = []
        barrier = threading.Barrier(6)

        def reader(tid: int) -> None:
            try:
                barrier.wait()
                for _ in range(8):
                    np.testing.assert_array_equal(f["grid"][:], base_arr)
                    assert f["flags"].shape == (3,)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=reader, args=(i,)) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors, f"concurrent r+ read errors: {errors!r}"

        # Create CompoundType / EnumType / VLType datasets with initial data on r+ editor.
        ct_dt = np.dtype([("code", "<i4"), ("weight", "<f4")])
        ct = CompoundType(f, ct_dt, "item_t")
        ct_data = np.array([(7, 0.25), (9, 0.75)], dtype=ct_dt)
        f.create_dataset("udt_compound", data=ct_data, dtype=ct)

        et = EnumType(f, "i4", "status_t", {"IDLE": 0, "ACTIVE": 1})
        et_data = np.array([0, 1, 1], dtype=np.int32)
        f.create_dataset("udt_enum", data=et_data, dtype=et)

        vt = VLType(f, "i4", "vec_t")
        vt_data = np.array([np.array([10, 20], dtype=np.int32), np.array([30], dtype=np.int32)], dtype=object)
        f.create_dataset("udt_vlen", shape=(2,), data=vt_data, dtype=vt)

    with h5py.File(path, "r") as f:
        np.testing.assert_array_equal(f["udt_compound"][:]["code"], np.array([7, 9], dtype=np.int32))
        np.testing.assert_array_equal(f["udt_enum"][:], np.array([0, 1, 1], dtype=np.int32))
        got_vlen = f["udt_vlen"][:]
        np.testing.assert_array_equal(got_vlen[0], np.array([10, 20], dtype=np.int32))
        np.testing.assert_array_equal(got_vlen[1], np.array([30], dtype=np.int32))


def test_h5py_vlen_sequences_rmw_strings_enum_and_bytesio(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "vlen_strings_enum.h5"
    with h5py.File(path, "w") as f:
        # Equal-length 1-D sequences with explicit shape=(2,) pack cleanly as vlen items.
        f.create_dataset(
            "eq_vlen",
            shape=(2,),
            dtype=h5py.vlen_dtype(np.int32),
            data=[[1, 2], [3, 4]],
        )
        # Non-boolean 2-member enums must remain integer, never reclassified as bool.
        f.create_dataset(
            "binary_state",
            data=np.array([0, 1, 0], dtype=np.int32),
            dtype=h5py.enum_dtype({"NO": 0, "YES": 1}, basetype=np.int32),
        )
        f.create_dataset(
            "wide_bool_label",
            data=np.array([0, 1], dtype=np.int32),
            dtype=h5py.enum_dtype({"FALSE": 0, "TRUE": 1}, basetype=np.int32),
        )
        f.create_dataset(
            "labels",
            data=np.array(["a", "b", "c"], dtype=object),
            dtype=h5py.string_dtype("utf-8"),
        )

    with h5py.File(path, "r+") as f:
        # RMW update writing much longer strings into a strided slice must not truncate to <U1.
        f["labels"][::2] = ["long_alpha_label", "long_gamma_label"]
        # RMW update via boolean mask on equal-length vlen dataset.
        f["eq_vlen"][np.array([False, True])] = [[9, 10, 11]]

    with h5py.File(path, "r") as f:
        assert np.issubdtype(f["binary_state"].dtype, np.integer)
        assert f["binary_state"].dtype != np.dtype(bool)
        assert np.issubdtype(f["wide_bool_label"].dtype, np.integer)
        assert f["wide_bool_label"].dtype != np.dtype(bool)
        assert list(f["labels"].asstr()[:]) == ["long_alpha_label", "b", "long_gamma_label"]
        np.testing.assert_array_equal(f["eq_vlen"][0], np.array([1, 2], dtype=np.int32))
        np.testing.assert_array_equal(f["eq_vlen"][1], np.array([9, 10, 11], dtype=np.int32))

    # Binary stream write works cleanly even with default driver=None.
    bio = io.BytesIO()
    with h5py.File(bio, "w") as bf:
        bf.create_dataset("vals", data=np.array([1.5, 2.5], dtype=np.float32))
        bf.attrs["source"] = "stream"
    bio.seek(0)
    with h5py.File(bio, "r") as bf:
        assert bf.attrs["source"] == "stream"
        np.testing.assert_array_equal(bf["vals"][:], np.array([1.5, 2.5], dtype=np.float32))

    assert h5py.is_hdf5(path)
    assert h5py.is_hdf5(path, max_userblock_bytes=0)
    with pytest.raises(ValueError, match="max_userblock_bytes"):
        h5py.is_hdf5(path, max_userblock_bytes=-1)

    # Zero-initialized CompoundType staged dataset resize works cleanly with fillvalue=None.
    from netcdfrust.compat import CompoundType

    udt_path = tmp_path / "udt_staged_resize.h5"
    ct_dt = np.dtype([("code", "<i4"), ("val", "<f4")])
    with h5py.File(udt_path, "w") as uf:
        ct = CompoundType(uf, ct_dt, "pair_t")
        ud = uf.create_dataset("pairs", shape=(1,), maxshape=(None,), dtype=ct, chunks=(2,))
        ud.resize((3,))
        ud[2] = np.array((42, 3.5), dtype=ct_dt)
    with h5py.File(udt_path, "r") as uf:
        got = uf["pairs"][:]
        assert got.shape == (3,)
        assert int(got["code"][2]) == 42


def test_h5py_compound_coercion_0d_bounds_unwritten_reads_and_compression_opts(
    tmp_path: pathlib.Path,
) -> None:
    # 1. Pre-flush compression / compression_opts parity with post-flush across codecs.
    comp_path = tmp_path / "comp_opts.h5"
    with h5py.File(comp_path, "w") as f:
        dz = f.create_dataset(
            "z", shape=(4,), dtype="f4", chunks=(2,), compression="zstd", compression_opts=3
        )
        db = f.create_dataset(
            "b", shape=(4,), dtype="f4", chunks=(2,), compression="bzip2", compression_opts=5
        )
        dz_def = f.create_dataset("z_def", shape=(4,), dtype="f4", chunks=(2,), compression="zstd")
        db_def = f.create_dataset("b_def", shape=(4,), dtype="f4", chunks=(2,), compression="bzip2")
        dsz = f.create_dataset("sz", shape=(16,), dtype="f4", chunks=(16,), compression="szip", shuffle=False)
        dbl = f.create_dataset(
            "bl", shape=(4,), dtype="f4", chunks=(2,), compression="blosc_zstd", compression_opts=4
        )
        dbl2 = f.create_dataset(
            "bl2", shape=(4,), dtype="f4", chunks=(2,), compression="blosc2_zstd", compression_opts=2
        )
        pre_meta = {
            name: (ds.compression, ds.compression_opts)
            for name, ds in (
                ("z", dz),
                ("b", db),
                ("z_def", dz_def),
                ("b_def", db_def),
                ("sz", dsz),
                ("bl", dbl),
                ("bl2", dbl2),
            )
        }
        assert pre_meta["z"] == ("zstd", 3) and isinstance(pre_meta["z"][1], int)
        assert pre_meta["b"] == ("bzip2", 5) and isinstance(pre_meta["b"][1], int)
        assert pre_meta["z_def"] == ("zstd", 5) and isinstance(pre_meta["z_def"][1], int)
        assert pre_meta["b_def"] == ("bzip2", 5) and isinstance(pre_meta["b_def"][1], int)
        assert pre_meta["sz"] == ("szip", (40, 16, 32, 16))
        assert pre_meta["bl"][0] == "blosc"
        assert pre_meta["bl2"][0] == "blosc2"
        f.flush()
    with h5py.File(comp_path, "r") as f:
        for name, pre_val in pre_meta.items():
            assert (f[name].compression, f[name].compression_opts) == pre_val
        assert isinstance(f["z"].compression_opts, int)
        assert isinstance(f["z_def"].compression_opts, int)
        assert isinstance(f["b_def"].compression_opts, int)

    # 2. Reading unwritten newly-created datasets in w/x/a modes returns fill/zero data.
    for mode, fname in (("w", "unwritten_w.h5"), ("x", "unwritten_x.h5"), ("a", "unwritten_a.h5")):
        upath = tmp_path / fname
        with h5py.File(upath, mode) as f:
            df = f.create_dataset("f", shape=(4,), dtype="f4", fillvalue=-3.5)
            dz = f.create_dataset("z", shape=(3,), dtype="i4")
            ds_str = f.create_dataset("s", shape=(2,), dtype=h5py.string_dtype("utf-8"))
            np.testing.assert_array_equal(df[:], np.full((4,), -3.5, dtype=np.float32))
            np.testing.assert_array_equal(dz[0:2], np.zeros((2,), dtype=np.int32))
            assert list(ds_str[:]) == ["", ""]

            # 0-D integer np.ndarray bounds validation on writes.
            with pytest.raises(IndexError):
                df[np.array(-99)] = 1.0
            with pytest.raises(IndexError):
                df[np.array(99)] = 1.0
            df[np.array(-1)] = 9.5
            assert float(df[3]) == 9.5

    # 3. Boolean mask, strided RMW, and fancy writes coerce compound Mapping/dicts in staged & r+ modes.
    cmp_dt = np.dtype([("a", "<i4"), ("b", "<f4")])
    cmp_path = tmp_path / "cmp_coerce.h5"
    with h5py.File(cmp_path, "w") as f:
        d = f.create_dataset("d", shape=(5,), dtype=cmp_dt, chunks=(2,))
        d[[0, 2]] = [{"a": 10, "b": 1.5}, {"a": 30, "b": 3.5}]
        mask = np.array([False, True, False, True, False])
        d[mask] = [{"a": 20, "b": 2.5}, {"a": 40, "b": 4.5}]
        d[4] = {"a": 50, "b": 5.5}
        d[[0, 2]] = {"a": 111}
        got = d[:]
        np.testing.assert_array_equal(got["a"], np.array([111, 20, 111, 40, 50], dtype=np.int32))
        np.testing.assert_allclose(got["b"], np.array([1.5, 2.5, 3.5, 4.5, 5.5], dtype=np.float32))

    with h5py.File(cmp_path, "r+") as f:
        d = f["d"]
        with pytest.raises(IndexError):
            d[np.array(-99)] = {"a": 1, "b": 1.0}
        with pytest.raises(IndexError):
            d[np.array(99)] = {"a": 1, "b": 1.0}

        d[[1, 3]] = [{"a": 222, "b": 22.5}, {"a": 444, "b": 44.5}]
        rmw_mask = np.array([True, False, False, False, True])
        d[rmw_mask] = [{"a": 101, "b": 10.5}, {"a": 505, "b": 50.5}]
        d[::2] = {"b": 99.0}

    with h5py.File(cmp_path, "r") as f:
        got = f["d"][:]
        np.testing.assert_array_equal(got["a"], np.array([101, 222, 111, 444, 505], dtype=np.int32))
        np.testing.assert_allclose(got["b"], np.array([99.0, 22.5, 99.0, 44.5, 99.0], dtype=np.float32))


def test_h5py_links_soft_hard_and_external(tmp_path: pathlib.Path) -> None:
    ext_path = tmp_path / "external_target.h5"
    ext_vals = np.array([10.0, 20.0, 30.0], dtype=np.float64)
    with h5py.File(ext_path, "w") as ef:
        ef.create_dataset("ext_arr", data=ext_vals)

    main_path = tmp_path / "links_main.h5"
    base_vals = np.arange(6, dtype=np.int32).reshape(2, 3)
    with h5py.File(main_path, "w") as f:
        grp = f.create_group("grp")
        sub = grp.create_group("sub")
        ds = grp.create_dataset("values", data=base_vals)
        f["soft_abs"] = h5py.SoftLink("/grp/values")
        grp["soft_rel"] = h5py.SoftLink("values")
        sub["soft_up"] = h5py.SoftLink("../values")
        f["hard_obj"] = ds
        f["hard_path"] = h5py.HardLink("/grp/values")
        f["ext_link"] = h5py.ExternalLink("external_target.h5", "/ext_arr")
        f["dangling"] = h5py.SoftLink("/missing_target")

        assert isinstance(f.get("soft_abs", getlink=True), h5py.SoftLink)
        assert isinstance(f.get("ext_link", getlink=True), h5py.ExternalLink)
        assert isinstance(f.get("hard_obj", getlink=True), h5py.HardLink)
        assert f.get("grp", getclass=True) is h5py.Group
        assert f.get("hard_obj", getclass=True) is h5py.Dataset
        assert "dangling" in f
        with pytest.raises(KeyError):
            _ = f["dangling"]

        # Link names cannot be shadowed by create_group or create_dataset.
        with pytest.raises(ValueError, match="already exists"):
            f.create_group("soft_abs")
        with pytest.raises(ValueError, match="already exists"):
            f.create_dataset("soft_abs", data=np.array([1], dtype=np.int32))
        with pytest.raises(ValueError, match="already exists"):
            f.create_group("dangling")
        with pytest.raises(ValueError, match="already exists"):
            f.create_dataset("dangling", data=np.array([1], dtype=np.int32))

        np.testing.assert_array_equal(f["soft_abs"][:], base_vals)
        np.testing.assert_array_equal(f["/grp/soft_rel"][:], base_vals)
        np.testing.assert_array_equal(f["/grp/sub/soft_up"][:], base_vals)
        np.testing.assert_array_equal(f["hard_obj"][:], base_vals)
        np.testing.assert_array_equal(f["hard_path"][:], base_vals)

    # Also test in-place link creation via Nc4Editor in r+ mode.
    with h5py.File(main_path, "r+") as f:
        f["rplus_soft"] = h5py.SoftLink("/grp/values")
        f["rplus_hard"] = h5py.HardLink("/grp/values")
        f["rplus_ext"] = h5py.ExternalLink("external_target.h5", "/ext_arr")
        with pytest.raises(ValueError, match="already exists"):
            f.create_group("dangling")
        with pytest.raises(ValueError, match="already exists"):
            f.create_dataset("rplus_soft", data=np.array([1], dtype=np.int32))

    with h5py.File(main_path, "r", allow_external_links=True) as r:
        assert isinstance(r.get("soft_abs", getlink=True), h5py.SoftLink)
        assert r.get("soft_abs", getlink=True).path == "/grp/values"
        assert isinstance(r.get("ext_link", getlink=True), h5py.ExternalLink)
        assert r.get("ext_link", getlink=True).filename == "external_target.h5"
        assert r.get("ext_link", getlink=True).path == "/ext_arr"
        assert isinstance(r.get("hard_obj", getlink=True), h5py.HardLink)
        assert "dangling" in r
        assert isinstance(r.get("dangling", getlink=True), h5py.SoftLink)
        assert r.get("dangling", getlink=True).path == "/missing_target"
        assert r.get("dangling", default=None) is None
        with pytest.raises(KeyError):
            _ = r["dangling"]
        assert isinstance(r.get("/grp/sub/soft_up", getlink=True), h5py.SoftLink)
        assert r.get("/grp/sub/soft_up", getlink=True).path == "../values"
        np.testing.assert_array_equal(r["soft_abs"][:], base_vals)
        np.testing.assert_array_equal(r["/grp/soft_rel"][:], base_vals)
        np.testing.assert_array_equal(r["/grp/sub/soft_up"][:], base_vals)
        np.testing.assert_array_equal(r["hard_obj"][:], base_vals)
        np.testing.assert_array_equal(r["hard_path"][:], base_vals)
        np.testing.assert_array_equal(r["ext_link"][:], ext_vals)
        np.testing.assert_array_equal(r["rplus_soft"][:], base_vals)
        np.testing.assert_array_equal(r["rplus_hard"][:], base_vals)
        np.testing.assert_array_equal(r["rplus_ext"][:], ext_vals)

    if ref_h5py is not None:
        with ref_h5py.File(main_path, "r") as rf:
            assert isinstance(rf.get("soft_abs", getlink=True), ref_h5py.SoftLink)
            assert isinstance(rf.get("ext_link", getlink=True), ref_h5py.ExternalLink)
            assert isinstance(rf.get("hard_obj", getlink=True), ref_h5py.HardLink)
            np.testing.assert_array_equal(rf["soft_abs"][:], base_vals)
            np.testing.assert_array_equal(rf["rplus_ext"][:], ext_vals)

    h5dump = shutil.which("h5dump")
    if h5dump is not None:
        out = subprocess.run([h5dump, "-H", str(main_path)], capture_output=True, text=True, check=False)
        assert out.returncode == 0, out.stderr
        assert "SOFTLINK" in out.stdout
        assert "EXTERNAL_LINK" in out.stdout


def test_h5py_userblock_create_reopen_and_mutation(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "with_userblock.h5"
    with pytest.raises(ValueError, match="power of 2"):
        h5py.File(path, "w", userblock_size=100)
    with pytest.raises(ValueError, match="power of 2"):
        h5py.File(path, "w", userblock_size=768)
    with pytest.raises(TypeError):
        h5py.File(path, "w", userblock_size=True)

    arr = np.array([1.0, 2.5, 4.0], dtype=np.float32)
    with h5py.File(path, "w", userblock_size=512) as f:
        assert f.userblock_size == 512
        f.create_dataset("vec", data=arr, maxshape=(None,), chunks=(2,))
        f.flush()
        f["vec"].resize((4,))
        f["vec"][3] = np.float32(8.5)

    raw = bytearray(path.read_bytes())
    assert raw[:8] != b"\x89HDF\r\n\x1a\n"
    assert raw[512:520] == b"\x89HDF\r\n\x1a\n"
    assert h5py.is_hdf5(path) is True

    # Write custom userblock payload and verify r+ preserves it verbatim.
    custom_banner = b"CUSTOM_USERBLOCK_HEADER_V1"
    raw[: len(custom_banner)] = custom_banner
    path.write_bytes(bytes(raw))

    with pytest.raises(ValueError, match="does not match"):
        h5py.File(path, "r", userblock_size=1024)

    with h5py.File(path, "r+", userblock_size=512) as f:
        assert f.userblock_size == 512
        f.create_dataset("extra", data=np.array([7, 8], dtype=np.int32))

    after = path.read_bytes()
    assert after[: len(custom_banner)] == custom_banner
    assert after[512:520] == b"\x89HDF\r\n\x1a\n"

    with h5py.File(path, "r") as r:
        assert r.userblock_size == 512
        np.testing.assert_array_equal(r["vec"][:], np.array([1.0, 2.5, 4.0, 8.5], dtype=np.float32))
        np.testing.assert_array_equal(r["extra"][:], np.array([7, 8], dtype=np.int32))

    h5dump = shutil.which("h5dump")
    if h5dump is not None:
        out = subprocess.run([h5dump, "-B", "-H", str(path)], capture_output=True, text=True, check=False)
        assert out.returncode == 0, out.stderr
        assert "USERBLOCK" in out.stdout or "512" in out.stdout


def test_h5py_swmr_writer_and_concurrent_reader(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "swmr_live.h5"
    with h5py.File(path, "w", libver="latest") as wf:
        d = wf.create_dataset("stream", shape=(2,), maxshape=(None,), chunks=(2,), dtype="i4")
        d[:] = np.array([10, 20], dtype=np.int32)
        wf.swmr_mode = True
        assert wf.swmr_mode is True

        # Superblock v3 consistency flags must signal active SWMR writer on disk.
        header = path.read_bytes()[:48]
        assert header[8] == 3
        assert (header[11] & 0x05) == 0x05

        with h5py.File(path, "r", swmr=True) as rf:
            rd = rf["stream"]
            np.testing.assert_array_equal(rd[:], np.array([10, 20], dtype=np.int32))

            d.resize((4,))
            d[2:4] = np.array([30, 40], dtype=np.int32)
            wf.flush()
            assert wf.swmr_mode is True

            rd.refresh()
            assert rd.shape == (4,)
            np.testing.assert_array_equal(rd[:], np.array([10, 20, 30, 40], dtype=np.int32))

    # Closing exits SWMR write mode cleanly (consistency_flags == 0).
    closed_header = path.read_bytes()[:48]
    assert closed_header[11] == 0

    # Also validate File(path, "w", swmr=True) creation path.
    path2 = tmp_path / "swmr_init_flag.h5"
    with h5py.File(path2, "w", swmr=True) as wf2:
        d2 = wf2.create_dataset("vals", shape=(2,), maxshape=(None,), chunks=(2,), dtype="f4")
        d2[:] = np.array([1.0, 2.0], dtype=np.float32)
        wf2.flush()
        assert wf2.swmr_mode is True
        d2.resize((3,))
        d2[2] = np.float32(3.0)
        wf2.flush()

    with h5py.File(path2, "r") as r2:
        np.testing.assert_array_equal(r2["vals"][:], np.array([1.0, 2.0, 3.0], dtype=np.float32))


def test_h5py_shrink_resize_and_reextend(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "shrink_resize.h5"
    init = np.arange(1, 13, dtype=np.int32).reshape(4, 3)
    with h5py.File(path, "w") as f:
        f.create_dataset(
            "mat",
            data=init,
            maxshape=(None, 3),
            chunks=(2, 3),
            fillvalue=np.int32(-77),
        )

    with h5py.File(path, "r+") as f:
        d = f["mat"]
        # Shrink across both full trailing chunk and partial leading chunk.
        d.resize((1, 2))
        assert d.shape == (1, 2)
        np.testing.assert_array_equal(d[:], np.array([[1, 2]], dtype=np.int32))

        # Re-extend: shrunk-off regions must read fillvalue (-77), never stale values.
        d.resize((3, 3))
        assert d.shape == (3, 3)
        expected = np.array(
            [[1, 2, -77], [-77, -77, -77], [-77, -77, -77]],
            dtype=np.int32,
        )
        np.testing.assert_array_equal(d[:], expected)

    with h5py.File(path, "r") as r:
        assert r["mat"].shape == (3, 3)
        np.testing.assert_array_equal(r["mat"][:], expected)

    # Shrinking to zero elements along an axis and regrowing works cleanly.
    with h5py.File(path, "r+") as f:
        d = f["mat"]
        d.resize((0, 3))
        assert d.shape == (0, 3)
        assert d[:].shape == (0, 3)
        d.resize((2, 3))
        np.testing.assert_array_equal(d[:], np.full((2, 3), -77, dtype=np.int32))


def test_h5py_post_flush_softlink_create_dataset_and_assign_link(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "softlink_post_flush.h5"
    vals_w = np.arange(4, dtype=np.float32) + 1.5
    vals_rp = np.arange(4, dtype=np.float32) + 10.0

    with h5py.File(path, "w") as f:
        f.create_group("real_grp")
        f["alias"] = h5py.SoftLink("/real_grp")
        f.flush()
        d = f.create_dataset("/alias/vec", shape=(4,), dtype="f4")
        d[:] = vals_w
        f["/alias/nested_link"] = h5py.SoftLink("/real_grp/vec")

    with h5py.File(path, "r+") as f:
        d2 = f.create_dataset("/alias/vec_rp", shape=(4,), dtype="f4")
        d2[:] = vals_rp

    with h5py.File(path, "r") as r:
        np.testing.assert_array_equal(r["/real_grp/vec"][:], vals_w)
        np.testing.assert_array_equal(r["/alias/vec"][:], vals_w)
        np.testing.assert_array_equal(r["/real_grp/nested_link"][:], vals_w)
        np.testing.assert_array_equal(r["/real_grp/vec_rp"][:], vals_rp)


def test_h5py_zero_sized_fixed_dataset_write_and_netcdf_validation(
    tmp_path: pathlib.Path,
) -> None:
    h5_path = tmp_path / "zero_fixed.h5"
    with h5py.File(h5_path, "w") as f:
        d = f.create_dataset("empty", shape=(0, 4), dtype=np.float32)
        d_chunk = f.create_dataset("empty_chunked", shape=(0, 4), chunks=(2, 4), dtype=np.int32)
        assert d.shape == (0, 4)
        assert d.maxshape == (0, 4)
        assert d_chunk.shape == (0, 4)

    with h5py.File(h5_path, "r") as r:
        assert r["empty"].shape == (0, 4)
        assert r["empty"].maxshape == (0, 4)
        assert r["empty"][:].shape == (0, 4)
        assert r["empty_chunked"].shape == (0, 4)
        assert r["empty_chunked"][:].shape == (0, 4)

    # NetCDF spec without HDF5 allow_zero_fixed_dims must still reject 0-sized fixed dims.
    bad_nc_path = tmp_path / "bad_zero_fixed.nc"
    with pytest.raises(ValueError, match="non-zero size"):
        netcdfrust._netcdfrust_rs.write_nc_dataset_spec(
            str(bad_nc_path),
            {
                "format": "NETCDF4",
                "dims": [("bad_zero", 0, False)],
                "attrs": [],
                "vars": [],
                "groups": [],
            },
            diskless_bytes=False,
        )


def test_nc4_editor_resize_coordinate_backed_dimension(tmp_path: pathlib.Path) -> None:
    nc_path = tmp_path / "editor_resize_coord.nc"
    with netcdfrust.Dataset(nc_path, "w") as ds:
        ds.createDimension("time", None)
        t = ds.createVariable("time", "f8", ("time",))
        v = ds.createVariable("v", "f4", ("time",))
        t[:] = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64)
        v[:] = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32)

    ed = netcdfrust._netcdfrust_rs.Nc4Editor.open(str(nc_path))
    ed.resize_dataset("time", [2])
    ed.resize_dataset("v", [2])
    assert ed.dimension_size("time") == 2
    ed.close()

    with netcdfrust.Dataset(nc_path, "r") as ds:
        assert len(ds.dimensions["time"]) == 2
        np.testing.assert_array_equal(ds.variables["time"][:], np.array([0.0, 1.0]))
        np.testing.assert_array_equal(ds.variables["v"][:], np.array([10.0, 20.0], dtype=np.float32))
