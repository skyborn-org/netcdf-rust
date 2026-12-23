"""Tests and parity checks for ``netcdfrust.compat.h5py``."""

from __future__ import annotations

import io
import pathlib
import subprocess
import sys
import threading

import numpy as np
import pytest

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
        fa.create_dataset("extra", data=np.array([7, 8, 9], dtype=np.int32), compression="zstd", compression_opts=3)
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
        d = g.create_dataset("rad", data=arr, chunks=(2, 3), compression="gzip", compression_opts=3, shuffle=True)
        d.attrs["scale"] = np.float64(0.25)
        g.create_dataset("meta", data=recs)
        g.create_dataset("flags", data=np.array([True, False, True, False], dtype=bool))
        g.create_dataset("names", data=np.array(["a", "b"], dtype=object), dtype=ref_h5py.string_dtype("utf-8"))

    # Read upstream-authored file (no NetCDF dimension scales!) with compat.h5py.
    with h5py.File(ref_path, "r") as cf, ref_h5py.File(ref_path, "r") as rf:
        assert cf.attrs["origin"] == "upstream_h5py"
        assert set(cf["l1b"].keys()) == set(rf["l1b"].keys())
        np.testing.assert_array_equal(cf["/l1b/rad"][:], rf["/l1b/rad"][:])
        np.testing.assert_array_equal(cf["/l1b/rad"][1:4:2, [0, 3, 5]], arr[1:4:2, [0, 3, 5]])
        assert cf["/l1b/rad"].chunks == rf["/l1b/rad"].chunks
        assert cf["/l1b/rad"].compression == rf["/l1b/rad"].compression
        np.testing.assert_array_equal(cf["/l1b/flags"][:], rf["/l1b/flags"][:])
        np.testing.assert_array_equal(cf["/l1b/meta"]["id"] if False else cf["/l1b/meta"][:]["id"], rf["/l1b/meta"][:]["id"])
        assert list(cf["/l1b/names"].asstr()[:]) == list(rf["/l1b/names"].asstr()[:])
