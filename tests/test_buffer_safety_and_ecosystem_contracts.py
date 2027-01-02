"""Targeted contract tests covering buffer immutability, store option
round-tripping, exception fidelity, netCDF4 compatibility semantics, Arrow
pushdown/memory bounds, multi-file DataTree isolation, CLI flags, VirtualiZarr
dtypes, and GeoParquet PROJJSON encoding.
"""

from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import netcdfrust as ncr
from netcdfrust import compat
from netcdfrust._netcdfrust_rs import Nc4Editor, NcFileHandle, write_nc_dataset_spec
from netcdfrust.dataframe import _build_geoparquet_meta
from netcdfrust.manifest import to_kerchunk_refs
from netcdfrust.ops import repack_netcdf, trace_io
from netcdfrust.virtualizarr_plugin import NetcdfRustVirtualiZarrParser
from netcdfrust.xarray_plugin import (
    FileHandlePool,
    NetcdfRustBackendArray,
    NetcdfRustDataStore,
    clear_file_cache,
)


def _make_simple_nc4_bytes(tmp_path: Path, name: str = "sample.nc") -> bytes:
    path = tmp_path / name
    with compat.Dataset(path, "w") as ds:
        ds.createDimension("x", 4)
        v = ds.createVariable("temp", "f4", ("x",))
        v[:] = np.array([1.0, 2.0, 3.0, 4.0], dtype="f4")
    return path.read_bytes()


def test_from_bytes_copies_readonly_views_of_mutable_buffers(tmp_path: Path) -> None:
    raw = _make_simple_nc4_bytes(tmp_path)

    # Read-only memoryview over mutable bytearray.
    ba = bytearray(raw)
    ro_mv = memoryview(ba).toreadonly()
    h_mv = NcFileHandle.from_bytes(ro_mv)
    ba[:] = b"\x00" * len(ba)
    np.testing.assert_array_equal(
        np.asarray(h_mv.read_variable("temp")),
        np.array([1.0, 2.0, 3.0, 4.0], dtype="f4"),
    )

    # Read-only NumPy view over writable ndarray.
    arr = np.frombuffer(bytearray(raw), dtype=np.uint8).copy()
    ro_arr = arr.view()
    ro_arr.setflags(write=False)
    h_np = NcFileHandle.from_bytes(ro_arr)
    arr[:] = 0
    np.testing.assert_array_equal(
        np.asarray(h_np.read_variable("temp")),
        np.array([1.0, 2.0, 3.0, 4.0], dtype="f4"),
    )

    # Exact immutable bytes remain readable across worker threads.
    h_bytes = NcFileHandle.from_bytes(raw)
    errors: list[BaseException] = []

    def _reader() -> None:
        try:
            for _ in range(8):
                vals = np.asarray(h_bytes.read_variable("temp"))
                np.testing.assert_array_equal(vals, np.array([1.0, 2.0, 3.0, 4.0], dtype="f4"))
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=_reader) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors


def test_xarray_store_preserves_all_open_options_across_reopen_and_pickle(tmp_path: Path) -> None:
    path = tmp_path / "opts.nc"
    with compat.Dataset(path, "w") as ds:
        ds.createDimension("x", 6)
        v = ds.createVariable("temp", "f4", ("x",), chunksizes=(3,))
        v[:] = np.arange(6, dtype="f4")

    ext_dir = str(tmp_path / "ext")
    opts: dict[str, Any] = {
        "storage_mode": "mmap",
        "chunk_cache_preemption": 0.25,
        "max_chunk_bytes": 1024 * 1024,
        "max_object_header_bytes": 256 * 1024,
        "max_metadata_cache_bytes": 512 * 1024,
        "evict_on_close": True,
        "allow_external_files": True,
        "allow_external_links": True,
        "external_base_dir": ext_dir,
    }
    store = NetcdfRustDataStore(path, **opts)
    orig_key = store._handle_key
    assert orig_key is not None

    clear_file_cache()
    reopened = store._reopen_handle()
    assert reopened is not None
    assert store._handle_key == orig_key

    store_rt = pickle.loads(pickle.dumps(store))
    assert store_rt._reopen_handle() is not None
    assert store_rt._handle_key == orig_key

    barr = NetcdfRustBackendArray(store, "temp", (6,), "f4")
    barr_rt = pickle.loads(pickle.dumps(barr))
    for k, expected in opts.items():
        assert getattr(barr_rt.datastore, f"_{k}") == expected
    assert barr_rt.datastore._reopen_handle() is not None
    assert barr_rt.datastore._handle_key == orig_key
    store.close()


def test_writer_errors_bytes_attrs_and_callback_interrupts(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        Nc4Editor.open(str(tmp_path / "missing.nc"))

    # Untyped bytes attribute stays u1 (not i8 list).
    out = tmp_path / "bytes_attr.nc"
    write_nc_dataset_spec(
        str(out),
        {
            "format": "NETCDF4",
            "dims": [("x", 2, False)],
            "attrs": [("/", "raw_tag", None, b"\x01\x02\xff")],
            "vars": [],
            "groups": [],
        },
    )
    h = NcFileHandle.open(str(out))
    meta = h.group_metadata()[2]
    del h
    assert list(meta["raw_tag"]) == [1, 2, 255]
    assert np.asarray(meta["raw_tag"]).dtype == np.uint8

    # Range callback KeyboardInterrupt survives untouched instead of becoming ValueError.
    def _interrupt_reader(_off: int, _len: int) -> bytes:
        raise KeyboardInterrupt("stop-range")

    with pytest.raises(KeyboardInterrupt, match="stop-range"):
        NcFileHandle.from_range_reader(64, _interrupt_reader)


def test_file_handle_pool_caps_concurrent_misses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = []
    for i in range(4):
        p = tmp_path / f"f{i}.nc"
        with compat.Dataset(p, "w") as ds:
            ds.createDimension("x", 2)
            v = ds.createVariable("v", "f4", ("x",))
            v[:] = np.array([float(i), float(i + 1)], dtype="f4")
        paths.append(str(p))

    real_open = NcFileHandle.open
    lock = threading.Lock()
    active = 0
    peak = 0

    def _spy_open(*args: Any, **kwargs: Any) -> Any:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            time.sleep(0.03)
            return real_open(*args, **kwargs)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(NcFileHandle, "open", _spy_open)
    pool = FileHandlePool(max_open_files=1)
    errors: list[BaseException] = []

    def _worker(p: str) -> None:
        try:
            pool.acquire_pinned(
                p,
                owner=None,
                chunk_cache_bytes=1024,
                chunk_cache_slots=17,
                lossy_metadata=False,
            )
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(p,)) for p in paths]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert peak == 1


def test_sort_files_by_packed_coord_in_xarray_plugin(tmp_path: Path) -> None:
    pytest.importorskip("xarray")
    p_hi = tmp_path / "hi.nc"
    p_lo = tmp_path / "lo.nc"
    # Raw int16 values look reversed until scale_factor + add_offset are unpacked.
    with compat.Dataset(p_hi, "w") as ds:
        ds.createDimension("time", 2)
        t = ds.createVariable("time", "i2", ("time",))
        t.scale_factor = -1.0
        t.add_offset = 100.0
        t.set_auto_scale(False)
        t[:] = np.array([10, 9], dtype="i2")  # unpacked: 90, 91
        t.set_auto_scale(True)
        v = ds.createVariable("v", "f4", ("time",))
        v[:] = np.array([20.0, 21.0], dtype="f4")
    with compat.Dataset(p_lo, "w") as ds:
        ds.createDimension("time", 2)
        t = ds.createVariable("time", "i2", ("time",))
        t.scale_factor = -1.0
        t.add_offset = 100.0
        t.set_auto_scale(False)
        t[:] = np.array([50, 49], dtype="i2")  # unpacked: 50, 51
        t.set_auto_scale(True)
        v = ds.createVariable("v", "f4", ("time",))
        v[:] = np.array([10.0, 11.0], dtype="f4")

    ds_out = ncr.open_mfdataset([str(p_hi), str(p_lo)], concat_dim="time")
    try:
        np.testing.assert_allclose(ds_out["v"].values, [10.0, 11.0, 20.0, 21.0])
    finally:
        ds_out.close()


def test_compat_udt_staging_and_subarray_compound_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "udt.nc"
    rec_dt = np.dtype([("id", "<i4"), ("vec", "<f4", (2,)), ("label", "S4")])
    with compat.Dataset(path, "w") as ds:
        ds.createDimension("n", 3)
        ct = ds.createCompoundType(rec_dt, "rec_t")
        vc = ds.createVariable("recs", ct, ("n",))
        vc[0] = (1, np.array([1.5, 2.5], dtype="<f4"), b"abcd")
        vc[2] = {"id": 3, "vec": np.array([3.5, 4.5], dtype="<f4"), "label": b"wxyz"}

        vt = ds.createVLType(np.float64, "vf64")
        vv = ds.createVariable("vals", vt, ("n",))
        vv[0] = [1, 2, 3]
        vv[2] = [4.5]

        vs = ds.createVariable("names", str, ("n",))
        vs[0] = "alpha"

        et = ds.createEnumType(np.int8, "flag_t", {"ZERO": 0, "ONE": 1})
        ve = ds.createVariable("flags", et, ("n",))
        ve[1] = 1

    with compat.Dataset(path, "r") as ds:
        recs = ds.variables["recs"][:]
        assert int(recs[0]["id"]) == 1
        assert int(recs[2]["id"]) == 3
        vvals = ds.variables["vals"][:]
        np.testing.assert_allclose(vvals[0], [1.0, 2.0, 3.0])
        np.testing.assert_allclose(vvals[2], [4.5])
        svals = ds.variables["names"][:]
        assert svals[0] == "alpha"
        assert svals[1] == ""
        assert int(ds.variables["flags"][1]) == 1


def test_compat_inplace_mask_slices_broadcast_and_quantize(tmp_path: Path) -> None:
    path = tmp_path / "inplace.nc"
    with compat.Dataset(path, "w") as ds:
        ds.createDimension("t", 4)
        ds.createDimension("x", 3)
        v = ds.createVariable("a", "f4", ("t", "x"), chunksizes=(2, 3))
        v[:] = np.arange(12, dtype="f4").reshape(4, 3)

    with compat.Dataset(path, "r+") as ds:
        v = ds.variables["a"]
        mask = np.zeros((4, 3), dtype=bool)
        mask[1, 2] = True
        v[mask] = -5.0
        v[-1:, 0:10] = 99.0
        v[:, 1] = np.array([10.0, 20.0, 30.0, 99.0], dtype="f4")

        ds.set_fill_off()
        vf = ds.createVariable("explicit_fill", "f4", ("t",), fill_value=-999.0, chunksizes=(2,))
        vf[0:2] = np.array([1.0, 2.0], dtype="f4")
        vq = ds.createVariable(
            "quantized",
            "f4",
            ("t",),
            chunksizes=(2,),
            significant_digits=3,
            quantize_mode="BitGroom",
        )
        vq[:] = np.array([1.2345679, 2.3456789, 3.4567891, 4.5678912], dtype="f4")

    with compat.Dataset(path, "r") as ds:
        arr = np.asarray(ds.variables["a"][:])
        assert arr[0, 0] == 0.0
        assert arr[1, 2] == -5.0
        assert np.all(arr[3, :] == 99.0)
        np.testing.assert_array_equal(arr[:, 1], [10.0, 20.0, 30.0, 99.0])
        assert "_QuantizeBitGroomNumberOfSignificantDigits" in ds.variables["quantized"].ncattrs()
        qvals = np.asarray(ds.variables["quantized"][:])
        assert not np.array_equal(
            qvals,
            np.array([1.2345679, 2.3456789, 3.4567891, 4.5678912], dtype="f4"),
        )
        vf = ds.variables["explicit_fill"]
        assert float(vf.getncattr("_FillValue")) == -999.0


def test_compat_inplace_compound_dict_and_opaque_bytes(tmp_path: Path) -> None:
    path = tmp_path / "inplace_udt.nc"
    rec_dt = np.dtype([("id", "<i4"), ("val", "<f4")])
    opaque_spec = {"kind": "opaque", "size": 3, "tag": "raw"}
    write_nc_dataset_spec(
        str(path),
        {
            "format": "NETCDF4",
            "dims": [("n", 3, False)],
            "attrs": [],
            "groups": [],
            "vars": [
                {
                    "name": "obs",
                    "dims": ["n"],
                    "dtype": {
                        "kind": "compound",
                        "size": int(rec_dt.itemsize),
                        "fields": [
                            {"name": "id", "offset": 0, "dtype": "i4"},
                            {"name": "val", "offset": 4, "dtype": "f4"},
                        ],
                    },
                    "data": np.zeros(3, dtype=rec_dt).tobytes(),
                },
                {
                    "name": "blob",
                    "dims": ["n"],
                    "dtype": opaque_spec,
                    "data": b"\x00" * 9,
                },
            ],
        },
    )
    with compat.Dataset(path, "r+") as ds:
        ct = ds.createCompoundType(rec_dt, "rec_t")
        vo = ds.variables["obs"]
        object.__setattr__(vo, "_write_spec", {"dtype_spec": ct._to_spec()})
        object.__setattr__(vo, "dtype", rec_dt)
        vo[1] = {"id": 42, "val": 3.5}
        vo[0:0] = {"id": 99, "val": 9.0}

        vb = ds.variables["blob"]
        object.__setattr__(vb, "_write_spec", {"dtype_spec": opaque_spec})
        vb[2] = b"xyz"

    with compat.Dataset(path, "r") as ds:
        recs = ds.variables["obs"][:]
        assert int(recs[1]["id"]) == 42
        assert float(recs[1]["val"]) == 3.5
        blobs = ds.variables["blob"][:]
        assert bytes(blobs[2]) == b"xyz"


def test_compat_fast_path_nan_valid_range_and_unsigned_fill(tmp_path: Path) -> None:
    path = tmp_path / "mask_parity.nc"
    with compat.Dataset(path, "w") as ds:
        ds.createDimension("x", 4)
        vf = ds.createVariable("nan_valid", "f4", ("x",), fill_value=False)
        vf.valid_range = np.array([0.0, 10.0], dtype="f4")
        vf[:] = np.array([1.0, np.nan, 20.0, 5.0], dtype="f4")

        vu = ds.createVariable("u8_var", "i1", ("x",), fill_value=np.int8(-1))
        vu.setncattr("_Unsigned", "true")
        vu[:] = np.array([10, -1, 20, 30], dtype="i1")

    with compat.Dataset(path, "r") as ds:
        full_slice = ds.variables["nan_valid"][:]
        full_ell = ds.variables["nan_valid"][...]
        full_empty = ds.variables["nan_valid"][()]
        partial = ds.variables["nan_valid"][0:4]
        for out in (full_slice, full_ell, full_empty, partial):
            assert np.ma.isMaskedArray(out)
            assert bool(out.mask[2]) is True
            assert bool(out.mask[1]) is False
            assert np.isnan(out.data[1])

        uvals = ds.variables["u8_var"][:]
        assert np.ma.isMaskedArray(uvals)
        assert bool(uvals.mask[1]) is True
        assert int(uvals.data[0]) == 10


def test_compat_helpers_rounding_masks_utf8_descending_and_ellipsis(tmp_path: Path) -> None:
    # Microsecond rounding carry across second/day boundary.
    dt_val = compat.num2date(
        0.9999999,
        "seconds since 2020-01-01 00:00:59",
        only_use_python_datetimes=True,
    )
    assert dt_val.minute == 1 and dt_val.second == 0 and dt_val.microsecond == 0

    # chartostring preserves mask.
    c_data = np.ma.MaskedArray(
        np.array([[b"a", b"b"], [b"c", b"d"]], dtype="S1"),
        mask=[[False, False], [True, True]],
    )
    c_out = compat.chartostring(c_data)
    assert np.ma.isMaskedArray(c_out)
    assert list(c_out.mask) == [False, True]
    assert c_out[0] == "ab"

    # stringtoarr slices Unicode characters, not UTF-8 bytes.
    u_out = compat.stringtoarr("你好世界", 2, dtype="U")
    assert "".join(u_out) == "你好"

    # date2index supports descending and masked time variables.
    class _MockTimeVar:
        units = "days since 2020-01-01"
        calendar = "standard"

        def __getitem__(self, _key: Any) -> Any:
            return np.ma.MaskedArray([10.0, 999.0, 5.0, 0.0], mask=[False, True, False, False])

    import datetime as dt

    assert compat.date2index(dt.datetime(2020, 1, 6), _MockTimeVar(), select="exact") == 2
    assert compat.date2index(dt.datetime(2020, 1, 7), _MockTimeVar(), select="before") == 2
    assert compat.date2index(dt.datetime(2020, 1, 7), _MockTimeVar(), select="after") == 0

    # Ellipsis unlimited growth resizes sibling staged arrays.
    grow_path = tmp_path / "grow.nc"
    with compat.Dataset(grow_path, "w") as ds:
        ds.createDimension("t", None)
        ds.createDimension("x", 2)
        va = ds.createVariable("a", "f4", ("t", "x"))
        vb = ds.createVariable("b", "f4", ("t", "x"))
        va[0, :] = [1.0, 2.0]
        vb[0, :] = [3.0, 4.0]
        va[..., 1] = np.array([2.0, 5.0, 8.0], dtype="f4")
        assert va.shape == (3, 2)
        assert vb.shape == (3, 2)


def test_arrow_stream_non_monotonic_packed_fills_and_bounds(tmp_path: Path) -> None:
    pa = pytest.importorskip("pyarrow")
    path = tmp_path / "arrow_edge.nc"
    with compat.Dataset(path, "w") as ds:
        ds.createDimension("time", 4)
        ds.createDimension("lon", 4)
        t = ds.createVariable("time", "i2", ("time",))
        t.scale_factor = 10.0
        t.add_offset = 0.0
        t[:] = np.array([3, 1, 4, 1], dtype="i2")  # unpacked: 30, 10, 40, 10
        lon = ds.createVariable("lon", "f8", ("lon",))
        lon[:] = np.array([175.0, -175.0, 0.0, 179.0], dtype="f8")
        v = ds.createVariable("temp", "i4", ("time", "lon"), fill_value=-999)
        v.missing_value = np.array([-888.0, -777.0], dtype="f4")
        v[:] = np.array(
            [
                [1, 2, 3, 4],
                [-999, -888, 10, -777],
                [20, 21, 22, 23],
                [30, 31, 32, 33],
            ],
            dtype="i4",
        )

    stream = ncr.to_arrow_stream(
        path,
        filters=[("time", 10.0, 10.0)],
        bbox=(170.0, -90.0, -170.0, 90.0),
        scale_values=True,
    )
    tbl = pa.RecordBatchReader.from_stream(stream).read_all()
    assert tbl.column("time").to_pylist() == [10.0] * 6
    assert set(tbl.column("lon").to_pylist()) == {175.0, -175.0, 179.0}
    assert tbl.column("temp").null_count == 3


def test_mfdatatree_hlg_group_keys_and_s1_dtype(tmp_path: Path) -> None:
    pytest.importorskip("dask")
    pytest.importorskip("xarray")
    path = tmp_path / "groups.nc"
    with compat.Dataset(path, "w") as ds:
        g1 = ds.createGroup("g1")
        g1.createDimension("x", 4)
        v1 = g1.createVariable("temp", "f4", ("x",), chunksizes=(2,))
        v1[:] = np.array([1.0, 2.0, 3.0, 4.0], dtype="f4")
        c1 = g1.createVariable("code", "S1", ("x",), chunksizes=(2,))
        c1[:] = np.array([b"a", b"b", b"c", b"d"], dtype="S1")

        g2 = ds.createGroup("g2")
        g2.createDimension("x", 4)
        v2 = g2.createVariable("temp", "f4", ("x",), chunksizes=(2,))
        v2[:] = np.array([10.0, 20.0, 30.0, 40.0], dtype="f4")

    dt = ncr.open_mfdatatree([path], chunks={"x": 2}, dask_fusion=True)
    res_g1, res_g2, code_g1 = (
        dt["g1"]["temp"].values,
        dt["g2"]["temp"].values,
        dt["g1"]["code"].values,
    )
    np.testing.assert_array_equal(res_g1, [1.0, 2.0, 3.0, 4.0])
    np.testing.assert_array_equal(res_g2, [10.0, 20.0, 30.0, 40.0])
    assert code_g1.dtype == np.dtype("S1")
    np.testing.assert_array_equal(code_g1, np.array([b"a", b"b", b"c", b"d"], dtype="S1"))


def test_cli_copy_without_kind_and_diff_stats(tmp_path: Path) -> None:
    src = tmp_path / "src.nc"
    dst = tmp_path / "dst.nc"
    other = tmp_path / "other.nc"
    with compat.Dataset(src, "w") as ds:
        ds.createDimension("x", 4)
        v = ds.createVariable("a", "f4", ("x",))
        v[:] = np.array([1.0, 2.0, 3.0, 4.0], dtype="f4")
    with compat.Dataset(other, "w") as ds:
        ds.createDimension("x", 4)
        v = ds.createVariable("a", "f4", ("x",))
        v[:] = np.array([1.0, 3.0, 3.0, 4.0], dtype="f4")

    subprocess.run(
        [sys.executable, "-B", "-m", "netcdfrust.cli", "copy", str(src), "-o", str(dst), "--jobs", "2"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert dst.exists()

    diff_res = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "netcdfrust.cli",
            "diff",
            str(src),
            str(other),
            "--stats",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert diff_res.returncode == 1
    payload = json.loads(diff_res.stdout)
    assert payload["summary_stats"]["variables_differing"] == 1
    assert payload["summary_stats"]["total_differing"] == 1


def test_virtualizarr_s1_real_numpy_dtype(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    vz_mod = types.ModuleType("virtualizarr")
    manifests_mod = types.ModuleType("virtualizarr.manifests")
    utils_mod = types.ModuleType("virtualizarr.manifests.utils")
    seen_dtypes: list[np.dtype[Any]] = []

    class _ChunkManifest:
        def __init__(self, entries: object, shape: object) -> None:
            self.entries = entries
            self.shape = shape

    class _ManifestArray:
        def __init__(self, metadata: object, chunkmanifest: object) -> None:
            self.metadata = metadata
            self.chunkmanifest = chunkmanifest

    class _ManifestGroup:
        def __init__(self, arrays: object) -> None:
            self.arrays = arrays

    class _ManifestStore:
        def __init__(self, group: object, registry: object = None) -> None:
            self.group = group

    def _create_meta(**kwargs: Any) -> dict[str, Any]:
        seen_dtypes.append(kwargs["data_type"])
        return dict(kwargs)

    manifests_mod.ChunkManifest = _ChunkManifest  # type: ignore[attr-defined]
    manifests_mod.ManifestArray = _ManifestArray  # type: ignore[attr-defined]
    manifests_mod.ManifestGroup = _ManifestGroup  # type: ignore[attr-defined]
    manifests_mod.ManifestStore = _ManifestStore  # type: ignore[attr-defined]
    utils_mod.create_v3_array_metadata = _create_meta  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "virtualizarr", vz_mod)
    monkeypatch.setitem(sys.modules, "virtualizarr.manifests", manifests_mod)
    monkeypatch.setitem(sys.modules, "virtualizarr.manifests.utils", utils_mod)

    nc_path = tmp_path / "chars.nc"
    with compat.Dataset(nc_path, "w") as ds:
        ds.createDimension("x", 4)
        c = ds.createVariable("flag", "S1", ("x",), chunksizes=(2,))
        c[:] = np.array([b"a", b"b", b"c", b"d"], dtype="S1")

    parser = NetcdfRustVirtualiZarrParser()
    parser(nc_path)
    assert np.dtype("S1") in seen_dtypes


def test_geoparquet_projjson_and_ops_and_manifest_subgroups(tmp_path: Path) -> None:
    wkt = (
        'GEOGCRS["WGS 84",DATUM["World Geodetic System 1984",'
        'ELLIPSOID["WGS 84",6378137,298.257223563]],ID["EPSG",4326]]'
    )
    meta = _build_geoparquet_meta({"geo:geometry_type": "Point", "geo:crs_wkt": wkt})
    assert meta is not None
    geo = json.loads(meta[b"geo"].decode("utf-8"))
    crs = geo["columns"]["geometry"]["crs"]
    assert isinstance(crs, dict)
    assert crs["type"] == "GeographicCRS"
    assert crs["id"] == {"authority": "EPSG", "code": 4326}

    # repack_netcdf refuses silently dropping fix_all_unlimited on rechunk branch.
    src = tmp_path / "sub.nc"
    with compat.Dataset(src, "w") as ds:
        g = ds.createGroup("nested")
        g.createDimension("x", 2)
        v = g.createVariable("temp", "f4", ("x",))
        v.units = "K"
        v[:] = np.array([280.0, 281.0], dtype="f4")

    with pytest.raises(ValueError, match="fix_all_unlimited"):
        repack_netcdf(src, tmp_path / "out.nc", max_mem_bytes=1024, fix_all_unlimited=True)

    # trace_io does not leak depth when set_log_level fails.
    import netcdfrust.ops as ops_mod

    before_depth = ops_mod._TRACE_DEPTH
    with pytest.raises(ValueError):
        old = os.environ.get("NETCDFRUST_LOG_LEVEL")
        os.environ["NETCDFRUST_LOG_LEVEL"] = "not-a-valid-level"
        try:
            with trace_io("summary"):
                pass
        finally:
            if old is None:
                os.environ.pop("NETCDFRUST_LOG_LEVEL", None)
            else:
                os.environ["NETCDFRUST_LOG_LEVEL"] = old
    assert ops_mod._TRACE_DEPTH == before_depth

    # to_kerchunk_refs preserves subgroup variable attributes.
    refs = to_kerchunk_refs(src, include_attrs=True)["refs"]
    assert json.loads(refs["nested/temp/.zattrs"])["units"] == "K"


def test_mfdataset_bool_mask_and_with_read_handle_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = []
    for i in range(2):
        p = tmp_path / f"mf_{i}.nc"
        with compat.Dataset(p, "w") as ds:
            ds.createDimension("t", 2)
            ds.createDimension("x", 2)
            v = ds.createVariable("a", "f4", ("t", "x"))
            v[:] = np.arange(4, dtype="f4").reshape(2, 2) + i * 10.0
        paths.append(str(p))

    with compat.MFDataset(paths, aggdim="t") as mf:
        mask = np.zeros((4, 2), dtype=bool)
        mask[0, 1] = True
        mask[3, 0] = True
        out = mf.variables["a"][mask]
        np.testing.assert_array_equal(out, np.array([1.0, 12.0], dtype="f4"))

    # If Nc4Editor.open fails inside _with_read_handle finally, dataset marks itself closed.
    edit_path = tmp_path / "edit_fail.nc"
    with compat.Dataset(edit_path, "w") as ds:
        ds.createDimension("x", 2)
        v = ds.createVariable("a", "f4", ("x",))
        v[:] = np.array([1.0, 2.0], dtype="f4")

    ds_r = compat.Dataset(edit_path, "r+")
    orig_open = compat.Nc4Editor.open

    def _boom(_p: str) -> Any:
        raise OSError("reopen failed")

    monkeypatch.setattr(compat.Nc4Editor, "open", _boom)
    with pytest.raises(OSError, match="reopen failed"):
        ds_r._with_read_handle(lambda h: np.asarray(h.read_variable("a")))
    assert ds_r._closed is True
    assert ds_r._editor is None
    monkeypatch.setattr(compat.Nc4Editor, "open", orig_open)


def test_mfdatatree_subgroup_cftime_detection(tmp_path: Path) -> None:
    pytest.importorskip("xarray")
    paths = []
    for i in range(2):
        p = tmp_path / f"sub_t_{i}.nc"
        with compat.Dataset(p, "w") as ds:
            ds.createDimension("n", 2)
            rn = ds.createVariable("n", "i4", ("n",))
            rn[:] = np.array([0, 1], dtype="i4")
            g = ds.createGroup("obs")
            g.createDimension("stamp", 2)
            gt = g.createVariable("stamp", "f8", ("stamp",))
            gt.units = "days since 2020-01-01"
            gt.calendar = "standard"
            gt[:] = np.array([i * 2.0, i * 2.0 + 1.0], dtype="f8")
            gv = g.createVariable("val", "f4", ("stamp",))
            gv[:] = np.array([i * 10.0, i * 10.0 + 1.0], dtype="f4")
        paths.append(str(p))

    dt = ncr.open_mfdatatree(paths, combine="by_coords")
    np.testing.assert_array_equal(dt["obs"]["val"].values, [0.0, 1.0, 10.0, 11.0])


def test_arrow_stream_dsg_and_geometry_respect_tight_budget(tmp_path: Path) -> None:
    pa = pytest.importorskip("pyarrow")
    # Build DSG timeseries file with 3 stations x 4 obs each.
    dsg_path = tmp_path / "dsg_budget.nc"
    with compat.Dataset(dsg_path, "w") as ds:
        ds.featureType = "timeSeries"
        ds.createDimension("station", 3)
        ds.createDimension("obs", 12)
        sid = ds.createVariable("station_id", "i4", ("station",))
        sid.cf_role = "timeseries_id"
        sid[:] = np.array([10, 20, 30], dtype="i4")
        lat = ds.createVariable("lat", "f8", ("station",))
        lat.standard_name = "latitude"
        lat[:] = np.array([0.0, 10.0, 20.0])
        lon = ds.createVariable("lon", "f8", ("station",))
        lon.standard_name = "longitude"
        lon[:] = np.array([0.0, 10.0, 20.0])
        rs = ds.createVariable("row_size", "i4", ("station",))
        rs.sample_dimension = "obs"
        rs[:] = np.array([4, 4, 4], dtype="i4")
        temp = ds.createVariable("temp", "f8", ("obs",))
        temp[:] = np.arange(12, dtype="f8")

    dsg_stream = ncr.to_arrow_stream(dsg_path, mode="dsg", max_mem_bytes=64, row_group_rows=100)
    dsg_batches = list(pa.RecordBatchReader.from_stream(dsg_stream))
    assert len(dsg_batches) > 1
    assert sum(b.num_rows for b in dsg_batches) == 12
    assert dsg_stream.pushdown_stats()["read_windows"] == len(dsg_batches)

    # Build CF Simple Geometries point file with 4 features.
    geom_path = tmp_path / "geom_budget.nc"
    with compat.Dataset(geom_path, "w") as ds:
        ds.createDimension("instance", 4)
        ds.createDimension("node", 4)
        gc = ds.createVariable("geom_container", "i4", ())
        gc.assignValue(0)
        gc.geometry_type = "point"
        gc.node_coordinates = "x y"
        gx = ds.createVariable("x", "f8", ("node",))
        gx[:] = np.array([0.0, 1.0, 2.0, 3.0])
        gy = ds.createVariable("y", "f8", ("node",))
        gy[:] = np.array([10.0, 11.0, 12.0, 13.0])
        dv = ds.createVariable("val", "f8", ("instance",))
        dv.geometry = "geom_container"
        dv[:] = np.array([100.0, 200.0, 300.0, 400.0])

    geom_stream = ncr.to_arrow_stream(geom_path, mode="geometry", max_mem_bytes=40, row_group_rows=100)
    geom_batches = list(pa.RecordBatchReader.from_stream(geom_stream))
    assert len(geom_batches) == 4
    assert sum(b.num_rows for b in geom_batches) == 4
    assert geom_stream.pushdown_stats()["read_windows"] == 4


def test_compat_opaque_and_none_staging_encoding() -> None:
    opaque_spec = {"kind": "opaque", "size": 3, "tag": "raw"}
    payload = compat._encode_udt_payload(
        np.array([b"abc", None, b"xyz"], dtype=object),
        opaque_spec,
        np.dtype(object),
    )
    assert payload == b"abc\x00\x00\x00xyz"
    assert compat._encode_udt_payload(np.array(["hi", None], dtype=object), "string", np.dtype(object)) == [
        "hi",
        "",
    ]
    enum_spec = {"kind": "enum", "base": "i1", "members": {"OK": 1}}
    assert compat._encode_udt_payload(
        np.array([1, None], dtype=object),
        enum_spec,
        np.dtype(object),
        fill_value=9,
    ) == [1, 9]


def test_compat_unlimited_slice_growth_parity_across_backends(tmp_path: Path) -> None:
    cases: list[tuple[str, dict[str, Any]]] = [
        ("classic", {"format": "NETCDF3_CLASSIC"}),
        ("diskless", {"format": "NETCDF4", "diskless": True, "persist": False}),
        ("nc4_disk", {"format": "NETCDF4"}),
    ]
    results: list[tuple[np.ndarray, np.ndarray, np.ndarray, int, int]] = []
    for tag, open_kw in cases:
        p_v = tmp_path / f"{tag}_v.nc"
        with compat.Dataset(p_v, "w", **open_kw) as ds:
            ds.createDimension("t", None)
            v = ds.createVariable("v", "f4", ("t",), fill_value=-999.0)
            v[::2] = np.array([1.0, 2.0, 3.0], dtype=np.float32)
            got_v = np.asarray(v[:], dtype=np.float32)

        p_w = tmp_path / f"{tag}_w.nc"
        with compat.Dataset(p_w, "w", **open_kw) as ds:
            ds.createDimension("t", None)
            w = ds.createVariable("w", "f4", ("t",), fill_value=-999.0)
            w[:] = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32)
            w[-2:] = np.array([100.0, 200.0, 300.0], dtype=np.float32)
            w[1:8:-1] = []
            assert len(w) == 5
            w[-2::2] = np.array([500.0, 600.0], dtype=np.float32)
            got_w = np.asarray(w[:], dtype=np.float32)
            t_w_len = len(ds.dimensions["t"])

        p_m = tmp_path / f"{tag}_m.nc"
        with compat.Dataset(p_m, "w", **open_kw) as ds:
            ds.createDimension("t", None)
            ds.createDimension("x", 2)
            m = ds.createVariable("m", "f4", ("t", "x"), fill_value=-999.0)
            m[0, :] = [1.0, 2.0]
            m[::2, 1] = np.array([10.0, 20.0], dtype=np.float32)
            m[..., 0] = np.array([3.0, 4.0, 5.0], dtype=np.float32)
            # Multi-axis empty writes (empty slice, empty reverse slice, empty fancy index) must not grow t.
            m[0:5, 1:1] = np.empty((5, 0), dtype=np.float32)
            m[0:5, 1:8:-1] = np.empty((5, 0), dtype=np.float32)
            m[0:5, []] = np.empty((5, 0), dtype=np.float32)
            assert m.shape == (3, 2)
            t_m_len = len(ds.dimensions["t"])
            got_m = np.asarray(m[:], dtype=np.float32)

        results.append((got_v, got_w, got_m, t_w_len, t_m_len))

        if not open_kw.get("diskless", False):
            for path, vname, expected in ((p_v, "v", got_v), (p_w, "w", got_w), (p_m, "m", got_m)):
                with compat.Dataset(path, "r") as rds:
                    np.testing.assert_array_equal(
                        np.asarray(rds.variables[vname][:], dtype=np.float32), expected
                    )

    exp_v = np.array([1.0, -999.0, 2.0, -999.0, 3.0], dtype=np.float32)
    exp_w = np.array([10.0, 20.0, 100.0, 500.0, 300.0, 600.0], dtype=np.float32)
    exp_m = np.array([[3.0, 10.0], [4.0, -999.0], [5.0, 20.0]], dtype=np.float32)
    for got_v, got_w, got_m, t_w_len, t_m_len in results:
        np.testing.assert_array_equal(got_v, exp_v)
        np.testing.assert_array_equal(got_w, exp_w)
        np.testing.assert_array_equal(got_m, exp_m)
        assert t_w_len == 6
        assert t_m_len == 3
