"""Runtime tests for Arrow 0-D scalars, io_concurrency caps, GIL detach, thread budgets, and NCZarr/DAP schema_version."""

from __future__ import annotations

import ctypes
import os
import pathlib
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from netcdfrust import (
    DapDatasetHandle,
    NcFileHandle,
    NczarrDatasetHandle,
    NczarrWriterHandle,
    _netcdfrust_rs as ext,
)
from netcdfrust._netcdfrust_rs import MfNcStore, Nc4Editor, extract_chunk_manifests
from netcdfrust.budget import resource_budget, scoped_threads
from netcdfrust.compat import Dataset as CompatDataset, Group as CompatGroup
from tests.test_nczarr_and_dap_bindings import _MockDapAndZarrServer


class _CArrowArray(ctypes.Structure):
    pass


_CArrowArray._fields_ = [
    ("length", ctypes.c_int64),
    ("null_count", ctypes.c_int64),
    ("offset", ctypes.c_int64),
    ("n_buffers", ctypes.c_int64),
    ("n_children", ctypes.c_int64),
    ("buffers", ctypes.POINTER(ctypes.c_void_p)),
    ("children", ctypes.POINTER(ctypes.POINTER(_CArrowArray))),
    ("dictionary", ctypes.POINTER(_CArrowArray)),
    ("release", ctypes.CFUNCTYPE(None, ctypes.POINTER(_CArrowArray))),
    ("private_data", ctypes.c_void_p),
]


class _CArrowStream(ctypes.Structure):
    pass


_CArrowStream._fields_ = [
    ("get_schema", ctypes.c_void_p),
    ("get_next", ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(_CArrowStream), ctypes.POINTER(_CArrowArray))),
    ("get_last_error", ctypes.c_void_p),
    ("release", ctypes.CFUNCTYPE(None, ctypes.POINTER(_CArrowStream))),
    ("private_data", ctypes.c_void_p),
]


def _consume_arrow_scalar_stream(stream: object) -> tuple[int, int, float]:
    cap = stream.__arrow_c_stream__()  # type: ignore[attr-defined]
    get_ptr = ctypes.pythonapi.PyCapsule_GetPointer
    get_ptr.restype = ctypes.c_void_p
    get_ptr.argtypes = [ctypes.py_object, ctypes.c_char_p]
    stream_ptr = ctypes.cast(get_ptr(cap, b"arrow_array_stream"), ctypes.POINTER(_CArrowStream))
    batch = _CArrowArray()
    rc = stream_ptr.contents.get_next(stream_ptr, ctypes.byref(batch))
    assert rc == 0 and batch.length == 1 and batch.n_children == 2
    val_a = ctypes.c_int32.from_address(batch.children[0].contents.buffers[1]).value
    val_b = ctypes.c_double.from_address(batch.children[1].contents.buffers[1]).value
    batch.release(ctypes.byref(batch))
    eof = _CArrowArray()
    assert stream_ptr.contents.get_next(stream_ptr, ctypes.byref(eof)) == 0
    assert not bool(eof.release)
    return 1, val_a, val_b


def test_arrow_stream_validates_variables_and_supports_scalars(tmp_path: pathlib.Path) -> None:
    nc4 = pytest.importorskip("netCDF4")

    src = tmp_path / "scalar_and_grid.nc"
    with nc4.Dataset(src, "w", format="NETCDF4") as ds:
        ds.createDimension("x", 4)
        vx = ds.createVariable("x", "f8", ("x",))
        vx[:] = np.arange(4, dtype=np.float64)
        vgrid = ds.createVariable("grid_temp", "f4", ("x",))
        vgrid[:] = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)

        vscal_a = ds.createVariable("scalar_a", "i4", ())
        vscal_a[()] = 42
        vscal_b = ds.createVariable("scalar_b", "f8", ())
        vscal_b[()] = 3.25

        cmpd_dt = np.dtype([("re", "<f4"), ("im", "<f4")])
        cmpd = ds.createCompoundType(cmpd_dt, "cplx")
        vcmp = ds.createVariable("cplx_var", cmpd, ("x",))
        arr = np.empty(4, dtype=cmpd_dt)
        arr["re"] = 1.0
        arr["im"] = 2.0
        vcmp[:] = arr

    with pytest.raises(ValueError, match="not found"):
        ext.open_arrow_stream(str(src), variables=["nonexistent"])

    with pytest.raises(ValueError, match="unsupported"):
        ext.open_arrow_stream(str(src), variables=["cplx_var"])

    with pytest.raises(ValueError, match="incompatible"):
        ext.open_arrow_stream(str(src), variables=["scalar_a", "grid_temp"])

    with pytest.raises(ValueError, match="incompatible"):
        ext.open_arrow_stream(str(src), variables=["grid_temp", "scalar_a"])

    stream = ext.open_arrow_stream(str(src), variables=["scalar_a", "scalar_b"])
    assert stream.column_names == ["scalar_a", "scalar_b"]
    rows, val_a, val_b = _consume_arrow_scalar_stream(stream)
    assert rows == 1 and val_a == 42 and val_b == pytest.approx(3.25)
    assert stream.pushdown_stats()["rows_emitted"] == 1

    try:
        pa = __import__("pyarrow")
    except ImportError:
        pa = None
    if pa is not None:
        stream_pa = ext.open_arrow_stream(str(src), variables=["scalar_a", "scalar_b"])
        table = pa.Table.from_batches(list(pa.RecordBatchReader.from_stream(stream_pa)))
        assert table.num_rows == 1
        assert table.column("scalar_a").to_pylist() == [42]
        assert table.column("scalar_b").to_pylist() == [3.25]


def test_io_concurrency_caps_across_single_mf_char_and_coalesced_reads(tmp_path: pathlib.Path) -> None:
    nc4 = pytest.importorskip("netCDF4")

    rng = np.random.default_rng(7)
    paths: list[str] = []
    expected_num: list[np.ndarray] = []
    expected_char: list[np.ndarray] = []
    for f_idx in range(3):
        p = tmp_path / f"part_{f_idx}.nc"
        num = rng.standard_normal((4, 16, 16)).astype(np.float32) + np.float32(f_idx * 100.0)
        ch = np.full((4, 6), fill_value=ord("A") + f_idx, dtype="S1")
        with nc4.Dataset(p, "w", format="NETCDF4") as ds:
            ds.createDimension("time", None)
            ds.createDimension("y", 16)
            ds.createDimension("x", 16)
            ds.createDimension("strlen", 6)
            vt = ds.createVariable("time", "i4", ("time",))
            vt[:] = np.arange(f_idx * 4, (f_idx + 1) * 4, dtype=np.int32)
            vn = ds.createVariable("temp", "f4", ("time", "y", "x"), chunksizes=(1, 8, 8), zlib=True)
            vn[:] = num
            vc = ds.createVariable("label", "S1", ("time", "strlen"), chunksizes=(1, 6))
            vc[:] = ch
        paths.append(str(p))
        expected_num.append(num)
        expected_char.append(ch)

    expected_concat = np.concatenate(expected_num, axis=0)

    # NcFileHandle with io_concurrency=1 across numeric, char, and read_many.
    handle = NcFileHandle.open(paths[0], num_threads=4, io_concurrency=1, io_prefetch_bytes=1024)
    np.testing.assert_array_equal(np.asarray(handle.read_variable("temp")), expected_num[0])
    np.testing.assert_array_equal(
        np.asarray(handle.read_slice("temp", [(True, 0, 4, 1), (True, 0, 16, 1), (True, 0, 16, 1)])),
        expected_num[0],
    )
    np.testing.assert_array_equal(
        np.asarray(handle.read_variable("label")).view("S1"),
        expected_char[0],
    )
    np.testing.assert_array_equal(
        np.asarray(handle.read_slice("label", [(True, 0, 3, 1), (True, 0, 6, 1)])).view("S1"),
        expected_char[0][:3],
    )
    many_res = handle.read_many([("temp", None, [], None), ("label", None, [], None)])
    np.testing.assert_array_equal(np.asarray(many_res[0]), expected_num[0])
    np.testing.assert_array_equal(np.asarray(many_res[1]), expected_char[0])

    # MfNcStore single-file slice (decoupled path), char outer slice, concat, and batch chunks.
    store = MfNcStore.open(
        paths,
        num_threads=4,
        io_concurrency=1,
        io_prefetch_bytes=1024,
        chunk_cache_bytes=0,
    )
    got_single = np.asarray(
        store.read_file_slice(0, "temp", [("s", 0, 4, 1), ("s", 0, 16, 1), ("s", 0, 16, 1)])
    )
    np.testing.assert_array_equal(got_single, expected_num[0])
    assert store.plan_summary()["decoupled_pipeline_runs"] >= 1

    got_char = np.asarray(store.read_file_slice(1, "label", [("a", [0, 2, 3]), ("s", 0, 6, 1)])).view("S1")
    np.testing.assert_array_equal(got_char, expected_char[1][[0, 2, 3], :])

    got_concat = np.asarray(
        store.read_concat_slice("temp", 0, [4, 4, 4], [("s", 0, 12, 1), ("s", 0, 16, 1), ("s", 0, 16, 1)])
    )
    np.testing.assert_array_equal(got_concat, expected_concat)

    batch = store.read_batch_chunks(0, [("temp", None, [], None), ("label", None, [], None)])
    np.testing.assert_array_equal(np.asarray(batch[0]), expected_num[0])
    np.testing.assert_array_equal(np.asarray(batch[1]), expected_char[0])

    # Sequential flat_threads=1 with io_concurrency=1 must skip prefetch_all cleanly.
    seq_store = MfNcStore.open(paths, num_threads=1, io_concurrency=1, io_prefetch_bytes=1024)
    got_seq = np.asarray(
        seq_store.read_concat_slice("temp", 0, [4, 4, 4], [("s", 0, 12, 1), ("s", 0, 16, 1), ("s", 0, 16, 1)])
    )
    np.testing.assert_array_equal(got_seq, expected_concat)


def test_gil_detach_arrow_lookups_and_editors(tmp_path: pathlib.Path) -> None:
    nc4 = pytest.importorskip("netCDF4")

    src = tmp_path / "gil_read.nc"
    with nc4.Dataset(src, "w", format="NETCDF4") as ds:
        ds.createDimension("x", 8)
        v = ds.createVariable("temp", "f4", ("x",), zlib=True, chunksizes=(4,))
        v.units = "K"
        v[:] = np.arange(8, dtype=np.float32)

    handle = NcFileHandle.open(str(src), num_threads=2)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = []
        for _ in range(4):

            def _arrow_export() -> int:
                holder = handle.variable_to_arrow("temp")
                assert holder.num_rows == 8
                schema_cap, arr_cap = holder.__arrow_c_array__()
                assert schema_cap is not None and arr_cap is not None
                return holder.num_rows

            futs.append(pool.submit(_arrow_export))
            futs.append(pool.submit(lambda: handle.variable_filters("temp")))
            futs.append(pool.submit(lambda: handle.variable_storage_meta("temp")))
            futs.append(pool.submit(lambda: handle.attribute_metadata("units", "temp")))
        for fut in futs:
            res = fut.result()
            assert res is not None

    edit_path = tmp_path / "edit_target.nc"
    with nc4.Dataset(edit_path, "w", format="NETCDF4") as ds:
        ds.createDimension("x", 4)
        v = ds.createVariable("base", "i4", ("x",))
        v[:] = np.array([1, 2, 3, 4], dtype=np.int32)

    ed = Nc4Editor.open(str(edit_path))
    ed.create_group("/sub")
    ed.add_dimension("y", 3)
    ed.add_variable("added", ["y"], "f4", raw_le_bytes=np.array([1.5, 2.5, 3.5], dtype="<f4").tobytes())
    ed.write_region("added", "f4", [1], [1], np.array([9.5], dtype="<f4").tobytes())
    ed.set_attribute("added", "units", "m")
    assert "added" in ed.variable_names()
    ed.close()

    with nc4.Dataset(edit_path, "r") as ds:
        np.testing.assert_allclose(ds["added"][:], [1.5, 9.5, 3.5])
        assert ds["added"].units == "m"

    zdir = tmp_path / "writer_meta.zarr"
    zw = NczarrWriterHandle.create(str(zdir), format="nczarr_v2")
    zw.create_group("grp")
    zw.define_dimension("grp", "x", 3)
    zw.set_group_attribute("grp", "title", "meta_test")
    vpath = zw.define_variable("grp", "arr", "<f4", ["x"], chunk_shape=[3])
    zw.write_variable(vpath, np.array([1.0, 2.0, 3.0], dtype="<f4").tobytes())
    zw.finish()

    zh = NczarrDatasetHandle.open_directory(str(zdir), num_threads=2)
    np.testing.assert_allclose(np.asarray(zh.read_variable("arr", group_path="grp")), [1.0, 2.0, 3.0])


def test_thread_budgets_diagnostics_and_manifest_extraction(tmp_path: pathlib.Path) -> None:
    nc4 = pytest.importorskip("netCDF4")

    files: list[str] = []
    for i in range(3):
        p = tmp_path / f"m_{i}.nc"
        with nc4.Dataset(p, "w", format="NETCDF4") as ds:
            ds.createDimension("x", 8)
            v = ds.createVariable("v", "f4", ("x",), chunksizes=(4,))
            v[:] = np.arange(8, dtype=np.float32)
        files.append(str(p))

    with scoped_threads(2):
        manifests = extract_chunk_manifests(files, parallel=True)
        assert len(manifests) == 3
        assert ext.current_scoped_threads() == 2

    with resource_budget(num_threads=1):
        manifests_seq = extract_chunk_manifests(files, parallel=True)
        assert len(manifests_seq) == 3

    env = dict(os.environ)
    env["NETCDFRUST_NUM_THREADS"] = "3"
    out = subprocess.check_output(
        [
            sys.executable,
            "-B",
            "-c",
            "import netcdfrust; print(netcdfrust.backend_info()['default_threads'])",
        ],
        env=env,
        text=True,
    )
    assert int(out.strip()) == 3


def test_nczarr_and_dap_schema_version_and_scalar_guards(tmp_path: pathlib.Path) -> None:
    zdir = tmp_path / "schema_test.zarr"
    zw = NczarrWriterHandle.create(str(zdir), format="nczarr_v2")
    zw.define_dimension("/", "x", 4)
    vp = zw.define_variable(
        "/",
        "temp",
        "<f4",
        ["x"],
        chunk_shape=[2],
        codecs=[{"name": "zlib", "level": 3}],
    )
    zw.write_variable(vp, np.array([1.0, 2.0, 3.0, 4.0], dtype="<f4").tobytes())
    sp = zw.define_variable("/", "scalar_v", "<i4", [], is_scalar=True)
    zw.write_variable(sp, np.array([7], dtype="<i4").tobytes())
    zw.finish()

    zh = NczarrDatasetHandle.open_directory(str(zdir))
    _d1, v1, _a1, _c1 = zh.group_metadata(schema_version=1)
    assert isinstance(v1[0], tuple)

    _d2, v2, _a2, _c2 = zh.group_metadata(schema_version=2)
    assert isinstance(v2, list)
    by_name = {entry["name"]: entry for entry in v2}
    assert by_name["temp"]["version"] == 2
    assert by_name["temp"]["storage"]["layout"] == "chunked"
    assert by_name["temp"]["storage"]["chunks"] == [2]
    assert by_name["temp"]["storage"]["filters"][0]["id"] == 1
    assert by_name["temp"]["storage"]["filters"][0]["level"] == 3
    assert by_name["scalar_v"]["storage"]["layout"] == "contiguous"

    walked = zh.walk_groups_metadata(schema_version=2)
    assert walked[0][0] == "/"
    assert isinstance(walked[0][2][0], dict)

    for bad in (0, 3):
        with pytest.raises(ValueError, match="schema_version"):
            zh.group_metadata(schema_version=bad)
        with pytest.raises(ValueError, match="schema_version"):
            zh.walk_groups_metadata(schema_version=bad)

    # Scalar slice/outer guards: empty allowed, non-empty rejected.
    assert int(np.asarray(zh.read_slice("scalar_v", [])).item()) == 7
    assert int(np.asarray(zh.read_outer("scalar_v", [])).item()) == 7
    with pytest.raises(ValueError):
        zh.read_slice("scalar_v", [(True, 0, 1, 1)])
    with pytest.raises(ValueError):
        zh.read_outer("scalar_v", [0])

    # Verify compat.Dataset / Group populates cleanly from NczarrDatasetHandle (schema_version=2).
    nc_ds = object.__new__(CompatDataset)
    CompatGroup.__init__(nc_ds, None, "/", "/")
    object.__setattr__(nc_ds, "_format", "NETCDF4")
    object.__setattr__(nc_ds, "_handle", zh)
    object.__setattr__(nc_ds, "_editor", None)
    object.__setattr__(nc_ds, "_closed", False)
    object.__setattr__(nc_ds, "_auto_mask", True)
    object.__setattr__(nc_ds, "_auto_scale", True)
    object.__setattr__(nc_ds, "_always_mask", False)
    nc_ds._populate_from_handle(zh)
    assert nc_ds.variables["temp"].chunking() == [2]
    assert nc_ds.variables["temp"].filters()["zlib"] is True
    object.__setattr__(nc_ds, "_closed", True)

    # DAP2 schema_version=1, schema_version=2, invalid schema_version, and compat.Group.
    grid = np.arange(6, dtype="<f4").reshape(2, 3)
    with _MockDapAndZarrServer(grid) as srv:
        dh = DapDatasetHandle.open(srv.url("/grid.nc"), version="dap2")
        _dd1, dv1, _da1, _dc1 = dh.group_metadata(schema_version=1)
        assert isinstance(dv1[0], tuple)
        _dd2, dv2, _da2, _dc2 = dh.group_metadata(schema_version=2)
        assert isinstance(dv2[0], dict) and dv2[0]["version"] == 2
        assert dv2[0]["storage"]["layout"] == "contiguous"
        dwalk = dh.walk_groups_metadata(schema_version=2)
        assert isinstance(dwalk[0][2][0], dict)
        for bad in (0, 3):
            with pytest.raises(ValueError, match="schema_version"):
                dh.group_metadata(schema_version=bad)
            with pytest.raises(ValueError, match="schema_version"):
                dh.walk_groups_metadata(schema_version=bad)

        dap_grp = CompatGroup(None, "/", "/")
        dap_grp._populate_from_handle(dh)
        assert "temp" in dap_grp.variables


def _assert_arrow_holder_buffers_aligned(
    holder: object,
    checks: tuple[tuple[int, type[ctypes._SimpleCData]], ...],
) -> None:
    schema_cap, arr_cap = holder.__arrow_c_array__()  # type: ignore[attr-defined]
    get_ptr = ctypes.pythonapi.PyCapsule_GetPointer
    get_ptr.restype = ctypes.c_void_p
    get_ptr.argtypes = [ctypes.py_object, ctypes.c_char_p]
    arr_ptr = ctypes.cast(get_ptr(arr_cap, b"arrow_array"), ctypes.POINTER(_CArrowArray))
    arr = arr_ptr.contents
    for buf_idx, ctype in checks:
        assert buf_idx < arr.n_buffers
        buf_addr = arr.buffers[buf_idx]
        assert buf_addr, f"expected non-null buffer[{buf_idx}]"
        assert buf_addr % ctypes.alignment(ctype) == 0
        assert buf_addr % 64 == 0
    del arr, arr_ptr, arr_cap, schema_cap


def test_arrow_exported_buffers_aligned_across_empty_and_non_empty(tmp_path: pathlib.Path) -> None:
    src = tmp_path / "arrow_aligned.nc"
    with CompatDataset(src, "w", format="NETCDF4") as ds:
        ds.createDimension("empty", None)
        ds.createDimension("n", 4)
        ds.createDimension("lat", 3)

        ds.createVariable("empty_f64", "f8", ("empty",))
        ds.createVariable("empty_f32", "f4", ("empty",))
        ds.createVariable("empty_i32", "i4", ("empty",))
        ds.createVariable("empty_str", str, ("empty",))

        v_f64 = ds.createVariable("vals_f64", "f8", ("n",))
        v_f64[:] = np.array([1.5, 2.5, 3.5, 4.5], dtype=np.float64)
        v_f32 = ds.createVariable("vals_f32", "f4", ("n",))
        v_f32[:] = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        v_i32 = ds.createVariable("vals_i32", "i4", ("n",))
        v_i32[:] = np.array([10, 20, 30, 40], dtype=np.int32)
        v_i16 = ds.createVariable("vals_i16", "i2", ("n",))
        v_i16[:] = np.array([1, 2, 3, 4], dtype=np.int16)
        v_str = ds.createVariable("vals_str", str, ("n",))
        v_str[:] = np.array(["a", "bb", "ccc", "dddd"], dtype=object)

        v_lat = ds.createVariable("lat", "f8", ("lat",))
        v_lat[:] = np.array([0.0, 5.0, 1.0], dtype=np.float64)
        v_grid = ds.createVariable("grid_f64", "f8", ("n", "lat"))
        v_grid[:] = np.arange(12, dtype=np.float64).reshape(4, 3)

    handle = NcFileHandle.open(str(src))
    try:
        # 0-length unlimited dimension and 0-length v[0:0] slices must export aligned pointers.
        for name, ctype in (
            ("empty_f64", ctypes.c_double),
            ("empty_f32", ctypes.c_float),
            ("empty_i32", ctypes.c_int32),
        ):
            _assert_arrow_holder_buffers_aligned(handle.variable_to_arrow(name), ((1, ctype),))

        _assert_arrow_holder_buffers_aligned(
            handle.variable_to_arrow("empty_str"),
            ((1, ctypes.c_int32), (2, ctypes.c_uint8)),
        )

        empty_slice = [(True, 0, 0, 1)]
        for name, ctype in (
            ("vals_f64", ctypes.c_double),
            ("vals_f32", ctypes.c_float),
            ("vals_i32", ctypes.c_int32),
            ("vals_i16", ctypes.c_int16),
        ):
            _assert_arrow_holder_buffers_aligned(
                handle.variable_to_arrow(name, selections=empty_slice),
                ((1, ctype),),
            )
            _assert_arrow_holder_buffers_aligned(handle.variable_to_arrow(name), ((1, ctype),))

        _assert_arrow_holder_buffers_aligned(
            handle.variable_to_arrow("vals_str", selections=empty_slice),
            ((1, ctypes.c_int32), (2, ctypes.c_uint8)),
        )
        _assert_arrow_holder_buffers_aligned(
            handle.variable_to_arrow("vals_str"),
            ((1, ctypes.c_int32), (2, ctypes.c_uint8)),
        )

        # Streaming export with non-contiguous inner gather (exercises take_owned_array).
        stream = ext.open_arrow_stream(
            str(src),
            variables=["grid_f64"],
            filters=[("lat", 0.0, 2.0)],
            row_group_rows=4,
        )
        cap = stream.__arrow_c_stream__()
        get_ptr = ctypes.pythonapi.PyCapsule_GetPointer
        get_ptr.restype = ctypes.c_void_p
        get_ptr.argtypes = [ctypes.py_object, ctypes.c_char_p]
        stream_ptr = ctypes.cast(get_ptr(cap, b"arrow_array_stream"), ctypes.POINTER(_CArrowStream))
        total_rows = 0
        while True:
            batch = _CArrowArray()
            rc = stream_ptr.contents.get_next(stream_ptr, ctypes.byref(batch))
            assert rc == 0
            if not bool(batch.release):
                break
            total_rows += batch.length
            for col_idx in range(batch.n_children):
                col = batch.children[col_idx].contents
                assert col.n_buffers >= 2
                val_addr = col.buffers[1]
                assert val_addr
                assert val_addr % ctypes.alignment(ctypes.c_double) == 0
                assert val_addr % 64 == 0
            batch.release(ctypes.byref(batch))
        assert total_rows == 8
        del stream_ptr, cap
        stream.close()

        try:
            pa = __import__("pyarrow")
        except ImportError:
            pa = None
        if pa is not None:
            assert pa.array(handle.variable_to_arrow("empty_f64")).to_pylist() == []
            assert pa.array(handle.variable_to_arrow("vals_f64", selections=empty_slice)).to_pylist() == []
            assert pa.array(handle.variable_to_arrow("vals_f64")).to_pylist() == [
                1.5,
                2.5,
                3.5,
                4.5,
            ]
            assert pa.array(handle.variable_to_arrow("vals_str", selections=empty_slice)).to_pylist() == []
    finally:
        del handle
