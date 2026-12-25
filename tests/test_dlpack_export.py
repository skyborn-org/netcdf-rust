"""Tests for zero-copy DLPack v1.0, legacy DLPack, order preservation, and PEP 3118 export."""

from __future__ import annotations

import ctypes
import gc
import pathlib
import subprocess
import sys

import numpy as np
import pytest

import netcdfrust

netCDF4 = pytest.importorskip("netCDF4")

DLPACK_FLAG_READ_ONLY = 1 << 0
DLPACK_FLAG_IS_COPIED = 1 << 1
K_DL_CPU = 1
K_DL_INT = 0
K_DL_UINT = 1
K_DL_FLOAT = 2


class _DLPackVersion(ctypes.Structure):
    _fields_ = [("major", ctypes.c_int32), ("minor", ctypes.c_int32)]


class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]


class _DLDataType(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", _DLDevice),
        ("ndim", ctypes.c_int32),
        ("dtype", _DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


class _DLManagedTensor(ctypes.Structure):
    pass


_LEGACY_DELETER = ctypes.CFUNCTYPE(None, ctypes.POINTER(_DLManagedTensor))
_DLManagedTensor._fields_ = [
    ("dl_tensor", _DLTensor),
    ("manager_ctx", ctypes.c_void_p),
    ("deleter", _LEGACY_DELETER),
]


class _DLManagedTensorVersioned(ctypes.Structure):
    pass


_VERSIONED_DELETER = ctypes.CFUNCTYPE(None, ctypes.POINTER(_DLManagedTensorVersioned))
_DLManagedTensorVersioned._fields_ = [
    ("version", _DLPackVersion),
    ("manager_ctx", ctypes.c_void_p),
    ("deleter", _VERSIONED_DELETER),
    ("flags", ctypes.c_uint64),
    ("dl_tensor", _DLTensor),
]

_PY = ctypes.pythonapi
_PY.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
_PY.PyCapsule_GetPointer.restype = ctypes.c_void_p
_PY.PyCapsule_SetName.argtypes = [ctypes.py_object, ctypes.c_char_p]
_PY.PyCapsule_SetName.restype = ctypes.c_int
_PY.PyCapsule_GetName.argtypes = [ctypes.py_object]
_PY.PyCapsule_GetName.restype = ctypes.c_char_p


_DTYPE_SPECS = [
    ("v_i8", "i1", np.int8, K_DL_INT, 8),
    ("v_u8", "u1", np.uint8, K_DL_UINT, 8),
    ("v_i16", "i2", np.int16, K_DL_INT, 16),
    ("v_u16", "u2", np.uint16, K_DL_UINT, 16),
    ("v_i32", "i4", np.int32, K_DL_INT, 32),
    ("v_u32", "u4", np.uint32, K_DL_UINT, 32),
    ("v_i64", "i8", np.int64, K_DL_INT, 64),
    ("v_u64", "u8", np.uint64, K_DL_UINT, 64),
    ("v_f32", "f4", np.float32, K_DL_FLOAT, 32),
    ("v_f64", "f8", np.float64, K_DL_FLOAT, 64),
]


def _write_sample_nc(path: pathlib.Path) -> dict[str, np.ndarray]:
    expected: dict[str, np.ndarray] = {}
    with netCDF4.Dataset(path, "w", format="NETCDF4") as nc:
        nc.createDimension("y", 3)
        nc.createDimension("x", 4)
        nc.createDimension("z", 0)
        for name, nc_dt, np_dt, _code, _bits in _DTYPE_SPECS:
            arr = np.arange(12, dtype=np_dt).reshape(3, 4)
            v = nc.createVariable(name, nc_dt, ("y", "x"))
            v[:] = arr
            expected[name] = arr

        scalar = nc.createVariable("scalar_f64", "f8", ())
        scalar.assignValue(42.5)
        expected["scalar_f64"] = np.array(42.5, dtype=np.float64)

        empty_1d = nc.createVariable("empty_1d", "f4", ("z",))
        expected["empty_1d"] = np.empty((0,), dtype=np.float32)
        del empty_1d

        empty_2d = nc.createVariable("empty_2d", "i4", ("z", "x"))
        expected["empty_2d"] = np.empty((0, 4), dtype=np.int32)
        del empty_2d

        ch = nc.createVariable("chars", "S1", ("y",))
        ch[:] = np.array([b"a", b"b", b"c"], dtype="S1")

        txt = nc.createVariable("labels", str, ("y",))
        txt[0] = "alpha"
        txt[1] = "beta"
        txt[2] = "gamma"
    return expected


def test_dlpack_abi_version_and_all_dtypes_zero_copy(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "dlpack_dtypes.nc"
    expected = _write_sample_nc(path)
    handle = netcdfrust.NcFileHandle.open(str(path))
    assert netcdfrust.dlpack_abi_version() == (1, 0)
    baseline = netcdfrust.dlpack_live_buffer_count()

    for name, _nc_dt, np_dt, dl_code, dl_bits in _DTYPE_SPECS:
        tensor = netcdfrust.read_tensor(handle, name)
        assert tensor.__dlpack_device__() == (K_DL_CPU, 0)
        assert tensor.order == "C"
        assert tensor.is_c_contiguous is True
        assert tensor.shape == [3, 4]
        assert tensor.strides == [4, 1]

        np_arr = np.from_dlpack(tensor)
        assert np_arr.dtype == np_dt
        assert np_arr.ctypes.data == tensor.data_ptr
        np.testing.assert_array_equal(np_arr, expected[name])

        # Verify DLPack v1.0 versioned capsule layout via ctypes consumer.
        cap = tensor.__dlpack__(max_version=(1, 0), copy=False)
        assert _PY.PyCapsule_GetName(cap) == b"dltensor_versioned"
        raw_ptr = _PY.PyCapsule_GetPointer(cap, b"dltensor_versioned")
        managed = ctypes.cast(raw_ptr, ctypes.POINTER(_DLManagedTensorVersioned))
        assert managed.contents.version.major == 1
        assert managed.contents.version.minor == 0
        assert (managed.contents.flags & DLPACK_FLAG_READ_ONLY) != 0
        assert (managed.contents.flags & DLPACK_FLAG_IS_COPIED) == 0
        dt = managed.contents.dl_tensor.dtype
        assert (dt.code, dt.bits, dt.lanes) == (dl_code, dl_bits, 1)
        assert managed.contents.dl_tensor.data == tensor.data_ptr
        assert [managed.contents.dl_tensor.shape[i] for i in range(2)] == [3, 4]
        assert [managed.contents.dl_tensor.strides[i] for i in range(2)] == [4, 1]
        assert _PY.PyCapsule_SetName(cap, b"used_dltensor_versioned") == 0
        managed.contents.deleter(managed)
        del cap, np_arr, tensor

    # Char variable exports cleanly as uint8.
    char_t = netcdfrust.read_tensor(handle, "chars")
    np.testing.assert_array_equal(np.from_dlpack(char_t), np.frombuffer(b"abc", dtype=np.uint8))
    del char_t

    # Unsupported string dtype raises TypeError cleanly.
    with pytest.raises(TypeError, match="DLPack"):
        netcdfrust.read_tensor(handle, "labels")

    gc.collect()
    assert netcdfrust.dlpack_live_buffer_count() == baseline


def test_dlpack_legacy_fortran_strided_scalar_and_empty(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "dlpack_layouts.nc"
    expected = _write_sample_nc(path)
    handle = netcdfrust.NcFileHandle.open(str(path))
    baseline = netcdfrust.dlpack_live_buffer_count()

    # Fortran order read preserves column-major layout and element strides.
    f_tensor = netcdfrust.read_tensor(handle, "v_f32", order="F")
    assert f_tensor.order == "F"
    assert f_tensor.is_f_contiguous is True
    assert f_tensor.strides == [1, 3]
    f_np = np.from_dlpack(f_tensor)
    assert f_np.flags.f_contiguous is True
    assert f_np.ctypes.data == f_tensor.data_ptr
    np.testing.assert_array_equal(f_np, expected["v_f32"])

    # Zero-copy transpose flips shape and strides without copying.
    tr = f_tensor.transpose()
    assert tr.shape == [4, 3]
    assert tr.strides == [3, 1]
    assert tr.data_ptr == f_tensor.data_ptr
    tr_np = np.from_dlpack(tr)
    assert tr_np.ctypes.data == f_tensor.data_ptr
    np.testing.assert_array_equal(tr_np, expected["v_f32"].T)

    # Hyperslab selection + to_order conversion.
    sub = netcdfrust.read_tensor(
        handle,
        "v_i32",
        selections=[(True, 0, 3, 2), (True, 1, 4, 1)],
        order="C",
    )
    np.testing.assert_array_equal(np.from_dlpack(sub), expected["v_i32"][::2, 1:4])
    sub_f = sub.to_order("F")
    assert sub_f.is_f_contiguous is True
    np.testing.assert_array_equal(np.from_dlpack(sub_f), expected["v_i32"][::2, 1:4])

    # copy=True allocates a distinct buffer and sets IS_COPIED.
    cap_copy = netcdfrust.to_dlpack_capsule(f_tensor, max_version=(1, 0), copy=True)
    raw_copy = _PY.PyCapsule_GetPointer(cap_copy, b"dltensor_versioned")
    m_copy = ctypes.cast(raw_copy, ctypes.POINTER(_DLManagedTensorVersioned))
    assert (m_copy.contents.flags & DLPACK_FLAG_IS_COPIED) != 0
    assert m_copy.contents.dl_tensor.data != f_tensor.data_ptr
    assert _PY.PyCapsule_SetName(cap_copy, b"used_dltensor_versioned") == 0
    m_copy.contents.deleter(m_copy)

    # Legacy capsule when max_version is absent or < (1, 0).
    for mv in (None, (0, 8)):
        cap_leg = f_tensor.__dlpack__(max_version=mv)
        assert _PY.PyCapsule_GetName(cap_leg) == b"dltensor"
        raw_leg = _PY.PyCapsule_GetPointer(cap_leg, b"dltensor")
        m_leg = ctypes.cast(raw_leg, ctypes.POINTER(_DLManagedTensor))
        assert m_leg.contents.dl_tensor.data == f_tensor.data_ptr
        assert _PY.PyCapsule_SetName(cap_leg, b"used_dltensor") == 0
        m_leg.contents.deleter(m_leg)

    # One-shot read_dlpack direct transfer.
    direct_cap = netcdfrust.read_dlpack(handle, "v_f64", max_version=(1, 0), read_only=True)
    assert _PY.PyCapsule_GetName(direct_cap) == b"dltensor_versioned"
    raw_direct = _PY.PyCapsule_GetPointer(direct_cap, b"dltensor_versioned")
    m_direct = ctypes.cast(raw_direct, ctypes.POINTER(_DLManagedTensorVersioned))
    assert (m_direct.contents.flags & DLPACK_FLAG_READ_ONLY) != 0
    assert _PY.PyCapsule_SetName(direct_cap, b"used_dltensor_versioned") == 0
    m_direct.contents.deleter(m_direct)

    # 0-D scalar and empty arrays.
    sc = netcdfrust.read_tensor(handle, "scalar_f64")
    assert sc.shape == [] and sc.ndim == 0 and sc.size == 1
    sc_np = np.from_dlpack(sc)
    assert sc_np.shape == () and float(sc_np) == 42.5

    for empty_name, empty_shape in (("empty_1d", [0]), ("empty_2d", [0, 4])):
        emp = netcdfrust.read_tensor(handle, empty_name, order="F")
        assert emp.shape == empty_shape and emp.size == 0
        emp_np = np.from_dlpack(emp)
        assert list(emp_np.shape) == empty_shape

    del f_tensor, f_np, tr, tr_np, sub, sub_f, sc, sc_np, emp, emp_np
    gc.collect()
    assert netcdfrust.dlpack_live_buffer_count() == baseline


def test_pep3118_buffer_protocol_and_error_contracts(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "dlpack_buffer.nc"
    expected = _write_sample_nc(path)
    handle = netcdfrust.NcFileHandle.open(str(path))

    t_c = netcdfrust.read_tensor(handle, "v_f32", order="C", read_only=True)
    mv = memoryview(t_c)
    assert mv.readonly is True
    assert mv.shape == (3, 4)
    assert mv.strides == (16, 4)
    assert mv.format == "f"
    via_asarray = np.asarray(t_c)
    assert via_asarray.ctypes.data == t_c.data_ptr
    np.testing.assert_array_equal(via_asarray, expected["v_f32"])
    mv.release()

    t_f = netcdfrust.read_tensor(handle, "v_f32", order="F")
    mv_f = memoryview(t_f)
    assert mv_f.shape == (3, 4)
    assert mv_f.strides == (4, 12)
    mv_f.release()

    # Unsupported buffer flags / device / stream / order.
    with pytest.raises(BufferError):
        t_c.__dlpack__(dl_device=(2, 0), copy=False)
    with pytest.raises(ValueError):
        t_c.__dlpack__(dl_device=(2, 0), copy=True)
    with pytest.raises(ValueError):
        t_c.__dlpack__(stream=1)
    with pytest.raises(ValueError):
        netcdfrust.read_tensor(handle, "v_f32", order="Z")

    ro_view = t_f.read_only_view()
    assert ro_view.read_only is True and ro_view.data_ptr == t_f.data_ptr


def test_dlpack_lifetime_stress_zero_leaks(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "dlpack_stress.nc"
    _write_sample_nc(path)
    handle = netcdfrust.NcFileHandle.open(str(path))
    baseline = netcdfrust.dlpack_live_buffer_count()

    tensor = netcdfrust.read_tensor(handle, "v_f64")
    for idx in range(500):
        # Unconsumed versioned and legacy capsules collected immediately.
        _u1 = tensor.__dlpack__(max_version=(1, 0), copy=(idx % 3 == 0))
        _u2 = tensor.__dlpack__(max_version=None, copy=(idx % 5 == 0))
        del _u1, _u2
        # Consumed via NumPy.
        arr = np.from_dlpack(tensor)
        assert arr.ctypes.data == tensor.data_ptr
        del arr
        # Consumed direct read_dlpack (unconsumed on even, consumed via ctypes on odd).
        cap = netcdfrust.read_dlpack(handle, "v_i32", max_version=(1, 0), read_only=(idx % 2 == 0))
        if idx % 2 == 1:
            raw = _PY.PyCapsule_GetPointer(cap, b"dltensor_versioned")
            managed = ctypes.cast(raw, ctypes.POINTER(_DLManagedTensorVersioned))
            assert _PY.PyCapsule_SetName(cap, b"used_dltensor_versioned") == 0
            managed.contents.deleter(managed)
        del cap

    # Dropping DlpackTensor while consumer still holds array must remain valid.
    live_arr = np.from_dlpack(tensor)
    del tensor
    gc.collect()
    assert netcdfrust.dlpack_live_buffer_count() == baseline + 1
    assert float(live_arr[2, 3]) == 11.0
    del live_arr
    gc.collect()
    assert netcdfrust.dlpack_live_buffer_count() == baseline


def test_dlpack_torch_interop_if_available(tmp_path: pathlib.Path) -> None:
    torch = pytest.importorskip("torch")
    path = tmp_path / "dlpack_torch.nc"
    expected = _write_sample_nc(path)
    handle = netcdfrust.NcFileHandle.open(str(path))
    baseline = netcdfrust.dlpack_live_buffer_count()

    for name in ("v_i8", "v_u8", "v_i16", "v_i32", "v_i64", "v_f32", "v_f64"):
        tensor = netcdfrust.read_tensor(handle, name)
        th = torch.from_dlpack(tensor)
        assert th.data_ptr() == tensor.data_ptr
        np.testing.assert_array_equal(th.numpy(), expected[name])
        del th, tensor

    f_t = netcdfrust.read_tensor(handle, "v_f32", order="F")
    th_f = torch.from_dlpack(f_t)
    assert th_f.data_ptr() == f_t.data_ptr
    assert th_f.stride() == (1, 3)
    np.testing.assert_array_equal(th_f.numpy(), expected["v_f32"])
    del th_f, f_t

    sc = netcdfrust.read_tensor(handle, "scalar_f64")
    th_sc = torch.from_dlpack(sc)
    assert th_sc.shape == ()
    assert float(th_sc.item()) == 42.5
    del th_sc, sc

    gc.collect()
    assert netcdfrust.dlpack_live_buffer_count() == baseline


def test_dlpack_module_lazy_imports() -> None:
    code = (
        "import sys\n"
        "import netcdfrust, netcdfrust.dlpack\n"
        "bad = [m for m in ('numpy', 'xarray', 'pandas', 'torch', 'jax', 'cupy') if m in sys.modules]\n"
        "assert not bad, bad\n"
    )
    res = subprocess.run(
        [sys.executable, "-B", "-c", code], capture_output=True, text=True, check=False
    )
    assert res.returncode == 0, res.stderr


def test_dlpack_unconsumed_capsule_destructor_clears_errors(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "dlpack_unconsumed.nc"
    _write_sample_nc(path)
    handle = netcdfrust.NcFileHandle.open(str(path))
    baseline = netcdfrust.dlpack_live_buffer_count()

    # Export unconsumed capsules (both legacy and versioned) and drop without consuming.
    for ver in (None, (1, 0)):
        t = netcdfrust.read_tensor(handle, "v_f32")
        cap = t.__dlpack__(max_version=ver) if ver is not None else t.__dlpack__()
        del cap, t

    gc.collect()
    # Ensure no dangling CPython exception was left by capsule destructors.
    assert int("123") == 123
    assert netcdfrust.dlpack_live_buffer_count() == baseline


def test_dlpack_cpu_read_tensor_and_read_dlpack_negative_selections(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "dlpack_neg_sel.nc"
    arr = np.arange(4 * 5 * 6, dtype=np.float32).reshape(4, 5, 6)
    with netcdfrust.Dataset(path, "w") as ds:
        ds.createDimension("z", 4)
        ds.createDimension("y", 5)
        ds.createDimension("x", 6)
        v = ds.createVariable("cube", "f4", ("z", "y", "x"), chunksizes=(2, 3, 3))
        v[:] = arr

    neg_sel = [(False, -1, 0, 1), (True, 1, -1, 2), (True, -4, -1, 1)]
    expected = arr[-1, 1:-1:2, -4:-1:1]

    with netcdfrust.open(path) as ds:
        t_cpu = netcdfrust.read_tensor(ds, "cube", selections=neg_sel, device="cpu")
        np.testing.assert_array_equal(np.from_dlpack(t_cpu), expected)

        cap_cpu = netcdfrust.read_dlpack(
            ds, "cube", selections=neg_sel, device="cpu", max_version=(1, 0)
        )
        assert _PY.PyCapsule_GetName(cap_cpu) == b"dltensor_versioned"
        raw_cap = _PY.PyCapsule_GetPointer(cap_cpu, b"dltensor_versioned")
        managed = ctypes.cast(raw_cap, ctypes.POINTER(_DLManagedTensorVersioned))
        dl_t = managed.contents.dl_tensor
        cap_shape = tuple(dl_t.shape[i] for i in range(dl_t.ndim))
        assert cap_shape == expected.shape
        cap_arr = np.ctypeslib.as_array(
            ctypes.cast(dl_t.data, ctypes.POINTER(ctypes.c_float)),
            shape=cap_shape,
        ).copy()
        assert _PY.PyCapsule_SetName(cap_cpu, b"used_dltensor_versioned") == 0
        managed.contents.deleter(managed)
        np.testing.assert_array_equal(cap_arr, expected)

        # Also verify negative selections when device is omitted (defaults to CPU).
        t_default = netcdfrust.read_tensor(ds, "cube", selections=neg_sel)
        np.testing.assert_array_equal(np.from_dlpack(t_default), expected)
