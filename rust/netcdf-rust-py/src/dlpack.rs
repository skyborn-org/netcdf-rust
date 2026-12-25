//! Pure-Rust DLPack v1.0 (`DLManagedTensorVersioned`) and legacy (`DLManagedTensor`)
//! zero-copy tensor exporter with C/Fortran-order stride preservation and PEP 3118 buffer export.
//!
//! Zero external C dependencies and zero mandatory ML framework dependencies.

use std::ffi::{c_char, c_int, c_void, CStr};
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use crate::ffi_detach::detach_scoped;

use ndarray::ArrayD;
use netcdf_core::{NcSliceInfo, NcType};
use netcdf_reader::{NcFile, NcReadable};
use pyo3::exceptions::{PyBufferError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;

use crate::nc_err_to_py;

/// DLPack ABI major version emitted for versioned capsules.
pub(crate) const DLPACK_MAJOR_VERSION: i32 = 1;
/// DLPack ABI minor version emitted for versioned capsules.
pub(crate) const DLPACK_MINOR_VERSION: i32 = 0;

/// DLPack device code for host CPU memory.
const K_DL_CPU: i32 = 1;
/// DLPack dtype codes per ABI specification.
const K_DL_INT: u8 = 0;
const K_DL_UINT: u8 = 1;
const K_DL_FLOAT: u8 = 2;

/// DLPack v1.0 tensor flag indicating read-only backing storage.
const DLPACK_FLAG_BITMASK_READ_ONLY: u64 = 1 << 0;
/// DLPack v1.0 tensor flag indicating a fresh copy was made on export.
const DLPACK_FLAG_BITMASK_IS_COPIED: u64 = 1 << 1;

const DLPACK_CAPSULE_NAME: &CStr = c"dltensor";
const DLPACK_VERSIONED_CAPSULE_NAME: &CStr = c"dltensor_versioned";

static LIVE_MANAGED_CONTEXTS: AtomicUsize = AtomicUsize::new(0);

/// DLPack ABI version pair.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DLPackVersion {
    major: i32,
    minor: i32,
}

/// DLPack device descriptor.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DLDevice {
    device_type: i32,
    device_id: i32,
}

/// DLPack element dtype descriptor.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DLDataType {
    code: u8,
    bits: u8,
    lanes: u16,
}

/// DLPack tensor descriptor (strides are in elements, not bytes).
#[repr(C)]
struct DLTensor {
    data: *mut c_void,
    device: DLDevice,
    ndim: i32,
    dtype: DLDataType,
    shape: *mut i64,
    strides: *mut i64,
    byte_offset: u64,
}

/// Legacy unversioned DLPack managed tensor (`"dltensor"` capsule).
#[repr(C)]
struct DLManagedTensor {
    dl_tensor: DLTensor,
    manager_ctx: *mut c_void,
    deleter: Option<unsafe extern "C" fn(*mut DLManagedTensor)>,
}

/// DLPack v1.0 versioned managed tensor (`"dltensor_versioned"` capsule).
#[repr(C)]
struct DLManagedTensorVersioned {
    version: DLPackVersion,
    manager_ctx: *mut c_void,
    deleter: Option<unsafe extern "C" fn(*mut DLManagedTensorVersioned)>,
    flags: u64,
    dl_tensor: DLTensor,
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(std::mem::size_of::<DLPackVersion>() == 8);
    assert!(std::mem::size_of::<DLDevice>() == 8);
    assert!(std::mem::size_of::<DLDataType>() == 4);
    assert!(std::mem::size_of::<DLTensor>() == 48);
    assert!(std::mem::size_of::<DLManagedTensor>() == 64);
    assert!(std::mem::size_of::<DLManagedTensorVersioned>() == 80);
};

/// Host memory layout order for contiguous tensor buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MemoryOrder {
    C,
    F,
}

impl MemoryOrder {
    pub(crate) fn parse(raw: &str) -> PyResult<Self> {
        match raw.trim().to_ascii_uppercase().as_str() {
            "C" => Ok(Self::C),
            "F" => Ok(Self::F),
            other => Err(PyValueError::new_err(format!(
                "unsupported order '{other}': expected 'C' or 'F'"
            ))),
        }
    }
}

/// Scalar numeric dtype tag stored in [`TensorStorage`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScalarKind {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    F32,
    F64,
}

impl ScalarKind {
    fn from_nc_type(dtype: &NcType) -> PyResult<Self> {
        match dtype {
            NcType::Byte => Ok(Self::I8),
            NcType::UByte | NcType::Char => Ok(Self::U8),
            NcType::Short => Ok(Self::I16),
            NcType::UShort => Ok(Self::U16),
            NcType::Int => Ok(Self::I32),
            NcType::UInt => Ok(Self::U32),
            NcType::Int64 => Ok(Self::I64),
            NcType::UInt64 => Ok(Self::U64),
            NcType::Float => Ok(Self::F32),
            NcType::Double => Ok(Self::F64),
            other => Err(PyTypeError::new_err(format!(
                "DLPack export does not support NetCDF dtype {other:?}"
            ))),
        }
    }

    fn itemsize(self) -> usize {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::I64 | Self::U64 | Self::F64 => 8,
        }
    }

    fn dl_dtype(self) -> DLDataType {
        let (code, bits) = match self {
            Self::I8 => (K_DL_INT, 8),
            Self::U8 => (K_DL_UINT, 8),
            Self::I16 => (K_DL_INT, 16),
            Self::U16 => (K_DL_UINT, 16),
            Self::I32 => (K_DL_INT, 32),
            Self::U32 => (K_DL_UINT, 32),
            Self::I64 => (K_DL_INT, 64),
            Self::U64 => (K_DL_UINT, 64),
            Self::F32 => (K_DL_FLOAT, 32),
            Self::F64 => (K_DL_FLOAT, 64),
        };
        DLDataType {
            code,
            bits,
            lanes: 1,
        }
    }

    fn dtype_name(self) -> &'static str {
        match self {
            Self::I8 => "int8",
            Self::U8 => "uint8",
            Self::I16 => "int16",
            Self::U16 => "uint16",
            Self::I32 => "int32",
            Self::U32 => "uint32",
            Self::I64 => "int64",
            Self::U64 => "uint64",
            Self::F32 => "float32",
            Self::F64 => "float64",
        }
    }

    fn pep3118_format(self) -> &'static CStr {
        match self {
            Self::I8 => c"b",
            Self::U8 => c"B",
            Self::I16 => c"h",
            Self::U16 => c"H",
            Self::I32 => c"i",
            Self::U32 => c"I",
            Self::I64 => c"q",
            Self::U64 => c"Q",
            Self::F32 => c"f",
            Self::F64 => c"d",
        }
    }
}

/// Type-erased, properly aligned contiguous backing storage for numeric tensors.
struct TensorStorage {
    kind: ScalarKind,
    byte_len: usize,
    ptr: *const u8,
    _owner: Box<dyn std::any::Any + Send + Sync>,
}

// SAFETY: `_owner` is `Send + Sync`, owns the immutable backing allocation behind
// `ptr`, and is never mutated after construction.
unsafe impl Send for TensorStorage {}
// SAFETY: `_owner` is `Send + Sync`, owns the immutable backing allocation behind
// `ptr`, and is never mutated after construction.
unsafe impl Sync for TensorStorage {}

trait StorageElement: Copy + Default + NcReadable + Send + Sync + 'static {
    const KIND: ScalarKind;
}

macro_rules! impl_storage_element {
    ($ty:ty, $kind:ident) => {
        impl StorageElement for $ty {
            const KIND: ScalarKind = ScalarKind::$kind;
        }
    };
}

impl_storage_element!(i8, I8);
impl_storage_element!(u8, U8);
impl_storage_element!(i16, I16);
impl_storage_element!(u16, U16);
impl_storage_element!(i32, I32);
impl_storage_element!(u32, U32);
impl_storage_element!(i64, I64);
impl_storage_element!(u64, U64);
impl_storage_element!(f32, F32);
impl_storage_element!(f64, F64);

fn contiguous_strides(shape: &[i64], order: MemoryOrder) -> Vec<i64> {
    if shape.is_empty() {
        return Vec::new();
    }
    let mut strides = vec![0i64; shape.len()];
    let mut running = 1i64;
    match order {
        MemoryOrder::C => {
            for idx in (0..shape.len()).rev() {
                strides[idx] = running;
                running = running.saturating_mul(shape[idx]);
            }
        }
        MemoryOrder::F => {
            for idx in 0..shape.len() {
                strides[idx] = running;
                running = running.saturating_mul(shape[idx]);
            }
        }
    }
    strides
}

fn check_contiguous(shape: &[i64], strides: &[i64], order: MemoryOrder) -> bool {
    if shape.is_empty() || shape.contains(&0) {
        return true;
    }
    let mut expected = 1i64;
    let check_axis = |idx: usize, expected: &mut i64| -> bool {
        let len = shape[idx];
        if len == 1 {
            return true;
        }
        if strides[idx] != *expected {
            return false;
        }
        *expected = expected.saturating_mul(len);
        true
    };
    match order {
        MemoryOrder::C => {
            for idx in (0..shape.len()).rev() {
                if !check_axis(idx, &mut expected) {
                    return false;
                }
            }
        }
        MemoryOrder::F => {
            for idx in 0..shape.len() {
                if !check_axis(idx, &mut expected) {
                    return false;
                }
            }
        }
    }
    true
}

fn dlpack_shape_and_strides(
    raw_shape: &[usize],
    order: MemoryOrder,
) -> PyResult<(Vec<i64>, MemoryOrder, Vec<i64>)> {
    let shape: Vec<i64> = raw_shape
        .iter()
        .map(|&d| i64::try_from(d))
        .collect::<Result<_, _>>()
        .map_err(|_| PyValueError::new_err("dimension exceeds i64"))?;
    let eff_order = if shape.len() <= 1 {
        MemoryOrder::C
    } else {
        order
    };
    let elem_strides = contiguous_strides(&shape, eff_order);
    Ok((shape, eff_order, elem_strides))
}

fn prepare_strided_copy(
    shape: &[i64],
    order: MemoryOrder,
) -> PyResult<(MemoryOrder, Vec<i64>, usize)> {
    let eff_order = if shape.len() <= 1 {
        MemoryOrder::C
    } else {
        order
    };
    let dst_strides = contiguous_strides(shape, eff_order);
    let total = shape.iter().try_fold(1usize, |acc, &d| {
        let dim = usize::try_from(d)
            .map_err(|_| PyValueError::new_err("negative dimension in tensor shape"))?;
        acc.checked_mul(dim)
            .ok_or_else(|| PyValueError::new_err("tensor element count overflows usize"))
    })?;
    Ok((eff_order, dst_strides, total))
}

#[inline(never)]
fn finish_c_storage(
    c_storage: TensorStorage,
    raw_shape: &[usize],
    order: MemoryOrder,
) -> PyResult<(TensorStorage, Vec<i64>, Vec<i64>)> {
    let (shape, eff_order, elem_strides) = dlpack_shape_and_strides(raw_shape, order)?;
    if eff_order == MemoryOrder::F && shape.len() > 1 && c_storage.byte_len > 0 {
        let c_strides = contiguous_strides(&shape, MemoryOrder::C);
        return c_storage.copy_with_order(&shape, &c_strides, 0, MemoryOrder::F);
    }
    Ok((c_storage, shape, elem_strides))
}

#[inline(never)]
fn ndarray_to_storage<T: StorageElement>(
    arr: ArrayD<T>,
    order: MemoryOrder,
) -> PyResult<(TensorStorage, Vec<i64>, Vec<i64>)> {
    let raw_shape = arr.shape().to_vec();
    let total_elems: usize = arr.len();
    let std_arr = if arr.is_standard_layout() {
        arr
    } else {
        arr.as_standard_layout().into_owned()
    };
    let (raw_vec, offset) = std_arr.into_raw_vec_and_offset();
    let boxed = if offset == Some(0) && raw_vec.len() == total_elems {
        raw_vec.into_boxed_slice()
    } else {
        let start = offset.unwrap_or(0);
        raw_vec[start..start + total_elems]
            .to_vec()
            .into_boxed_slice()
    };
    finish_c_storage(
        TensorStorage::from_typed_boxed(T::KIND, boxed),
        &raw_shape,
        order,
    )
}

#[inline(never)]
fn copy_strided_bytes(
    src: &[u8],
    kind: ScalarKind,
    shape: &[i64],
    src_strides: &[i64],
    elem_offset: usize,
    order: MemoryOrder,
) -> PyResult<(TensorStorage, Vec<i64>, Vec<i64>)> {
    let (eff_order, dst_strides, total) = prepare_strided_copy(shape, order)?;
    if total == 0 {
        return Ok((TensorStorage::empty(kind), shape.to_vec(), dst_strides));
    }
    let itemsize = kind.itemsize();
    let total_bytes = total
        .checked_mul(itemsize)
        .ok_or_else(|| PyValueError::new_err("tensor byte length overflows usize"))?;
    let mut words = vec![0u64; total_bytes.div_ceil(8)].into_boxed_slice();
    // SAFETY: `words` is uniquely owned, initialized, and has at least `total_bytes` bytes.
    let dst =
        unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), total_bytes) };
    if elem_offset == 0
        && src.len() == total_bytes
        && check_contiguous(shape, src_strides, eff_order)
    {
        dst.copy_from_slice(src);
        return Ok((
            TensorStorage::from_aligned_words(kind, words, total_bytes),
            shape.to_vec(),
            dst_strides,
        ));
    }
    let total_src_elems = src.len() / itemsize;
    let mut coords = vec![0i64; shape.len()];
    let rank = shape.len();
    for out_idx in 0..total {
        let mut idx = elem_offset as i128;
        for ax in 0..rank {
            idx += i128::from(coords[ax]) * i128::from(src_strides[ax]);
        }
        let u_idx = usize::try_from(idx)
            .ok()
            .filter(|&i| i < total_src_elems)
            .ok_or_else(|| PyValueError::new_err("strided tensor index out of bounds"))?;
        let s_off = u_idx * itemsize;
        let d_off = out_idx * itemsize;
        dst[d_off..d_off + itemsize].copy_from_slice(&src[s_off..s_off + itemsize]);
        match eff_order {
            MemoryOrder::C => {
                for ax in (0..rank).rev() {
                    coords[ax] += 1;
                    if coords[ax] < shape[ax] {
                        break;
                    }
                    coords[ax] = 0;
                }
            }
            MemoryOrder::F => {
                for ax in 0..rank {
                    coords[ax] += 1;
                    if coords[ax] < shape[ax] {
                        break;
                    }
                    coords[ax] = 0;
                }
            }
        }
    }
    Ok((
        TensorStorage::from_aligned_words(kind, words, total_bytes),
        shape.to_vec(),
        dst_strides,
    ))
}

impl TensorStorage {
    fn empty(kind: ScalarKind) -> Self {
        let words: Box<[u64]> = Box::new([]);
        let ptr = words.as_ptr().cast::<u8>();
        Self {
            kind,
            byte_len: 0,
            ptr,
            _owner: Box::new(words),
        }
    }

    fn from_aligned_words(kind: ScalarKind, words: Box<[u64]>, byte_len: usize) -> Self {
        let ptr = words.as_ptr().cast::<u8>();
        Self {
            kind,
            byte_len,
            ptr,
            _owner: Box::new(words),
        }
    }

    fn from_typed_boxed<T: Send + Sync + 'static>(kind: ScalarKind, boxed: Box<[T]>) -> Self {
        let ptr = boxed.as_ptr().cast::<u8>();
        let byte_len = std::mem::size_of_val(&*boxed);
        Self {
            kind,
            byte_len,
            ptr,
            _owner: Box::new(boxed),
        }
    }

    fn as_bytes(&self) -> &[u8] {
        if self.byte_len == 0 {
            return &[];
        }
        // SAFETY: `self.ptr` points to `self.byte_len` immutable initialized bytes owned by `self._owner`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.byte_len) }
    }

    fn dl_dtype(&self) -> DLDataType {
        self.kind.dl_dtype()
    }

    fn dtype_name(&self) -> &'static str {
        self.kind.dtype_name()
    }

    fn pep3118_format(&self) -> &'static CStr {
        self.kind.pep3118_format()
    }

    fn itemsize(&self) -> usize {
        self.kind.itemsize()
    }

    fn base_ptr(&self) -> *const c_void {
        self.ptr.cast::<c_void>()
    }

    fn copy_with_order(
        &self,
        shape: &[i64],
        strides: &[i64],
        byte_offset: usize,
        order: MemoryOrder,
    ) -> PyResult<(Self, Vec<i64>, Vec<i64>)> {
        let itemsize = self.itemsize();
        if byte_offset % itemsize != 0 {
            return Err(PyValueError::new_err(
                "tensor byte_offset is not aligned to element size",
            ));
        }
        let elem_offset = byte_offset / itemsize;
        copy_strided_bytes(
            self.as_bytes(),
            self.kind,
            shape,
            strides,
            elem_offset,
            order,
        )
    }
}

enum BufferOwner {
    Unique(TensorStorage),
    Shared(Arc<TensorStorage>),
}

impl BufferOwner {
    fn base_ptr(&self) -> *mut c_void {
        match self {
            Self::Unique(s) => s.base_ptr().cast_mut(),
            Self::Shared(s) => s.base_ptr().cast_mut(),
        }
    }

    fn dl_dtype(&self) -> DLDataType {
        match self {
            Self::Unique(s) => s.dl_dtype(),
            Self::Shared(s) => s.dl_dtype(),
        }
    }
}

struct ManagerCtx {
    _owner: BufferOwner,
    shape: Box<[i64]>,
    strides: Box<[i64]>,
}

impl ManagerCtx {
    fn new(owner: BufferOwner, shape: Box<[i64]>, strides: Box<[i64]>) -> Box<Self> {
        LIVE_MANAGED_CONTEXTS.fetch_add(1, Ordering::Relaxed);
        Box::new(Self {
            _owner: owner,
            shape,
            strides,
        })
    }
}

impl Drop for ManagerCtx {
    fn drop(&mut self) {
        LIVE_MANAGED_CONTEXTS.fetch_sub(1, Ordering::Relaxed);
    }
}

unsafe extern "C" fn delete_managed_versioned(self_ptr: *mut DLManagedTensorVersioned) {
    if self_ptr.is_null() {
        return;
    }
    // SAFETY: `self_ptr` was created via `Box::into_raw` in `build_versioned_capsule` and is
    // freed exactly once either by the consuming framework or by the unconsumed capsule destructor.
    let managed = unsafe { Box::from_raw(self_ptr) };
    if !managed.manager_ctx.is_null() {
        // SAFETY: `manager_ctx` was created via `Box::into_raw` from `ManagerCtx::new` and is
        // uniquely owned by `managed`.
        let _ctx = unsafe { Box::from_raw(managed.manager_ctx.cast::<ManagerCtx>()) };
    }
}

unsafe extern "C" fn delete_managed_legacy(self_ptr: *mut DLManagedTensor) {
    if self_ptr.is_null() {
        return;
    }
    // SAFETY: `self_ptr` was created via `Box::into_raw` in `build_legacy_capsule` and is
    // freed exactly once either by the consuming framework or by the unconsumed capsule destructor.
    let managed = unsafe { Box::from_raw(self_ptr) };
    if !managed.manager_ctx.is_null() {
        // SAFETY: `manager_ctx` was created via `Box::into_raw` from `ManagerCtx::new` and is
        // uniquely owned by `managed`.
        let _ctx = unsafe { Box::from_raw(managed.manager_ctx.cast::<ManagerCtx>()) };
    }
}

unsafe fn capsule_matches_name(capsule: *mut ffi::PyObject, expected: &CStr) -> bool {
    if capsule.is_null() {
        return false;
    }
    // SAFETY: `capsule` is a live `PyCapsule` passed by CPython during capsule finalization.
    let name_ptr = unsafe { ffi::PyCapsule_GetName(capsule) };
    if name_ptr.is_null() {
        // SAFETY: Clear any Python error set by `PyCapsule_GetName` when name lookup fails.
        unsafe { ffi::PyErr_Clear() };
        return false;
    }
    // SAFETY: `PyCapsule_GetName` returns a NUL-terminated C string owned by the capsule.
    unsafe { CStr::from_ptr(name_ptr) == expected }
}

unsafe extern "C" fn versioned_capsule_destructor(capsule: *mut ffi::PyObject) {
    // SAFETY: `capsule` is a valid `PyCapsule` finalized by CPython; we only invoke `deleter`
    // if the capsule name is still `"dltensor_versioned"` (unconsumed).
    if unsafe { capsule_matches_name(capsule, DLPACK_VERSIONED_CAPSULE_NAME) } {
        // SAFETY: name was verified to match `DLPACK_VERSIONED_CAPSULE_NAME`, so the pointer
        // belongs to a `Box<DLManagedTensorVersioned>` allocated by `build_versioned_capsule`.
        let ptr =
            unsafe { ffi::PyCapsule_GetPointer(capsule, DLPACK_VERSIONED_CAPSULE_NAME.as_ptr()) }
                .cast::<DLManagedTensorVersioned>();
        if ptr.is_null() {
            // SAFETY: Clear any error set when pointer lookup fails on an invalid/consumed capsule.
            unsafe { ffi::PyErr_Clear() };
            return;
        }
        // SAFETY: `ptr` is non-null and points to a valid unconsumed `DLManagedTensorVersioned`.
        if let Some(deleter) = unsafe { (*ptr).deleter } {
            // SAFETY: transferring final ownership of unconsumed managed tensor to `deleter`.
            unsafe { deleter(ptr) };
        }
    }
}

unsafe extern "C" fn legacy_capsule_destructor(capsule: *mut ffi::PyObject) {
    // SAFETY: `capsule` is a valid `PyCapsule` finalized by CPython; we only invoke `deleter`
    // if the capsule name is still `"dltensor"` (unconsumed).
    if unsafe { capsule_matches_name(capsule, DLPACK_CAPSULE_NAME) } {
        // SAFETY: name was verified to match `DLPACK_CAPSULE_NAME`, so the pointer belongs to
        // a `Box<DLManagedTensor>` allocated by `build_legacy_capsule`.
        let ptr = unsafe { ffi::PyCapsule_GetPointer(capsule, DLPACK_CAPSULE_NAME.as_ptr()) }
            .cast::<DLManagedTensor>();
        if ptr.is_null() {
            // SAFETY: Clear any error set when pointer lookup fails on an invalid/consumed capsule.
            unsafe { ffi::PyErr_Clear() };
            return;
        }
        // SAFETY: `ptr` is non-null and points to a valid unconsumed `DLManagedTensor`.
        if let Some(deleter) = unsafe { (*ptr).deleter } {
            // SAFETY: transferring final ownership of unconsumed managed tensor to `deleter`.
            unsafe { deleter(ptr) };
        }
    }
}

fn build_dl_tensor(ctx: &mut ManagerCtx, byte_offset: usize) -> PyResult<DLTensor> {
    let ndim = i32::try_from(ctx.shape.len())
        .map_err(|_| PyValueError::new_err("tensor rank exceeds i32"))?;
    let (shape_ptr, strides_ptr) = if ctx.shape.is_empty() {
        (ptr::null_mut(), ptr::null_mut())
    } else {
        (ctx.shape.as_mut_ptr(), ctx.strides.as_mut_ptr())
    };
    Ok(DLTensor {
        data: ctx._owner.base_ptr(),
        device: DLDevice {
            device_type: K_DL_CPU,
            device_id: 0,
        },
        ndim,
        dtype: ctx._owner.dl_dtype(),
        shape: shape_ptr,
        strides: strides_ptr,
        byte_offset: u64::try_from(byte_offset)
            .map_err(|_| PyValueError::new_err("byte_offset exceeds u64"))?,
    })
}

fn wrap_capsule<'py>(
    py: Python<'py>,
    ptr: *mut c_void,
    name: &'static CStr,
    destructor: ffi::PyCapsule_Destructor,
    on_failure: unsafe extern "C" fn(*mut c_void),
) -> PyResult<Py<PyAny>> {
    // SAFETY: `name` is a `'static` NUL-terminated C string, `ptr` is a valid heap allocation
    // owned by the capsule, and `destructor` safely releases it if unconsumed.
    let cap_ptr = unsafe { ffi::PyCapsule_New(ptr, name.as_ptr(), Some(destructor)) };
    if cap_ptr.is_null() {
        // SAFETY: capsule creation failed, so ownership of `ptr` remains here and must be freed.
        unsafe { on_failure(ptr) };
        return Err(PyErr::fetch(py));
    }
    // SAFETY: `cap_ptr` is a newly owned Python reference returned by `PyCapsule_New`.
    Ok(unsafe { Bound::from_owned_ptr(py, cap_ptr) }.unbind())
}

unsafe extern "C" fn free_versioned_on_err(ptr: *mut c_void) {
    // SAFETY: called only on `PyCapsule_New` failure with the raw `DLManagedTensorVersioned`.
    unsafe { delete_managed_versioned(ptr.cast::<DLManagedTensorVersioned>()) };
}

unsafe extern "C" fn free_legacy_on_err(ptr: *mut c_void) {
    // SAFETY: called only on `PyCapsule_New` failure with the raw `DLManagedTensor`.
    unsafe { delete_managed_legacy(ptr.cast::<DLManagedTensor>()) };
}

fn build_dlpack_capsule<'py>(
    py: Python<'py>,
    owner: BufferOwner,
    shape: Box<[i64]>,
    strides: Box<[i64]>,
    byte_offset: usize,
    use_versioned: bool,
    flags: u64,
) -> PyResult<Py<PyAny>> {
    let mut ctx = ManagerCtx::new(owner, shape, strides);
    let dl_tensor = build_dl_tensor(&mut ctx, byte_offset)?;
    let ctx_raw = Box::into_raw(ctx).cast::<c_void>();
    if use_versioned {
        let managed = Box::new(DLManagedTensorVersioned {
            version: DLPackVersion {
                major: DLPACK_MAJOR_VERSION,
                minor: DLPACK_MINOR_VERSION,
            },
            manager_ctx: ctx_raw,
            deleter: Some(delete_managed_versioned),
            flags,
            dl_tensor,
        });
        wrap_capsule(
            py,
            Box::into_raw(managed).cast::<c_void>(),
            DLPACK_VERSIONED_CAPSULE_NAME,
            versioned_capsule_destructor,
            free_versioned_on_err,
        )
    } else {
        let managed = Box::new(DLManagedTensor {
            dl_tensor,
            manager_ctx: ctx_raw,
            deleter: Some(delete_managed_legacy),
        });
        wrap_capsule(
            py,
            Box::into_raw(managed).cast::<c_void>(),
            DLPACK_CAPSULE_NAME,
            legacy_capsule_destructor,
            free_legacy_on_err,
        )
    }
}

type BufMeta = (Box<[ffi::Py_ssize_t]>, Box<[ffi::Py_ssize_t]>);

fn build_buf_meta(shape: &[i64], elem_strides: &[i64], itemsize: usize) -> PyResult<BufMeta> {
    let b_shape: Vec<ffi::Py_ssize_t> = shape
        .iter()
        .map(|&d| ffi::Py_ssize_t::try_from(d))
        .collect::<Result<_, _>>()
        .map_err(|_| PyValueError::new_err("shape exceeds Py_ssize_t"))?;
    let item = ffi::Py_ssize_t::try_from(itemsize)
        .map_err(|_| PyValueError::new_err("itemsize exceeds Py_ssize_t"))?;
    let b_strides: Vec<ffi::Py_ssize_t> = elem_strides
        .iter()
        .map(|&s| {
            ffi::Py_ssize_t::try_from(s)
                .ok()
                .and_then(|v| v.checked_mul(item))
                .ok_or_else(|| PyValueError::new_err("byte stride overflows Py_ssize_t"))
        })
        .collect::<PyResult<_>>()?;
    Ok((b_shape.into_boxed_slice(), b_strides.into_boxed_slice()))
}

fn compute_elem_count(shape: &[i64]) -> usize {
    shape
        .iter()
        .fold(1usize, |acc, &d| acc.saturating_mul(d.max(0) as usize))
}

/// Zero-copy CPU tensor view implementing DLPack v1.0 (`__dlpack__` / `__dlpack_device__`)
/// and the PEP 3118 buffer protocol.
#[pyclass(frozen, module = "netcdfrust._netcdfrust_rs")]
pub struct DlpackTensor {
    storage: Arc<TensorStorage>,
    shape: Box<[i64]>,
    elem_strides: Box<[i64]>,
    buf_shape: Box<[ffi::Py_ssize_t]>,
    buf_strides: Box<[ffi::Py_ssize_t]>,
    byte_offset: usize,
    read_only: bool,
}

impl DlpackTensor {
    fn from_storage(
        storage: TensorStorage,
        shape: Vec<i64>,
        elem_strides: Vec<i64>,
        byte_offset: usize,
        read_only: bool,
    ) -> PyResult<Self> {
        let (buf_shape, buf_strides) = build_buf_meta(&shape, &elem_strides, storage.itemsize())?;
        Ok(Self {
            storage: Arc::new(storage),
            shape: shape.into_boxed_slice(),
            elem_strides: elem_strides.into_boxed_slice(),
            buf_shape,
            buf_strides,
            byte_offset,
            read_only,
        })
    }

    fn effective_ptr(&self) -> *const u8 {
        // SAFETY: `self.byte_offset` is validated on construction and slicing to remain within
        // the backing allocation owned by `self.storage`.
        unsafe { self.storage.base_ptr().cast::<u8>().add(self.byte_offset) }
    }
}

#[pymethods]
impl DlpackTensor {
    #[getter]
    fn shape(&self) -> Vec<i64> {
        self.shape.to_vec()
    }

    #[getter]
    fn strides(&self) -> Vec<i64> {
        self.elem_strides.to_vec()
    }

    #[getter]
    fn byte_strides(&self) -> Vec<isize> {
        self.buf_strides.to_vec()
    }

    #[getter]
    fn ndim(&self) -> usize {
        self.shape.len()
    }

    #[getter]
    fn size(&self) -> usize {
        compute_elem_count(&self.shape)
    }

    #[getter]
    fn itemsize(&self) -> usize {
        self.storage.itemsize()
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        self.storage.dtype_name()
    }

    #[getter]
    fn read_only(&self) -> bool {
        self.read_only
    }

    #[getter]
    fn is_c_contiguous(&self) -> bool {
        check_contiguous(&self.shape, &self.elem_strides, MemoryOrder::C)
    }

    #[getter]
    fn is_f_contiguous(&self) -> bool {
        check_contiguous(&self.shape, &self.elem_strides, MemoryOrder::F)
    }

    #[getter]
    fn order(&self) -> &'static str {
        if self.is_c_contiguous() {
            "C"
        } else if self.is_f_contiguous() {
            "F"
        } else {
            "K"
        }
    }

    #[getter]
    fn data_ptr(&self) -> usize {
        self.effective_ptr() as usize
    }

    #[pyo3(signature = (order="C"))]
    fn to_order(&self, order: &str) -> PyResult<Self> {
        let target = MemoryOrder::parse(order)?;
        if check_contiguous(&self.shape, &self.elem_strides, target) {
            return Ok(Self {
                storage: Arc::clone(&self.storage),
                shape: self.shape.clone(),
                elem_strides: self.elem_strides.clone(),
                buf_shape: self.buf_shape.clone(),
                buf_strides: self.buf_strides.clone(),
                byte_offset: self.byte_offset,
                read_only: self.read_only,
            });
        }
        let (copied, shape, strides) = self.storage.copy_with_order(
            &self.shape,
            &self.elem_strides,
            self.byte_offset,
            target,
        )?;
        Self::from_storage(copied, shape, strides, 0, self.read_only)
    }

    /// Return a zero-copy view with reversed axes and strides.
    fn transpose(&self) -> PyResult<Self> {
        let mut shape = self.shape.to_vec();
        let mut strides = self.elem_strides.to_vec();
        shape.reverse();
        strides.reverse();
        let (buf_shape, buf_strides) = build_buf_meta(&shape, &strides, self.storage.itemsize())?;
        Ok(Self {
            storage: Arc::clone(&self.storage),
            shape: shape.into_boxed_slice(),
            elem_strides: strides.into_boxed_slice(),
            buf_shape,
            buf_strides,
            byte_offset: self.byte_offset,
            read_only: self.read_only,
        })
    }

    /// Return a zero-copy read-only view sharing the underlying backing buffer.
    fn read_only_view(&self) -> Self {
        Self {
            storage: Arc::clone(&self.storage),
            shape: self.shape.clone(),
            elem_strides: self.elem_strides.clone(),
            buf_shape: self.buf_shape.clone(),
            buf_strides: self.buf_strides.clone(),
            byte_offset: self.byte_offset,
            read_only: true,
        }
    }

    fn __dlpack_device__(&self) -> (i32, i32) {
        (K_DL_CPU, 0)
    }

    #[pyo3(signature = (*, stream=None, max_version=None, dl_device=None, copy=None))]
    fn __dlpack__<'py>(
        &self,
        py: Python<'py>,
        stream: Option<Bound<'py, PyAny>>,
        max_version: Option<(i32, i32)>,
        dl_device: Option<(i32, i32)>,
        copy: Option<bool>,
    ) -> PyResult<Py<PyAny>> {
        if let Some(s) = stream {
            if !s.is_none() {
                return Err(PyValueError::new_err(
                    "CPU DLPack export requires stream=None",
                ));
            }
        }
        if let Some(dev) = dl_device {
            if dev != (K_DL_CPU, 0) {
                let msg = format!(
                    "cannot export CPU tensor to requested DLPack device ({}, {})",
                    dev.0, dev.1
                );
                if copy == Some(false) {
                    return Err(PyBufferError::new_err(msg));
                }
                return Err(PyValueError::new_err(msg));
            }
        }
        let use_versioned = max_version.is_some_and(|(major, _)| major >= DLPACK_MAJOR_VERSION);
        if copy == Some(true) {
            let target_order = if self.is_f_contiguous() && !self.is_c_contiguous() {
                MemoryOrder::F
            } else {
                MemoryOrder::C
            };
            let (copied, shape, strides) = self.storage.copy_with_order(
                &self.shape,
                &self.elem_strides,
                self.byte_offset,
                target_order,
            )?;
            let mut flags = DLPACK_FLAG_BITMASK_IS_COPIED;
            if self.read_only {
                flags |= DLPACK_FLAG_BITMASK_READ_ONLY;
            }
            return build_dlpack_capsule(
                py,
                BufferOwner::Unique(copied),
                shape.into_boxed_slice(),
                strides.into_boxed_slice(),
                0,
                use_versioned,
                flags,
            );
        }
        // Shared zero-copy exports from the frozen `DlpackTensor` always advertise READ_ONLY
        // because multiple Python/framework views may alias the same `Arc` buffer. Use
        // `read_dlpack(..., read_only=False)` for unique ownership transfer without READ_ONLY.
        let flags = DLPACK_FLAG_BITMASK_READ_ONLY;
        build_dlpack_capsule(
            py,
            BufferOwner::Shared(Arc::clone(&self.storage)),
            self.shape.clone(),
            self.elem_strides.clone(),
            self.byte_offset,
            use_versioned,
            flags,
        )
    }

    unsafe fn __getbuffer__(
        slf: PyRef<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        if view.is_null() {
            return Err(PyBufferError::new_err(
                "null Py_buffer passed to __getbuffer__",
            ));
        }
        if (flags & ffi::PyBUF_WRITABLE) != 0 {
            return Err(PyBufferError::new_err(
                "DlpackTensor buffer view is read-only",
            ));
        }
        let is_c = slf.is_c_contiguous();
        let is_f = slf.is_f_contiguous();
        if (flags & ffi::PyBUF_C_CONTIGUOUS) == ffi::PyBUF_C_CONTIGUOUS && !is_c {
            return Err(PyBufferError::new_err("tensor is not C-contiguous"));
        }
        if (flags & ffi::PyBUF_F_CONTIGUOUS) == ffi::PyBUF_F_CONTIGUOUS && !is_f {
            return Err(PyBufferError::new_err("tensor is not F-contiguous"));
        }
        if (flags & ffi::PyBUF_ANY_CONTIGUOUS) == ffi::PyBUF_ANY_CONTIGUOUS && !is_c && !is_f {
            return Err(PyBufferError::new_err("tensor is not contiguous"));
        }
        if (flags & ffi::PyBUF_STRIDES) != ffi::PyBUF_STRIDES && !is_c {
            return Err(PyBufferError::new_err(
                "non-C-contiguous tensor requires PyBUF_STRIDES",
            ));
        }
        let itemsize = slf.storage.itemsize();
        let total_bytes = slf
            .size()
            .checked_mul(itemsize)
            .and_then(|n| ffi::Py_ssize_t::try_from(n).ok())
            .ok_or_else(|| PyBufferError::new_err("buffer byte length overflows Py_ssize_t"))?;
        let ndim = c_int::try_from(slf.shape.len())
            .map_err(|_| PyBufferError::new_err("tensor rank exceeds c_int"))?;
        let obj_ptr = slf.as_ptr();
        // SAFETY: `obj_ptr` is the live Python wrapper keeping `slf.storage`, `buf_shape`, and
        // `buf_strides` alive for the entire lifetime of this `Py_buffer`; `Py_INCREF` matches the
        // `Py_DECREF` performed by CPython's `PyBuffer_Release`.
        unsafe {
            ffi::Py_INCREF(obj_ptr);
            (*view).obj = obj_ptr;
            (*view).buf = slf.effective_ptr().cast_mut().cast::<c_void>();
            (*view).len = total_bytes;
            (*view).readonly = 1;
            (*view).itemsize = ffi::Py_ssize_t::try_from(itemsize).unwrap_or(1);
            (*view).format = if (flags & ffi::PyBUF_FORMAT) != 0 {
                slf.storage.pep3118_format().as_ptr().cast_mut() as *mut c_char
            } else {
                ptr::null_mut()
            };
            (*view).ndim = if (flags & ffi::PyBUF_ND) != 0 {
                ndim
            } else {
                0
            };
            (*view).shape = if ndim > 0 && (flags & ffi::PyBUF_ND) != 0 {
                slf.buf_shape.as_ptr().cast_mut()
            } else {
                ptr::null_mut()
            };
            (*view).strides = if ndim > 0 && (flags & ffi::PyBUF_STRIDES) == ffi::PyBUF_STRIDES {
                slf.buf_strides.as_ptr().cast_mut()
            } else {
                ptr::null_mut()
            };
            (*view).suboffsets = ptr::null_mut();
            (*view).internal = ptr::null_mut();
        }
        Ok(())
    }

    unsafe fn __releasebuffer__(_slf: PyRef<'_, Self>, _view: *mut ffi::Py_buffer) {
        // Backing storage, `buf_shape`, and `buf_strides` live on the frozen `DlpackTensor`
        // kept alive by `(*view).obj`, which CPython decrefs automatically after this call.
    }
}

#[inline(never)]
fn read_typed_storage<T: StorageElement>(
    py: Python<'_>,
    file: &Arc<NcFile>,
    var_path: String,
    sel: Option<NcSliceInfo>,
    order: MemoryOrder,
    threads: Option<usize>,
) -> PyResult<(TensorStorage, Vec<i64>, Vec<i64>)> {
    let file_cloned = Arc::clone(file);
    let arr = detach_scoped(py, threads, move || match sel.as_ref() {
        Some(slice_info) if threads == Some(1) => {
            file_cloned.read_variable_slice::<T>(&var_path, slice_info)
        }
        Some(slice_info) => file_cloned.read_variable_slice_parallel::<T>(&var_path, slice_info),
        None if threads == Some(1) => file_cloned.read_variable::<T>(&var_path),
        None => file_cloned.read_variable_parallel::<T>(&var_path),
    })
    .map_err(nc_err_to_py)?;
    ndarray_to_storage(arr, order)
}

fn read_char_storage(
    py: Python<'_>,
    file: &Arc<NcFile>,
    var_path: String,
    sel: Option<NcSliceInfo>,
    order: MemoryOrder,
    threads: Option<usize>,
) -> PyResult<(TensorStorage, Vec<i64>, Vec<i64>)> {
    let file_cloned = Arc::clone(file);
    let arr = detach_scoped(py, threads, move || match sel.as_ref() {
        Some(slice_info) if threads == Some(1) => {
            file_cloned.read_char_slice(&var_path, slice_info)
        }
        Some(slice_info) => file_cloned.read_char_slice_parallel(&var_path, slice_info),
        None if threads == Some(1) => file_cloned.read_char_bytes(&var_path),
        None => file_cloned.read_char_bytes_parallel(&var_path),
    })
    .map_err(nc_err_to_py)?;
    ndarray_to_storage(arr, order)
}

fn read_var_storage(
    py: Python<'_>,
    file: &Arc<NcFile>,
    full_path: String,
    sel: Option<NcSliceInfo>,
    out_shape: Option<Vec<usize>>,
    order: MemoryOrder,
    threads: Option<usize>,
) -> PyResult<(TensorStorage, Vec<i64>, Vec<i64>)> {
    let var = file.variable(&full_path).map_err(nc_err_to_py)?;
    let dtype = var.dtype.clone();
    if let Some(shape) = out_shape {
        if shape.contains(&0) {
            let empty_i64: Vec<i64> = shape
                .iter()
                .map(|&d| i64::try_from(d))
                .collect::<Result<_, _>>()
                .map_err(|_| PyValueError::new_err("dimension exceeds i64"))?;
            let eff_order = if empty_i64.len() <= 1 {
                MemoryOrder::C
            } else {
                order
            };
            let strides = contiguous_strides(&empty_i64, eff_order);
            let storage = TensorStorage::empty(ScalarKind::from_nc_type(&dtype)?);
            return Ok((storage, empty_i64, strides));
        }
    }
    let eff_sel = sel.filter(|s| !s.selections.is_empty());
    match dtype {
        NcType::Byte => read_typed_storage::<i8>(py, file, full_path, eff_sel, order, threads),
        NcType::UByte => read_typed_storage::<u8>(py, file, full_path, eff_sel, order, threads),
        NcType::Char => read_char_storage(py, file, full_path, eff_sel, order, threads),
        NcType::Short => read_typed_storage::<i16>(py, file, full_path, eff_sel, order, threads),
        NcType::UShort => read_typed_storage::<u16>(py, file, full_path, eff_sel, order, threads),
        NcType::Int => read_typed_storage::<i32>(py, file, full_path, eff_sel, order, threads),
        NcType::UInt => read_typed_storage::<u32>(py, file, full_path, eff_sel, order, threads),
        NcType::Int64 => read_typed_storage::<i64>(py, file, full_path, eff_sel, order, threads),
        NcType::UInt64 => read_typed_storage::<u64>(py, file, full_path, eff_sel, order, threads),
        NcType::Float => read_typed_storage::<f32>(py, file, full_path, eff_sel, order, threads),
        NcType::Double => read_typed_storage::<f64>(py, file, full_path, eff_sel, order, threads),
        other => Err(PyTypeError::new_err(format!(
            "DLPack export does not support NetCDF dtype {other:?}"
        ))),
    }
}

pub(crate) fn read_tensor(
    py: Python<'_>,
    file: &Arc<NcFile>,
    full_path: String,
    sel: Option<(NcSliceInfo, Vec<usize>)>,
    order: &str,
    read_only: bool,
    threads: Option<usize>,
) -> PyResult<DlpackTensor> {
    let mem_order = MemoryOrder::parse(order)?;
    let (sel_info, out_shape) = match sel {
        Some((s, o)) => (Some(s), Some(o)),
        None => (None, None),
    };
    let (storage, shape, strides) =
        read_var_storage(py, file, full_path, sel_info, out_shape, mem_order, threads)?;
    DlpackTensor::from_storage(storage, shape, strides, 0, read_only)
}

#[expect(
    clippy::too_many_arguments,
    reason = "exports direct DLPack capsule options matching __dlpack__ negotiation"
)]
pub(crate) fn read_dlpack<'py>(
    py: Python<'py>,
    file: &Arc<NcFile>,
    full_path: String,
    sel: Option<(NcSliceInfo, Vec<usize>)>,
    order: &str,
    read_only: bool,
    max_version: Option<(i32, i32)>,
    copy: Option<bool>,
    threads: Option<usize>,
) -> PyResult<Py<PyAny>> {
    let mem_order = MemoryOrder::parse(order)?;
    let (sel_info, out_shape) = match sel {
        Some((s, o)) => (Some(s), Some(o)),
        None => (None, None),
    };
    let (storage, shape, strides) =
        read_var_storage(py, file, full_path, sel_info, out_shape, mem_order, threads)?;
    let use_versioned = max_version.is_some_and(|(major, _)| major >= DLPACK_MAJOR_VERSION);
    let mut flags = 0u64;
    if read_only {
        flags |= DLPACK_FLAG_BITMASK_READ_ONLY;
    }
    if copy == Some(true) {
        flags |= DLPACK_FLAG_BITMASK_IS_COPIED;
    }
    build_dlpack_capsule(
        py,
        BufferOwner::Unique(storage),
        shape.into_boxed_slice(),
        strides.into_boxed_slice(),
        0,
        use_versioned,
        flags,
    )
}

/// Return the DLPack ABI version implemented by this build (`(major, minor)`).
#[pyfunction]
fn dlpack_abi_version() -> (i32, i32) {
    (DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION)
}

/// Return the number of currently live DLPack managed tensor contexts (for leak verification).
#[pyfunction]
fn dlpack_live_buffer_count() -> usize {
    LIVE_MANAGED_CONTEXTS.load(Ordering::Relaxed)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<DlpackTensor>()?;
    m.add_function(wrap_pyfunction!(dlpack_abi_version, m)?)?;
    m.add_function(wrap_pyfunction!(dlpack_live_buffer_count, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::IxDyn;

    #[test]
    fn contiguous_and_fortran_strides_match_spec() {
        let shape = vec![2i64, 3, 4];
        let c = contiguous_strides(&shape, MemoryOrder::C);
        let f = contiguous_strides(&shape, MemoryOrder::F);
        assert_eq!(c, vec![12, 4, 1]);
        assert_eq!(f, vec![1, 2, 6]);
        assert!(check_contiguous(&shape, &c, MemoryOrder::C));
        assert!(!check_contiguous(&shape, &c, MemoryOrder::F));
        assert!(check_contiguous(&shape, &f, MemoryOrder::F));
        assert!(!check_contiguous(&shape, &f, MemoryOrder::C));
        assert!(contiguous_strides(&[], MemoryOrder::C).is_empty());
        assert_eq!(contiguous_strides(&[0, 4], MemoryOrder::F), vec![1, 0]);
    }

    #[test]
    fn ndarray_order_conversion_preserves_values() {
        let arr =
            ArrayD::from_shape_vec(IxDyn(&[2, 3]), vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let (storage, shape, strides) = ndarray_to_storage(arr, MemoryOrder::F).unwrap();
        assert_eq!(shape, vec![2, 3]);
        assert_eq!(strides, vec![1, 2]);
        assert_eq!(storage.kind, ScalarKind::F32);
        let vals: Vec<f32> = storage
            .as_bytes()
            .chunks_exact(4)
            .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(vals, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    }
}
