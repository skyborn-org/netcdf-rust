//! Zero-dependency pure-Rust Arrow C Data Interface and Arrow C Stream Interface
//! (`ArrowSchema`, `ArrowArray`, `ArrowArrayStream`) exported via PyCapsules.
//!
//! Conforms to the Apache Arrow C Data Interface ABI without any external Arrow
//! or C library dependencies.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::fmt;
use std::mem::MaybeUninit;
use std::ops::Deref;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::PyDict;

const ARROW_SCHEMA_CAPSULE_NAME: &CStr = c"arrow_schema";
const ARROW_ARRAY_CAPSULE_NAME: &CStr = c"arrow_array";
const ARROW_STREAM_CAPSULE_NAME: &CStr = c"arrow_array_stream";

const ARROW_FLAG_DICTIONARY_ORDERED: i64 = 1;
const ARROW_FLAG_NULLABLE: i64 = 2;

const ENOMEM_CODE: c_int = 12;
const EINVAL_CODE: c_int = 22;
const EIO_CODE: c_int = 5;

static LIVE_ARROW_BUFFERS: AtomicUsize = AtomicUsize::new(0);

/// Return `(major, minor)` protocol version for Arrow C Data Interface exports.
pub(crate) const fn arrow_abi_version() -> (i32, i32) {
    (1, 0)
}

/// Arrow C Data Interface `ArrowSchema` ABI struct.
#[repr(C)]
pub(crate) struct ArrowSchema {
    pub(crate) format: *const c_char,
    pub(crate) name: *const c_char,
    pub(crate) metadata: *const c_char,
    pub(crate) flags: i64,
    pub(crate) n_children: i64,
    pub(crate) children: *mut *mut ArrowSchema,
    pub(crate) dictionary: *mut ArrowSchema,
    pub(crate) release: Option<unsafe extern "C" fn(*mut ArrowSchema)>,
    pub(crate) private_data: *mut c_void,
}

/// Arrow C Data Interface `ArrowArray` ABI struct.
#[repr(C)]
pub(crate) struct ArrowArray {
    pub(crate) length: i64,
    pub(crate) null_count: i64,
    pub(crate) offset: i64,
    pub(crate) n_buffers: i64,
    pub(crate) n_children: i64,
    pub(crate) buffers: *mut *const c_void,
    pub(crate) children: *mut *mut ArrowArray,
    pub(crate) dictionary: *mut ArrowArray,
    pub(crate) release: Option<unsafe extern "C" fn(*mut ArrowArray)>,
    pub(crate) private_data: *mut c_void,
}

/// Arrow C Stream Interface `ArrowArrayStream` ABI struct.
#[repr(C)]
pub(crate) struct ArrowArrayStream {
    pub(crate) get_schema:
        Option<unsafe extern "C" fn(*mut ArrowArrayStream, *mut ArrowSchema) -> c_int>,
    pub(crate) get_next:
        Option<unsafe extern "C" fn(*mut ArrowArrayStream, *mut ArrowArray) -> c_int>,
    pub(crate) get_last_error: Option<unsafe extern "C" fn(*mut ArrowArrayStream) -> *const c_char>,
    pub(crate) release: Option<unsafe extern "C" fn(*mut ArrowArrayStream)>,
    pub(crate) private_data: *mut c_void,
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(std::mem::size_of::<ArrowSchema>() == 72);
    assert!(std::mem::size_of::<ArrowArray>() == 80);
    assert!(std::mem::size_of::<ArrowArrayStream>() == 40);
};

/// Logical Arrow data types supported by the zero-dependency exporter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ArrowType {
    Int8,
    UInt8,
    Int16,
    UInt16,
    Int32,
    UInt32,
    Int64,
    UInt64,
    Float32,
    Float64,
    Utf8,
    Binary,
    Dictionary {
        index_type: Box<ArrowType>,
        value_type: Box<ArrowType>,
    },
    Struct(Vec<ArrowField>),
}

impl ArrowType {
    pub(crate) fn format_str(&self) -> &'static str {
        match self {
            ArrowType::Int8 => "c",
            ArrowType::UInt8 => "C",
            ArrowType::Int16 => "s",
            ArrowType::UInt16 => "S",
            ArrowType::Int32 => "i",
            ArrowType::UInt32 => "I",
            ArrowType::Int64 => "l",
            ArrowType::UInt64 => "L",
            ArrowType::Float32 => "f",
            ArrowType::Float64 => "g",
            ArrowType::Utf8 => "u",
            ArrowType::Binary => "z",
            ArrowType::Dictionary { index_type, .. } => index_type.format_str(),
            ArrowType::Struct(_) => "+s",
        }
    }

    pub(crate) fn label(&self) -> &'static str {
        match self {
            ArrowType::Int8 => "int8",
            ArrowType::UInt8 => "uint8",
            ArrowType::Int16 => "int16",
            ArrowType::UInt16 => "uint16",
            ArrowType::Int32 => "int32",
            ArrowType::UInt32 => "uint32",
            ArrowType::Int64 => "int64",
            ArrowType::UInt64 => "uint64",
            ArrowType::Float32 => "float32",
            ArrowType::Float64 => "float64",
            ArrowType::Utf8 => "utf8",
            ArrowType::Binary => "binary",
            ArrowType::Dictionary { .. } => "dictionary",
            ArrowType::Struct(_) => "struct",
        }
    }
}

/// Named field carrying optional Arrow binary metadata key-value pairs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ArrowField {
    pub(crate) name: String,
    pub(crate) dtype: ArrowType,
    pub(crate) nullable: bool,
    pub(crate) metadata: Vec<(String, String)>,
}

/// Pack `(key, value)` pairs using the Arrow C Data Interface metadata wire format.
fn encode_arrow_metadata(pairs: &[(String, String)]) -> Result<Option<Vec<u8>>, String> {
    if pairs.is_empty() {
        return Ok(None);
    }
    let count = i32::try_from(pairs.len())
        .map_err(|_| "Arrow metadata entry count exceeds i32".to_string())?;
    let mut buf = Vec::new();
    buf.extend_from_slice(&count.to_le_bytes());
    for (k, v) in pairs {
        let klen = i32::try_from(k.len())
            .map_err(|_| "Arrow metadata key length exceeds i32".to_string())?;
        let vlen = i32::try_from(v.len())
            .map_err(|_| "Arrow metadata value length exceeds i32".to_string())?;
        buf.extend_from_slice(&klen.to_le_bytes());
        buf.extend_from_slice(k.as_bytes());
        buf.extend_from_slice(&vlen.to_le_bytes());
        buf.extend_from_slice(v.as_bytes());
    }
    Ok(Some(buf))
}

struct SchemaPrivateData {
    format: CString,
    name: Option<CString>,
    metadata: Option<Vec<u8>>,
    children_ptrs: Vec<*mut ArrowSchema>,
    dictionary_ptr: *mut ArrowSchema,
}

unsafe extern "C" fn release_arrow_schema(schema: *mut ArrowSchema) {
    if schema.is_null() {
        return;
    }
    // SAFETY: Caller guarantees `schema` is a live pointer allocated by `export_arrow_schema_ptr`
    // or placed inside an `ArrowSchema` slot populated by `build_arrow_schema`.
    let release_fn = unsafe { (*schema).release };
    if release_fn.is_none() {
        return;
    }
    // SAFETY: Mark released before dropping owned allocations to keep release idempotent.
    let priv_ptr = unsafe {
        (*schema).release = None;
        (*schema).private_data.cast::<SchemaPrivateData>()
    };
    if !priv_ptr.is_null() {
        // SAFETY: `priv_ptr` was produced by `Box::into_raw` in `build_arrow_schema`.
        let priv_data = unsafe { Box::from_raw(priv_ptr) };
        for child_ptr in priv_data.children_ptrs {
            if !child_ptr.is_null() {
                // SAFETY: Each child pointer was created by `Box::into_raw(Box::new(child_schema))`.
                unsafe {
                    release_arrow_schema(child_ptr);
                    drop(Box::from_raw(child_ptr));
                }
            }
        }
        if !priv_data.dictionary_ptr.is_null() {
            // SAFETY: Dictionary schema was created by `Box::into_raw`.
            unsafe {
                release_arrow_schema(priv_data.dictionary_ptr);
                drop(Box::from_raw(priv_data.dictionary_ptr));
            }
        }
    }
    // SAFETY: Zero dangling fields after releasing private storage.
    unsafe {
        (*schema).format = ptr::null();
        (*schema).name = ptr::null();
        (*schema).metadata = ptr::null();
        (*schema).children = ptr::null_mut();
        (*schema).dictionary = ptr::null_mut();
        (*schema).private_data = ptr::null_mut();
    }
    LIVE_ARROW_BUFFERS.fetch_sub(1, Ordering::Relaxed);
}

fn build_arrow_schema(field: &ArrowField) -> Result<ArrowSchema, String> {
    let format =
        CString::new(field.dtype.format_str()).map_err(|_| "invalid Arrow format".to_string())?;
    let name = Some(
        CString::new(field.name.as_str())
            .map_err(|_| "Arrow field name contains NUL byte".to_string())?,
    );
    let metadata = encode_arrow_metadata(&field.metadata)?;

    let mut children_ptrs = Vec::new();
    let mut dictionary_ptr = ptr::null_mut();
    let mut flags = if field.nullable {
        ARROW_FLAG_NULLABLE
    } else {
        0
    };

    match &field.dtype {
        ArrowType::Struct(children) => {
            children_ptrs.reserve(children.len());
            for child in children {
                let child_schema = match build_arrow_schema(child) {
                    Ok(s) => s,
                    Err(err) => {
                        for p in children_ptrs.drain(..) {
                            // SAFETY: Each pushed pointer is owned and live.
                            unsafe {
                                release_arrow_schema(p);
                                drop(Box::from_raw(p));
                            }
                        }
                        return Err(err);
                    }
                };
                children_ptrs.push(Box::into_raw(Box::new(child_schema)));
            }
        }
        ArrowType::Dictionary { value_type, .. } => {
            flags &= !ARROW_FLAG_DICTIONARY_ORDERED;
            let val_field = ArrowField {
                name: String::new(),
                dtype: (**value_type).clone(),
                nullable: true,
                metadata: Vec::new(),
            };
            let dict_schema = build_arrow_schema(&val_field)?;
            dictionary_ptr = Box::into_raw(Box::new(dict_schema));
        }
        _ => {}
    }

    let n_children = i64::try_from(children_ptrs.len())
        .map_err(|_| "Arrow child count exceeds i64".to_string())?;
    let mut priv_box = Box::new(SchemaPrivateData {
        format,
        name,
        metadata,
        children_ptrs,
        dictionary_ptr,
    });

    let format_ptr = priv_box.format.as_ptr();
    let name_ptr = priv_box.name.as_ref().map_or(ptr::null(), |s| s.as_ptr());
    let metadata_ptr = priv_box
        .metadata
        .as_ref()
        .map_or(ptr::null(), |m| m.as_ptr().cast::<c_char>());
    let children_ptr = if priv_box.children_ptrs.is_empty() {
        ptr::null_mut()
    } else {
        priv_box.children_ptrs.as_mut_ptr()
    };
    let dict_ptr = priv_box.dictionary_ptr;

    LIVE_ARROW_BUFFERS.fetch_add(1, Ordering::Relaxed);
    Ok(ArrowSchema {
        format: format_ptr,
        name: name_ptr,
        metadata: metadata_ptr,
        flags,
        n_children,
        children: children_ptr,
        dictionary: dict_ptr,
        release: Some(release_arrow_schema),
        private_data: Box::into_raw(priv_box).cast::<c_void>(),
    })
}

#[repr(align(64))]
#[derive(Clone, Copy)]
struct Aligned64([u8; 64]);

static EMPTY_ALIGNED_64: Aligned64 = Aligned64([0u8; 64]);

/// 64-byte-aligned owned byte buffer for Arrow C Data Interface exports.
///
/// Empty buffers expose a 64-byte-aligned static sentinel rather than
/// `NonNull::dangling()` (`0x1`) so typed consumers checking `align_of::<T>()`
/// on zero-length arrays always observe an aligned, non-null pointer.
#[derive(Clone)]
pub(crate) struct AlignedArrowBuffer {
    blocks: Box<[Aligned64]>,
    byte_len: usize,
}

#[inline]
fn write_uninit_slice(dst: &mut [MaybeUninit<u8>], src: &[u8]) {
    debug_assert_eq!(dst.len(), src.len());
    // SAFETY: `src` is an initialized `[u8]` of length `src.len()`, and `MaybeUninit<u8>`
    // has identical size, alignment, and layout to `u8`.
    let src_uninit =
        unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<MaybeUninit<u8>>(), src.len()) };
    dst.copy_from_slice(src_uninit);
}

/// Safe append-only writer for initializing `AlignedArrowBuffer` payloads in place.
pub(crate) struct UninitByteWriter<'a> {
    dst: &'a mut [MaybeUninit<u8>],
    written: usize,
}

impl UninitByteWriter<'_> {
    #[inline]
    pub(crate) fn write_bytes(&mut self, src: &[u8]) -> Result<(), String> {
        let end = self
            .written
            .checked_add(src.len())
            .filter(|&e| e <= self.dst.len())
            .ok_or_else(|| "Arrow buffer write exceeds allocated capacity".to_string())?;
        write_uninit_slice(&mut self.dst[self.written..end], src);
        self.written = end;
        Ok(())
    }

    #[inline]
    pub(crate) fn fill(&mut self, byte: u8) {
        self.dst[self.written..].fill(MaybeUninit::new(byte));
        self.written = self.dst.len();
    }

    #[inline]
    pub(crate) fn written(&self) -> usize {
        self.written
    }
}

impl AlignedArrowBuffer {
    pub(crate) fn empty() -> Self {
        Self {
            blocks: Box::new([]),
            byte_len: 0,
        }
    }

    /// Allocate a 64-byte-aligned buffer of `byte_len` bytes, invoking `init`
    /// to initialize `0..byte_len` sequentially via [`UninitByteWriter`].
    /// Verifies `writer.written() == byte_len` before exposing the buffer and
    /// zeroes only the trailing padding bytes (`<= 63`) up to the 64-byte boundary.
    pub(crate) fn try_init<F>(byte_len: usize, init: F) -> Result<Self, String>
    where
        F: FnOnce(&mut UninitByteWriter<'_>) -> Result<(), String>,
    {
        if byte_len == 0 {
            return Ok(Self::empty());
        }
        let n_blocks = byte_len.div_ceil(64);
        let mut blocks: Vec<MaybeUninit<Aligned64>> = Vec::new();
        blocks
            .try_reserve_exact(n_blocks)
            .map_err(|_| "Arrow buffer allocation failed".to_string())?;
        let total_bytes = n_blocks * 64;
        // SAFETY: `try_reserve_exact(n_blocks)` allocated capacity for at least
        // `n_blocks` `Aligned64` blocks (`total_bytes` bytes), and viewing spare
        // capacity as `&mut [MaybeUninit<u8>]` requires no prior initialization.
        let uninit_bytes = unsafe {
            std::slice::from_raw_parts_mut(
                blocks.as_mut_ptr().cast::<MaybeUninit<u8>>(),
                total_bytes,
            )
        };
        let written = {
            let mut writer = UninitByteWriter {
                dst: &mut uninit_bytes[..byte_len],
                written: 0,
            };
            init(&mut writer)?;
            writer.written()
        };
        if written != byte_len {
            return Err(format!(
                "Arrow buffer initialization incomplete: wrote {written} of {byte_len} bytes"
            ));
        }
        for b in &mut uninit_bytes[byte_len..] {
            b.write(0);
        }
        // SAFETY: `written == byte_len` proves `0..byte_len` was initialized via
        // `UninitByteWriter`, and the loop initialized `byte_len..total_bytes`.
        unsafe { blocks.set_len(n_blocks) };
        let boxed_uninit: Box<[MaybeUninit<Aligned64>]> = blocks.into_boxed_slice();
        let raw_ptr = Box::into_raw(boxed_uninit).cast::<Aligned64>();
        let raw_slice = ptr::slice_from_raw_parts_mut(raw_ptr, n_blocks);
        // SAFETY: `MaybeUninit<Aligned64>` is `#[repr(transparent)]` over `Aligned64`
        // and all `n_blocks * 64` bytes are now initialized.
        let initialized = unsafe { Box::from_raw(raw_slice) };
        Ok(Self {
            blocks: initialized,
            byte_len,
        })
    }

    pub(crate) fn from_slice(src: &[u8]) -> Result<Self, String> {
        Self::try_init(src.len(), |w| w.write_bytes(src))
    }

    pub(crate) fn from_typed_vec<T: Copy>(mut values: Vec<T>) -> Result<Self, String> {
        let elem_size = std::mem::size_of::<T>();
        if elem_size == 0 || values.is_empty() {
            return Ok(Self::empty());
        }
        let byte_len = values
            .len()
            .checked_mul(elem_size)
            .ok_or_else(|| "Arrow buffer byte size overflow".to_string())?;
        // SAFETY: `T: Copy` guarantees `byte_len` initialized bytes starting at `values.as_ptr()`.
        let src = unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), byte_len) };
        let buf = Self::from_slice(src)?;
        values.clear();
        Ok(buf)
    }

    pub(crate) fn as_aligned_ptr(&self) -> *const u8 {
        if self.byte_len == 0 {
            EMPTY_ALIGNED_64.0.as_ptr()
        } else {
            self.blocks.as_ptr().cast::<u8>()
        }
    }

    pub(crate) fn as_slice(&self) -> &[u8] {
        if self.byte_len == 0 {
            return &[];
        }
        // SAFETY: `self.blocks` holds `self.byte_len.div_ceil(64) * 64 >= self.byte_len`
        // initialized `u8` bytes.
        unsafe { std::slice::from_raw_parts(self.blocks.as_ptr().cast::<u8>(), self.byte_len) }
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.byte_len == 0 {
            return &mut [];
        }
        // SAFETY: `self.blocks` holds `self.byte_len.div_ceil(64) * 64 >= self.byte_len`
        // uniquely owned initialized `u8` bytes.
        unsafe {
            std::slice::from_raw_parts_mut(self.blocks.as_mut_ptr().cast::<u8>(), self.byte_len)
        }
    }
}

impl Deref for AlignedArrowBuffer {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl fmt::Debug for AlignedArrowBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.as_slice(), f)
    }
}

/// Owned raw Arrow column payload ready for zero-copy export via `ArrowArray`.
#[derive(Debug)]
pub(crate) struct OwnedArrowArray {
    pub(crate) dtype: ArrowType,
    pub(crate) length: usize,
    pub(crate) null_count: usize,
    /// Valid 64-byte-aligned buffer payloads (`None` represents an omitted validity bitmap).
    pub(crate) buffers: Vec<Option<AlignedArrowBuffer>>,
    pub(crate) children: Vec<OwnedArrowArray>,
    pub(crate) dictionary: Option<Box<OwnedArrowArray>>,
}

impl OwnedArrowArray {
    pub(crate) fn primitive_from_buffer(
        dtype: ArrowType,
        length: usize,
        data: AlignedArrowBuffer,
        validity: Option<AlignedArrowBuffer>,
        null_count: usize,
    ) -> Self {
        Self {
            dtype,
            length,
            null_count,
            buffers: vec![validity, Some(data)],
            children: Vec::new(),
            dictionary: None,
        }
    }

    pub(crate) fn primitive<T: Copy>(
        dtype: ArrowType,
        values: Vec<T>,
        validity: Option<AlignedArrowBuffer>,
        null_count: usize,
    ) -> Result<Self, String> {
        let len = values.len();
        let bytes = AlignedArrowBuffer::from_typed_vec(values)?;
        Ok(Self::primitive_from_buffer(
            dtype, len, bytes, validity, null_count,
        ))
    }

    pub(crate) fn variable_width_buffers(
        dtype: ArrowType,
        length: usize,
        offsets: AlignedArrowBuffer,
        data: AlignedArrowBuffer,
        validity: Option<AlignedArrowBuffer>,
        null_count: usize,
    ) -> Self {
        Self {
            dtype,
            length,
            null_count,
            buffers: vec![validity, Some(offsets), Some(data)],
            children: Vec::new(),
            dictionary: None,
        }
    }

    pub(crate) fn utf8(
        items: &[String],
        validity: Option<AlignedArrowBuffer>,
        null_count: usize,
    ) -> Result<Self, String> {
        Self::variable_width_from_bytes(
            ArrowType::Utf8,
            items.iter().map(|s| s.as_bytes()),
            items.len(),
            validity,
            null_count,
        )
    }

    pub(crate) fn binary(
        items: &[Vec<u8>],
        validity: Option<AlignedArrowBuffer>,
        null_count: usize,
    ) -> Result<Self, String> {
        Self::variable_width_from_bytes(
            ArrowType::Binary,
            items.iter().map(Vec::as_slice),
            items.len(),
            validity,
            null_count,
        )
    }

    fn variable_width_from_bytes<'a>(
        dtype: ArrowType,
        items: impl Iterator<Item = &'a [u8]> + Clone,
        count: usize,
        validity: Option<AlignedArrowBuffer>,
        null_count: usize,
    ) -> Result<Self, String> {
        let label = dtype.label();
        let off_bytes_len = count
            .checked_add(1)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| format!("Arrow {label} offset buffer size overflow"))?;
        let mut total_bytes = 0usize;
        let offset_buf = AlignedArrowBuffer::try_init(off_bytes_len, |w| {
            w.write_bytes(&0i32.to_le_bytes())?;
            for bytes in items.clone() {
                total_bytes = total_bytes
                    .checked_add(bytes.len())
                    .ok_or_else(|| format!("Arrow {label} buffer size overflow"))?;
                let off = i32::try_from(total_bytes)
                    .map_err(|_| format!("Arrow {label} offset exceeds i32"))?;
                w.write_bytes(&off.to_le_bytes())?;
            }
            Ok(())
        })?;
        let data = AlignedArrowBuffer::try_init(total_bytes, |w| {
            for bytes in items {
                w.write_bytes(bytes)?;
            }
            Ok(())
        })?;
        Ok(Self::variable_width_buffers(
            dtype, count, offset_buf, data, validity, null_count,
        ))
    }

    pub(crate) fn dictionary(indices: OwnedArrowArray, dictionary: OwnedArrowArray) -> Self {
        let len = indices.length;
        let null_count = indices.null_count;
        let idx_type = indices.dtype.clone();
        let val_type = dictionary.dtype.clone();
        Self {
            dtype: ArrowType::Dictionary {
                index_type: Box::new(idx_type),
                value_type: Box::new(val_type),
            },
            length: len,
            null_count,
            buffers: indices.buffers,
            children: Vec::new(),
            dictionary: Some(Box::new(dictionary)),
        }
    }

    pub(crate) fn struct_batch(fields: Vec<ArrowField>, columns: Vec<OwnedArrowArray>) -> Self {
        let length = columns.first().map_or(0, |c| c.length);
        Self {
            dtype: ArrowType::Struct(fields),
            length,
            null_count: 0,
            buffers: vec![None],
            children: columns,
            dictionary: None,
        }
    }
}

/// Build a 64-byte-aligned LSB-first validity bitmap where `is_valid(i)` is `true`
/// for non-null rows. Returns `(None, 0)` when all rows are valid.
pub(crate) fn build_validity_bitmap(
    len: usize,
    mut is_valid: impl FnMut(usize) -> bool,
) -> Result<(Option<AlignedArrowBuffer>, usize), String> {
    let mut bitmap: Option<AlignedArrowBuffer> = None;
    let mut nulls = 0usize;
    for i in 0..len {
        if is_valid(i) {
            if let Some(ref mut bm) = bitmap {
                bm.as_mut_slice()[i / 8] |= 1u8 << (i % 8);
            }
        } else {
            let bm = match bitmap {
                Some(ref mut existing) => existing,
                None => {
                    let byte_len = len.div_ceil(8);
                    let mut buf = AlignedArrowBuffer::try_init(byte_len, |w| {
                        w.fill(0xFFu8);
                        Ok(())
                    })?;
                    let rem = len % 8;
                    if rem != 0 {
                        if let Some(last) = buf.as_mut_slice().last_mut() {
                            *last = (1u8 << rem) - 1;
                        }
                    }
                    bitmap.insert(buf)
                }
            };
            bm.as_mut_slice()[i / 8] &= !(1u8 << (i % 8));
            nulls = nulls.saturating_add(1);
        }
    }
    Ok((bitmap, nulls))
}

struct ArrayPrivateData {
    _buffers: Vec<Option<AlignedArrowBuffer>>,
    buffer_ptrs: Vec<*const c_void>,
    children_ptrs: Vec<*mut ArrowArray>,
    dictionary_ptr: *mut ArrowArray,
}

pub(crate) unsafe extern "C" fn release_arrow_array(arr: *mut ArrowArray) {
    if arr.is_null() {
        return;
    }
    // SAFETY: Caller guarantees `arr` is a live pointer built by `build_arrow_array`.
    let release_fn = unsafe { (*arr).release };
    if release_fn.is_none() {
        return;
    }
    // SAFETY: Mark released before freeing private buffers for idempotency.
    let priv_ptr = unsafe {
        (*arr).release = None;
        (*arr).private_data.cast::<ArrayPrivateData>()
    };
    if !priv_ptr.is_null() {
        // SAFETY: `priv_ptr` originated from `Box::into_raw` in `build_arrow_array`.
        let priv_data = unsafe { Box::from_raw(priv_ptr) };
        for child_ptr in priv_data.children_ptrs {
            if !child_ptr.is_null() {
                // SAFETY: Each child pointer was allocated with `Box::into_raw`.
                unsafe {
                    release_arrow_array(child_ptr);
                    drop(Box::from_raw(child_ptr));
                }
            }
        }
        if !priv_data.dictionary_ptr.is_null() {
            // SAFETY: Dictionary array pointer was allocated with `Box::into_raw`.
            unsafe {
                release_arrow_array(priv_data.dictionary_ptr);
                drop(Box::from_raw(priv_data.dictionary_ptr));
            }
        }
    }
    // SAFETY: Clear dangling pointers after private data drop.
    unsafe {
        (*arr).buffers = ptr::null_mut();
        (*arr).children = ptr::null_mut();
        (*arr).dictionary = ptr::null_mut();
        (*arr).private_data = ptr::null_mut();
    }
    LIVE_ARROW_BUFFERS.fetch_sub(1, Ordering::Relaxed);
}

pub(crate) fn build_arrow_array(owned: OwnedArrowArray) -> Result<ArrowArray, String> {
    let length = i64::try_from(owned.length).map_err(|_| "Arrow length exceeds i64".to_string())?;
    let null_count =
        i64::try_from(owned.null_count).map_err(|_| "Arrow null_count exceeds i64".to_string())?;
    let n_buffers = i64::try_from(owned.buffers.len())
        .map_err(|_| "Arrow buffer count exceeds i64".to_string())?;
    let n_children = i64::try_from(owned.children.len())
        .map_err(|_| "Arrow child count exceeds i64".to_string())?;

    let mut buffer_ptrs = Vec::with_capacity(owned.buffers.len());
    for opt_buf in &owned.buffers {
        let p = match opt_buf {
            Some(buf) => buf.as_aligned_ptr().cast::<c_void>(),
            None => ptr::null(),
        };
        buffer_ptrs.push(p);
    }

    let mut children_ptrs = Vec::with_capacity(owned.children.len());
    for child in owned.children {
        let child_arr = match build_arrow_array(child) {
            Ok(a) => a,
            Err(err) => {
                for cp in children_ptrs.drain(..) {
                    // SAFETY: Previously pushed child pointers are owned and live.
                    unsafe {
                        release_arrow_array(cp);
                        drop(Box::from_raw(cp));
                    }
                }
                return Err(err);
            }
        };
        children_ptrs.push(Box::into_raw(Box::new(child_arr)));
    }

    let dictionary_ptr = match owned.dictionary {
        Some(dict) => match build_arrow_array(*dict) {
            Ok(d) => Box::into_raw(Box::new(d)),
            Err(err) => {
                for cp in children_ptrs.drain(..) {
                    // SAFETY: Previously pushed child pointers are owned and live.
                    unsafe {
                        release_arrow_array(cp);
                        drop(Box::from_raw(cp));
                    }
                }
                return Err(err);
            }
        },
        None => ptr::null_mut(),
    };

    let mut priv_box = Box::new(ArrayPrivateData {
        _buffers: owned.buffers,
        buffer_ptrs,
        children_ptrs,
        dictionary_ptr,
    });
    let buffers_ptr = if priv_box.buffer_ptrs.is_empty() {
        ptr::null_mut()
    } else {
        priv_box.buffer_ptrs.as_mut_ptr()
    };
    let children_ptr = if priv_box.children_ptrs.is_empty() {
        ptr::null_mut()
    } else {
        priv_box.children_ptrs.as_mut_ptr()
    };
    let dict_ptr = priv_box.dictionary_ptr;

    LIVE_ARROW_BUFFERS.fetch_add(1, Ordering::Relaxed);
    Ok(ArrowArray {
        length,
        null_count,
        offset: 0,
        n_buffers,
        n_children,
        buffers: buffers_ptr,
        children: children_ptr,
        dictionary: dict_ptr,
        release: Some(release_arrow_array),
        private_data: Box::into_raw(priv_box).cast::<c_void>(),
    })
}

unsafe extern "C" fn capsule_drop_schema(capsule: *mut ffi::PyObject) {
    // SAFETY: PyCapsule destructor receives the live capsule created by `wrap_schema_capsule`.
    let raw = unsafe { ffi::PyCapsule_GetPointer(capsule, ARROW_SCHEMA_CAPSULE_NAME.as_ptr()) };
    if raw.is_null() {
        // SAFETY: Clear any error set when pointer lookup fails on an already-consumed capsule.
        unsafe { ffi::PyErr_Clear() };
        return;
    }
    let schema_ptr = raw.cast::<ArrowSchema>();
    // SAFETY: Pointer was allocated via `Box::into_raw` and not yet consumed.
    unsafe {
        release_arrow_schema(schema_ptr);
        drop(Box::from_raw(schema_ptr));
    }
}

unsafe extern "C" fn capsule_drop_array(capsule: *mut ffi::PyObject) {
    // SAFETY: PyCapsule destructor receives the live capsule created by `wrap_array_capsule`.
    let raw = unsafe { ffi::PyCapsule_GetPointer(capsule, ARROW_ARRAY_CAPSULE_NAME.as_ptr()) };
    if raw.is_null() {
        // SAFETY: Clear any error set when pointer lookup fails.
        unsafe { ffi::PyErr_Clear() };
        return;
    }
    let arr_ptr = raw.cast::<ArrowArray>();
    // SAFETY: Pointer was allocated via `Box::into_raw`.
    unsafe {
        release_arrow_array(arr_ptr);
        drop(Box::from_raw(arr_ptr));
    }
}

unsafe extern "C" fn capsule_drop_stream(capsule: *mut ffi::PyObject) {
    // SAFETY: PyCapsule destructor receives the live capsule created by `wrap_stream_capsule`.
    let raw = unsafe { ffi::PyCapsule_GetPointer(capsule, ARROW_STREAM_CAPSULE_NAME.as_ptr()) };
    if raw.is_null() {
        // SAFETY: Clear any error set when pointer lookup fails.
        unsafe { ffi::PyErr_Clear() };
        return;
    }
    let stream_ptr = raw.cast::<ArrowArrayStream>();
    // SAFETY: Stream was allocated via `Box::into_raw`.
    unsafe {
        if let Some(release_fn) = (*stream_ptr).release {
            release_fn(stream_ptr);
        }
        drop(Box::from_raw(stream_ptr));
    }
}

pub(crate) fn wrap_schema_capsule<'py>(py: Python<'py>, field: &ArrowField) -> PyResult<Py<PyAny>> {
    let schema = build_arrow_schema(field).map_err(PyValueError::new_err)?;
    let ptr = Box::into_raw(Box::new(schema));
    // SAFETY: `ptr` is valid and owned by the capsule until consumer takes ownership or destructor runs.
    let obj = unsafe {
        ffi::PyCapsule_New(
            ptr.cast::<c_void>(),
            ARROW_SCHEMA_CAPSULE_NAME.as_ptr(),
            Some(capsule_drop_schema),
        )
    };
    if obj.is_null() {
        // SAFETY: Reclaim allocation if Python failed to create capsule.
        unsafe {
            release_arrow_schema(ptr);
            drop(Box::from_raw(ptr));
        }
        return Err(PyErr::fetch(py));
    }
    // SAFETY: `PyCapsule_New` returns a new strong reference when non-null.
    Ok(unsafe { Bound::from_owned_ptr(py, obj) }.unbind())
}

pub(crate) fn wrap_array_capsule<'py>(
    py: Python<'py>,
    array: OwnedArrowArray,
) -> PyResult<Py<PyAny>> {
    let arr = build_arrow_array(array).map_err(PyValueError::new_err)?;
    let ptr = Box::into_raw(Box::new(arr));
    // SAFETY: `ptr` is valid and owned by the capsule until consumer releases it.
    let obj = unsafe {
        ffi::PyCapsule_New(
            ptr.cast::<c_void>(),
            ARROW_ARRAY_CAPSULE_NAME.as_ptr(),
            Some(capsule_drop_array),
        )
    };
    if obj.is_null() {
        // SAFETY: Reclaim allocation on capsule construction failure.
        unsafe {
            release_arrow_array(ptr);
            drop(Box::from_raw(ptr));
        }
        return Err(PyErr::fetch(py));
    }
    // SAFETY: `PyCapsule_New` returns a new strong reference when non-null.
    Ok(unsafe { Bound::from_owned_ptr(py, obj) }.unbind())
}

/// Producer trait implemented by pure-Rust streaming batch readers.
pub(crate) trait ArrowBatchProducer: Send {
    fn schema(&self) -> ArrowField;
    fn next_batch(&mut self) -> Result<Option<OwnedArrowArray>, String>;
}

struct StreamPrivateData {
    producer: Box<dyn ArrowBatchProducer>,
    last_error: Option<CString>,
}

unsafe extern "C" fn stream_get_schema(
    stream: *mut ArrowArrayStream,
    out: *mut ArrowSchema,
) -> c_int {
    if stream.is_null() || out.is_null() {
        return EIO_CODE;
    }
    // SAFETY: `stream` is live while caller holds the stream struct.
    let priv_ptr = unsafe { (*stream).private_data.cast::<StreamPrivateData>() };
    if priv_ptr.is_null() {
        return EIO_CODE;
    }
    // SAFETY: Arrow C Stream interface guarantees single-threaded consumer calls per stream.
    let priv_data = unsafe { &mut *priv_ptr };
    match build_arrow_schema(&priv_data.producer.schema()) {
        Ok(schema) => {
            // SAFETY: Caller provides a valid writable `ArrowSchema` pointer.
            unsafe { ptr::write(out, schema) };
            priv_data.last_error = None;
            0
        }
        Err(msg) => {
            priv_data.last_error = CString::new(msg).ok();
            // SAFETY: Mark `out->release = NULL` per Arrow spec on error.
            unsafe {
                (*out).release = None;
            }
            EINVAL_CODE
        }
    }
}

unsafe extern "C" fn stream_get_next(stream: *mut ArrowArrayStream, out: *mut ArrowArray) -> c_int {
    if stream.is_null() || out.is_null() {
        return EIO_CODE;
    }
    // SAFETY: `stream` is live while caller holds it.
    let priv_ptr = unsafe { (*stream).private_data.cast::<StreamPrivateData>() };
    if priv_ptr.is_null() {
        return EIO_CODE;
    }
    // SAFETY: Single-threaded consumer contract per Arrow C Stream interface.
    let priv_data = unsafe { &mut *priv_ptr };
    match priv_data.producer.next_batch() {
        Ok(Some(batch)) => match build_arrow_array(batch) {
            Ok(arr) => {
                // SAFETY: Caller provides a valid writable `ArrowArray` pointer.
                unsafe { ptr::write(out, arr) };
                priv_data.last_error = None;
                0
            }
            Err(msg) => {
                priv_data.last_error = CString::new(msg).ok();
                // SAFETY: Per Arrow spec, set release = NULL on error.
                unsafe { (*out).release = None };
                ENOMEM_CODE
            }
        },
        Ok(None) => {
            // End-of-stream marker: release = NULL and return 0.
            // SAFETY: Caller provides a valid writable `ArrowArray` pointer.
            unsafe {
                (*out).release = None;
                (*out).length = 0;
            }
            priv_data.last_error = None;
            0
        }
        Err(msg) => {
            priv_data.last_error = CString::new(msg).ok();
            // SAFETY: Per Arrow spec, set release = NULL on error.
            unsafe { (*out).release = None };
            EIO_CODE
        }
    }
}

unsafe extern "C" fn stream_get_last_error(stream: *mut ArrowArrayStream) -> *const c_char {
    if stream.is_null() {
        return ptr::null();
    }
    // SAFETY: `stream` is live while caller calls `get_last_error`.
    let priv_ptr = unsafe { (*stream).private_data.cast::<StreamPrivateData>() };
    if priv_ptr.is_null() {
        return ptr::null();
    }
    // SAFETY: Read-only borrow of `last_error` CString owned by stream.
    let priv_data = unsafe { &*priv_ptr };
    priv_data
        .last_error
        .as_ref()
        .map_or(ptr::null(), |s| s.as_ptr())
}

unsafe extern "C" fn stream_release(stream: *mut ArrowArrayStream) {
    if stream.is_null() {
        return;
    }
    // SAFETY: `stream` points to a valid `ArrowArrayStream`.
    let release_fn = unsafe { (*stream).release };
    if release_fn.is_none() {
        return;
    }
    // SAFETY: Mark released before dropping private state for idempotency.
    let priv_ptr = unsafe {
        (*stream).release = None;
        (*stream).private_data.cast::<StreamPrivateData>()
    };
    if !priv_ptr.is_null() {
        // SAFETY: `priv_ptr` came from `Box::into_raw`.
        unsafe { drop(Box::from_raw(priv_ptr)) };
    }
    // SAFETY: Clear function pointers and private_data pointer.
    unsafe {
        (*stream).get_schema = None;
        (*stream).get_next = None;
        (*stream).get_last_error = None;
        (*stream).private_data = ptr::null_mut();
    }
    LIVE_ARROW_BUFFERS.fetch_sub(1, Ordering::Relaxed);
}

pub(crate) fn wrap_stream_capsule<'py>(
    py: Python<'py>,
    producer: Box<dyn ArrowBatchProducer>,
) -> PyResult<Py<PyAny>> {
    let priv_data = Box::new(StreamPrivateData {
        producer,
        last_error: None,
    });
    let stream = Box::new(ArrowArrayStream {
        get_schema: Some(stream_get_schema),
        get_next: Some(stream_get_next),
        get_last_error: Some(stream_get_last_error),
        release: Some(stream_release),
        private_data: Box::into_raw(priv_data).cast::<c_void>(),
    });
    LIVE_ARROW_BUFFERS.fetch_add(1, Ordering::Relaxed);
    let ptr = Box::into_raw(stream);
    // SAFETY: `ptr` is valid and owned by the capsule until consumer takes ownership or destructor runs.
    let obj = unsafe {
        ffi::PyCapsule_New(
            ptr.cast::<c_void>(),
            ARROW_STREAM_CAPSULE_NAME.as_ptr(),
            Some(capsule_drop_stream),
        )
    };
    if obj.is_null() {
        // SAFETY: Reclaim allocation if capsule creation fails.
        unsafe {
            stream_release(ptr);
            drop(Box::from_raw(ptr));
        }
        return Err(PyErr::fetch(py));
    }
    // SAFETY: `PyCapsule_New` returns a new strong reference when non-null.
    Ok(unsafe { Bound::from_owned_ptr(py, obj) }.unbind())
}

/// Python holder exposing `__arrow_c_schema__` and `__arrow_c_array__` for one array.
#[pyclass(frozen, module = "netcdfrust._netcdfrust_rs")]
pub(crate) struct ArrowArrayHolder {
    field: ArrowField,
    array: Mutex<Option<OwnedArrowArray>>,
    num_rows: usize,
    null_count: usize,
}

impl ArrowArrayHolder {
    pub(crate) fn new(field: ArrowField, array: OwnedArrowArray) -> Self {
        let num_rows = array.length;
        let null_count = array.null_count;
        Self {
            field,
            array: Mutex::new(Some(array)),
            num_rows,
            null_count,
        }
    }
}

#[pymethods]
impl ArrowArrayHolder {
    #[getter]
    fn num_rows(&self) -> usize {
        self.num_rows
    }

    #[getter]
    fn null_count(&self) -> usize {
        self.null_count
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        self.field.dtype.label()
    }

    #[getter]
    fn name(&self) -> &str {
        &self.field.name
    }

    fn __arrow_c_schema__<'py>(&self, py: Python<'py>) -> PyResult<Py<PyAny>> {
        wrap_schema_capsule(py, &self.field)
    }

    #[pyo3(signature = (requested_schema=None))]
    fn __arrow_c_array__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<Bound<'py, PyAny>>,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let _ = requested_schema;
        let mut guard = self.array.lock().unwrap_or_else(|e| e.into_inner());
        let owned = guard
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("Arrow array capsule already consumed"))?;
        let schema_cap = wrap_schema_capsule(py, &self.field)?;
        let array_cap = wrap_array_capsule(py, owned)?;
        Ok((schema_cap, array_cap))
    }
}

/// Return count of live exported Arrow schema, array, and stream allocations.
#[pyfunction]
fn arrow_live_buffer_count() -> usize {
    LIVE_ARROW_BUFFERS.load(Ordering::Relaxed)
}

/// Return Arrow C Data Interface ABI metadata.
#[pyfunction]
fn arrow_abi_info<'py>(py: Python<'py>) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    let (maj, min) = arrow_abi_version();
    d.set_item("major", maj)?;
    d.set_item("minor", min)?;
    d.set_item("c_data_interface", true)?;
    d.set_item("c_stream_interface", true)?;
    d.set_item("zero_dependency", true)?;
    Ok(d.unbind())
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<ArrowArrayHolder>()?;
    m.add_function(wrap_pyfunction!(arrow_live_buffer_count, m)?)?;
    m.add_function(wrap_pyfunction!(arrow_abi_info, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_exported_buffers_aligned<T>(owned: OwnedArrowArray, buffer_indices: &[usize]) {
        let mut arr = build_arrow_array(owned).expect("build_arrow_array");
        for &idx in buffer_indices {
            assert!(
                idx < usize::try_from(arr.n_buffers).unwrap(),
                "missing buffer {idx}"
            );
            // SAFETY: `arr.buffers` points to `arr.n_buffers` entries owned by `arr`.
            let ptr = unsafe { *arr.buffers.add(idx) };
            assert!(!ptr.is_null(), "buffer {idx} should be non-null");
            assert_eq!(
                (ptr as usize) % std::mem::align_of::<T>(),
                0,
                "buffer {idx} pointer {ptr:p} misaligned for {}",
                std::any::type_name::<T>()
            );
            assert_eq!(
                (ptr as usize) % 64,
                0,
                "buffer {idx} pointer {ptr:p} not 64-byte aligned"
            );
        }
        // SAFETY: `arr` was produced by `build_arrow_array` and is released once.
        unsafe { release_arrow_array(&mut arr) };
    }

    #[test]
    fn primitive_empty_and_non_empty_buffers_are_64_byte_aligned() {
        assert_exported_buffers_aligned::<f64>(
            OwnedArrowArray::primitive(ArrowType::Float64, Vec::<f64>::new(), None, 0).unwrap(),
            &[1],
        );
        let (valid, nulls) = build_validity_bitmap(3, |i| i != 1).unwrap();
        assert_eq!(nulls, 1);
        assert_exported_buffers_aligned::<f64>(
            OwnedArrowArray::primitive(
                ArrowType::Float64,
                vec![1.25f64, 2.5f64, 3.75f64],
                valid,
                nulls,
            )
            .unwrap(),
            &[0, 1],
        );
        assert_exported_buffers_aligned::<f32>(
            OwnedArrowArray::primitive(ArrowType::Float32, Vec::<f32>::new(), None, 0).unwrap(),
            &[1],
        );
        assert_exported_buffers_aligned::<i64>(
            OwnedArrowArray::primitive(ArrowType::Int64, vec![7i64, 11i64], None, 0).unwrap(),
            &[1],
        );
        assert_exported_buffers_aligned::<i16>(
            OwnedArrowArray::primitive(ArrowType::Int16, vec![3i16], None, 0).unwrap(),
            &[1],
        );
    }

    #[test]
    fn variable_width_empty_and_non_empty_offsets_and_data_are_aligned() {
        let empty_utf8 = OwnedArrowArray::utf8(&[], None, 0).unwrap();
        assert_exported_buffers_aligned::<i32>(empty_utf8, &[1, 2]);

        let non_empty_utf8 =
            OwnedArrowArray::utf8(&["alpha".to_string(), "beta".to_string()], None, 0).unwrap();
        assert_exported_buffers_aligned::<i32>(non_empty_utf8, &[1, 2]);

        let empty_bin = OwnedArrowArray::binary(&[], None, 0).unwrap();
        assert_exported_buffers_aligned::<i32>(empty_bin, &[1, 2]);
    }

    #[test]
    fn try_init_rejects_incomplete_or_overflowing_writes() {
        assert!(AlignedArrowBuffer::try_init(8, |w| w.write_bytes(&[1, 2, 3])).is_err());
        assert!(AlignedArrowBuffer::try_init(4, |w| w.write_bytes(&[1, 2, 3, 4, 5])).is_err());
    }
}
