//! Zero-dependency `extern "C"` WASM linear-memory ABI for browser JS/TS hosts.
//!
//! All session state lives inside a global `Mutex` table keyed by `u32` handles
//! (`0` indicates an error; inspect [`netcdf_wasm_last_error_ptr`] /
//! [`netcdf_wasm_last_error_len`]). Every exported function is safe against
//! panics and never invokes threads, filesystem APIs, or sockets.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use crate::cdl::WasmCdlOptions;
use crate::config::WasmRangeConfig;
use crate::error::{Result, WasmError};
use crate::inspect::{
    RemoteNetcdfSession, SessionStep, WasmChunkManifestRequest, WasmSliceValues,
    WasmTypedSliceRequest,
};

const STATUS_OK: i32 = 0;
const STATUS_NEED_RANGE: i32 = 1;
const STATUS_ERROR: i32 = -1;

enum BinarySliceBuf {
    Empty,
    #[cfg(target_endian = "little")]
    I8(Vec<i8>),
    #[cfg(target_endian = "little")]
    U8(Vec<u8>),
    #[cfg(target_endian = "little")]
    I16(Vec<i16>),
    #[cfg(target_endian = "little")]
    U16(Vec<u16>),
    #[cfg(target_endian = "little")]
    I32(Vec<i32>),
    #[cfg(target_endian = "little")]
    U32(Vec<u32>),
    #[cfg(target_endian = "little")]
    I64(Vec<i64>),
    #[cfg(target_endian = "little")]
    U64(Vec<u64>),
    #[cfg(target_endian = "little")]
    F32(Vec<f32>),
    #[cfg(target_endian = "little")]
    F64(Vec<f64>),
    #[cfg(not(target_endian = "little"))]
    AlignedBytes(Vec<u64>, usize),
}

impl BinarySliceBuf {
    fn from_values(values: WasmSliceValues) -> Self {
        #[cfg(target_endian = "little")]
        {
            match values {
                WasmSliceValues::F32(v) => Self::F32(v),
                WasmSliceValues::F64(v) => Self::F64(v),
                WasmSliceValues::I8(v) => Self::I8(v),
                WasmSliceValues::U8(v) | WasmSliceValues::Char(v) => Self::U8(v),
                WasmSliceValues::I16(v) => Self::I16(v),
                WasmSliceValues::U16(v) => Self::U16(v),
                WasmSliceValues::I32(v) => Self::I32(v),
                WasmSliceValues::U32(v) => Self::U32(v),
                WasmSliceValues::I64(v) => Self::I64(v),
                WasmSliceValues::U64(v) => Self::U64(v),
                WasmSliceValues::Strings(_) => Self::Empty,
            }
        }
        #[cfg(not(target_endian = "little"))]
        {
            let mut raw = Vec::new();
            match values {
                WasmSliceValues::F32(v) => {
                    for x in v {
                        raw.extend_from_slice(&x.to_le_bytes());
                    }
                }
                WasmSliceValues::F64(v) => {
                    for x in v {
                        raw.extend_from_slice(&x.to_le_bytes());
                    }
                }
                WasmSliceValues::I8(v) => {
                    for x in v {
                        raw.extend_from_slice(&x.to_le_bytes());
                    }
                }
                WasmSliceValues::U8(v) | WasmSliceValues::Char(v) => raw = v,
                WasmSliceValues::I16(v) => {
                    for x in v {
                        raw.extend_from_slice(&x.to_le_bytes());
                    }
                }
                WasmSliceValues::U16(v) => {
                    for x in v {
                        raw.extend_from_slice(&x.to_le_bytes());
                    }
                }
                WasmSliceValues::I32(v) => {
                    for x in v {
                        raw.extend_from_slice(&x.to_le_bytes());
                    }
                }
                WasmSliceValues::U32(v) => {
                    for x in v {
                        raw.extend_from_slice(&x.to_le_bytes());
                    }
                }
                WasmSliceValues::I64(v) => {
                    for x in v {
                        raw.extend_from_slice(&x.to_le_bytes());
                    }
                }
                WasmSliceValues::U64(v) => {
                    for x in v {
                        raw.extend_from_slice(&x.to_le_bytes());
                    }
                }
                WasmSliceValues::Strings(_) => return Self::Empty,
            }
            if raw.is_empty() {
                return Self::Empty;
            }
            let byte_len = raw.len();
            let mut words = Vec::with_capacity(byte_len.div_ceil(8));
            for chunk in raw.chunks(8) {
                let mut padded = [0u8; 8];
                padded[..chunk.len()].copy_from_slice(chunk);
                words.push(u64::from_ne_bytes(padded));
            }
            Self::AlignedBytes(words, byte_len)
        }
    }

    fn as_ptr_and_len(&self) -> (*const u8, usize) {
        #[cfg(target_endian = "little")]
        {
            match self {
                Self::Empty => (std::ptr::null(), 0),
                Self::I8(v) => slice_ptr_len(v),
                Self::U8(v) => slice_ptr_len(v),
                Self::I16(v) => slice_ptr_len(v),
                Self::U16(v) => slice_ptr_len(v),
                Self::I32(v) => slice_ptr_len(v),
                Self::U32(v) => slice_ptr_len(v),
                Self::I64(v) => slice_ptr_len(v),
                Self::U64(v) => slice_ptr_len(v),
                Self::F32(v) => slice_ptr_len(v),
                Self::F64(v) => slice_ptr_len(v),
            }
        }
        #[cfg(not(target_endian = "little"))]
        {
            match self {
                Self::Empty => (std::ptr::null(), 0),
                Self::AlignedBytes(words, byte_len) => {
                    if *byte_len == 0 {
                        (std::ptr::null(), 0)
                    } else {
                        (words.as_ptr().cast::<u8>(), *byte_len)
                    }
                }
            }
        }
    }
}

#[cfg(target_endian = "little")]
fn slice_ptr_len<T>(v: &[T]) -> (*const u8, usize) {
    if v.is_empty() {
        (std::ptr::null(), 0)
    } else {
        (
            v.as_ptr().cast::<u8>(),
            v.len().saturating_mul(std::mem::size_of::<T>()),
        )
    }
}

struct SessionSlot {
    session: RemoteNetcdfSession,
    pending_offset: u64,
    pending_len: usize,
    result_buf: Vec<u8>,
    binary: BinarySliceBuf,
}

impl SessionSlot {
    fn record_need_range(&mut self, offset: u64, len: usize) -> i32 {
        self.pending_offset = offset;
        self.pending_len = len;
        STATUS_NEED_RANGE
    }

    fn clear_pending(&mut self) {
        self.pending_offset = 0;
        self.pending_len = 0;
    }
}

struct AbiRegistry {
    next_handle: u32,
    sessions: HashMap<u32, SessionSlot>,
    last_error: Vec<u8>,
}

impl AbiRegistry {
    fn new() -> Self {
        Self {
            next_handle: 1,
            sessions: HashMap::new(),
            last_error: Vec::new(),
        }
    }

    fn set_error(&mut self, msg: impl Into<String>) {
        self.last_error = msg.into().into_bytes();
    }

    fn clear_error(&mut self) {
        self.last_error.clear();
    }
}

static REGISTRY: OnceLock<Mutex<AbiRegistry>> = OnceLock::new();

fn registry() -> &'static Mutex<AbiRegistry> {
    REGISTRY.get_or_init(|| Mutex::new(AbiRegistry::new()))
}

fn with_session_mut(handle: u32, f: impl FnOnce(&mut SessionSlot) -> Result<i32>) -> i32 {
    let Ok(mut guard) = registry().lock() else {
        return STATUS_ERROR;
    };
    guard.clear_error();
    let res = match guard.sessions.get_mut(&handle) {
        Some(slot) => f(slot),
        None => Err(WasmError::InvalidConfig(format!(
            "unknown session handle {handle}"
        ))),
    };
    match res {
        Ok(code) => code,
        Err(err) => {
            guard.set_error(err.to_string());
            STATUS_ERROR
        }
    }
}

fn read_session_field<T: Copy>(handle: u32, default: T, f: impl FnOnce(&SessionSlot) -> T) -> T {
    registry().lock().ok().map_or(default, |guard| {
        guard.sessions.get(&handle).map_or(default, f)
    })
}

unsafe fn read_byte_slice<'a>(ptr: *const u8, len: usize) -> Result<&'a [u8]> {
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err(WasmError::InvalidConfig(
            "null pointer passed with non-zero length".to_string(),
        ));
    }
    // SAFETY: Caller guarantees `ptr` is valid for `len` bytes inside WASM linear memory.
    Ok(unsafe { std::slice::from_raw_parts(ptr, len) })
}

unsafe fn read_utf8_slice<'a>(ptr: *const u8, len: usize) -> Result<&'a str> {
    // SAFETY: Caller satisfies `read_byte_slice` preconditions for `ptr..ptr+len`.
    let bytes = unsafe { read_byte_slice(ptr, len)? };
    std::str::from_utf8(bytes)
        .map_err(|err| WasmError::InvalidConfig(format!("invalid UTF-8 payload: {err}")))
}

/// Allocate `len` bytes inside WASM linear memory for host-to-guest writes.
#[no_mangle]
pub extern "C" fn netcdf_wasm_alloc(len: usize) -> *mut u8 {
    if len == 0 {
        return std::ptr::NonNull::<u8>::dangling().as_ptr();
    }
    let mut buf = Vec::<u8>::with_capacity(len);
    let ptr = buf.as_mut_ptr();
    std::mem::forget(buf);
    ptr
}

/// Free a buffer previously allocated by [`netcdf_wasm_alloc`].
///
/// # Safety
/// `ptr` must have been returned by [`netcdf_wasm_alloc`] with the exact same `len`.
#[no_mangle]
pub unsafe extern "C" fn netcdf_wasm_dealloc(ptr: *mut u8, len: usize) {
    if len == 0 || ptr.is_null() {
        return;
    }
    // SAFETY: Caller upholds that `(ptr, len)` came from `netcdf_wasm_alloc(len)`.
    let buf = unsafe { Vec::from_raw_parts(ptr, 0, len) };
    drop(buf);
}

/// Pointer to the UTF-8 bytes of the last ABI error message.
#[no_mangle]
pub extern "C" fn netcdf_wasm_last_error_ptr() -> *const u8 {
    let Ok(guard) = registry().lock() else {
        return std::ptr::null();
    };
    if guard.last_error.is_empty() {
        std::ptr::null()
    } else {
        guard.last_error.as_ptr()
    }
}

/// Byte length of the last ABI error message.
#[no_mangle]
pub extern "C" fn netcdf_wasm_last_error_len() -> usize {
    registry().lock().map_or(0, |guard| guard.last_error.len())
}

/// Create a new remote inspection session (`0` on error).
///
/// # Safety
/// When `config_json_len > 0`, `config_json_ptr` must reference `config_json_len` readable UTF-8 bytes.
#[no_mangle]
pub unsafe extern "C" fn netcdf_wasm_session_new(
    total_len: u64,
    config_json_ptr: *const u8,
    config_json_len: usize,
) -> u32 {
    let Ok(mut guard) = registry().lock() else {
        return 0;
    };
    guard.clear_error();
    // SAFETY: Caller satisfies UTF-8 buffer invariants documented on `netcdf_wasm_session_new`.
    let cfg_res = unsafe { read_utf8_slice(config_json_ptr, config_json_len) }.and_then(|json| {
        if json.trim().is_empty() {
            let cfg = WasmRangeConfig::default();
            cfg.validate()?;
            Ok(cfg)
        } else {
            WasmRangeConfig::from_json(json)
        }
    });
    let config = match cfg_res {
        Ok(c) => c,
        Err(err) => {
            guard.set_error(err.to_string());
            return 0;
        }
    };
    let session = match RemoteNetcdfSession::new(total_len, config) {
        Ok(s) => s,
        Err(err) => {
            guard.set_error(err.to_string());
            return 0;
        }
    };
    let handle = loop {
        let candidate = guard.next_handle;
        guard.next_handle = guard.next_handle.wrapping_add(1).max(1);
        if candidate != 0 && !guard.sessions.contains_key(&candidate) {
            break candidate;
        }
    };
    guard.sessions.insert(
        handle,
        SessionSlot {
            session,
            pending_offset: 0,
            pending_len: 0,
            result_buf: Vec::new(),
            binary: BinarySliceBuf::Empty,
        },
    );
    handle
}

/// Destroy a remote inspection session created by [`netcdf_wasm_session_new`].
#[no_mangle]
pub extern "C" fn netcdf_wasm_session_free(handle: u32) {
    if let Ok(mut guard) = registry().lock() {
        guard.sessions.remove(&handle);
    }
}

/// Seed an initial prefix starting at byte `0` (e.g., returned by length probing).
///
/// # Safety
/// When `data_len > 0`, `data_ptr` must reference `data_len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn netcdf_wasm_seed_prefix(
    handle: u32,
    data_ptr: *const u8,
    data_len: usize,
) -> i32 {
    // SAFETY: Caller satisfies byte buffer invariants documented on `netcdf_wasm_seed_prefix`.
    let bytes = match unsafe { read_byte_slice(data_ptr, data_len) } {
        Ok(b) => b,
        Err(err) => {
            if let Ok(mut guard) = registry().lock() {
                guard.set_error(err.to_string());
            }
            return STATUS_ERROR;
        }
    };
    with_session_mut(handle, |slot| {
        slot.session.seed_prefix(bytes)?;
        Ok(STATUS_OK)
    })
}

/// Feed fetched HTTP Range bytes into a session (`0` = ok, `-1` = error).
///
/// # Safety
/// When `data_len > 0`, `data_ptr` must reference `data_len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn netcdf_wasm_feed_range(
    handle: u32,
    offset: u64,
    data_ptr: *const u8,
    data_len: usize,
) -> i32 {
    // SAFETY: Caller satisfies byte buffer invariants documented on `netcdf_wasm_feed_range`.
    let bytes = match unsafe { read_byte_slice(data_ptr, data_len) } {
        Ok(b) => b,
        Err(err) => {
            if let Ok(mut guard) = registry().lock() {
                guard.set_error(err.to_string());
            }
            return STATUS_ERROR;
        }
    };
    with_session_mut(handle, |slot| {
        slot.session.feed_range(offset, bytes)?;
        Ok(STATUS_OK)
    })
}

/// Advance opening the remote dataset (`0` = ready, `1` = need range, `-1` = error).
#[no_mangle]
pub extern "C" fn netcdf_wasm_step_open(handle: u32) -> i32 {
    with_session_mut(handle, |slot| match slot.session.step_open()? {
        SessionStep::Ready(()) => {
            slot.clear_pending();
            Ok(STATUS_OK)
        }
        SessionStep::NeedRange { offset, len } => Ok(slot.record_need_range(offset, len)),
    })
}

/// Pending byte offset when `step_*` returned `1` (`STATUS_NEED_RANGE`).
#[no_mangle]
pub extern "C" fn netcdf_wasm_pending_offset(handle: u32) -> u64 {
    read_session_field(handle, 0, |slot| slot.pending_offset)
}

/// Pending byte length when `step_*` returned `1` (`STATUS_NEED_RANGE`).
#[no_mangle]
pub extern "C" fn netcdf_wasm_pending_len(handle: u32) -> usize {
    read_session_field(handle, 0, |slot| slot.pending_len)
}

/// Serialize the dataset summary to JSON in the session's result buffer (`0` = ok, `-1` = error).
#[no_mangle]
pub extern "C" fn netcdf_wasm_summary_json(handle: u32) -> i32 {
    with_session_mut(handle, |slot| {
        let summary = slot.session.summary()?;
        slot.result_buf = serde_json::to_vec(&summary)?;
        Ok(STATUS_OK)
    })
}

/// Advance reading a variable slice (`0` = ready, `1` = need range, `-1` = error).
///
/// On `0`, the session's result buffer holds JSON metadata (`WasmSliceMetaJson`) and
/// its binary buffer holds contiguous little-endian native element bytes (or is empty
/// for `NC_STRING` variables, whose strings live in `meta.strings`).
///
/// # Safety
/// When `req_json_len > 0`, `req_json_ptr` must reference `req_json_len` readable UTF-8 bytes.
#[no_mangle]
pub unsafe extern "C" fn netcdf_wasm_step_read_slice(
    handle: u32,
    req_json_ptr: *const u8,
    req_json_len: usize,
) -> i32 {
    // SAFETY: Caller satisfies UTF-8 buffer invariants documented on `netcdf_wasm_step_read_slice`.
    let req: WasmTypedSliceRequest = match unsafe { read_utf8_slice(req_json_ptr, req_json_len) }
        .and_then(|raw| serde_json::from_str(raw).map_err(WasmError::from))
    {
        Ok(r) => r,
        Err(err) => {
            if let Ok(mut guard) = registry().lock() {
                guard.set_error(err.to_string());
            }
            return STATUS_ERROR;
        }
    };
    with_session_mut(handle, |slot| {
        match slot.session.step_read_typed_slice(&req)? {
            SessionStep::Ready(data) => {
                slot.clear_pending();
                slot.result_buf = serde_json::to_vec(&data.to_meta_json())?;
                slot.binary = BinarySliceBuf::from_values(data.values);
                Ok(STATUS_OK)
            }
            SessionStep::NeedRange { offset, len } => Ok(slot.record_need_range(offset, len)),
        }
    })
}

/// Advance exporting CDL text (`0` = ready, `1` = need range, `-1` = error).
///
/// On `0`, the session's result buffer holds the UTF-8 CDL string.
///
/// # Safety
/// When `opts_json_len > 0`, `opts_json_ptr` must reference `opts_json_len` readable UTF-8 bytes.
#[no_mangle]
pub unsafe extern "C" fn netcdf_wasm_step_to_cdl(
    handle: u32,
    opts_json_ptr: *const u8,
    opts_json_len: usize,
) -> i32 {
    // SAFETY: Caller satisfies UTF-8 buffer invariants documented on `netcdf_wasm_step_to_cdl`.
    let opts: WasmCdlOptions = match unsafe { read_utf8_slice(opts_json_ptr, opts_json_len) }
        .and_then(|raw| {
            if raw.trim().is_empty() {
                Ok(WasmCdlOptions::default())
            } else {
                serde_json::from_str(raw).map_err(WasmError::from)
            }
        }) {
        Ok(o) => o,
        Err(err) => {
            if let Ok(mut guard) = registry().lock() {
                guard.set_error(err.to_string());
            }
            return STATUS_ERROR;
        }
    };
    with_session_mut(handle, |slot| match slot.session.step_to_cdl(&opts)? {
        SessionStep::Ready(cdl) => {
            slot.clear_pending();
            slot.result_buf = cdl.into_bytes();
            Ok(STATUS_OK)
        }
        SessionStep::NeedRange { offset, len } => Ok(slot.record_need_range(offset, len)),
    })
}

/// Advance exporting chunk / byte-range manifest(s) (`0` = ready, `1` = need range, `-1` = error).
///
/// On `0`, the session's result buffer holds JSON (`WasmChunkManifestReport`).
///
/// # Safety
/// When `req_json_len > 0`, `req_json_ptr` must reference `req_json_len` readable UTF-8 bytes.
#[no_mangle]
pub unsafe extern "C" fn netcdf_wasm_step_chunk_manifest(
    handle: u32,
    req_json_ptr: *const u8,
    req_json_len: usize,
) -> i32 {
    // SAFETY: Caller satisfies UTF-8 buffer invariants documented on `netcdf_wasm_step_chunk_manifest`.
    let req: WasmChunkManifestRequest = match unsafe { read_utf8_slice(req_json_ptr, req_json_len) }
        .and_then(|raw| {
            if raw.trim().is_empty() {
                Ok(WasmChunkManifestRequest::default())
            } else {
                serde_json::from_str(raw).map_err(WasmError::from)
            }
        }) {
        Ok(r) => r,
        Err(err) => {
            if let Ok(mut guard) = registry().lock() {
                guard.set_error(err.to_string());
            }
            return STATUS_ERROR;
        }
    };
    with_session_mut(handle, |slot| {
        match slot.session.step_chunk_manifest(&req)? {
            SessionStep::Ready(report) => {
                slot.clear_pending();
                slot.result_buf = serde_json::to_vec(&report)?;
                Ok(STATUS_OK)
            }
            SessionStep::NeedRange { offset, len } => Ok(slot.record_need_range(offset, len)),
        }
    })
}

/// Serialize current HTTP Range budget statistics into the session's result buffer.
#[no_mangle]
pub extern "C" fn netcdf_wasm_stats_json(handle: u32) -> i32 {
    with_session_mut(handle, |slot| {
        slot.result_buf = serde_json::to_vec(&slot.session.stats())?;
        Ok(STATUS_OK)
    })
}

/// Pointer to the session's UTF-8 JSON result buffer.
#[no_mangle]
pub extern "C" fn netcdf_wasm_result_ptr(handle: u32) -> *const u8 {
    read_session_field(handle, std::ptr::null(), |slot| {
        if slot.result_buf.is_empty() {
            std::ptr::null()
        } else {
            slot.result_buf.as_ptr()
        }
    })
}

/// Byte length of the session's UTF-8 JSON result buffer.
#[no_mangle]
pub extern "C" fn netcdf_wasm_result_len(handle: u32) -> usize {
    read_session_field(handle, 0, |slot| slot.result_buf.len())
}

/// Pointer to the session's little-endian binary slice buffer.
#[no_mangle]
pub extern "C" fn netcdf_wasm_binary_ptr(handle: u32) -> *const u8 {
    read_session_field(handle, std::ptr::null(), |slot| {
        slot.binary.as_ptr_and_len().0
    })
}

/// Byte length of the session's little-endian binary slice buffer.
#[no_mangle]
pub extern "C" fn netcdf_wasm_binary_len(handle: u32) -> usize {
    read_session_field(handle, 0, |slot| slot.binary.as_ptr_and_len().1)
}
