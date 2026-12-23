//! Zero-dependency `extern "C"` WASM linear-memory ABI for browser JS/TS hosts.
//!
//! All session state lives inside a global `Mutex` table keyed by `u32` handles
//! (`0` indicates an error; inspect [`netcdf_wasm_last_error_ptr`] /
//! [`netcdf_wasm_last_error_len`]). Every exported function is safe against
//! panics and never invokes threads, filesystem APIs, or sockets.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use crate::config::WasmRangeConfig;
use crate::error::{Result, WasmError};
use crate::inspect::{RemoteNetcdfSession, SessionStep, WasmSliceRequest};

const STATUS_OK: i32 = 0;
const STATUS_NEED_RANGE: i32 = 1;
const STATUS_ERROR: i32 = -1;

struct SessionSlot {
    session: RemoteNetcdfSession,
    pending_offset: u64,
    pending_len: usize,
    result_buf: Vec<u8>,
    binary_buf: Vec<u8>,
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

unsafe fn read_utf8_slice<'a>(ptr: *const u8, len: usize) -> Result<&'a str> {
    if len == 0 {
        return Ok("");
    }
    if ptr.is_null() {
        return Err(WasmError::InvalidConfig(
            "null pointer passed with non-zero length".to_string(),
        ));
    }
    // SAFETY: Caller guarantees `ptr` is valid for `len` bytes inside WASM linear memory.
    let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
    std::str::from_utf8(bytes)
        .map_err(|err| WasmError::InvalidConfig(format!("invalid UTF-8 payload: {err}")))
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
            binary_buf: Vec::new(),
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
    let Ok(mut guard) = registry().lock() else {
        return STATUS_ERROR;
    };
    guard.clear_error();
    // SAFETY: Caller satisfies byte buffer invariants documented on `netcdf_wasm_feed_range`.
    let bytes = match unsafe { read_byte_slice(data_ptr, data_len) } {
        Ok(b) => b,
        Err(err) => {
            guard.set_error(err.to_string());
            return STATUS_ERROR;
        }
    };
    let res = match guard.sessions.get(&handle) {
        Some(slot) => slot.session.feed_range(offset, bytes),
        None => Err(WasmError::InvalidConfig(format!(
            "unknown session handle {handle}"
        ))),
    };
    match res {
        Ok(()) => STATUS_OK,
        Err(err) => {
            guard.set_error(err.to_string());
            STATUS_ERROR
        }
    }
}

/// Advance opening the remote dataset (`0` = ready, `1` = need range, `-1` = error).
#[no_mangle]
pub extern "C" fn netcdf_wasm_step_open(handle: u32) -> i32 {
    let Ok(mut guard) = registry().lock() else {
        return STATUS_ERROR;
    };
    guard.clear_error();
    let res = match guard.sessions.get_mut(&handle) {
        Some(slot) => match slot.session.step_open() {
            Ok(SessionStep::Ready(())) => {
                slot.pending_offset = 0;
                slot.pending_len = 0;
                Ok(STATUS_OK)
            }
            Ok(SessionStep::NeedRange { offset, len }) => {
                slot.pending_offset = offset;
                slot.pending_len = len;
                Ok(STATUS_NEED_RANGE)
            }
            Err(err) => Err(err),
        },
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

/// Pending byte offset when `step_*` returned `1` (`STATUS_NEED_RANGE`).
#[no_mangle]
pub extern "C" fn netcdf_wasm_pending_offset(handle: u32) -> u64 {
    registry().lock().ok().map_or(0, |guard| {
        guard
            .sessions
            .get(&handle)
            .map_or(0, |slot| slot.pending_offset)
    })
}

/// Pending byte length when `step_*` returned `1` (`STATUS_NEED_RANGE`).
#[no_mangle]
pub extern "C" fn netcdf_wasm_pending_len(handle: u32) -> usize {
    registry().lock().ok().map_or(0, |guard| {
        guard
            .sessions
            .get(&handle)
            .map_or(0, |slot| slot.pending_len)
    })
}

/// Serialize the dataset summary to JSON in the session's result buffer (`0` = ok, `-1` = error).
#[no_mangle]
pub extern "C" fn netcdf_wasm_summary_json(handle: u32) -> i32 {
    let Ok(mut guard) = registry().lock() else {
        return STATUS_ERROR;
    };
    guard.clear_error();
    let res = match guard.sessions.get_mut(&handle) {
        Some(slot) => slot
            .session
            .summary()
            .and_then(|summary| serde_json::to_vec(&summary).map_err(WasmError::from))
            .map(|json_bytes| {
                slot.result_buf = json_bytes;
            }),
        None => Err(WasmError::InvalidConfig(format!(
            "unknown session handle {handle}"
        ))),
    };
    match res {
        Ok(()) => STATUS_OK,
        Err(err) => {
            guard.set_error(err.to_string());
            STATUS_ERROR
        }
    }
}

/// Advance reading a variable slice (`0` = ready, `1` = need range, `-1` = error).
///
/// On `0`, the session's result buffer holds JSON metadata and its binary buffer
/// holds contiguous little-endian `f64` element bytes.
///
/// # Safety
/// When `req_json_len > 0`, `req_json_ptr` must reference `req_json_len` readable UTF-8 bytes.
#[no_mangle]
pub unsafe extern "C" fn netcdf_wasm_step_read_slice(
    handle: u32,
    req_json_ptr: *const u8,
    req_json_len: usize,
) -> i32 {
    let Ok(mut guard) = registry().lock() else {
        return STATUS_ERROR;
    };
    guard.clear_error();
    // SAFETY: Caller satisfies UTF-8 buffer invariants documented on `netcdf_wasm_step_read_slice`.
    let req: WasmSliceRequest = match unsafe { read_utf8_slice(req_json_ptr, req_json_len) }
        .and_then(|raw| serde_json::from_str(raw).map_err(WasmError::from))
    {
        Ok(r) => r,
        Err(err) => {
            guard.set_error(err.to_string());
            return STATUS_ERROR;
        }
    };
    let res = match guard.sessions.get_mut(&handle) {
        Some(slot) => match slot.session.step_read_slice(&req) {
            Ok(SessionStep::Ready(data)) => {
                slot.pending_offset = 0;
                slot.pending_len = 0;
                match serde_json::to_vec(&data.to_meta_json()) {
                    Ok(meta_bytes) => {
                        slot.result_buf = meta_bytes;
                        slot.binary_buf = data.to_f64_le_bytes();
                        Ok(STATUS_OK)
                    }
                    Err(err) => Err(WasmError::from(err)),
                }
            }
            Ok(SessionStep::NeedRange { offset, len }) => {
                slot.pending_offset = offset;
                slot.pending_len = len;
                Ok(STATUS_NEED_RANGE)
            }
            Err(err) => Err(err),
        },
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

/// Serialize current HTTP Range budget statistics into the session's result buffer.
#[no_mangle]
pub extern "C" fn netcdf_wasm_stats_json(handle: u32) -> i32 {
    let Ok(mut guard) = registry().lock() else {
        return STATUS_ERROR;
    };
    guard.clear_error();
    let res = match guard.sessions.get_mut(&handle) {
        Some(slot) => serde_json::to_vec(&slot.session.stats())
            .map_err(WasmError::from)
            .map(|bytes| {
                slot.result_buf = bytes;
            }),
        None => Err(WasmError::InvalidConfig(format!(
            "unknown session handle {handle}"
        ))),
    };
    match res {
        Ok(()) => STATUS_OK,
        Err(err) => {
            guard.set_error(err.to_string());
            STATUS_ERROR
        }
    }
}

/// Pointer to the session's UTF-8 JSON result buffer.
#[no_mangle]
pub extern "C" fn netcdf_wasm_result_ptr(handle: u32) -> *const u8 {
    registry().lock().ok().map_or(std::ptr::null(), |guard| {
        guard
            .sessions
            .get(&handle)
            .map_or(std::ptr::null(), |slot| {
                if slot.result_buf.is_empty() {
                    std::ptr::null()
                } else {
                    slot.result_buf.as_ptr()
                }
            })
    })
}

/// Byte length of the session's UTF-8 JSON result buffer.
#[no_mangle]
pub extern "C" fn netcdf_wasm_result_len(handle: u32) -> usize {
    registry().lock().ok().map_or(0, |guard| {
        guard
            .sessions
            .get(&handle)
            .map_or(0, |slot| slot.result_buf.len())
    })
}

/// Pointer to the session's little-endian `f64` binary slice buffer.
#[no_mangle]
pub extern "C" fn netcdf_wasm_binary_ptr(handle: u32) -> *const u8 {
    registry().lock().ok().map_or(std::ptr::null(), |guard| {
        guard
            .sessions
            .get(&handle)
            .map_or(std::ptr::null(), |slot| {
                if slot.binary_buf.is_empty() {
                    std::ptr::null()
                } else {
                    slot.binary_buf.as_ptr()
                }
            })
    })
}

/// Byte length of the session's little-endian `f64` binary slice buffer.
#[no_mangle]
pub extern "C" fn netcdf_wasm_binary_len(handle: u32) -> usize {
    registry().lock().ok().map_or(0, |guard| {
        guard
            .sessions
            .get(&handle)
            .map_or(0, |slot| slot.binary_buf.len())
    })
}
