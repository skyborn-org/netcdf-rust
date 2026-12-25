//! Minimal `libnetcdf`-compatible C-ABI library backed by pure-Rust `netcdf-reader` and `netcdf-writer`.
//!
//! This crate is standalone and excluded from the root workspace so default Rust
//! builds and Python wheels incur zero compile-time, dependency, or binary-size cost.
//!
//! # Thread safety
//!
//! Open file handles live in a global `RwLock`-protected map holding `OpenHandle`.
//! File opening, creation, and metadata indexing occur outside the lock. Read handles
//! clone `Arc<OpenFile>` and execute lock-free; write handles clone `Arc<Mutex<WriteSession>>`
//! and release the global lock before locking their per-file mutex.

pub mod constants;
mod convert;
mod handles;
pub mod inquiry;
pub mod read;
pub mod udt;
pub mod write;

use std::ffi::c_int;
use std::panic::{catch_unwind, AssertUnwindSafe};

pub use constants::*;
pub use inquiry::*;
pub use read::*;
pub use udt::*;
pub use write::*;

/// Execute an FFI operation while preventing any Rust panic from unwinding across `extern "C"`.
pub(crate) fn ffi_guard(op: impl FnOnce() -> Result<c_int, c_int>) -> c_int {
    match catch_unwind(AssertUnwindSafe(op)) {
        Ok(Ok(code)) => code,
        Ok(Err(code)) => code,
        Err(_) => constants::NC_EIO,
    }
}
