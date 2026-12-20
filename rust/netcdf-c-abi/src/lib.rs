//! Minimal `libnetcdf`-compatible read-only C-ABI library backed by `netcdf-reader`.
//!
//! This crate is standalone and excluded from the root workspace so default Rust
//! builds and Python wheels incur zero compile-time, dependency, or binary-size cost.
//!
//! # Thread safety
//!
//! Open file handles live in a global `RwLock`-protected map holding `Arc<OpenFile>`.
//! File opening and indexing occur outside the lock, and every inquiry or read call
//! clones the `Arc` under a brief read lock before releasing it and executing I/O.

pub mod constants;
mod convert;
mod handles;
pub mod inquiry;
pub mod read;

use std::ffi::c_int;
use std::panic::{catch_unwind, AssertUnwindSafe};

pub use constants::*;
pub use inquiry::*;
pub use read::*;

/// Execute an FFI operation while preventing any Rust panic from unwinding across `extern "C"`.
pub(crate) fn ffi_guard(op: impl FnOnce() -> Result<c_int, c_int>) -> c_int {
    match catch_unwind(AssertUnwindSafe(op)) {
        Ok(Ok(code)) => code,
        Ok(Err(code)) => code,
        Err(_) => constants::NC_EIO,
    }
}
