//! Error types for the `netcdf-wasm` HTTP Range inspection engine.

use thiserror::Error;

/// Errors returned by `netcdf-wasm` configuration, HTTP Range adapters, and decoders.
#[derive(Debug, Error)]
pub enum WasmError {
    /// Invalid [`crate::WasmRangeConfig`] or slice specification.
    #[error("invalid configuration or selection: {0}")]
    InvalidConfig(String),

    /// A single HTTP Range request exceeded `max_range_bytes`.
    #[error("HTTP Range request of {requested} bytes exceeds max_range_bytes ({max_range_bytes})")]
    RangeTooLarge {
        requested: usize,
        max_range_bytes: usize,
    },

    /// Cumulative fetched bytes would exceed `max_total_fetch_bytes`.
    #[error(
        "HTTP Range fetch budget exceeded: requested {requested} bytes with {fetched} already fetched (limit {max_total_fetch_bytes})"
    )]
    FetchBudgetExceeded {
        requested: u64,
        fetched: u64,
        max_total_fetch_bytes: u64,
    },

    /// The HTTP Range reader returned out-of-bounds or mismatched byte lengths.
    #[error("invalid HTTP Range response: {0}")]
    InvalidRangeResponse(String),

    /// An untrusted-input resource ceiling from `SecurityLimits` was violated.
    #[error("security limit exceeded: {0}")]
    SecurityLimit(String),

    /// Underlying NetCDF decoder error.
    #[error("NetCDF error: {0}")]
    Netcdf(#[from] netcdf_reader::Error),

    /// Underlying HDF5 storage or decoder error.
    #[error("HDF5 error: {0}")]
    Hdf5(#[from] hdf5_reader::error::Error),

    /// JSON serialization or deserialization failure.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    /// Asynchronous / ABI replay signal indicating a missing byte range must be fetched.
    #[error("missing byte range {offset}..{} ({len} bytes)", offset.saturating_add(*len as u64))]
    NeedRange { offset: u64, len: usize },
}

/// Convenience result alias for `netcdf-wasm`.
pub type Result<T> = std::result::Result<T, WasmError>;

impl WasmError {
    /// Map underlying reader errors while preserving security-limit classifications.
    pub(crate) fn from_netcdf(err: netcdf_reader::Error) -> Self {
        if err.is_resource_limit() {
            Self::SecurityLimit(err.to_string())
        } else {
            Self::Netcdf(err)
        }
    }
}
