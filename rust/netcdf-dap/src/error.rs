//! Typed errors produced by DAP2/DAP4 metadata parsing, decoding, and transport operations.

/// Errors returned by `netcdf-dap`.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("invalid DAP URL: {0}")]
    InvalidUrl(String),
    #[error("invalid constraint expression: {0}")]
    InvalidConstraint(String),
    #[error("invalid DAP2 DDS: {0}")]
    InvalidDds(String),
    #[error("invalid DAP2 DAS: {0}")]
    InvalidDas(String),
    #[error("invalid DAP4 DMR XML: {0}")]
    InvalidDmr(String),
    #[error("invalid DAP binary payload: {0}")]
    InvalidPayload(String),
    #[error("remote DAP error (code={code:?}): {message}")]
    RemoteError { code: Option<u32>, message: String },
    #[error("HTTP {status} {reason}: {body}")]
    HttpStatus {
        status: u16,
        reason: String,
        body: String,
    },
    #[error("DAP4 CRC32 checksum mismatch: expected 0x{expected:08x}, got 0x{actual:08x}")]
    ChecksumMismatch { expected: u32, actual: u32 },
    #[error("{label} limit exceeded: {actual} > {limit}")]
    LimitExceeded {
        label: &'static str,
        actual: u64,
        limit: u64,
    },
    #[error("object not found: {0}")]
    NotFound(String),
    #[error("unsupported DAP feature: {0}")]
    Unsupported(String),
    #[error("NetCDF core error: {0}")]
    Core(#[from] netcdf_core::Error),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Convenience result alias for `netcdf-dap`.
pub type Result<T> = std::result::Result<T, Error>;
