//! Typed errors for NCZarr v2 and Zarr v2/v3 store, codec, and dataset operations.

/// Errors returned by `netcdf-nczarr`.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("invalid NCZarr/Zarr URI: {0}")]
    InvalidUri(String),
    #[error("invalid store key: {0}")]
    InvalidKey(String),
    #[error("object not found: {0}")]
    NotFound(String),
    #[error("invalid metadata: {0}")]
    InvalidMetadata(String),
    #[error("unsupported codec: {0}")]
    UnsupportedCodec(String),
    #[error("codec error: {0}")]
    Codec(String),
    #[error("checksum mismatch: expected 0x{expected:08x}, got 0x{actual:08x}")]
    ChecksumMismatch { expected: u32, actual: u32 },
    #[error("invalid ZIP archive: {0}")]
    InvalidArchive(String),
    #[error("invalid shape or bounds: {0}")]
    InvalidShape(String),
    #[error("unsupported data type: {0}")]
    UnsupportedType(String),
    #[error("store is read-only: {0}")]
    ReadOnlyStore(String),
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("NetCDF core error: {0}")]
    Core(#[from] netcdf_core::Error),
    #[error("planner error: {0}")]
    Planner(#[from] netcdf_planner::PlannerError),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

impl From<hdf5_core::codec::CodecError> for Error {
    fn from(err: hdf5_core::codec::CodecError) -> Self {
        match err {
            hdf5_core::codec::CodecError::ChecksumMismatch { expected, actual } => {
                Self::ChecksumMismatch { expected, actual }
            }
            hdf5_core::codec::CodecError::Invalid(msg)
            | hdf5_core::codec::CodecError::Unsupported(msg) => Self::Codec(msg),
        }
    }
}

/// Convenience result alias for `netcdf-nczarr`.
pub type Result<T> = std::result::Result<T, Error>;
