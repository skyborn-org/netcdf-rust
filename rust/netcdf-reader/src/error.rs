/// Errors produced by the NetCDF reader.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("invalid NetCDF magic bytes")]
    InvalidMagic,

    #[error("unsupported NetCDF format version {0}")]
    UnsupportedVersion(u8),

    #[error("variable not found: {0}")]
    VariableNotFound(String),

    #[error("dimension not found: {0}")]
    DimensionNotFound(String),

    #[error("attribute not found: {0}")]
    AttributeNotFound(String),

    #[error("group not found: {0}")]
    GroupNotFound(String),

    #[error("type mismatch: expected {expected}, got {actual}")]
    TypeMismatch { expected: String, actual: String },

    #[error("invalid data: {0}")]
    InvalidData(String),

    #[error("unsupported feature: {0}")]
    UnsupportedFeature(String),

    #[error(
        "unexpected end of file at offset {offset}: need {needed} bytes, available {available}"
    )]
    UnexpectedEof {
        offset: u64,
        needed: u64,
        available: u64,
    },

    #[error("HDF5 error: {0}")]
    #[cfg(any(feature = "netcdf4", feature = "hdf4"))]
    Hdf5(hdf5_reader::error::Error),

    #[error(transparent)]
    Guard(#[from] io_guard::GuardError),

    #[error("NetCDF-4 support not enabled (enable 'netcdf4' feature)")]
    Nc4NotEnabled,
}

#[cfg(any(feature = "netcdf4", feature = "hdf4"))]
impl From<hdf5_reader::error::Error> for Error {
    fn from(err: hdf5_reader::error::Error) -> Self {
        match err {
            hdf5_reader::error::Error::Guard(guard) => Error::Guard(guard),
            other => Error::Hdf5(other),
        }
    }
}

pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    /// Return `true` if this error represents an enforced resource limit.
    pub fn is_resource_limit(&self) -> bool {
        match self {
            #[cfg(any(feature = "netcdf4", feature = "hdf4"))]
            Error::Hdf5(err) => err.is_resource_limit(),
            _ => false,
        }
    }
}

impl From<netcdf_core::Error> for Error {
    fn from(err: netcdf_core::Error) -> Self {
        match err {
            netcdf_core::Error::InvalidData(message) => Error::InvalidData(message),
        }
    }
}
