//! Typed Python exception hierarchy and lossless error conversion from
//! `netcdf-reader` / `hdf5-reader` errors.

use std::fmt;
use std::io::ErrorKind;
use std::sync::Mutex;

use netcdf_reader::{Error as NcError, GuardError};
use pyo3::create_exception;
use pyo3::exceptions::{
    PyException, PyFileExistsError, PyFileNotFoundError, PyIndexError, PyKeyError, PyOSError,
    PyPermissionError, PyRuntimeError, PyTypeError, PyValueError,
};
use pyo3::prelude::*;

create_exception!(
    netcdfrust._netcdfrust_rs,
    NetcdfError,
    PyException,
    "Base exception for netcdf-rust specific errors."
);
create_exception!(
    netcdfrust._netcdfrust_rs,
    UnsupportedFilterError,
    NetcdfError,
    "Raised when an HDF5 filter or Zarr codec mapping is unsupported."
);
create_exception!(
    netcdfrust._netcdfrust_rs,
    UnsupportedEncodingError,
    NetcdfError,
    "Raised when a valid HDF5 or NetCDF encoding is not supported."
);
create_exception!(
    netcdfrust._netcdfrust_rs,
    ChecksumError,
    NetcdfError,
    "Raised when a Fletcher-32 or container checksum validation fails."
);
create_exception!(
    netcdfrust._netcdfrust_rs,
    ResourceLimitError,
    NetcdfError,
    "Raised when a file request exceeds configured memory or cardinality limits."
);
create_exception!(
    netcdfrust._netcdfrust_rs,
    SliceOutOfBoundsError,
    PyIndexError,
    "Raised when a requested hyperslab or element index lies outside dataset bounds."
);
create_exception!(
    netcdfrust._netcdfrust_rs,
    DatasetNotFoundError,
    PyKeyError,
    "Raised when a requested dataset or variable does not exist."
);
create_exception!(
    netcdfrust._netcdfrust_rs,
    GroupNotFoundError,
    PyKeyError,
    "Raised when a requested group path does not exist."
);
create_exception!(
    netcdfrust._netcdfrust_rs,
    AttributeNotFoundError,
    PyKeyError,
    "Raised when a requested attribute does not exist."
);

struct PyErrCarrier(Mutex<Option<PyErr>>);

impl fmt::Debug for PyErrCarrier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("PyErrCarrier")
    }
}

impl fmt::Display for PyErrCarrier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Python callback exception")
    }
}

impl std::error::Error for PyErrCarrier {}

/// Wrap a Python exception inside `std::io::Error` so it survives Rust reader
/// error propagation (including `KeyboardInterrupt`) without flattening.
pub(crate) fn wrap_py_err_in_io(err: PyErr) -> std::io::Error {
    std::io::Error::other(PyErrCarrier(Mutex::new(Some(err))))
}

fn take_py_err_from_io(io_err: &std::io::Error) -> Option<PyErr> {
    let carrier = io_err.get_ref()?.downcast_ref::<PyErrCarrier>()?;
    carrier.0.lock().ok()?.take()
}

pub(crate) fn io_err_to_py(io_err: &std::io::Error, msg: String) -> PyErr {
    if let Some(py_err) = take_py_err_from_io(io_err) {
        return py_err;
    }
    match io_err.kind() {
        ErrorKind::NotFound => PyFileNotFoundError::new_err(msg),
        ErrorKind::AlreadyExists => PyFileExistsError::new_err(msg),
        ErrorKind::PermissionDenied => PyPermissionError::new_err(msg),
        _ => PyOSError::new_err(msg),
    }
}

fn enrich_corruption(msg: &str) -> String {
    if msg.contains("scan_file") && msg.contains("recover_file") {
        return msg.to_string();
    }
    format!(
        "File structure or metadata appears damaged or truncated. \
         Inspect the file with scan_file() or attempt recovery with recover_file(). \
         Details: {msg}"
    )
}

fn enrich_checksum(msg: &str) -> String {
    if msg.contains("scan_file") && msg.contains("recover_file") {
        return msg.to_string();
    }
    format!(
        "File integrity check failed because a checksum did not match (data or metadata may be corrupted). \
         Inspect the file with scan_file() or attempt recovery with recover_file(). \
         Details: {msg}"
    )
}

fn enrich_unsupported_filter(msg: &str) -> String {
    if msg.contains("supported_filters") && msg.contains("FilterRegistry") {
        return msg.to_string();
    }
    format!(
        "Dataset uses an HDF5 compression or filter that is not built in. \
         Call supported_filters() to inspect built-in filters, or register a custom decoder with FilterRegistry. \
         Details: {msg}"
    )
}

pub(crate) fn enrich_resource_limit(msg: &str) -> String {
    if msg.contains("SecurityLimits") {
        return msg.to_string();
    }
    format!(
        "File operation exceeded a configured safety limit. \
         Pass a customized SecurityLimits(...) via security=... to raise the limit if you trust this file. \
         Details: {msg}"
    )
}

fn hdf5_err_to_py(err: &netcdf_reader::hdf5_error::Error, full_msg: String) -> PyErr {
    use netcdf_reader::hdf5_error::Error as H5Error;
    match err {
        H5Error::Context { source, .. } => hdf5_err_to_py(source, full_msg),
        H5Error::Io(io_err) => io_err_to_py(io_err, full_msg),
        H5Error::UnexpectedEof { .. } => PyOSError::new_err(enrich_corruption(&full_msg)),
        H5Error::Guard(guard) => guard_err_to_py(guard, full_msg),
        H5Error::DatasetNotFound(_) => DatasetNotFoundError::new_err(full_msg),
        H5Error::GroupNotFound(_) => GroupNotFoundError::new_err(full_msg),
        H5Error::AttributeNotFound(_) => AttributeNotFoundError::new_err(full_msg),
        H5Error::TypeMismatch { .. } => PyTypeError::new_err(full_msg),
        H5Error::UnsupportedFilter(_) => {
            UnsupportedFilterError::new_err(enrich_unsupported_filter(&full_msg))
        }
        H5Error::UnsupportedEncoding(_) => UnsupportedEncodingError::new_err(full_msg),
        H5Error::ChecksumMismatch { .. } => ChecksumError::new_err(enrich_checksum(&full_msg)),
        H5Error::ResourceLimit(_) => ResourceLimitError::new_err(enrich_resource_limit(&full_msg)),
        H5Error::SliceOutOfBounds { .. } => SliceOutOfBoundsError::new_err(full_msg),
        H5Error::InvalidMagic
        | H5Error::InvalidBTreeSignature
        | H5Error::InvalidSymbolTableNodeSignature
        | H5Error::InvalidLocalHeapSignature
        | H5Error::InvalidGlobalHeapSignature
        | H5Error::InvalidFractalHeapSignature
        | H5Error::InvalidObjectHeaderSignature
        | H5Error::InvalidBTreeV2Signature { .. }
        | H5Error::InvalidFixedArraySignature { .. }
        | H5Error::InvalidExtensibleArraySignature { .. }
        | H5Error::InvalidData(_)
        | H5Error::OffsetOutOfBounds(_)
        | H5Error::UndefinedAddress => PyValueError::new_err(enrich_corruption(&full_msg)),
        H5Error::UnsupportedSuperblockVersion(_)
        | H5Error::UnsupportedObjectHeaderVersion(_)
        | H5Error::UnsupportedBTreeVersion(_)
        | H5Error::UnsupportedSymbolTableNodeVersion(_)
        | H5Error::UnsupportedLocalHeapVersion(_)
        | H5Error::UnsupportedGlobalHeapVersion(_)
        | H5Error::UnsupportedFractalHeapVersion(_)
        | H5Error::UnsupportedDataspaceVersion(_)
        | H5Error::UnsupportedDatatypeClass(_)
        | H5Error::UnsupportedLayoutClass(_)
        | H5Error::UnsupportedLayoutVersion(_)
        | H5Error::UnsupportedFilterPipelineVersion(_)
        | H5Error::UnsupportedFillValueVersion(_)
        | H5Error::UnsupportedLinkVersion(_)
        | H5Error::UnsupportedLinkType(_)
        | H5Error::UnsupportedAttributeVersion(_)
        | H5Error::UnsupportedBTreeV2RecordType(_)
        | H5Error::UnsupportedChunkIndexType(_)
        | H5Error::UnsupportedOffsetSize(_)
        | H5Error::UnsupportedLengthSize(_) => PyValueError::new_err(full_msg),
        H5Error::DecompressionError(_) | H5Error::FilterError(_) => NetcdfError::new_err(full_msg),
        H5Error::Other(_) => PyRuntimeError::new_err(full_msg),
    }
}

pub(crate) fn guard_err_to_py(guard: &GuardError, msg: String) -> PyErr {
    match guard {
        GuardError::InvalidPolicy(_) => PyValueError::new_err(msg),
        GuardError::Io(io_err) => io_err_to_py(io_err, msg),
        GuardError::FileModifiedExternally { .. } | GuardError::LockFailed { .. } => {
            PyOSError::new_err(msg)
        }
        _ => PyOSError::new_err(msg),
    }
}

fn enrich_hdf5_msg(err: &netcdf_reader::hdf5_error::Error, msg: &str) -> String {
    use netcdf_reader::hdf5_error::Error as H5Error;
    match err {
        H5Error::Context { source, .. } => enrich_hdf5_msg(source, msg),
        H5Error::ResourceLimit(_) => enrich_resource_limit(msg),
        H5Error::ChecksumMismatch { .. } => enrich_checksum(msg),
        H5Error::UnsupportedFilter(_) => enrich_unsupported_filter(msg),
        H5Error::UnexpectedEof { .. }
        | H5Error::InvalidMagic
        | H5Error::InvalidBTreeSignature
        | H5Error::InvalidSymbolTableNodeSignature
        | H5Error::InvalidLocalHeapSignature
        | H5Error::InvalidGlobalHeapSignature
        | H5Error::InvalidFractalHeapSignature
        | H5Error::InvalidObjectHeaderSignature
        | H5Error::InvalidBTreeV2Signature { .. }
        | H5Error::InvalidFixedArraySignature { .. }
        | H5Error::InvalidExtensibleArraySignature { .. }
        | H5Error::InvalidData(_)
        | H5Error::OffsetOutOfBounds(_)
        | H5Error::UndefinedAddress => enrich_corruption(msg),
        _ => msg.to_string(),
    }
}

pub(crate) fn h5_err_to_limit_or_runtime(err: &netcdf_reader::hdf5_error::Error) -> PyErr {
    let msg = err.to_string();
    if err.is_resource_limit() {
        ResourceLimitError::new_err(enrich_resource_limit(&msg))
    } else {
        PyRuntimeError::new_err(enrich_hdf5_msg(err, &msg))
    }
}

pub(crate) fn resource_limit_override(err: &NcError, msg: &str) -> Option<PyErr> {
    if err.is_resource_limit() {
        Some(ResourceLimitError::new_err(enrich_resource_limit(msg)))
    } else {
        None
    }
}

/// Convert a [`netcdf_reader::Error`] into the most specific Python exception.
pub(crate) fn nc_err_to_py(err: NcError) -> PyErr {
    let msg = err.to_string();
    match &err {
        NcError::Io(io_err) => io_err_to_py(io_err, msg),
        NcError::UnexpectedEof { .. } => PyOSError::new_err(enrich_corruption(&msg)),
        NcError::VariableNotFound(_) => DatasetNotFoundError::new_err(msg),
        NcError::GroupNotFound(_) => GroupNotFoundError::new_err(msg),
        NcError::DimensionNotFound(_) => PyKeyError::new_err(msg),
        NcError::AttributeNotFound(_) => AttributeNotFoundError::new_err(msg),
        NcError::TypeMismatch { .. } => PyTypeError::new_err(msg),
        NcError::InvalidData(_) | NcError::InvalidMagic => {
            PyValueError::new_err(enrich_corruption(&msg))
        }
        NcError::UnsupportedVersion(_) | NcError::UnsupportedFeature(_) => {
            PyValueError::new_err(msg)
        }
        NcError::Guard(guard) => guard_err_to_py(guard, msg),
        NcError::Nc4NotEnabled => UnsupportedEncodingError::new_err(msg),
        NcError::Hdf5(h5_err) => hdf5_err_to_py(h5_err, msg),
    }
}

pub(crate) fn ensure_not_hdf4(path: &std::path::Path) -> PyResult<()> {
    if let Ok(mut fh) = std::fs::File::open(path) {
        use std::io::Read as _;
        let mut hdr = [0u8; 4];
        if fh.read_exact(&mut hdr).is_ok() && hdr == netcdf_reader::HDF4_MAGIC {
            return Err(PyPermissionError::new_err(
                "HDF4-SD datasets are read-only (NC_EPERM)",
            ));
        }
    }
    Ok(())
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add("NetcdfError", py.get_type::<NetcdfError>())?;
    m.add(
        "UnsupportedFilterError",
        py.get_type::<UnsupportedFilterError>(),
    )?;
    m.add(
        "UnsupportedEncodingError",
        py.get_type::<UnsupportedEncodingError>(),
    )?;
    m.add("ChecksumError", py.get_type::<ChecksumError>())?;
    m.add("ResourceLimitError", py.get_type::<ResourceLimitError>())?;
    m.add(
        "SliceOutOfBoundsError",
        py.get_type::<SliceOutOfBoundsError>(),
    )?;
    m.add(
        "DatasetNotFoundError",
        py.get_type::<DatasetNotFoundError>(),
    )?;
    m.add("GroupNotFoundError", py.get_type::<GroupNotFoundError>())?;
    m.add(
        "AttributeNotFoundError",
        py.get_type::<AttributeNotFoundError>(),
    )?;
    Ok(())
}
