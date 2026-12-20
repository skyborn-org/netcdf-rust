//! Standard `<netcdf.h>` ABI constants and error-to-status mapping.

use std::ffi::{c_char, c_int};

use netcdf_core::{NcFormat, NcType};
use netcdf_reader::Error;

// Type codes matching `<netcdf.h>` (reusing `netcdf_core` numeric values).
pub const NC_NAT: c_int = 0;
pub const NC_BYTE: c_int = netcdf_core::NC_BYTE as c_int;
pub const NC_CHAR: c_int = netcdf_core::NC_CHAR as c_int;
pub const NC_SHORT: c_int = netcdf_core::NC_SHORT as c_int;
pub const NC_INT: c_int = netcdf_core::NC_INT as c_int;
pub const NC_FLOAT: c_int = netcdf_core::NC_FLOAT as c_int;
pub const NC_DOUBLE: c_int = netcdf_core::NC_DOUBLE as c_int;
pub const NC_UBYTE: c_int = netcdf_core::NC_UBYTE as c_int;
pub const NC_USHORT: c_int = netcdf_core::NC_USHORT as c_int;
pub const NC_UINT: c_int = netcdf_core::NC_UINT as c_int;
pub const NC_INT64: c_int = netcdf_core::NC_INT64 as c_int;
pub const NC_UINT64: c_int = netcdf_core::NC_UINT64 as c_int;
pub const NC_STRING: c_int = 12;
pub const NC_VLEN: c_int = 13;
pub const NC_OPAQUE: c_int = 14;
pub const NC_ENUM: c_int = 15;
pub const NC_COMPOUND: c_int = 16;

// Special selectors and limits.
pub const NC_GLOBAL: c_int = -1;
pub const NC_MAX_NAME: usize = 256;

// Open mode flags.
pub const NC_NOWRITE: c_int = 0x0000;
pub const NC_WRITE: c_int = 0x0001;
pub const NC_CLASSIC_MODEL: c_int = 0x0100;
pub const NC_64BIT_OFFSET: c_int = 0x0200;
pub const NC_64BIT_DATA: c_int = 0x0020;
pub const NC_NETCDF4: c_int = 0x1000;

// Format constants (`nc_inq_format`).
pub const NC_FORMAT_CLASSIC: c_int = 1;
pub const NC_FORMAT_64BIT_OFFSET: c_int = 2;
pub const NC_FORMAT_NETCDF4: c_int = 3;
pub const NC_FORMAT_NETCDF4_CLASSIC: c_int = 4;
pub const NC_FORMAT_64BIT_DATA: c_int = 5;

// Extended format constants (`nc_inq_format_extended`).
pub const NC_FORMATX_NC3: c_int = 1;
pub const NC_FORMATX_NC_HDF5: c_int = 2;

// Variable storage layout constants (`nc_inq_var_chunking`).
pub const NC_CHUNKED: c_int = 0;
pub const NC_CONTIGUOUS: c_int = 1;
pub const NC_COMPACT: c_int = 2;

// Status codes matching `<netcdf.h>`.
pub const NC_NOERR: c_int = 0;
pub const NC_EBADID: c_int = -33;
pub const NC_EINVAL: c_int = -36;
pub const NC_EPERM: c_int = -37;
pub const NC_EINVALCOORDS: c_int = -40;
pub const NC_ENOTATT: c_int = -43;
pub const NC_EBADTYPE: c_int = -45;
pub const NC_EBADDIM: c_int = -46;
pub const NC_ENOTVAR: c_int = -49;
pub const NC_ENOTNC: c_int = -51;
pub const NC_EMAXNAME: c_int = -53;
pub const NC_ECHAR: c_int = -56;
pub const NC_EEDGE: c_int = -57;
pub const NC_ESTRIDE: c_int = -58;
pub const NC_ERANGE: c_int = -60;
pub const NC_ENOMEM: c_int = -61;
pub const NC_EIO: c_int = -68;
pub const NC_EHDFERR: c_int = -101;
pub const NC_ECANTREAD: c_int = -102;
pub const NC_ENOTNC4: c_int = -111;
pub const NC_EBADGRPID: c_int = -116;
pub const NC_ENOGRP: c_int = -125;

/// Static NUL-terminated library version string returned by `nc_inq_libvers`.
pub const LIBVERS_CSTR: &std::ffi::CStr = c"0.1.0 (netcdf-rust C-ABI)";

/// Map a `netcdf_core::NcType` to its `<netcdf.h>` `nc_type` integer code.
pub fn nc_type_code(dtype: &NcType) -> c_int {
    match dtype.classic_type_code() {
        Some(code) => code as c_int,
        None => match dtype {
            NcType::String => NC_STRING,
            NcType::VLen { .. } => NC_VLEN,
            NcType::Opaque { .. } => NC_OPAQUE,
            NcType::Enum { .. } => NC_ENUM,
            NcType::Compound { .. } => NC_COMPOUND,
            NcType::Array { .. } => NC_NAT,
            _ => NC_NAT,
        },
    }
}

/// Map a `netcdf_core::NcFormat` to `nc_inq_format` output.
pub fn nc_format_code(format: NcFormat) -> c_int {
    match format {
        NcFormat::Classic => NC_FORMAT_CLASSIC,
        NcFormat::Offset64 => NC_FORMAT_64BIT_OFFSET,
        NcFormat::Cdf5 => NC_FORMAT_64BIT_DATA,
        NcFormat::Nc4 => NC_FORMAT_NETCDF4,
        NcFormat::Nc4Classic => NC_FORMAT_NETCDF4_CLASSIC,
    }
}

/// Map a `netcdf_core::NcFormat` to `nc_inq_format_extended` `(formatx, mode)`.
pub fn nc_format_extended(format: NcFormat) -> (c_int, c_int) {
    match format {
        NcFormat::Classic => (NC_FORMATX_NC3, NC_NOWRITE),
        NcFormat::Offset64 => (NC_FORMATX_NC3, NC_64BIT_OFFSET),
        NcFormat::Cdf5 => (NC_FORMATX_NC3, NC_64BIT_DATA),
        NcFormat::Nc4 => (NC_FORMATX_NC_HDF5, NC_NETCDF4),
        NcFormat::Nc4Classic => (NC_FORMATX_NC_HDF5, NC_NETCDF4 | NC_CLASSIC_MODEL),
    }
}

/// Map a `netcdf_reader::Error` to an `<netcdf.h>` error code.
pub fn map_reader_error(err: &Error) -> c_int {
    match err {
        Error::Io(io_err) => match io_err.kind() {
            std::io::ErrorKind::NotFound => NC_ECANTREAD,
            std::io::ErrorKind::PermissionDenied => NC_EPERM,
            std::io::ErrorKind::OutOfMemory => NC_ENOMEM,
            _ => NC_EIO,
        },
        Error::InvalidMagic | Error::UnsupportedVersion(_) => NC_ENOTNC,
        Error::VariableNotFound(_) => NC_ENOTVAR,
        Error::DimensionNotFound(_) => NC_EBADDIM,
        Error::AttributeNotFound(_) => NC_ENOTATT,
        Error::GroupNotFound(_) => NC_ENOGRP,
        Error::TypeMismatch { .. } => NC_EBADTYPE,
        Error::InvalidData(_) | Error::UnexpectedEof { .. } => NC_ECANTREAD,
        Error::UnsupportedFeature(_) => NC_EBADTYPE,
        #[cfg(feature = "netcdf4")]
        Error::Hdf5(_) => NC_EHDFERR,
        Error::Nc4NotEnabled => NC_ENOTNC4,
    }
}

/// Return a static NUL-terminated error message pointer for `ncerr`.
pub fn error_message_ptr(ncerr: c_int) -> *const c_char {
    let msg: &std::ffi::CStr = match ncerr {
        NC_NOERR => c"No error",
        NC_EBADID => c"NetCDF: Not a valid ID",
        NC_EINVAL => c"NetCDF: Invalid argument",
        NC_EPERM => c"NetCDF: Attempt to write to read-only file",
        NC_EINVALCOORDS => c"NetCDF: Index exceeds dimension bound",
        NC_ENOTATT => c"NetCDF: Attribute not found",
        NC_EBADTYPE => c"NetCDF: Not a valid data type or _FillValue type mismatch",
        NC_EBADDIM => c"NetCDF: Invalid dimension ID or name",
        NC_ENOTVAR => c"NetCDF: Variable not found",
        NC_ENOTNC => c"NetCDF: Unknown file format",
        NC_EMAXNAME => c"NetCDF: Name exceeds max length",
        NC_ECHAR => c"NetCDF: Attempt to convert between text & numbers",
        NC_EEDGE => c"NetCDF: Start+count exceeds dimension bound",
        NC_ESTRIDE => c"NetCDF: Illegal stride",
        NC_ERANGE => c"NetCDF: Numeric conversion not representable",
        NC_ENOMEM => c"NetCDF: Memory allocation (malloc) failure",
        NC_EIO => c"NetCDF: Read/Write failed",
        NC_EHDFERR => c"NetCDF: HDF error",
        NC_ECANTREAD => c"NetCDF: Can't read file",
        NC_ENOTNC4 => c"NetCDF: Attempting netcdf-4 operation on netcdf-3 file",
        NC_EBADGRPID => c"NetCDF: Bad group ID",
        NC_ENOGRP => c"NetCDF: Group not found",
        _ => c"NetCDF: Unknown error",
    };
    msg.as_ptr()
}
