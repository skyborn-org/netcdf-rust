//! File lifecycle, format query, and schema inquiry C-ABI entrypoints.

use std::ffi::{c_char, c_int, c_void, CStr};
use std::path::Path;
use std::ptr;

use netcdf_core::{NcAttrValue, NcFormat, NcType};
use netcdf_reader::{NcFile, NcStorageLayout};
use netcdf_writer::ClassicFileEditor;
#[cfg(feature = "netcdf4")]
use netcdf_writer::Nc4Appender;

#[cfg(not(feature = "netcdf4"))]
use crate::constants::NC_ENOTNC4;
use crate::constants::{
    error_message_ptr, map_reader_error, map_writer_error, nc_format_code, nc_format_extended,
    nc_type_code, write_format_to_nc_format, LIBVERS_CSTR, NC_CHUNKED, NC_COMPACT, NC_CONTIGUOUS,
    NC_EBADDIM, NC_EBADID, NC_EBADTYPE, NC_ECHAR, NC_EINVAL, NC_EMAXNAME, NC_ENDIAN_BIG,
    NC_ENDIAN_LITTLE, NC_ENDIAN_NATIVE, NC_ENOGRP, NC_ENOTATT, NC_ENOTVAR, NC_EPERM, NC_FLETCHER32,
    NC_MAX_NAME, NC_NOCHECKSUM, NC_NOERR, NC_NOQUANTIZE, NC_QUANTIZE_BITGROOM,
    NC_QUANTIZE_BITROUND, NC_QUANTIZE_GRANULARBR, NC_WRITE,
};
use crate::convert::NcCastFrom;
use crate::ffi_guard;
use crate::handles::{
    encode_ncid, insert_edit_classic_session, insert_file, lookup_handle, remove_file,
    ClassicEditSession, OpenFile, OpenHandle,
};
#[cfg(feature = "netcdf4")]
use crate::handles::{insert_edit_nc4_session, Nc4EditSession};

/// Write `val` to an optional non-NULL output pointer.
///
/// # Safety
///
/// When `ptr` is non-NULL, it must be valid, aligned, and writable for `T`.
#[inline]
pub(crate) unsafe fn write_opt<T>(ptr: *mut T, val: T) {
    if !ptr.is_null() {
        // SAFETY: caller guarantees non-NULL `ptr` points to writable aligned storage.
        unsafe { ptr::write(ptr, val) };
    }
}

/// Read a required NUL-terminated UTF-8 C string pointer.
///
/// # Safety
///
/// When `ptr` is non-NULL, it must point to a valid NUL-terminated byte string.
pub(crate) unsafe fn read_c_str<'a>(ptr: *const c_char) -> Result<&'a str, c_int> {
    if ptr.is_null() {
        return Err(NC_EINVAL);
    }
    // SAFETY: caller guarantees non-NULL `ptr` is NUL-terminated and readable.
    let cstr = unsafe { CStr::from_ptr(ptr) };
    cstr.to_str().map_err(|_| NC_EINVAL)
}

/// Copy a NetCDF name into a caller-supplied `NC_MAX_NAME + 1` byte buffer.
///
/// Names longer than `NC_MAX_NAME` bytes (possible on NetCDF-4/HDF5 files) are
/// safely truncated at a valid UTF-8 character boundary so fixed-buffer callers
/// never overflow; use `nc_inq_*_full` to inspect untruncated NetCDF-4 names.
///
/// # Safety
///
/// When `dst` is non-NULL, it must point to at least `NC_MAX_NAME + 1` writable bytes.
pub(crate) unsafe fn write_name(dst: *mut c_char, name: &str) -> Result<(), c_int> {
    // SAFETY: `NC_MAX_NAME + 1` bytes are guaranteed by `write_name`'s contract.
    unsafe { write_name_full(NC_MAX_NAME + 1, dst, ptr::null_mut(), name) }
}

fn truncated_utf8_prefix_len(name: &str, max_bytes: usize) -> usize {
    if name.len() <= max_bytes {
        return name.len();
    }
    let mut end = max_bytes;
    while end > 0 && !name.is_char_boundary(end) {
        end -= 1;
    }
    end
}

/// Write an arbitrarily long name into a caller-supplied buffer of size `buf_len`,
/// reporting the full byte length (excluding NUL) in `full_lenp` when non-NULL.
///
/// # Safety
///
/// When `dst` is non-NULL and `buf_len > 0`, `dst` must be writable for `buf_len` bytes.
unsafe fn write_name_full(
    buf_len: usize,
    dst: *mut c_char,
    full_lenp: *mut usize,
    name: &str,
) -> Result<(), c_int> {
    // SAFETY: `write_opt` skips NULL pointers.
    unsafe { write_opt(full_lenp, name.len()) };
    if dst.is_null() || buf_len == 0 {
        return Ok(());
    }
    let copy_len = truncated_utf8_prefix_len(name, buf_len - 1);
    // SAFETY: caller guarantees `dst` holds at least `buf_len` writable bytes and `copy_len < buf_len`.
    unsafe {
        ptr::copy_nonoverlapping(name.as_ptr().cast::<c_char>(), dst, copy_len);
        ptr::write(dst.add(copy_len), 0);
    }
    Ok(())
}

/// Determine the `<netcdf.h>` type code and element count for an attribute value.
pub(crate) fn attr_type_and_len(value: &NcAttrValue) -> (c_int, usize) {
    match value {
        NcAttrValue::Bytes(v) => (crate::constants::NC_BYTE, v.len()),
        NcAttrValue::Chars(s) => (crate::constants::NC_CHAR, s.len()),
        NcAttrValue::Shorts(v) => (crate::constants::NC_SHORT, v.len()),
        NcAttrValue::Ints(v) => (crate::constants::NC_INT, v.len()),
        NcAttrValue::Floats(v) => (crate::constants::NC_FLOAT, v.len()),
        NcAttrValue::Doubles(v) => (crate::constants::NC_DOUBLE, v.len()),
        NcAttrValue::UBytes(v) => (crate::constants::NC_UBYTE, v.len()),
        NcAttrValue::UShorts(v) => (crate::constants::NC_USHORT, v.len()),
        NcAttrValue::UInts(v) => (crate::constants::NC_UINT, v.len()),
        NcAttrValue::Int64s(v) => (crate::constants::NC_INT64, v.len()),
        NcAttrValue::UInt64s(v) => (crate::constants::NC_UINT64, v.len()),
        NcAttrValue::Strings(v) => (crate::constants::NC_STRING, v.len()),
        NcAttrValue::UserDefined { dtype, values } => (nc_type_code(dtype), values.len()),
    }
}

/// Write a single typed scalar fill value into `fill_valuep`.
///
/// # Safety
///
/// `fill_valuep` must be non-NULL, aligned for `T`, and writable for `size_of::<T>()` bytes.
unsafe fn write_typed_fill<T: NcCastFrom>(
    fill_valuep: *mut c_void,
    attr: Option<&NcAttrValue>,
    default: T,
) -> Result<(), c_int> {
    let mut val = default;
    if let Some(attr_val) = attr {
        let mut buf = [default];
        let _ = crate::convert::convert_attr_numeric(attr_val, &mut buf)?;
        val = buf[0];
    }
    // SAFETY: caller guarantees `fill_valuep` is valid writable storage for `T`.
    unsafe { ptr::write(fill_valuep.cast::<T>(), val) };
    Ok(())
}

/// Write a single NUL-terminated C string pointer into `fill_valuep`.
///
/// # Safety
///
/// `fill_valuep` must be non-NULL, aligned for `*mut c_char`, and writable.
unsafe fn write_string_fill(
    fill_valuep: *mut c_void,
    attr: Option<&NcAttrValue>,
) -> Result<(), c_int> {
    let bytes: &[u8] = match attr {
        Some(NcAttrValue::Strings(v)) => v.first().map(|s| s.as_bytes()).unwrap_or(b""),
        Some(NcAttrValue::Chars(s)) => s.as_bytes(),
        Some(_) => return Err(NC_EBADTYPE),
        None => b"",
    };
    let c_ptr = crate::read::alloc_c_string(bytes)?;
    // SAFETY: caller guarantees `fill_valuep` is valid writable storage for `*mut c_char`.
    unsafe { ptr::write(fill_valuep.cast::<*mut c_char>(), c_ptr) };
    Ok(())
}

/// Open an existing NetCDF file in read-only (`NC_NOWRITE`) or in-place
/// read-write (`NC_WRITE`) mode.
///
/// # Safety
///
/// `path` must point to a NUL-terminated path string and `ncidp` must be a valid writable pointer.
#[no_mangle]
pub unsafe extern "C" fn nc_open(path: *const c_char, mode: c_int, ncidp: *mut c_int) -> c_int {
    ffi_guard(|| {
        if ncidp.is_null() {
            return Err(NC_EINVAL);
        }
        // SAFETY: validated non-NULL inside `read_c_str`.
        let path_str = unsafe { read_c_str(path)? };
        let path_ref = Path::new(path_str);
        let ncid = if (mode & NC_WRITE) == 0 {
            let open_file = OpenFile::open(path_ref)?;
            insert_file(open_file)?
        } else {
            let format = NcFile::probe_file_format(path_ref).map_err(|e| map_reader_error(&e))?;
            match format {
                NcFormat::Classic | NcFormat::Offset64 | NcFormat::Cdf5 => {
                    let editor =
                        ClassicFileEditor::open_path(path_ref).map_err(|e| map_writer_error(&e))?;
                    insert_edit_classic_session(ClassicEditSession::new(editor))?
                }
                NcFormat::Nc4 | NcFormat::Nc4Classic => {
                    #[cfg(feature = "netcdf4")]
                    {
                        let mut appender =
                            Nc4Appender::open_path(path_ref).map_err(|e| map_writer_error(&e))?;
                        let storage = appender
                            .open_reader_storage()
                            .map_err(|e| map_writer_error(&e))?;
                        let snapshot = OpenFile::from_storage(storage)?;
                        insert_edit_nc4_session(Nc4EditSession::new(appender, snapshot)?)?
                    }
                    #[cfg(not(feature = "netcdf4"))]
                    {
                        return Err(NC_ENOTNC4);
                    }
                }
                NcFormat::Hdf4 => return Err(NC_EPERM),
            }
        };
        // SAFETY: `ncidp` was verified non-NULL above.
        unsafe { ptr::write(ncidp, ncid) };
        Ok(NC_NOERR)
    })
}

/// Validate a NetCDF object name (non-null, UTF-8, non-empty, no `/`, and
/// `<= NC_MAX_NAME` when `allow_long` is false).
///
/// # Safety
///
/// When `ptr` is non-NULL, it must point to a valid NUL-terminated byte string.
pub(crate) unsafe fn read_object_name_for_format<'a>(
    ptr: *const c_char,
    allow_long: bool,
) -> Result<&'a str, c_int> {
    // SAFETY: delegated to `read_c_str`, which checks NULL.
    let name = unsafe { read_c_str(ptr)? };
    if name.is_empty() || name.contains('/') {
        return Err(NC_EINVAL);
    }
    if !allow_long && name.len() > NC_MAX_NAME {
        return Err(NC_EMAXNAME);
    }
    Ok(name)
}

/// Write a typed fill value (explicit attribute or type default) into `fill_valuep`.
///
/// # Safety
///
/// `fill_valuep` must be non-NULL, aligned, and writable for one element of `dtype`.
unsafe fn write_fill_for_type(
    dtype: &NcType,
    attr: Option<&NcAttrValue>,
    fill_valuep: *mut c_void,
) -> Result<(), c_int> {
    // SAFETY: caller guarantees `fill_valuep` holds one aligned element of `dtype`.
    unsafe {
        match dtype {
            NcType::Byte => write_typed_fill(fill_valuep, attr, netcdf_core::NC_FILL_BYTE),
            NcType::UByte => write_typed_fill(fill_valuep, attr, netcdf_core::NC_FILL_UBYTE),
            NcType::Short => write_typed_fill(fill_valuep, attr, netcdf_core::NC_FILL_SHORT),
            NcType::UShort => write_typed_fill(fill_valuep, attr, netcdf_core::NC_FILL_USHORT),
            NcType::Int => write_typed_fill(fill_valuep, attr, netcdf_core::NC_FILL_INT),
            NcType::UInt => write_typed_fill(fill_valuep, attr, netcdf_core::NC_FILL_UINT),
            NcType::Int64 => write_typed_fill(fill_valuep, attr, netcdf_core::NC_FILL_INT64),
            NcType::UInt64 => write_typed_fill(fill_valuep, attr, netcdf_core::NC_FILL_UINT64),
            NcType::Float => write_typed_fill(fill_valuep, attr, netcdf_core::NC_FILL_FLOAT),
            NcType::Double => write_typed_fill(fill_valuep, attr, netcdf_core::NC_FILL_DOUBLE),
            NcType::Char => {
                let ch = match attr {
                    Some(NcAttrValue::Chars(s)) => s.as_bytes().first().copied().unwrap_or(0),
                    Some(_) => return Err(NC_ECHAR),
                    None => netcdf_core::NC_FILL_CHAR,
                };
                ptr::write(fill_valuep.cast::<u8>(), ch);
                Ok(())
            }
            NcType::String => write_string_fill(fill_valuep, attr),
            _ => Err(NC_EBADTYPE),
        }
    }
}

fn quantize_from_attrs(attrs: &[netcdf_core::NcAttribute]) -> (c_int, c_int) {
    for attr in attrs {
        let mode = match attr.name.as_str() {
            "_QuantizeBitGroomNumberOfSignificantDigits" => NC_QUANTIZE_BITGROOM,
            "_QuantizeGranularBitRoundNumberOfSignificantDigits" => NC_QUANTIZE_GRANULARBR,
            "_QuantizeBitRoundNumberOfSignificantBits" => NC_QUANTIZE_BITROUND,
            _ => continue,
        };
        let mut buf = [0_i32; 1];
        if crate::convert::convert_attr_numeric(&attr.value, &mut buf).is_ok() {
            return (mode, buf[0]);
        }
    }
    (NC_NOQUANTIZE, 0)
}

/// Close an open NetCDF file handle (flushing pending writes) and invalidate all associated group IDs.
#[no_mangle]
pub extern "C" fn nc_close(ncid: c_int) -> c_int {
    ffi_guard(|| {
        match remove_file(ncid)? {
            OpenHandle::Read(_) => {}
            OpenHandle::Write(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                guard.flush()?;
            }
            OpenHandle::EditClassic(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                let editor = guard.editor.take().ok_or(NC_EBADID)?;
                editor.finish().map_err(|e| map_writer_error(&e))?;
            }
            #[cfg(feature = "netcdf4")]
            OpenHandle::EditNc4(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                guard.flush_pending_vars()?;
                let appender = guard.appender.take().ok_or(NC_EBADID)?;
                appender.finish().map_err(|e| map_writer_error(&e))?;
            }
        }
        Ok(NC_NOERR)
    })
}

/// Query the NetCDF format code (`NC_FORMAT_*`).
///
/// # Safety
///
/// When `formatp` is non-NULL, it must be a valid writable `c_int` pointer.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_format(ncid: c_int, formatp: *mut c_int) -> c_int {
    ffi_guard(|| {
        let (handle, _) = lookup_handle(ncid)?;
        let format = match handle {
            OpenHandle::Read(file) => file.file.format(),
            OpenHandle::Write(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                write_format_to_nc_format(guard.format)
            }
            OpenHandle::EditClassic(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                guard.editor()?.format()
            }
            #[cfg(feature = "netcdf4")]
            OpenHandle::EditNc4(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                guard.format
            }
        };
        // SAFETY: `write_opt` skips NULL pointers.
        unsafe { write_opt(formatp, nc_format_code(format)) };
        Ok(NC_NOERR)
    })
}

/// Query extended format and open-mode flags (`NC_FORMATX_*`).
///
/// # Safety
///
/// Non-NULL output pointers must be valid and writable.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_format_extended(
    ncid: c_int,
    format_modep: *mut c_int,
    modep: *mut c_int,
) -> c_int {
    ffi_guard(|| {
        let (handle, _) = lookup_handle(ncid)?;
        let (formatx, mode) = match handle {
            OpenHandle::Read(file) => nc_format_extended(file.file.format()),
            OpenHandle::Write(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                let (fx, base_mode) = nc_format_extended(write_format_to_nc_format(guard.format));
                (fx, base_mode | NC_WRITE)
            }
            OpenHandle::EditClassic(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                let (fx, base_mode) = nc_format_extended(guard.editor()?.format());
                (fx, base_mode | NC_WRITE)
            }
            #[cfg(feature = "netcdf4")]
            OpenHandle::EditNc4(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                let (fx, base_mode) = nc_format_extended(guard.format);
                (fx, base_mode | NC_WRITE)
            }
        };
        // SAFETY: `write_opt` skips NULL pointers.
        unsafe {
            write_opt(format_modep, formatx);
            write_opt(modep, mode);
        }
        Ok(NC_NOERR)
    })
}

/// Return a pointer to a static error description string for `ncerr`.
#[no_mangle]
pub extern "C" fn nc_strerror(ncerr: c_int) -> *const c_char {
    error_message_ptr(ncerr)
}

/// Return a pointer to a static library version string.
#[no_mangle]
pub extern "C" fn nc_inq_libvers() -> *const c_char {
    LIBVERS_CSTR.as_ptr()
}

/// Query counts of dimensions, variables, attributes, and the first unlimited dimension ID.
///
/// # Safety
///
/// Non-NULL output pointers must be valid and writable.
#[no_mangle]
pub unsafe extern "C" fn nc_inq(
    ncid: c_int,
    ndimsp: *mut c_int,
    nvarsp: *mut c_int,
    ngattsp: *mut c_int,
    unlimdimidp: *mut c_int,
) -> c_int {
    ffi_guard(|| {
        let (handle, gid) = lookup_handle(ncid)?;
        let (ndims, nvars, natts, unlim_opt) = match handle {
            OpenHandle::Read(file) => {
                let group = file.group_ref(gid)?;
                (
                    group.dimensions.len(),
                    group.variables.len(),
                    group.attributes.len(),
                    file.first_unlimited_dim_id(gid),
                )
            }
            OpenHandle::Write(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                let group = guard.group(gid)?;
                (
                    group.local_dim_ids.len(),
                    group.var_ids.len(),
                    group.attrs.len(),
                    guard.first_unlimited_dim_id(gid),
                )
            }
            OpenHandle::EditClassic(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                let ed = guard.editor()?;
                let dims = ed.dimensions();
                let unlim = dims.iter().position(|(_, _, is_unlim)| *is_unlim);
                (
                    dims.len(),
                    ed.variables().len(),
                    ed.global_attributes().len(),
                    unlim,
                )
            }
            #[cfg(feature = "netcdf4")]
            OpenHandle::EditNc4(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                let grp = guard.group_entry(gid)?;
                (
                    grp.local_dim_ids.len(),
                    grp.var_ids.len() + guard.pending_vars_in_group(gid),
                    grp.attrs.len(),
                    guard.first_unlimited_dim_id(gid),
                )
            }
        };
        let ndims = c_int::try_from(ndims).map_err(|_| NC_EINVAL)?;
        let nvars = c_int::try_from(nvars).map_err(|_| NC_EINVAL)?;
        let natts = c_int::try_from(natts).map_err(|_| NC_EINVAL)?;
        let unlim = match unlim_opt {
            Some(id) => c_int::try_from(id).map_err(|_| NC_EINVAL)?,
            None => -1,
        };
        // SAFETY: `write_opt` skips NULL pointers.
        unsafe {
            write_opt(ndimsp, ndims);
            write_opt(nvarsp, nvars);
            write_opt(ngattsp, natts);
            write_opt(unlimdimidp, unlim);
        }
        Ok(NC_NOERR)
    })
}

/// Query the number of dimensions defined in this group.
///
/// # Safety
///
/// Non-NULL `ndimsp` must be valid and writable.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_ndims(ncid: c_int, ndimsp: *mut c_int) -> c_int {
    // SAFETY: delegated to `nc_inq`, which checks pointers for NULL.
    unsafe {
        nc_inq(
            ncid,
            ndimsp,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
        )
    }
}

/// Query the number of variables defined in this group.
///
/// # Safety
///
/// Non-NULL `nvarsp` must be valid and writable.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_nvars(ncid: c_int, nvarsp: *mut c_int) -> c_int {
    // SAFETY: delegated to `nc_inq`, which checks pointers for NULL.
    unsafe {
        nc_inq(
            ncid,
            ptr::null_mut(),
            nvarsp,
            ptr::null_mut(),
            ptr::null_mut(),
        )
    }
}

/// Query the number of group/global attributes.
///
/// # Safety
///
/// Non-NULL `ngattsp` must be valid and writable.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_natts(ncid: c_int, ngattsp: *mut c_int) -> c_int {
    // SAFETY: delegated to `nc_inq`, which checks pointers for NULL.
    unsafe {
        nc_inq(
            ncid,
            ptr::null_mut(),
            ptr::null_mut(),
            ngattsp,
            ptr::null_mut(),
        )
    }
}

/// Query the ID of the first unlimited dimension visible from this group (`-1` if none).
///
/// # Safety
///
/// Non-NULL `unlimdimidp` must be valid and writable.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_unlimdim(ncid: c_int, unlimdimidp: *mut c_int) -> c_int {
    // SAFETY: delegated to `nc_inq`, which checks pointers for NULL.
    unsafe {
        nc_inq(
            ncid,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            unlimdimidp,
        )
    }
}

fn resolve_dim_name_and_size(ncid: c_int, dimid: c_int) -> Result<(String, u64), c_int> {
    let (handle, _) = lookup_handle(ncid)?;
    let idx = usize::try_from(dimid).map_err(|_| NC_EBADDIM)?;
    match handle {
        OpenHandle::Read(file) => {
            let dim = file.dims.get(idx).ok_or(NC_EBADDIM)?;
            Ok((dim.name.clone(), dim.size))
        }
        OpenHandle::Write(session) => {
            let guard = session.lock().unwrap_or_else(|e| e.into_inner());
            let dim = guard.dims.get(idx).ok_or(NC_EBADDIM)?;
            Ok((dim.name.clone(), dim.size))
        }
        OpenHandle::EditClassic(session) => {
            let guard = session.lock().unwrap_or_else(|e| e.into_inner());
            let dims = guard.editor()?.dimensions();
            let (name, size, _) = dims.get(idx).ok_or(NC_EBADDIM)?;
            Ok(((*name).to_owned(), *size))
        }
        #[cfg(feature = "netcdf4")]
        OpenHandle::EditNc4(session) => {
            let guard = session.lock().unwrap_or_else(|e| e.into_inner());
            let dim = guard.dims.get(idx).ok_or(NC_EBADDIM)?;
            Ok((dim.name.clone(), dim.size))
        }
    }
}

/// Query a dimension's name and length.
///
/// # Safety
///
/// Non-NULL `name` must hold at least `NC_MAX_NAME + 1` bytes; non-NULL `lenp` must be writable.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_dim(
    ncid: c_int,
    dimid: c_int,
    name: *mut c_char,
    lenp: *mut usize,
) -> c_int {
    ffi_guard(|| {
        let (dim_name, dim_size) = resolve_dim_name_and_size(ncid, dimid)?;
        let len = usize::try_from(dim_size).map_err(|_| NC_EINVAL)?;
        // SAFETY: `write_name` and `write_opt` check for NULL.
        unsafe {
            write_name(name, &dim_name)?;
            write_opt(lenp, len);
        }
        Ok(NC_NOERR)
    })
}

/// Query a dimension ID by name, searching this group and then ancestors.
///
/// # Safety
///
/// `name` must be a valid NUL-terminated string; non-NULL `idp` must be writable.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_dimid(ncid: c_int, name: *const c_char, idp: *mut c_int) -> c_int {
    ffi_guard(|| {
        let (handle, gid) = lookup_handle(ncid)?;
        // SAFETY: validated non-NULL inside `read_c_str`.
        let dim_name = unsafe { read_c_str(name)? };
        let dim_id = match handle {
            OpenHandle::Read(file) => file.resolve_dim_id(gid, dim_name),
            OpenHandle::Write(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                guard.resolve_dim_id(gid, dim_name)
            }
            OpenHandle::EditClassic(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                guard
                    .editor()?
                    .dimensions()
                    .iter()
                    .position(|(n, _, _)| *n == dim_name)
            }
            #[cfg(feature = "netcdf4")]
            OpenHandle::EditNc4(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                guard.resolve_dim_id(gid, dim_name)
            }
        }
        .ok_or(NC_EBADDIM)?;
        let id = c_int::try_from(dim_id).map_err(|_| NC_EINVAL)?;
        // SAFETY: `write_opt` skips NULL pointers.
        unsafe { write_opt(idp, id) };
        Ok(NC_NOERR)
    })
}

/// Query a dimension's name.
///
/// # Safety
///
/// Non-NULL `name` must hold at least `NC_MAX_NAME + 1` bytes.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_dimname(ncid: c_int, dimid: c_int, name: *mut c_char) -> c_int {
    // SAFETY: delegated to `nc_inq_dim`.
    unsafe { nc_inq_dim(ncid, dimid, name, ptr::null_mut()) }
}

/// Query a dimension's full, untruncated name into a caller-sized buffer.
///
/// # Safety
///
/// Non-NULL `name` must hold at least `buf_len` writable bytes; non-NULL `full_lenp` must be writable.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_dimname_full(
    ncid: c_int,
    dimid: c_int,
    buf_len: usize,
    name: *mut c_char,
    full_lenp: *mut usize,
) -> c_int {
    ffi_guard(|| {
        let (dim_name, _) = resolve_dim_name_and_size(ncid, dimid)?;
        // SAFETY: delegated to `write_name_full`.
        unsafe { write_name_full(buf_len, name, full_lenp, &dim_name)? };
        Ok(NC_NOERR)
    })
}

/// Query a dimension's length.
///
/// # Safety
///
/// Non-NULL `lenp` must be writable.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_dimlen(ncid: c_int, dimid: c_int, lenp: *mut usize) -> c_int {
    // SAFETY: delegated to `nc_inq_dim`.
    unsafe { nc_inq_dim(ncid, dimid, ptr::null_mut(), lenp) }
}

fn resolve_var_meta(
    ncid: c_int,
    varid: c_int,
    need_dim_ids: bool,
) -> Result<(String, c_int, Vec<usize>, usize), c_int> {
    let (handle, gid) = lookup_handle(ncid)?;
    match handle {
        OpenHandle::Read(file) => {
            let (var, _) = file.variable_meta(gid, varid)?;
            let ids = if need_dim_ids {
                file.variable_dim_ids(gid, var)?
            } else {
                vec![0; var.dimensions.len()]
            };
            Ok((
                var.name.clone(),
                file.resolve_nc_type_id(gid, &var.dtype),
                ids,
                var.attributes.len(),
            ))
        }
        OpenHandle::Write(session) => {
            let guard = session.lock().unwrap_or_else(|e| e.into_inner());
            let slot = guard.var_slot(gid, varid)?;
            let var = &guard.vars[slot];
            let xtype = var
                .user_typeid
                .unwrap_or_else(|| guard.resolve_nc_type_id(gid, &var.dtype));
            Ok((
                var.name.clone(),
                xtype,
                var.dim_ids.clone(),
                var.attrs.len(),
            ))
        }
        OpenHandle::EditClassic(session) => {
            let guard = session.lock().unwrap_or_else(|e| e.into_inner());
            let var = guard.find_var(varid)?;
            Ok((
                var.name.clone(),
                nc_type_code(&var.dtype),
                var.dim_ids.clone(),
                var.attributes.len(),
            ))
        }
        #[cfg(feature = "netcdf4")]
        OpenHandle::EditNc4(session) => {
            let guard = session.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(pidx) = guard.pending_var_index(gid, varid)? {
                let pv = &guard.pending_vars[pidx];
                let xtype = pv
                    .user_typeid
                    .unwrap_or_else(|| guard.resolve_nc_type_id(gid, &pv.dtype));
                return Ok((pv.name.clone(), xtype, pv.dim_ids.clone(), pv.attrs.len()));
            }
            let slot = guard.var_slot(gid, varid)?;
            let var = &guard.vars[slot];
            let ids = if need_dim_ids {
                var.dim_ids.clone()
            } else {
                vec![0; var.dim_ids.len()]
            };
            Ok((
                var.name.clone(),
                guard.resolve_nc_type_id(gid, &var.dtype),
                ids,
                var.attrs.len(),
            ))
        }
    }
}

/// Query full metadata for a variable.
///
/// # Safety
///
/// Non-NULL `name` must hold `NC_MAX_NAME + 1` bytes; non-NULL `dimidsp` must hold `ndims` entries.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_var(
    ncid: c_int,
    varid: c_int,
    name: *mut c_char,
    xtypep: *mut c_int,
    ndimsp: *mut c_int,
    dimidsp: *mut c_int,
    nattsp: *mut c_int,
) -> c_int {
    ffi_guard(|| {
        let (var_name, xtype, dim_ids, natts) = resolve_var_meta(ncid, varid, !dimidsp.is_null())?;
        let ndims = c_int::try_from(dim_ids.len()).map_err(|_| NC_EINVAL)?;
        let natts = c_int::try_from(natts).map_err(|_| NC_EINVAL)?;
        // SAFETY: `write_name` and `write_opt` check for NULL.
        unsafe {
            write_name(name, &var_name)?;
            write_opt(xtypep, xtype);
            write_opt(ndimsp, ndims);
            write_opt(nattsp, natts);
        }
        if !dimidsp.is_null() {
            for (idx, dim_id) in dim_ids.into_iter().enumerate() {
                let id = c_int::try_from(dim_id).map_err(|_| NC_EINVAL)?;
                // SAFETY: caller guarantees `dimidsp` holds at least `ndims` slots.
                unsafe { ptr::write(dimidsp.add(idx), id) };
            }
        }
        Ok(NC_NOERR)
    })
}

/// Query a variable ID by name within the group identified by `ncid`.
///
/// # Safety
///
/// `name` must be a valid NUL-terminated string; non-NULL `varidp` must be writable.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_varid(
    ncid: c_int,
    name: *const c_char,
    varidp: *mut c_int,
) -> c_int {
    ffi_guard(|| {
        let (handle, gid) = lookup_handle(ncid)?;
        // SAFETY: validated non-NULL inside `read_c_str`.
        let var_name = unsafe { read_c_str(name)? };
        let idx = match handle {
            OpenHandle::Read(file) => *file
                .group_entry(gid)?
                .var_by_name
                .get(var_name)
                .ok_or(NC_ENOTVAR)?,
            OpenHandle::Write(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                *guard
                    .group(gid)?
                    .var_by_name
                    .get(var_name)
                    .ok_or(NC_ENOTVAR)?
            }
            OpenHandle::EditClassic(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                guard
                    .editor()?
                    .variables()
                    .iter()
                    .position(|v| v.name == var_name)
                    .ok_or(NC_ENOTVAR)?
            }
            #[cfg(feature = "netcdf4")]
            OpenHandle::EditNc4(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                let grp = guard.group_entry(gid)?;
                if let Some(&id) = grp.var_by_name.get(var_name) {
                    id
                } else {
                    let base_len = grp.var_ids.len();
                    let rel = guard
                        .pending_vars
                        .iter()
                        .filter(|pv| pv.group_id == gid)
                        .position(|pv| pv.name == var_name)
                        .ok_or(NC_ENOTVAR)?;
                    base_len + rel
                }
            }
        };
        let id = c_int::try_from(idx).map_err(|_| NC_EINVAL)?;
        // SAFETY: `write_opt` skips NULL pointers.
        unsafe { write_opt(varidp, id) };
        Ok(NC_NOERR)
    })
}

/// Query a variable's name.
///
/// # Safety
///
/// Non-NULL `name` must hold `NC_MAX_NAME + 1` bytes.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_varname(ncid: c_int, varid: c_int, name: *mut c_char) -> c_int {
    // SAFETY: delegated to `nc_inq_var`.
    unsafe {
        nc_inq_var(
            ncid,
            varid,
            name,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
        )
    }
}

/// Query a variable's full, untruncated name into a caller-sized buffer.
///
/// # Safety
///
/// Non-NULL `name` must hold at least `buf_len` writable bytes; non-NULL `full_lenp` must be writable.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_varname_full(
    ncid: c_int,
    varid: c_int,
    buf_len: usize,
    name: *mut c_char,
    full_lenp: *mut usize,
) -> c_int {
    ffi_guard(|| {
        let (var_name, _, _, _) = resolve_var_meta(ncid, varid, false)?;
        // SAFETY: delegated to `write_name_full`.
        unsafe { write_name_full(buf_len, name, full_lenp, &var_name)? };
        Ok(NC_NOERR)
    })
}

/// Query a variable's NetCDF type code.
///
/// # Safety
///
/// Non-NULL `xtypep` must be writable.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_vartype(ncid: c_int, varid: c_int, xtypep: *mut c_int) -> c_int {
    // SAFETY: delegated to `nc_inq_var`.
    unsafe {
        nc_inq_var(
            ncid,
            varid,
            ptr::null_mut(),
            xtypep,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
        )
    }
}

/// Query a variable's rank.
///
/// # Safety
///
/// Non-NULL `ndimsp` must be writable.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_varndims(ncid: c_int, varid: c_int, ndimsp: *mut c_int) -> c_int {
    // SAFETY: delegated to `nc_inq_var`.
    unsafe {
        nc_inq_var(
            ncid,
            varid,
            ptr::null_mut(),
            ptr::null_mut(),
            ndimsp,
            ptr::null_mut(),
            ptr::null_mut(),
        )
    }
}

/// Query a variable's dimension IDs.
///
/// # Safety
///
/// Non-NULL `dimidsp` must hold at least `ndims` entries.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_vardimid(ncid: c_int, varid: c_int, dimidsp: *mut c_int) -> c_int {
    // SAFETY: delegated to `nc_inq_var`.
    unsafe {
        nc_inq_var(
            ncid,
            varid,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            dimidsp,
            ptr::null_mut(),
        )
    }
}

/// Query a variable's attribute count.
///
/// # Safety
///
/// Non-NULL `nattsp` must be writable.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_varnatts(ncid: c_int, varid: c_int, nattsp: *mut c_int) -> c_int {
    // SAFETY: delegated to `nc_inq_var`.
    unsafe {
        nc_inq_var(
            ncid,
            varid,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            nattsp,
        )
    }
}

/// Query an attribute's type code and element count.
///
/// # Safety
///
/// `name` must be a valid NUL-terminated string; non-NULL output pointers must be writable.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_att(
    ncid: c_int,
    varid: c_int,
    name: *const c_char,
    xtypep: *mut c_int,
    lenp: *mut usize,
) -> c_int {
    ffi_guard(|| {
        let (handle, gid) = lookup_handle(ncid)?;
        // SAFETY: validated non-NULL inside `read_c_str`.
        let att_name = unsafe { read_c_str(name)? };
        let (xtype, len) = match handle {
            OpenHandle::Read(file) => {
                let (_, attr) = file.find_attr_by_name(gid, varid, att_name)?;
                let (mut code, len) = attr_type_and_len(&attr.value);
                if let NcAttrValue::UserDefined { dtype, .. } = &attr.value {
                    code = file.resolve_nc_type_id(gid, dtype);
                }
                (code, len)
            }
            OpenHandle::Write(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                let (_, attr) = guard.find_attr_by_name(gid, varid, att_name)?;
                let (mut code, len) = attr_type_and_len(&attr.value);
                if let NcAttrValue::UserDefined { dtype, .. } = &attr.value {
                    code = guard.resolve_nc_type_id(gid, dtype);
                }
                (code, len)
            }
            OpenHandle::EditClassic(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                let (_, attr) = guard.find_attr_by_name(varid, att_name)?;
                attr_type_and_len(&attr.value)
            }
            #[cfg(feature = "netcdf4")]
            OpenHandle::EditNc4(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                let (_, attr) = guard.find_attr_by_name(gid, varid, att_name)?;
                let (mut code, len) = attr_type_and_len(&attr.value);
                if let NcAttrValue::UserDefined { dtype, .. } = &attr.value {
                    code = guard.resolve_nc_type_id(gid, dtype);
                }
                (code, len)
            }
        };
        // SAFETY: `write_opt` skips NULL pointers.
        unsafe {
            write_opt(xtypep, xtype);
            write_opt(lenp, len);
        }
        Ok(NC_NOERR)
    })
}

/// Query an attribute's type code.
///
/// # Safety
///
/// `name` must be NUL-terminated; non-NULL `xtypep` must be writable.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_atttype(
    ncid: c_int,
    varid: c_int,
    name: *const c_char,
    xtypep: *mut c_int,
) -> c_int {
    // SAFETY: delegated to `nc_inq_att`.
    unsafe { nc_inq_att(ncid, varid, name, xtypep, ptr::null_mut()) }
}

/// Query an attribute's element count.
///
/// # Safety
///
/// `name` must be NUL-terminated; non-NULL `lenp` must be writable.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_attlen(
    ncid: c_int,
    varid: c_int,
    name: *const c_char,
    lenp: *mut usize,
) -> c_int {
    // SAFETY: delegated to `nc_inq_att`.
    unsafe { nc_inq_att(ncid, varid, name, ptr::null_mut(), lenp) }
}

fn resolve_att_name(ncid: c_int, varid: c_int, attnum: c_int) -> Result<String, c_int> {
    let (handle, gid) = lookup_handle(ncid)?;
    let idx = usize::try_from(attnum).map_err(|_| NC_ENOTATT)?;
    match handle {
        OpenHandle::Read(file) => {
            let attrs = file.attrs_for(gid, varid)?;
            Ok(attrs.get(idx).ok_or(NC_ENOTATT)?.name.clone())
        }
        OpenHandle::Write(session) => {
            let guard = session.lock().unwrap_or_else(|e| e.into_inner());
            let attrs = guard.attrs_for(gid, varid)?;
            Ok(attrs.get(idx).ok_or(NC_ENOTATT)?.attr.name.clone())
        }
        OpenHandle::EditClassic(session) => {
            let guard = session.lock().unwrap_or_else(|e| e.into_inner());
            let attrs = guard.attrs_for(varid)?;
            Ok(attrs.get(idx).ok_or(NC_ENOTATT)?.name.clone())
        }
        #[cfg(feature = "netcdf4")]
        OpenHandle::EditNc4(session) => {
            let guard = session.lock().unwrap_or_else(|e| e.into_inner());
            let attrs = guard.attrs_for(gid, varid)?;
            Ok(attrs.get(idx).ok_or(NC_ENOTATT)?.name.clone())
        }
    }
}

/// Query an attribute's name by attribute index.
///
/// # Safety
///
/// Non-NULL `name` must hold at least `NC_MAX_NAME + 1` bytes.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_attname(
    ncid: c_int,
    varid: c_int,
    attnum: c_int,
    name: *mut c_char,
) -> c_int {
    ffi_guard(|| {
        let att_name = resolve_att_name(ncid, varid, attnum)?;
        // SAFETY: `write_name` checks for NULL and truncates safely at `NC_MAX_NAME`.
        unsafe { write_name(name, &att_name)? };
        Ok(NC_NOERR)
    })
}

/// Query an attribute's full, untruncated name into a caller-sized buffer.
///
/// # Safety
///
/// Non-NULL `name` must hold at least `buf_len` writable bytes; non-NULL `full_lenp` must be writable.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_attname_full(
    ncid: c_int,
    varid: c_int,
    attnum: c_int,
    buf_len: usize,
    name: *mut c_char,
    full_lenp: *mut usize,
) -> c_int {
    ffi_guard(|| {
        let att_name = resolve_att_name(ncid, varid, attnum)?;
        // SAFETY: delegated to `write_name_full`.
        unsafe { write_name_full(buf_len, name, full_lenp, &att_name)? };
        Ok(NC_NOERR)
    })
}

/// Query an attribute's index by name.
///
/// # Safety
///
/// `name` must be NUL-terminated; non-NULL `idp` must be writable.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_attid(
    ncid: c_int,
    varid: c_int,
    name: *const c_char,
    idp: *mut c_int,
) -> c_int {
    ffi_guard(|| {
        let (handle, gid) = lookup_handle(ncid)?;
        // SAFETY: validated non-NULL inside `read_c_str`.
        let att_name = unsafe { read_c_str(name)? };
        let idx = match handle {
            OpenHandle::Read(file) => file.find_attr_by_name(gid, varid, att_name)?.0,
            OpenHandle::Write(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                guard.find_attr_by_name(gid, varid, att_name)?.0
            }
            OpenHandle::EditClassic(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                guard.find_attr_by_name(varid, att_name)?.0
            }
            #[cfg(feature = "netcdf4")]
            OpenHandle::EditNc4(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                guard.find_attr_by_name(gid, varid, att_name)?.0
            }
        };
        let id = c_int::try_from(idx).map_err(|_| NC_EINVAL)?;
        // SAFETY: `write_opt` skips NULL pointers.
        unsafe { write_opt(idp, id) };
        Ok(NC_NOERR)
    })
}

/// Query the number and IDs of direct child groups of `ncid`.
///
/// # Safety
///
/// Non-NULL `numgrps` must be writable; non-NULL `ncids` must hold `numgrps` entries.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_grps(ncid: c_int, numgrps: *mut c_int, ncids: *mut c_int) -> c_int {
    ffi_guard(|| {
        let (handle, gid) = lookup_handle(ncid)?;
        let (file_id, _) = crate::handles::decode_ncid(ncid)?;
        let child_gids: Vec<u16> = match handle {
            OpenHandle::Read(file) => file
                .group_entry(gid)?
                .children
                .iter()
                .map(|&(_, cg)| cg)
                .collect(),
            OpenHandle::Write(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                guard
                    .group(gid)?
                    .children
                    .iter()
                    .map(|&(_, cg)| cg)
                    .collect()
            }
            OpenHandle::EditClassic(_) => Vec::new(),
            #[cfg(feature = "netcdf4")]
            OpenHandle::EditNc4(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                guard
                    .group_entry(gid)?
                    .children
                    .iter()
                    .map(|&(_, cg)| cg)
                    .collect()
            }
        };
        let count = c_int::try_from(child_gids.len()).map_err(|_| NC_EINVAL)?;
        // SAFETY: `write_opt` skips NULL pointers.
        unsafe { write_opt(numgrps, count) };
        if !ncids.is_null() {
            for (idx, child_gid) in child_gids.into_iter().enumerate() {
                // SAFETY: caller guarantees `ncids` holds `count` entries.
                unsafe { ptr::write(ncids.add(idx), encode_ncid(file_id, child_gid)) };
            }
        }
        Ok(NC_NOERR)
    })
}

/// Look up a direct child group's `ncid` by name.
///
/// # Safety
///
/// `grp_name` must be NUL-terminated; non-NULL `grp_ncid` must be writable.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_grp_ncid(
    ncid: c_int,
    grp_name: *const c_char,
    grp_ncid: *mut c_int,
) -> c_int {
    ffi_guard(|| {
        let (handle, gid) = lookup_handle(ncid)?;
        let (file_id, _) = crate::handles::decode_ncid(ncid)?;
        // SAFETY: validated non-NULL inside `read_c_str`.
        let name = unsafe { read_c_str(grp_name)? };
        let child_gid = match handle {
            OpenHandle::Read(file) => file
                .group_entry(gid)?
                .children
                .iter()
                .find(|(child_name, _)| child_name == name)
                .map(|&(_, cg)| cg),
            OpenHandle::Write(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                guard
                    .group(gid)?
                    .children
                    .iter()
                    .find(|(child_name, _)| child_name == name)
                    .map(|&(_, cg)| cg)
            }
            OpenHandle::EditClassic(_) => None,
            #[cfg(feature = "netcdf4")]
            OpenHandle::EditNc4(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                guard
                    .group_entry(gid)?
                    .children
                    .iter()
                    .find(|(child_name, _)| child_name == name)
                    .map(|&(_, cg)| cg)
            }
        }
        .ok_or(NC_ENOGRP)?;
        // SAFETY: `write_opt` skips NULL pointers.
        unsafe { write_opt(grp_ncid, encode_ncid(file_id, child_gid)) };
        Ok(NC_NOERR)
    })
}

fn plan_nc4_var_chunking<'a>(
    dtype: &NcType,
    dims: impl Iterator<Item = (&'a str, u64, bool)>,
    has_filters: bool,
    explicit_chunks: Option<&[u64]>,
) -> Result<(c_int, Option<Vec<u64>>), c_int> {
    let mut shape = Vec::new();
    let mut is_unlimited = Vec::new();
    let mut dim_names = Vec::new();
    for (name, size, unlim) in dims {
        shape.push(size);
        is_unlimited.push(unlim);
        dim_names.push(name);
    }
    let elem_size = match dtype {
        // HDF5 variable-length / string descriptor (`hvl_t`) occupies 16 bytes on disk,
        // matching `netcdf_writer::nc4_hdf5_element_size`.
        NcType::String | NcType::VLen { .. } => 16,
        other => other.size().map_err(|_| NC_EBADTYPE)?,
    };
    let summary = netcdf_writer::chunking::plan_storage(
        &shape,
        &is_unlimited,
        &dim_names,
        elem_size,
        has_filters,
        explicit_chunks,
        false,
        &netcdf_writer::ChunkingConfig::default(),
    )
    .map_err(|e| map_writer_error(&e))?;
    match summary.storage {
        netcdf_writer::StorageClass::Chunked(chunks) => Ok((NC_CHUNKED, Some(chunks))),
        netcdf_writer::StorageClass::Compact => Ok((NC_COMPACT, None)),
        netcdf_writer::StorageClass::Contiguous => Ok((NC_CONTIGUOUS, None)),
    }
}

/// Query a variable's storage layout (`NC_CHUNKED`, `NC_CONTIGUOUS`, `NC_COMPACT`) and chunk shape.
///
/// # Safety
///
/// Non-NULL `storagep` must be writable; when chunked, non-NULL `chunksizesp` must hold `ndims` entries.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_var_chunking(
    ncid: c_int,
    varid: c_int,
    storagep: *mut c_int,
    chunksizesp: *mut usize,
) -> c_int {
    ffi_guard(|| {
        let (handle, gid) = lookup_handle(ncid)?;
        let (storage, chunk_shape) = match handle {
            OpenHandle::Read(file) => {
                let (_, path) = file.variable_meta(gid, varid)?;
                let info = file
                    .file
                    .variable_storage_info(&path)
                    .map_err(|e| map_reader_error(&e))?;
                let st = match info.layout {
                    NcStorageLayout::Chunked => NC_CHUNKED,
                    NcStorageLayout::Compact => NC_COMPACT,
                    NcStorageLayout::Contiguous | NcStorageLayout::External => NC_CONTIGUOUS,
                };
                (st, info.chunk_shape)
            }
            OpenHandle::Write(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                let slot = guard.var_slot(gid, varid)?;
                let var = &guard.vars[slot];
                if !guard.supports_nc4_storage() {
                    (NC_CONTIGUOUS, None)
                } else {
                    plan_nc4_var_chunking(
                        &var.dtype,
                        var.dim_ids.iter().map(|&dim_id| {
                            let dim = &guard.dims[dim_id];
                            (dim.name.as_str(), dim.size, dim.is_unlimited)
                        }),
                        var.has_filters(),
                        var.chunking.as_deref(),
                    )?
                }
            }
            OpenHandle::EditClassic(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                let _ = guard.find_var(varid)?;
                (NC_CONTIGUOUS, None)
            }
            #[cfg(feature = "netcdf4")]
            OpenHandle::EditNc4(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(pidx) = guard.pending_var_index(gid, varid)? {
                    let pv = &guard.pending_vars[pidx];
                    let has_filters = pv.shuffle
                        || pv.deflate_level.is_some()
                        || pv.fletcher32
                        || pv.zstd_level.is_some();
                    plan_nc4_var_chunking(
                        &pv.dtype,
                        pv.dim_ids.iter().map(|&dim_id| {
                            let dim = &guard.dims[dim_id];
                            (dim.name.as_str(), dim.size, dim.is_unlimited)
                        }),
                        has_filters,
                        pv.chunk_shape.as_deref(),
                    )?
                } else {
                    let slot = guard.var_slot(gid, varid)?;
                    let path = guard.vars[slot].full_path.clone();
                    guard.refresh_snapshot()?;
                    let info = guard
                        .snapshot
                        .file
                        .variable_storage_info(&path)
                        .map_err(|e| map_reader_error(&e))?;
                    let st = match info.layout {
                        NcStorageLayout::Chunked => NC_CHUNKED,
                        NcStorageLayout::Compact => NC_COMPACT,
                        NcStorageLayout::Contiguous | NcStorageLayout::External => NC_CONTIGUOUS,
                    };
                    (st, info.chunk_shape)
                }
            }
        };
        // SAFETY: `write_opt` skips NULL pointers.
        unsafe { write_opt(storagep, storage) };
        if storage == NC_CHUNKED && !chunksizesp.is_null() {
            if let Some(chunk_shape) = chunk_shape {
                for (idx, dim_chunk) in chunk_shape.into_iter().enumerate() {
                    let size = usize::try_from(dim_chunk).map_err(|_| NC_EINVAL)?;
                    // SAFETY: caller guarantees `chunksizesp` holds `ndims` entries.
                    unsafe { ptr::write(chunksizesp.add(idx), size) };
                }
            }
        }
        Ok(NC_NOERR)
    })
}

/// Query a variable's shuffle and deflate filter settings.
///
/// # Safety
///
/// Non-NULL output pointers must be valid and writable.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_var_deflate(
    ncid: c_int,
    varid: c_int,
    shufflep: *mut c_int,
    deflatep: *mut c_int,
    deflate_levelp: *mut c_int,
) -> c_int {
    ffi_guard(|| {
        let (handle, gid) = lookup_handle(ncid)?;
        let (shuffle, deflate_level) = match handle {
            OpenHandle::Read(file) => {
                let (_, path) = file.variable_meta(gid, varid)?;
                let info = file
                    .file
                    .variable_storage_info(&path)
                    .map_err(|e| map_reader_error(&e))?;
                (
                    info.shuffle,
                    info.deflate_level.map(|l| c_int::try_from(l).unwrap_or(0)),
                )
            }
            OpenHandle::Write(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                let slot = guard.var_slot(gid, varid)?;
                let var = &guard.vars[slot];
                (var.shuffle, var.deflate_level.map(c_int::from))
            }
            OpenHandle::EditClassic(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                let _ = guard.find_var(varid)?;
                (false, None)
            }
            #[cfg(feature = "netcdf4")]
            OpenHandle::EditNc4(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(pidx) = guard.pending_var_index(gid, varid)? {
                    let pv = &guard.pending_vars[pidx];
                    (pv.shuffle, pv.deflate_level.map(c_int::from))
                } else {
                    let slot = guard.var_slot(gid, varid)?;
                    let path = guard.vars[slot].full_path.clone();
                    guard.refresh_snapshot()?;
                    let info = guard
                        .snapshot
                        .file
                        .variable_storage_info(&path)
                        .map_err(|e| map_reader_error(&e))?;
                    (
                        info.shuffle,
                        info.deflate_level.map(|l| c_int::try_from(l).unwrap_or(0)),
                    )
                }
            }
        };
        let shuffle = c_int::from(shuffle);
        let deflate = c_int::from(deflate_level.is_some());
        let level = deflate_level.unwrap_or(0);
        // SAFETY: `write_opt` skips NULL pointers.
        unsafe {
            write_opt(shufflep, shuffle);
            write_opt(deflatep, deflate);
            write_opt(deflate_levelp, level);
        }
        Ok(NC_NOERR)
    })
}

/// Query a variable's fill mode (`no_fillp`) and fill value (`fill_valuep`).
///
/// For `NC_STRING` variables, a non-NULL `fill_valuep` receives a newly allocated
/// C string pointer that the caller must release via `nc_free_string`.
///
/// # Safety
///
/// Non-NULL `no_fillp` must be writable; non-NULL `fill_valuep` must point to storage
/// aligned and sized for one element of the variable's native type.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_var_fill(
    ncid: c_int,
    varid: c_int,
    no_fillp: *mut c_int,
    fill_valuep: *mut c_void,
) -> c_int {
    ffi_guard(|| {
        let (handle, gid) = lookup_handle(ncid)?;
        let (no_fill, dtype, attr) = match handle {
            OpenHandle::Read(file) => {
                let (var, path) = file.variable_meta(gid, varid)?;
                let info = file
                    .file
                    .variable_storage_info(&path)
                    .map_err(|e| map_reader_error(&e))?;
                (
                    info.no_fill,
                    var.dtype.clone(),
                    var.attribute("_FillValue").map(|a| a.value.clone()),
                )
            }
            OpenHandle::Write(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                let slot = guard.var_slot(gid, varid)?;
                let var = &guard.vars[slot];
                (var.no_fill, var.dtype.clone(), var.fill_value.clone())
            }
            OpenHandle::EditClassic(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                let var = guard.find_var(varid)?;
                (
                    false,
                    var.dtype.clone(),
                    var.attributes
                        .iter()
                        .find(|a| a.name == "_FillValue")
                        .map(|a| a.value.clone()),
                )
            }
            #[cfg(feature = "netcdf4")]
            OpenHandle::EditNc4(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(pidx) = guard.pending_var_index(gid, varid)? {
                    let pv = &guard.pending_vars[pidx];
                    (pv.no_fill, pv.dtype.clone(), pv.fill_value.clone())
                } else {
                    let slot = guard.var_slot(gid, varid)?;
                    let path = guard.vars[slot].full_path.clone();
                    let dtype = guard.vars[slot].dtype.clone();
                    let fill_attr = guard.vars[slot]
                        .attrs
                        .iter()
                        .find(|a| a.name == "_FillValue")
                        .map(|a| a.value.clone());
                    guard.refresh_snapshot()?;
                    let info = guard
                        .snapshot
                        .file
                        .variable_storage_info(&path)
                        .map_err(|e| map_reader_error(&e))?;
                    (info.no_fill, dtype, fill_attr)
                }
            }
        };
        // SAFETY: `write_opt` skips NULL pointers.
        unsafe { write_opt(no_fillp, c_int::from(no_fill)) };
        if fill_valuep.is_null() {
            return Ok(NC_NOERR);
        }
        // SAFETY: caller guarantees `fill_valuep` holds one aligned element of `dtype`.
        unsafe {
            if dtype.is_primitive() {
                write_fill_for_type(&dtype, attr.as_ref(), fill_valuep)?;
            } else {
                crate::udt::write_udt_fill_to_c(&dtype, attr.as_ref(), fill_valuep)?;
            }
        }
        Ok(NC_NOERR)
    })
}

/// Alias for `nc_inq_grp_ncid`.
///
/// # Safety
///
/// `name` must be NUL-terminated; non-NULL `grp_ncid` must be writable.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_ncid(
    ncid: c_int,
    name: *const c_char,
    grp_ncid: *mut c_int,
) -> c_int {
    // SAFETY: forwarded to `nc_inq_grp_ncid`.
    unsafe { nc_inq_grp_ncid(ncid, name, grp_ncid) }
}

fn group_path_for_handle(ncid: c_int) -> Result<(c_int, String, Option<u16>), c_int> {
    let (handle, gid) = lookup_handle(ncid)?;
    let (file_id, _) = crate::handles::decode_ncid(ncid)?;
    let (path, parent) = match handle {
        OpenHandle::Read(file) => {
            let entry = file.group_entry(gid)?;
            (entry.path.clone(), entry.parent)
        }
        OpenHandle::Write(session) => {
            let guard = session.lock().unwrap_or_else(|e| e.into_inner());
            let entry = guard.group(gid)?;
            (entry.path.clone(), entry.parent)
        }
        OpenHandle::EditClassic(_) => (String::new(), None),
        #[cfg(feature = "netcdf4")]
        OpenHandle::EditNc4(session) => {
            let guard = session.lock().unwrap_or_else(|e| e.into_inner());
            let entry = guard.group_entry(gid)?;
            (entry.path.clone(), entry.parent)
        }
    };
    let parent_ncid = parent.map(|p| encode_ncid(file_id, p));
    Ok((parent_ncid.unwrap_or(-1), path, parent))
}

/// Query the leaf name of the group identified by `ncid` (`"/"` for the root group).
///
/// # Safety
///
/// Non-NULL `name` must hold at least `NC_MAX_NAME + 1` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_grpname(ncid: c_int, name: *mut c_char) -> c_int {
    ffi_guard(|| {
        let (_, path, _) = group_path_for_handle(ncid)?;
        let leaf = if path.is_empty() {
            "/"
        } else {
            path.rsplit('/').next().unwrap_or(&path)
        };
        // SAFETY: `write_name` checks for NULL.
        unsafe { write_name(name, leaf)? };
        Ok(NC_NOERR)
    })
}

/// Query the byte length (excluding NUL) of the full group path for `ncid`.
///
/// # Safety
///
/// Non-NULL `lenp` must be writable.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_grpname_len(ncid: c_int, lenp: *mut usize) -> c_int {
    ffi_guard(|| {
        let (_, path, _) = group_path_for_handle(ncid)?;
        let full = if path.is_empty() { 1 } else { 1 + path.len() };
        // SAFETY: `write_opt` checks for NULL.
        unsafe { write_opt(lenp, full) };
        Ok(NC_NOERR)
    })
}

/// Query the full path (`"/"` for root, `"/a/b"` for nested groups) and length of `ncid`.
///
/// # Safety
///
/// Non-NULL `lenp` must be writable; non-NULL `full_name` must hold `full_len + 1` bytes.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_grpname_full(
    ncid: c_int,
    lenp: *mut usize,
    full_name: *mut c_char,
) -> c_int {
    ffi_guard(|| {
        let (_, path, _) = group_path_for_handle(ncid)?;
        let full = if path.is_empty() {
            "/".to_owned()
        } else {
            format!("/{path}")
        };
        // SAFETY: `write_opt` skips NULL; `full_name` holds `full.len() + 1` bytes per contract.
        unsafe {
            write_opt(lenp, full.len());
            if !full_name.is_null() {
                ptr::copy_nonoverlapping(full.as_ptr().cast::<c_char>(), full_name, full.len());
                ptr::write(full_name.add(full.len()), 0);
            }
        }
        Ok(NC_NOERR)
    })
}

/// Query the parent group `ncid` of `ncid` (`NC_ENOGRP` when called on the root group).
///
/// # Safety
///
/// Non-NULL `parent_ncid` must be writable.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_grp_parent(ncid: c_int, parent_ncid: *mut c_int) -> c_int {
    ffi_guard(|| {
        let (parent_id, _, parent_opt) = group_path_for_handle(ncid)?;
        if parent_opt.is_none() {
            return Err(NC_ENOGRP);
        }
        // SAFETY: `write_opt` checks for NULL.
        unsafe { write_opt(parent_ncid, parent_id) };
        Ok(NC_NOERR)
    })
}

/// Query all dimension IDs visible in `ncid` (and optionally ancestor groups).
///
/// # Safety
///
/// Non-NULL `ndims` must be writable; non-NULL `dimids` must hold `*ndims` entries.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_dimids(
    ncid: c_int,
    ndims: *mut c_int,
    dimids: *mut c_int,
    include_parents: c_int,
) -> c_int {
    ffi_guard(|| {
        let (handle, gid) = lookup_handle(ncid)?;
        let collect_chain = |local_fn: &dyn Fn(u16) -> Result<(Vec<usize>, Option<u16>), c_int>| -> Result<Vec<usize>, c_int> {
            let mut ids = Vec::new();
            let mut cur = Some(gid);
            while let Some(cgid) = cur {
                let (local, parent) = local_fn(cgid)?;
                ids.extend(local);
                if include_parents == 0 {
                    break;
                }
                cur = parent;
            }
            Ok(ids)
        };
        let ids: Vec<usize> = match handle {
            OpenHandle::Read(file) => collect_chain(&|cgid| {
                let g = file.group_entry(cgid)?;
                Ok((g.local_dim_ids.clone(), g.parent))
            })?,
            OpenHandle::Write(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                collect_chain(&|cgid| {
                    let g = guard.group(cgid)?;
                    Ok((g.local_dim_ids.clone(), g.parent))
                })?
            }
            OpenHandle::EditClassic(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                (0..guard.editor()?.dimensions().len()).collect()
            }
            #[cfg(feature = "netcdf4")]
            OpenHandle::EditNc4(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                collect_chain(&|cgid| {
                    let g = guard.group_entry(cgid)?;
                    Ok((g.local_dim_ids.clone(), g.parent))
                })?
            }
        };
        let count = c_int::try_from(ids.len()).map_err(|_| NC_EINVAL)?;
        // SAFETY: `write_opt` skips NULL pointers.
        unsafe { write_opt(ndims, count) };
        if !dimids.is_null() {
            for (i, id) in ids.into_iter().enumerate() {
                let cid = c_int::try_from(id).map_err(|_| NC_EINVAL)?;
                // SAFETY: caller guarantees `dimids` holds `count` entries.
                unsafe { ptr::write(dimids.add(i), cid) };
            }
        }
        Ok(NC_NOERR)
    })
}

/// Query all variable IDs (`0..nvars`) defined in `ncid`.
///
/// # Safety
///
/// Non-NULL `nvars` must be writable; non-NULL `varids` must hold `*nvars` entries.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_varids(
    ncid: c_int,
    nvars: *mut c_int,
    varids: *mut c_int,
) -> c_int {
    ffi_guard(|| {
        let mut count = 0;
        // SAFETY: `count` is valid local stack storage.
        let status = unsafe { nc_inq_nvars(ncid, &mut count) };
        if status != NC_NOERR {
            return Err(status);
        }
        // SAFETY: `write_opt` checks for NULL.
        unsafe { write_opt(nvars, count) };
        if !varids.is_null() {
            for i in 0..count {
                // SAFETY: caller guarantees `varids` holds `count` entries.
                unsafe { ptr::write(varids.add(i as usize), i) };
            }
        }
        Ok(NC_NOERR)
    })
}

/// Query all unlimited dimension IDs visible in `ncid` (including ancestors).
///
/// # Safety
///
/// Non-NULL `nunlimdimsp` must be writable; non-NULL `unlimdimidsp` must hold `*nunlimdimsp` entries.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_unlimdims(
    ncid: c_int,
    nunlimdimsp: *mut c_int,
    unlimdimidsp: *mut c_int,
) -> c_int {
    ffi_guard(|| {
        let (handle, gid) = lookup_handle(ncid)?;
        let mut unlim_ids = Vec::new();
        match handle {
            OpenHandle::Read(file) => {
                let mut cur = Some(gid);
                while let Some(cgid) = cur {
                    let g = file.group_entry(cgid)?;
                    for &dim_id in &g.local_dim_ids {
                        if file.dims.get(dim_id).is_some_and(|d| d.is_unlimited) {
                            unlim_ids.push(dim_id);
                        }
                    }
                    cur = g.parent;
                }
            }
            OpenHandle::Write(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                let mut cur = Some(gid);
                while let Some(cgid) = cur {
                    let g = guard.group(cgid)?;
                    for &dim_id in &g.local_dim_ids {
                        if guard.dims.get(dim_id).is_some_and(|d| d.is_unlimited) {
                            unlim_ids.push(dim_id);
                        }
                    }
                    cur = g.parent;
                }
            }
            OpenHandle::EditClassic(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                for (dim_id, (_, _, is_unlim)) in guard.editor()?.dimensions().iter().enumerate() {
                    if *is_unlim {
                        unlim_ids.push(dim_id);
                    }
                }
            }
            #[cfg(feature = "netcdf4")]
            OpenHandle::EditNc4(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                let mut cur = Some(gid);
                while let Some(cgid) = cur {
                    let g = guard.group_entry(cgid)?;
                    for &dim_id in &g.local_dim_ids {
                        if guard.dims.get(dim_id).is_some_and(|d| d.is_unlimited) {
                            unlim_ids.push(dim_id);
                        }
                    }
                    cur = g.parent;
                }
            }
        }
        let count = c_int::try_from(unlim_ids.len()).map_err(|_| NC_EINVAL)?;
        // SAFETY: `write_opt` checks for NULL.
        unsafe { write_opt(nunlimdimsp, count) };
        if !unlimdimidsp.is_null() {
            for (i, id) in unlim_ids.into_iter().enumerate() {
                let cid = c_int::try_from(id).map_err(|_| NC_EINVAL)?;
                // SAFETY: caller guarantees `unlimdimidsp` holds `count` entries.
                unsafe { ptr::write(unlimdimidsp.add(i), cid) };
            }
        }
        Ok(NC_NOERR)
    })
}

#[cfg(feature = "netcdf4")]
const HDF5_FILTER_ZSTD_ID: u16 = 32015;

#[cfg(feature = "netcdf4")]
fn zstd_from_file_filters(file: &NcFile, path: &str) -> Result<(c_int, c_int), c_int> {
    let filters = file
        .variable_filters(path)
        .map_err(|e| map_reader_error(&e))?;
    for (id, _, client_data) in filters {
        if id == HDF5_FILTER_ZSTD_ID {
            let level = client_data.first().copied().unwrap_or(3) as c_int;
            return Ok((1, level));
        }
    }
    Ok((0, 0))
}

/// Query whether Zstandard compression is active on a variable and its compression level.
///
/// # Safety
///
/// Non-NULL `hasfilterp` and `levelp` must be writable.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_var_zstd(
    ncid: c_int,
    varid: c_int,
    hasfilterp: *mut c_int,
    levelp: *mut c_int,
) -> c_int {
    ffi_guard(|| {
        let (handle, gid) = lookup_handle(ncid)?;
        let (has_filter, level) = match handle {
            OpenHandle::Read(file) => {
                let (_, path) = file.variable_meta(gid, varid)?;
                #[cfg(feature = "netcdf4")]
                {
                    zstd_from_file_filters(&file.file, &path)?
                }
                #[cfg(not(feature = "netcdf4"))]
                {
                    let _ = path;
                    (0, 0)
                }
            }
            OpenHandle::Write(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                let slot = guard.var_slot(gid, varid)?;
                match guard.vars[slot].zstd_level {
                    Some(lvl) => (1, lvl),
                    None => (0, 0),
                }
            }
            OpenHandle::EditClassic(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                let _ = guard.find_var(varid)?;
                (0, 0)
            }
            #[cfg(feature = "netcdf4")]
            OpenHandle::EditNc4(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(pidx) = guard.pending_var_index(gid, varid)? {
                    match guard.pending_vars[pidx].zstd_level {
                        Some(lvl) => (1, lvl),
                        None => (0, 0),
                    }
                } else {
                    let slot = guard.var_slot(gid, varid)?;
                    let path = guard.vars[slot].full_path.clone();
                    guard.refresh_snapshot()?;
                    zstd_from_file_filters(&guard.snapshot.file, &path)?
                }
            }
        };
        // SAFETY: `write_opt` checks for NULL.
        unsafe {
            write_opt(hasfilterp, has_filter);
            write_opt(levelp, level);
        }
        Ok(NC_NOERR)
    })
}

/// Alias for `nc_inq_var_zstd` matching `<netcdf_filter.h>`.
///
/// # Safety
///
/// Non-NULL `hasfilterp` and `levelp` must be writable.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_var_zstandard(
    ncid: c_int,
    varid: c_int,
    hasfilterp: *mut c_int,
    levelp: *mut c_int,
) -> c_int {
    // SAFETY: delegated to `nc_inq_var_zstd`.
    unsafe { nc_inq_var_zstd(ncid, varid, hasfilterp, levelp) }
}

/// Query IEEE-754 quantization mode (`NC_NOQUANTIZE` or `NC_QUANTIZE_*`) and precision (`nsd`/`nsb`).
///
/// # Safety
///
/// Non-NULL `quantize_modep` and `nsdp` must be writable.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_var_quantize(
    ncid: c_int,
    varid: c_int,
    quantize_modep: *mut c_int,
    nsdp: *mut c_int,
) -> c_int {
    ffi_guard(|| {
        let (handle, gid) = lookup_handle(ncid)?;
        let (mode, nsd) = match handle {
            OpenHandle::Read(file) => {
                let (var, _) = file.variable_meta(gid, varid)?;
                quantize_from_attrs(&var.attributes)
            }
            OpenHandle::Write(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                let slot = guard.var_slot(gid, varid)?;
                guard.vars[slot].quantize.unwrap_or((NC_NOQUANTIZE, 0))
            }
            OpenHandle::EditClassic(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                let _ = guard.find_var(varid)?;
                (NC_NOQUANTIZE, 0)
            }
            #[cfg(feature = "netcdf4")]
            OpenHandle::EditNc4(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(pidx) = guard.pending_var_index(gid, varid)? {
                    let _ = pidx;
                    (NC_NOQUANTIZE, 0)
                } else {
                    let slot = guard.var_slot(gid, varid)?;
                    quantize_from_attrs(&guard.vars[slot].attrs)
                }
            }
        };
        // SAFETY: `write_opt` checks for NULL.
        unsafe {
            write_opt(quantize_modep, mode);
            write_opt(nsdp, nsd);
        }
        Ok(NC_NOERR)
    })
}

/// Query whether Fletcher-32 checksum filter is enabled (`NC_FLETCHER32` or `NC_NOCHECKSUM`).
///
/// # Safety
///
/// Non-NULL `fletcher32p` must be writable.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_var_fletcher32(
    ncid: c_int,
    varid: c_int,
    fletcher32p: *mut c_int,
) -> c_int {
    ffi_guard(|| {
        let (handle, gid) = lookup_handle(ncid)?;
        let enabled = match handle {
            OpenHandle::Read(file) => {
                let (_, path) = file.variable_meta(gid, varid)?;
                let info = file
                    .file
                    .variable_storage_info(&path)
                    .map_err(|e| map_reader_error(&e))?;
                info.fletcher32
            }
            OpenHandle::Write(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                let slot = guard.var_slot(gid, varid)?;
                guard.vars[slot].fletcher32
            }
            OpenHandle::EditClassic(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                let _ = guard.find_var(varid)?;
                false
            }
            #[cfg(feature = "netcdf4")]
            OpenHandle::EditNc4(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(pidx) = guard.pending_var_index(gid, varid)? {
                    guard.pending_vars[pidx].fletcher32
                } else {
                    let slot = guard.var_slot(gid, varid)?;
                    let path = guard.vars[slot].full_path.clone();
                    guard.refresh_snapshot()?;
                    let info = guard
                        .snapshot
                        .file
                        .variable_storage_info(&path)
                        .map_err(|e| map_reader_error(&e))?;
                    info.fletcher32
                }
            }
        };
        // SAFETY: `write_opt` checks for NULL.
        unsafe {
            write_opt(
                fletcher32p,
                if enabled {
                    NC_FLETCHER32
                } else {
                    NC_NOCHECKSUM
                },
            )
        };
        Ok(NC_NOERR)
    })
}

/// Query a variable's on-disk byte order (`NC_ENDIAN_NATIVE`, `NC_ENDIAN_LITTLE`, `NC_ENDIAN_BIG`).
///
/// # Safety
///
/// Non-NULL `endianp` must be writable.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_var_endian(
    ncid: c_int,
    varid: c_int,
    endianp: *mut c_int,
) -> c_int {
    ffi_guard(|| {
        let (handle, gid) = lookup_handle(ncid)?;
        let map_order = |ord: Option<netcdf_reader::NcByteOrder>| -> c_int {
            match ord {
                Some(netcdf_reader::NcByteOrder::Little) => NC_ENDIAN_LITTLE,
                Some(netcdf_reader::NcByteOrder::Big) => NC_ENDIAN_BIG,
                None => NC_ENDIAN_NATIVE,
            }
        };
        let endian = match handle {
            OpenHandle::Read(file) => {
                let (_, path) = file.variable_meta(gid, varid)?;
                let info = file
                    .file
                    .variable_storage_info(&path)
                    .map_err(|e| map_reader_error(&e))?;
                map_order(info.endianness)
            }
            OpenHandle::Write(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                let slot = guard.var_slot(gid, varid)?;
                if !guard.supports_nc4_storage() {
                    NC_ENDIAN_BIG
                } else {
                    guard.vars[slot].endianness.unwrap_or(NC_ENDIAN_NATIVE)
                }
            }
            OpenHandle::EditClassic(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                let _ = guard.find_var(varid)?;
                NC_ENDIAN_BIG
            }
            #[cfg(feature = "netcdf4")]
            OpenHandle::EditNc4(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(pidx) = guard.pending_var_index(gid, varid)? {
                    match guard.pending_vars[pidx].endianness {
                        netcdf_writer::NcEndianness::Little => NC_ENDIAN_LITTLE,
                        netcdf_writer::NcEndianness::Big => NC_ENDIAN_BIG,
                        netcdf_writer::NcEndianness::Native => NC_ENDIAN_NATIVE,
                    }
                } else {
                    let slot = guard.var_slot(gid, varid)?;
                    let path = guard.vars[slot].full_path.clone();
                    guard.refresh_snapshot()?;
                    let info = guard
                        .snapshot
                        .file
                        .variable_storage_info(&path)
                        .map_err(|e| map_reader_error(&e))?;
                    map_order(info.endianness)
                }
            }
        };
        // SAFETY: `write_opt` checks for NULL.
        unsafe { write_opt(endianp, endian) };
        Ok(NC_NOERR)
    })
}
