//! File lifecycle, format query, and schema inquiry C-ABI entrypoints.

use std::ffi::{c_char, c_int, c_void, CStr};
use std::path::Path;
use std::ptr;

use netcdf_core::{NcAttrValue, NcType};
use netcdf_reader::NcStorageLayout;

use crate::constants::{
    error_message_ptr, map_reader_error, nc_format_code, nc_format_extended, nc_type_code,
    LIBVERS_CSTR, NC_CHUNKED, NC_COMPACT, NC_CONTIGUOUS, NC_EBADDIM, NC_EBADTYPE, NC_ECHAR,
    NC_EINVAL, NC_EMAXNAME, NC_ENOGRP, NC_ENOTATT, NC_ENOTNC4, NC_EPERM, NC_MAX_NAME, NC_NOERR,
    NC_WRITE,
};
use crate::convert::NcCastFrom;
use crate::ffi_guard;
use crate::handles::{encode_ncid, insert_file, lookup_handle, remove_file, OpenFile};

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
/// # Safety
///
/// When `dst` is non-NULL, it must point to at least `NC_MAX_NAME + 1` writable bytes.
pub(crate) unsafe fn write_name(dst: *mut c_char, name: &str) -> Result<(), c_int> {
    if dst.is_null() {
        return Ok(());
    }
    let bytes = name.as_bytes();
    if bytes.len() > NC_MAX_NAME {
        return Err(NC_EMAXNAME);
    }
    // SAFETY: caller guarantees `dst` has space for at least `NC_MAX_NAME + 1` bytes,
    // and we verified `bytes.len() <= NC_MAX_NAME`.
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr().cast::<c_char>(), dst, bytes.len());
        ptr::write(dst.add(bytes.len()), 0);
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

/// Open an existing NetCDF file in read-only mode.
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
        if (mode & NC_WRITE) != 0 {
            return Err(NC_EPERM);
        }
        // SAFETY: validated non-NULL inside `read_c_str`.
        let path_str = unsafe { read_c_str(path)? };
        let open_file = OpenFile::open(Path::new(path_str))?;
        let ncid = insert_file(open_file)?;
        // SAFETY: `ncidp` was verified non-NULL above.
        unsafe { ptr::write(ncidp, ncid) };
        Ok(NC_NOERR)
    })
}

/// Close an open NetCDF file handle and invalidate all associated group IDs.
#[no_mangle]
pub extern "C" fn nc_close(ncid: c_int) -> c_int {
    ffi_guard(|| {
        remove_file(ncid)?;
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
        let (file, _) = lookup_handle(ncid)?;
        // SAFETY: `write_opt` skips NULL pointers.
        unsafe { write_opt(formatp, nc_format_code(file.file.format())) };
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
        let (file, _) = lookup_handle(ncid)?;
        let (formatx, mode) = nc_format_extended(file.file.format());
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
        let (file, gid) = lookup_handle(ncid)?;
        let group = file.group_ref(gid)?;
        let ndims = c_int::try_from(group.dimensions.len()).map_err(|_| NC_EINVAL)?;
        let nvars = c_int::try_from(group.variables.len()).map_err(|_| NC_EINVAL)?;
        let natts = c_int::try_from(group.attributes.len()).map_err(|_| NC_EINVAL)?;
        let unlim = match file.first_unlimited_dim_id(gid) {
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
        let (file, _) = lookup_handle(ncid)?;
        let idx = usize::try_from(dimid).map_err(|_| NC_EBADDIM)?;
        let dim = file.dims.get(idx).ok_or(NC_EBADDIM)?;
        let len = usize::try_from(dim.size).map_err(|_| NC_EINVAL)?;
        // SAFETY: `write_name` and `write_opt` check for NULL.
        unsafe {
            write_name(name, &dim.name)?;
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
        let (file, gid) = lookup_handle(ncid)?;
        // SAFETY: validated non-NULL inside `read_c_str`.
        let dim_name = unsafe { read_c_str(name)? };
        let dim_id = file.resolve_dim_id(gid, dim_name).ok_or(NC_EBADDIM)?;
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
        let (file, gid) = lookup_handle(ncid)?;
        let (var, _) = file.variable_meta(gid, varid)?;
        let ndims = c_int::try_from(var.dimensions.len()).map_err(|_| NC_EINVAL)?;
        let natts = c_int::try_from(var.attributes.len()).map_err(|_| NC_EINVAL)?;
        let xtype = nc_type_code(&var.dtype);
        // SAFETY: `write_name` and `write_opt` check for NULL.
        unsafe {
            write_name(name, &var.name)?;
            write_opt(xtypep, xtype);
            write_opt(ndimsp, ndims);
            write_opt(nattsp, natts);
        }
        if !dimidsp.is_null() {
            let dim_ids = file.variable_dim_ids(gid, var)?;
            for (idx, dim_id) in dim_ids.into_iter().enumerate() {
                let id = c_int::try_from(dim_id).map_err(|_| NC_EINVAL)?;
                // SAFETY: caller guarantees `dimidsp` holds at least `var.dimensions.len()` slots.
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
        let (file, gid) = lookup_handle(ncid)?;
        // SAFETY: validated non-NULL inside `read_c_str`.
        let var_name = unsafe { read_c_str(name)? };
        let entry = file.group_entry(gid)?;
        let idx = *entry
            .var_by_name
            .get(var_name)
            .ok_or(crate::constants::NC_ENOTVAR)?;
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
        let (file, gid) = lookup_handle(ncid)?;
        // SAFETY: validated non-NULL inside `read_c_str`.
        let att_name = unsafe { read_c_str(name)? };
        let (_, attr) = file.find_attr_by_name(gid, varid, att_name)?;
        let (xtype, len) = attr_type_and_len(&attr.value);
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
        let (file, gid) = lookup_handle(ncid)?;
        let attrs = file.attrs_for(gid, varid)?;
        let idx = usize::try_from(attnum).map_err(|_| NC_ENOTATT)?;
        let attr = attrs.get(idx).ok_or(NC_ENOTATT)?;
        // SAFETY: `write_name` checks for NULL and `NC_MAX_NAME`.
        unsafe { write_name(name, &attr.name)? };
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
        let (file, gid) = lookup_handle(ncid)?;
        // SAFETY: validated non-NULL inside `read_c_str`.
        let att_name = unsafe { read_c_str(name)? };
        let (idx, _) = file.find_attr_by_name(gid, varid, att_name)?;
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
        let (file, gid) = lookup_handle(ncid)?;
        let (file_id, _) = crate::handles::decode_ncid(ncid)?;
        let entry = file.group_entry(gid)?;
        let count = c_int::try_from(entry.children.len()).map_err(|_| NC_EINVAL)?;
        // SAFETY: `write_opt` skips NULL pointers.
        unsafe { write_opt(numgrps, count) };
        if !ncids.is_null() {
            for (idx, &(_, child_gid)) in entry.children.iter().enumerate() {
                // SAFETY: caller guarantees `ncids` holds `entry.children.len()` entries.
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
        let (file, gid) = lookup_handle(ncid)?;
        let (file_id, _) = crate::handles::decode_ncid(ncid)?;
        // SAFETY: validated non-NULL inside `read_c_str`.
        let name = unsafe { read_c_str(grp_name)? };
        let entry = file.group_entry(gid)?;
        let &(_, child_gid) = entry
            .children
            .iter()
            .find(|(child_name, _)| child_name == name)
            .ok_or(NC_ENOGRP)?;
        // SAFETY: `write_opt` skips NULL pointers.
        unsafe { write_opt(grp_ncid, encode_ncid(file_id, child_gid)) };
        Ok(NC_NOERR)
    })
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
        let (file, gid) = lookup_handle(ncid)?;
        let (_, path) = file.variable_meta(gid, varid)?;
        let info = file
            .file
            .variable_storage_info(&path)
            .map_err(|e| map_reader_error(&e))?;
        let storage = match info.layout {
            NcStorageLayout::Chunked => NC_CHUNKED,
            NcStorageLayout::Compact => NC_COMPACT,
            NcStorageLayout::Contiguous | NcStorageLayout::External => NC_CONTIGUOUS,
        };
        // SAFETY: `write_opt` skips NULL pointers.
        unsafe { write_opt(storagep, storage) };
        if storage == NC_CHUNKED && !chunksizesp.is_null() {
            if let Some(chunk_shape) = info.chunk_shape {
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
        let (file, gid) = lookup_handle(ncid)?;
        let (_, path) = file.variable_meta(gid, varid)?;
        let info = file
            .file
            .variable_storage_info(&path)
            .map_err(|e| map_reader_error(&e))?;
        let shuffle = c_int::from(info.shuffle);
        let deflate = c_int::from(info.deflate_level.is_some());
        let level = info
            .deflate_level
            .map(|l| c_int::try_from(l).unwrap_or(0))
            .unwrap_or(0);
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
        let (file, gid) = lookup_handle(ncid)?;
        let (var, path) = file.variable_meta(gid, varid)?;
        let info = file
            .file
            .variable_storage_info(&path)
            .map_err(|e| map_reader_error(&e))?;
        // SAFETY: `write_opt` skips NULL pointers.
        unsafe { write_opt(no_fillp, c_int::from(info.no_fill)) };
        if fill_valuep.is_null() {
            return Ok(NC_NOERR);
        }
        let attr = var.attribute("_FillValue").map(|a| &a.value);
        // SAFETY: caller guarantees `fill_valuep` holds one aligned element of `var.dtype`.
        unsafe {
            match &var.dtype {
                NcType::Byte => write_typed_fill(fill_valuep, attr, netcdf_core::NC_FILL_BYTE)?,
                NcType::UByte => write_typed_fill(fill_valuep, attr, netcdf_core::NC_FILL_UBYTE)?,
                NcType::Short => write_typed_fill(fill_valuep, attr, netcdf_core::NC_FILL_SHORT)?,
                NcType::UShort => write_typed_fill(fill_valuep, attr, netcdf_core::NC_FILL_USHORT)?,
                NcType::Int => write_typed_fill(fill_valuep, attr, netcdf_core::NC_FILL_INT)?,
                NcType::UInt => write_typed_fill(fill_valuep, attr, netcdf_core::NC_FILL_UINT)?,
                NcType::Int64 => write_typed_fill(fill_valuep, attr, netcdf_core::NC_FILL_INT64)?,
                NcType::UInt64 => write_typed_fill(fill_valuep, attr, netcdf_core::NC_FILL_UINT64)?,
                NcType::Float => write_typed_fill(fill_valuep, attr, netcdf_core::NC_FILL_FLOAT)?,
                NcType::Double => write_typed_fill(fill_valuep, attr, netcdf_core::NC_FILL_DOUBLE)?,
                NcType::Char => {
                    let ch = match attr {
                        Some(NcAttrValue::Chars(s)) => s.as_bytes().first().copied().unwrap_or(0),
                        Some(_) => return Err(NC_ECHAR),
                        None => netcdf_core::NC_FILL_CHAR,
                    };
                    ptr::write(fill_valuep.cast::<u8>(), ch);
                }
                NcType::String => write_string_fill(fill_valuep, attr)?,
                _ => return Err(NC_ENOTNC4),
            }
        }
        Ok(NC_NOERR)
    })
}
