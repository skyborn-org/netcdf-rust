//! NetCDF-4 user-defined type (UDT) definition, inquiry, and generic untyped
//! variable/attribute access entrypoints.

use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_longlong, c_void};
use std::ptr;
use std::sync::{LazyLock, Mutex};

use netcdf_core::{
    NcAttrValue, NcCompoundField, NcCompoundValueField, NcEnumMember, NcEnumValue, NcIntegerValue,
    NcType, NcValue,
};

use crate::constants::{
    atomic_type_from_name, atomic_type_name_and_size, map_writer_error, nc_type_code,
    nc_type_from_code, nc_vlen_t, NC_BYTE, NC_CHAR, NC_COMPOUND, NC_DOUBLE, NC_EBADTYPE, NC_EINVAL,
    NC_ENAMEINUSE, NC_ENOMEM, NC_ENOTNC4, NC_ENUM, NC_FIRSTUSERTYPEID, NC_FLOAT, NC_GLOBAL, NC_INT,
    NC_INT64, NC_NAT, NC_NOERR, NC_OPAQUE, NC_SHORT, NC_STRING, NC_UBYTE, NC_UINT, NC_UINT64,
    NC_USHORT, NC_VLEN,
};
#[cfg(feature = "netcdf4")]
use crate::constants::{map_reader_error, NC_EPERM};
use crate::ffi_guard;
#[cfg(feature = "netcdf4")]
use crate::handles::Nc4EditSession;
use crate::handles::{
    lookup_handle, lookup_read_target, lookup_writable_handle, OpenHandle, ReadTarget,
    UserTypeEntry, WritableHandle, WriteSession,
};
use crate::inquiry::{nc_inq_att, read_c_str, read_object_name_for_format, write_name, write_opt};
#[cfg(feature = "netcdf4")]
use crate::read::resolve_read_sel;
use crate::read::{
    alloc_c_string, check_slice_byte_len, nc_get_att_double, nc_get_att_float, nc_get_att_int,
    nc_get_att_longlong, nc_get_att_schar, nc_get_att_short, nc_get_att_string, nc_get_att_text,
    nc_get_att_uchar, nc_get_att_uint, nc_get_att_ulonglong, nc_get_att_ushort, read_var_numeric,
    read_var_string, read_var_text, ReadSel,
};
use crate::write::{
    check_data_mode, check_define_mode, put_var_numeric, put_var_string, put_var_text,
    require_var_slot, resolve_write_sel, WriteSel,
};
#[cfg(feature = "netcdf4")]
use crate::write::{dispatch_edit_strided_write, prepare_edit_write_slice};

static VLEN_ALLOCS: LazyLock<Mutex<HashMap<usize, Layout>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

fn alloc_vlen_buf(byte_len: usize) -> Result<*mut c_void, c_int> {
    if byte_len == 0 {
        return Ok(ptr::null_mut());
    }
    let layout = Layout::from_size_align(byte_len, 16).map_err(|_| NC_ENOMEM)?;
    // SAFETY: `byte_len > 0` and alignment 16 is a valid power-of-two layout.
    let raw = unsafe { alloc_zeroed(layout) };
    if raw.is_null() {
        return Err(NC_ENOMEM);
    }
    VLEN_ALLOCS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(raw as usize, layout);
    Ok(raw.cast::<c_void>())
}

fn free_one_vlen(vl: &mut nc_vlen_t) {
    if !vl.p.is_null() {
        let addr = vl.p as usize;
        let layout_opt = VLEN_ALLOCS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&addr);
        if let Some(layout) = layout_opt {
            // SAFETY: `vl.p` was allocated with `alloc_zeroed(layout)` and removed from `VLEN_ALLOCS`.
            unsafe { dealloc(vl.p.cast::<u8>(), layout) };
        }
    }
    vl.p = ptr::null_mut();
    vl.len = 0;
}

/// Resolve an `<netcdf.h>` `nc_type` code against `WriteSession`.
pub(crate) fn resolve_type_for_write_session(
    guard: &WriteSession,
    xtype: c_int,
) -> Result<(NcType, Option<c_int>), c_int> {
    if xtype < NC_FIRSTUSERTYPEID {
        return Ok((nc_type_from_code(xtype)?, None));
    }
    let entry = guard.find_user_type(xtype)?;
    Ok((entry.dtype.clone(), Some(entry.typeid)))
}

/// Resolve an `<netcdf.h>` `nc_type` code against `Nc4EditSession`.
#[cfg(feature = "netcdf4")]
pub(crate) fn resolve_type_for_nc4_edit(
    guard: &Nc4EditSession,
    xtype: c_int,
) -> Result<(NcType, Option<c_int>), c_int> {
    if xtype < NC_FIRSTUSERTYPEID {
        return Ok((nc_type_from_code(xtype)?, None));
    }
    let entry = guard.find_user_type(xtype)?;
    Ok((entry.dtype.clone(), Some(entry.typeid)))
}

/// Mark a registered UDT in `WriteSession` as committed/in-use by a variable.
pub(crate) fn mark_type_in_use(guard: &mut WriteSession, typeid: c_int) {
    if let Ok(entry) = guard.find_user_type_mut(typeid) {
        entry.in_use = true;
    }
}

pub(crate) fn c_udt_size(dtype: &NcType) -> Result<usize, c_int> {
    let size = match dtype {
        NcType::VLen { .. } => std::mem::size_of::<nc_vlen_t>(),
        NcType::String => std::mem::size_of::<*mut c_char>(),
        NcType::Enum { base, .. } => base.size().map_err(|_| NC_EBADTYPE)?,
        NcType::Compound { size, .. } | NcType::Opaque { size, .. } => {
            usize::try_from(*size).map_err(|_| NC_ENOMEM)?
        }
        NcType::Array { base, dims } => {
            let elem = c_udt_size(base)?;
            let count = dims.iter().try_fold(1usize, |acc, &d| {
                let du = usize::try_from(d).map_err(|_| NC_ENOMEM)?;
                acc.checked_mul(du).ok_or(NC_ENOMEM)
            })?;
            elem.checked_mul(count).ok_or(NC_ENOMEM)?
        }
        other => other.size().map_err(|_| NC_EBADTYPE)?,
    };
    check_slice_byte_len::<u8>(size)?;
    Ok(size)
}

fn udt_class_code(dtype: &NcType) -> Option<c_int> {
    match dtype {
        NcType::VLen { .. } => Some(NC_VLEN),
        NcType::Opaque { .. } => Some(NC_OPAQUE),
        NcType::Enum { .. } => Some(NC_ENUM),
        NcType::Compound { .. } => Some(NC_COMPOUND),
        _ => None,
    }
}

type UserTypeContext = (u16, UserTypeEntry, Vec<UserTypeEntry>, Vec<Option<u16>>);

fn lookup_user_type_in_handle(ncid: c_int, xtype: c_int) -> Result<UserTypeContext, c_int> {
    let (handle, gid) = lookup_handle(ncid)?;
    match handle {
        OpenHandle::Read(file) => {
            let entry = file.find_user_type(xtype)?.clone();
            let parents = file.groups.iter().map(|g| g.parent).collect();
            Ok((gid, entry, file.user_types.clone(), parents))
        }
        OpenHandle::Write(session) => {
            let guard = session.lock().unwrap_or_else(|e| e.into_inner());
            let entry = guard.find_user_type(xtype)?.clone();
            let parents = guard.groups.iter().map(|g| g.parent).collect();
            Ok((gid, entry, guard.user_types.clone(), parents))
        }
        OpenHandle::EditClassic(_) => Err(NC_EBADTYPE),
        #[cfg(feature = "netcdf4")]
        OpenHandle::EditNc4(session) => {
            let guard = session.lock().unwrap_or_else(|e| e.into_inner());
            let entry = guard.find_user_type(xtype)?.clone();
            let parents = guard.groups.iter().map(|g| g.parent).collect();
            Ok((gid, entry, guard.user_types.clone(), parents))
        }
    }
}

fn resolve_nested_type_id(
    user_types: &[UserTypeEntry],
    parents: &[Option<u16>],
    gid: u16,
    dtype: &NcType,
) -> c_int {
    crate::handles::resolve_type_id_from_entries(
        user_types,
        |id| parents.get(usize::from(id)).copied().flatten(),
        gid,
        dtype,
    )
}

fn define_udt_in_write_session(
    guard: &mut WriteSession,
    gid: u16,
    name: &str,
    dtype: NcType,
) -> Result<c_int, c_int> {
    if !guard.is_netcdf4() {
        return Err(NC_ENOTNC4);
    }
    check_define_mode(guard)?;
    if guard
        .user_types
        .iter()
        .any(|ut| ut.group_id == gid && ut.name == name)
    {
        return Err(NC_ENAMEINUSE);
    }
    let typeid = guard.next_user_typeid;
    guard.next_user_typeid = guard.next_user_typeid.checked_add(1).ok_or(NC_ENOMEM)?;
    let idx = guard.user_types.len();
    guard.user_types.push(UserTypeEntry {
        typeid,
        group_id: gid,
        name: name.to_owned(),
        dtype,
        in_use: false,
        #[cfg(feature = "netcdf4")]
        committed_to_builder: false,
    });
    guard.user_type_by_id.insert(typeid, idx);
    guard.dirty = true;
    Ok(typeid)
}

fn is_enum_base_type(dtype: &NcType) -> bool {
    matches!(
        dtype,
        NcType::Byte
            | NcType::UByte
            | NcType::Short
            | NcType::UShort
            | NcType::Int
            | NcType::UInt
            | NcType::Int64
            | NcType::UInt64
    )
}

/// # Safety
///
/// `value` must be readable for `base.size()` bytes.
unsafe fn read_enum_value_from_c(
    base: &NcType,
    value: *const c_void,
) -> Result<NcIntegerValue, c_int> {
    if value.is_null() {
        return Err(NC_EINVAL);
    }
    // SAFETY: caller guarantees `value` points to one element of `base`.
    unsafe {
        match base {
            NcType::Byte => Ok(NcIntegerValue::I8(ptr::read_unaligned(value.cast::<i8>()))),
            NcType::UByte => Ok(NcIntegerValue::U8(ptr::read_unaligned(value.cast::<u8>()))),
            NcType::Short => Ok(NcIntegerValue::I16(ptr::read_unaligned(
                value.cast::<i16>(),
            ))),
            NcType::UShort => Ok(NcIntegerValue::U16(ptr::read_unaligned(
                value.cast::<u16>(),
            ))),
            NcType::Int => Ok(NcIntegerValue::I32(ptr::read_unaligned(
                value.cast::<i32>(),
            ))),
            NcType::UInt => Ok(NcIntegerValue::U32(ptr::read_unaligned(
                value.cast::<u32>(),
            ))),
            NcType::Int64 => Ok(NcIntegerValue::I64(ptr::read_unaligned(
                value.cast::<i64>(),
            ))),
            NcType::UInt64 => Ok(NcIntegerValue::U64(ptr::read_unaligned(
                value.cast::<u64>(),
            ))),
            _ => Err(NC_EBADTYPE),
        }
    }
}

/// # Safety
///
/// `dst` must be writable for `val` integer's native byte width.
unsafe fn write_enum_value_to_c(val: NcIntegerValue, dst: *mut c_void) -> Result<(), c_int> {
    if dst.is_null() {
        return Err(NC_EINVAL);
    }
    // SAFETY: caller guarantees `dst` holds enough writable bytes for the integer variant.
    unsafe {
        match val {
            NcIntegerValue::I8(v) => ptr::write_unaligned(dst.cast::<i8>(), v),
            NcIntegerValue::U8(v) => ptr::write_unaligned(dst.cast::<u8>(), v),
            NcIntegerValue::I16(v) => ptr::write_unaligned(dst.cast::<i16>(), v),
            NcIntegerValue::U16(v) => ptr::write_unaligned(dst.cast::<u16>(), v),
            NcIntegerValue::I32(v) => ptr::write_unaligned(dst.cast::<i32>(), v),
            NcIntegerValue::U32(v) => ptr::write_unaligned(dst.cast::<u32>(), v),
            NcIntegerValue::I64(v) => ptr::write_unaligned(dst.cast::<i64>(), v),
            NcIntegerValue::U64(v) => ptr::write_unaligned(dst.cast::<u64>(), v),
        }
    }
    Ok(())
}

/// Query a type's name and C datum size (atomic or user-defined).
///
/// # Safety
///
/// Non-NULL `name` must hold `NC_MAX_NAME + 1` bytes; non-NULL `size` must be writable.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_type(
    ncid: c_int,
    xtype: c_int,
    name: *mut c_char,
    size: *mut usize,
) -> c_int {
    ffi_guard(|| {
        if let Some((tname, tsize)) = atomic_type_name_and_size(xtype) {
            let _ = lookup_handle(ncid)?;
            // SAFETY: `write_name` and `write_opt` check for NULL.
            unsafe {
                write_name(name, tname)?;
                write_opt(size, tsize);
            }
            return Ok(NC_NOERR);
        }
        let (_, entry, _, _) = lookup_user_type_in_handle(ncid, xtype)?;
        let c_size = c_udt_size(&entry.dtype)?;
        // SAFETY: `write_name` and `write_opt` check for NULL.
        unsafe {
            write_name(name, &entry.name)?;
            write_opt(size, c_size);
        }
        Ok(NC_NOERR)
    })
}

/// Query all user-defined type IDs defined in the group `ncid`.
///
/// # Safety
///
/// Non-NULL `ntypes` must be writable; non-NULL `typeids` must hold `*ntypes` entries.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_typeids(
    ncid: c_int,
    ntypes: *mut c_int,
    typeids: *mut c_int,
) -> c_int {
    ffi_guard(|| {
        let (handle, gid) = lookup_handle(ncid)?;
        let ids: Vec<c_int> = match handle {
            OpenHandle::Read(file) => file
                .user_types
                .iter()
                .filter(|ut| ut.group_id == gid)
                .map(|ut| ut.typeid)
                .collect(),
            OpenHandle::Write(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                guard
                    .user_types
                    .iter()
                    .filter(|ut| ut.group_id == gid)
                    .map(|ut| ut.typeid)
                    .collect()
            }
            OpenHandle::EditClassic(_) => Vec::new(),
            #[cfg(feature = "netcdf4")]
            OpenHandle::EditNc4(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                guard
                    .user_types
                    .iter()
                    .filter(|ut| ut.group_id == gid)
                    .map(|ut| ut.typeid)
                    .collect()
            }
        };
        let count = c_int::try_from(ids.len()).map_err(|_| NC_EINVAL)?;
        // SAFETY: `write_opt` checks for NULL.
        unsafe { write_opt(ntypes, count) };
        if !typeids.is_null() {
            for (idx, tid) in ids.into_iter().enumerate() {
                // SAFETY: caller guarantees `typeids` holds `count` entries.
                unsafe { ptr::write(typeids.add(idx), tid) };
            }
        }
        Ok(NC_NOERR)
    })
}

fn find_typeid_by_name(
    user_types: &[UserTypeEntry],
    group_paths: &[String],
    parents: &[Option<u16>],
    gid: u16,
    name: &str,
) -> Option<c_int> {
    if let Some(stripped) = name.strip_prefix('/') {
        let (grp_path, leaf) = match stripped.rsplit_once('/') {
            Some((gp, lf)) => (gp, lf),
            None => ("", stripped),
        };
        let target_gid = group_paths.iter().position(|p| p == grp_path)? as u16;
        return user_types
            .iter()
            .find(|ut| ut.group_id == target_gid && ut.name == leaf)
            .map(|ut| ut.typeid);
    }
    let mut cur = Some(gid);
    while let Some(cgid) = cur {
        if let Some(ut) = user_types
            .iter()
            .find(|ut| ut.group_id == cgid && ut.name == name)
        {
            return Some(ut.typeid);
        }
        cur = parents.get(usize::from(cgid)).copied().flatten();
    }
    atomic_type_from_name(name)
}

/// Look up a type ID by name (group-relative, ancestor, absolute path, or atomic name).
///
/// # Safety
///
/// `name` must be NUL-terminated; non-NULL `typeidp` must be writable.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_typeid(
    ncid: c_int,
    name: *const c_char,
    typeidp: *mut c_int,
) -> c_int {
    ffi_guard(|| {
        let (handle, gid) = lookup_handle(ncid)?;
        // SAFETY: validated non-NULL inside `read_c_str`.
        let type_name = unsafe { read_c_str(name)? };
        let tid = match handle {
            OpenHandle::Read(file) => {
                let paths: Vec<String> = file.groups.iter().map(|g| g.path.clone()).collect();
                let parents: Vec<Option<u16>> = file.groups.iter().map(|g| g.parent).collect();
                find_typeid_by_name(&file.user_types, &paths, &parents, gid, type_name)
            }
            OpenHandle::Write(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                let paths: Vec<String> = guard.groups.iter().map(|g| g.path.clone()).collect();
                let parents: Vec<Option<u16>> = guard.groups.iter().map(|g| g.parent).collect();
                find_typeid_by_name(&guard.user_types, &paths, &parents, gid, type_name)
            }
            OpenHandle::EditClassic(_) => atomic_type_from_name(type_name),
            #[cfg(feature = "netcdf4")]
            OpenHandle::EditNc4(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                let paths: Vec<String> = guard.groups.iter().map(|g| g.path.clone()).collect();
                let parents: Vec<Option<u16>> = guard.groups.iter().map(|g| g.parent).collect();
                find_typeid_by_name(&guard.user_types, &paths, &parents, gid, type_name)
            }
        }
        .ok_or(NC_EBADTYPE)?;
        // SAFETY: `write_opt` checks for NULL.
        unsafe { write_opt(typeidp, tid) };
        Ok(NC_NOERR)
    })
}

/// Compare two types (across the same or different files) for structural equality.
///
/// # Safety
///
/// Non-NULL `equal` must be writable.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_type_equal(
    ncid1: c_int,
    typeid1: c_int,
    ncid2: c_int,
    typeid2: c_int,
    equal: *mut c_int,
) -> c_int {
    ffi_guard(|| {
        let resolve = |ncid: c_int, tid: c_int| -> Result<NcType, c_int> {
            if tid < NC_FIRSTUSERTYPEID {
                let _ = lookup_handle(ncid)?;
                return nc_type_from_code(tid);
            }
            let (_, entry, _, _) = lookup_user_type_in_handle(ncid, tid)?;
            Ok(entry.dtype)
        };
        let dt1 = resolve(ncid1, typeid1)?;
        let dt2 = resolve(ncid2, typeid2)?;
        // SAFETY: `write_opt` checks for NULL.
        unsafe { write_opt(equal, c_int::from(dt1 == dt2)) };
        Ok(NC_NOERR)
    })
}

/// Query general metadata for a user-defined type (`NC_VLEN`, `NC_OPAQUE`, `NC_ENUM`, `NC_COMPOUND`).
///
/// # Safety
///
/// Non-NULL `name` must hold `NC_MAX_NAME + 1` bytes; non-NULL output pointers must be writable.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_user_type(
    ncid: c_int,
    xtype: c_int,
    name: *mut c_char,
    size: *mut usize,
    base_nc_typep: *mut c_int,
    nfieldsp: *mut usize,
    classp: *mut c_int,
) -> c_int {
    ffi_guard(|| {
        let (gid, entry, user_types, parents) = lookup_user_type_in_handle(ncid, xtype)?;
        let c_size = c_udt_size(&entry.dtype)?;
        let class = udt_class_code(&entry.dtype).ok_or(NC_EBADTYPE)?;
        let (base_id, nfields) = match &entry.dtype {
            NcType::Enum { base, members } => (
                resolve_nested_type_id(&user_types, &parents, gid, base),
                members.len(),
            ),
            NcType::Compound { fields, .. } => (NC_NAT, fields.len()),
            NcType::VLen { base } => (
                resolve_nested_type_id(&user_types, &parents, gid, base),
                0usize,
            ),
            NcType::Opaque { .. } => (NC_NAT, 0usize),
            _ => return Err(NC_EBADTYPE),
        };
        // SAFETY: `write_name` and `write_opt` check for NULL.
        unsafe {
            write_name(name, &entry.name)?;
            write_opt(size, c_size);
            write_opt(base_nc_typep, base_id);
            write_opt(nfieldsp, nfields);
            write_opt(classp, class);
        }
        Ok(NC_NOERR)
    })
}

/// Define a new NetCDF-4 enumerated type (`NC_ENUM`).
///
/// # Safety
///
/// `name` must be NUL-terminated; non-NULL `typeidp` must be writable.
#[no_mangle]
pub unsafe extern "C" fn nc_def_enum(
    ncid: c_int,
    base_typeid: c_int,
    name: *const c_char,
    typeidp: *mut c_int,
) -> c_int {
    ffi_guard(|| {
        let base_dt = nc_type_from_code(base_typeid)?;
        if !is_enum_base_type(&base_dt) {
            return Err(NC_EBADTYPE);
        }
        let (handle, _, gid) = lookup_writable_handle(ncid)?;
        match handle {
            WritableHandle::Write(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                // SAFETY: validated non-NULL inside `read_object_name_for_format`.
                let tname = unsafe { read_object_name_for_format(name, true)? };
                let dtype = NcType::Enum {
                    base: Box::new(base_dt),
                    members: Vec::new(),
                };
                let tid = define_udt_in_write_session(&mut guard, gid, tname, dtype)?;
                // SAFETY: `write_opt` checks for NULL.
                unsafe { write_opt(typeidp, tid) };
                Ok(NC_NOERR)
            }
            WritableHandle::EditClassic(_) => Err(NC_ENOTNC4),
            #[cfg(feature = "netcdf4")]
            WritableHandle::EditNc4(_) => Err(NC_EPERM),
        }
    })
}

/// Insert a named member into a NetCDF-4 `NC_ENUM` type.
///
/// # Safety
///
/// `name` must be NUL-terminated; `value` must point to one element of the enum's base integer type.
#[no_mangle]
pub unsafe extern "C" fn nc_insert_enum(
    ncid: c_int,
    xtype: c_int,
    name: *const c_char,
    value: *const c_void,
) -> c_int {
    ffi_guard(|| {
        let (handle, _, _) = lookup_writable_handle(ncid)?;
        match handle {
            WritableHandle::Write(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                check_define_mode(&guard)?;
                // SAFETY: validated non-NULL inside `read_object_name_for_format`.
                let mname = unsafe { read_object_name_for_format(name, true)? };
                let entry = guard.find_user_type_mut(xtype)?;
                if entry.in_use {
                    return Err(NC_EINVAL);
                }
                let NcType::Enum { base, members } = &mut entry.dtype else {
                    return Err(NC_EBADTYPE);
                };
                if members.iter().any(|m| m.name == mname) {
                    return Err(NC_ENAMEINUSE);
                }
                // SAFETY: caller guarantees `value` holds one element of `base`.
                let int_val = unsafe { read_enum_value_from_c(base, value)? };
                members.push(NcEnumMember {
                    name: mname.to_owned(),
                    value: int_val,
                });
                guard.dirty = true;
                Ok(NC_NOERR)
            }
            WritableHandle::EditClassic(_) => Err(NC_ENOTNC4),
            #[cfg(feature = "netcdf4")]
            WritableHandle::EditNc4(_) => Err(NC_EPERM),
        }
    })
}

/// Query metadata for an `NC_ENUM` type.
///
/// # Safety
///
/// Non-NULL `name` must hold `NC_MAX_NAME + 1` bytes; non-NULL output pointers must be writable.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_enum(
    ncid: c_int,
    xtype: c_int,
    name: *mut c_char,
    base_nc_typep: *mut c_int,
    base_sizep: *mut usize,
    num_membersp: *mut usize,
) -> c_int {
    ffi_guard(|| {
        let (_, entry, _, _) = lookup_user_type_in_handle(ncid, xtype)?;
        let NcType::Enum { base, members } = &entry.dtype else {
            return Err(NC_EBADTYPE);
        };
        let base_id = nc_type_code(base);
        let base_size = base.size().map_err(|_| NC_EBADTYPE)?;
        // SAFETY: `write_name` and `write_opt` check for NULL.
        unsafe {
            write_name(name, &entry.name)?;
            write_opt(base_nc_typep, base_id);
            write_opt(base_sizep, base_size);
            write_opt(num_membersp, members.len());
        }
        Ok(NC_NOERR)
    })
}

/// Query the name and value of an `NC_ENUM` member by index `idx`.
///
/// # Safety
///
/// Non-NULL `name` must hold `NC_MAX_NAME + 1` bytes; non-NULL `value` must hold `base_size` bytes.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_enum_member(
    ncid: c_int,
    xtype: c_int,
    idx: c_int,
    name: *mut c_char,
    value: *mut c_void,
) -> c_int {
    ffi_guard(|| {
        let (_, entry, _, _) = lookup_user_type_in_handle(ncid, xtype)?;
        let NcType::Enum { members, .. } = &entry.dtype else {
            return Err(NC_EBADTYPE);
        };
        let index = usize::try_from(idx).map_err(|_| NC_EINVAL)?;
        let member = members.get(index).ok_or(NC_EINVAL)?;
        // SAFETY: `write_name` skips NULL; caller guarantees `value` holds `base_size` bytes.
        unsafe {
            write_name(name, &member.name)?;
            if !value.is_null() {
                write_enum_value_to_c(member.value, value)?;
            }
        }
        Ok(NC_NOERR)
    })
}

/// Look up an `NC_ENUM` member name corresponding to `value`.
///
/// # Safety
///
/// `identifier` must hold `NC_MAX_NAME + 1` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_enum_ident(
    ncid: c_int,
    xtype: c_int,
    value: c_longlong,
    identifier: *mut c_char,
) -> c_int {
    ffi_guard(|| {
        if identifier.is_null() {
            return Err(NC_EINVAL);
        }
        let (_, entry, _, _) = lookup_user_type_in_handle(ncid, xtype)?;
        let NcType::Enum { members, .. } = &entry.dtype else {
            return Err(NC_EBADTYPE);
        };
        let target = value as i128;
        let member = members
            .iter()
            .find(|m| m.value.as_i128() == Some(target))
            .ok_or(NC_EINVAL)?;
        // SAFETY: caller guarantees `identifier` holds `NC_MAX_NAME + 1` bytes.
        unsafe { write_name(identifier, &member.name)? };
        Ok(NC_NOERR)
    })
}

/// Define a new NetCDF-4 compound type (`NC_COMPOUND`) of fixed byte size `size`.
///
/// # Safety
///
/// `name` must be NUL-terminated; non-NULL `typeidp` must be writable.
#[no_mangle]
pub unsafe extern "C" fn nc_def_compound(
    ncid: c_int,
    size: usize,
    name: *const c_char,
    typeidp: *mut c_int,
) -> c_int {
    ffi_guard(|| {
        let size_u32 = u32::try_from(size).map_err(|_| NC_EINVAL)?;
        if size_u32 == 0 {
            return Err(NC_EINVAL);
        }
        let (handle, _, gid) = lookup_writable_handle(ncid)?;
        match handle {
            WritableHandle::Write(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                // SAFETY: validated non-NULL inside `read_object_name_for_format`.
                let tname = unsafe { read_object_name_for_format(name, true)? };
                let dtype = NcType::Compound {
                    size: size_u32,
                    fields: Vec::new(),
                };
                let tid = define_udt_in_write_session(&mut guard, gid, tname, dtype)?;
                // SAFETY: `write_opt` checks for NULL.
                unsafe { write_opt(typeidp, tid) };
                Ok(NC_NOERR)
            }
            WritableHandle::EditClassic(_) => Err(NC_ENOTNC4),
            #[cfg(feature = "netcdf4")]
            WritableHandle::EditNc4(_) => Err(NC_EPERM),
        }
    })
}

fn validate_c_abi_fixed_udt_member(dtype: &NcType) -> Result<(), c_int> {
    match dtype {
        NcType::String | NcType::VLen { .. } => Err(NC_EBADTYPE),
        NcType::Array { base, .. } => validate_c_abi_fixed_udt_member(base),
        NcType::Compound { fields, .. } => {
            for field in fields {
                validate_c_abi_fixed_udt_member(&field.dtype)?;
            }
            Ok(())
        }
        NcType::Enum { base, .. } => validate_c_abi_fixed_udt_member(base),
        _ => Ok(()),
    }
}

unsafe fn insert_compound_field_impl(
    ncid: c_int,
    xtype: c_int,
    name: *const c_char,
    offset: usize,
    field_typeid: c_int,
    ndims: c_int,
    dim_sizes: *const c_int,
) -> c_int {
    ffi_guard(|| {
        let rank = usize::try_from(ndims).map_err(|_| NC_EINVAL)?;
        if rank > 0 && dim_sizes.is_null() {
            return Err(NC_EINVAL);
        }
        let dims: Vec<u64> = if rank == 0 {
            Vec::new()
        } else {
            check_slice_byte_len::<c_int>(rank)?;
            // SAFETY: caller guarantees `dim_sizes` holds `rank` readable entries.
            let raw = unsafe { std::slice::from_raw_parts(dim_sizes, rank) };
            let mut out = Vec::with_capacity(rank);
            for &d in raw {
                if d <= 0 {
                    return Err(NC_EINVAL);
                }
                out.push(d as u64);
            }
            out
        };
        let (handle, _, _) = lookup_writable_handle(ncid)?;
        match handle {
            WritableHandle::Write(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                check_define_mode(&guard)?;
                // SAFETY: validated non-NULL inside `read_object_name_for_format`.
                let fname = unsafe { read_object_name_for_format(name, true)? };
                if xtype == field_typeid {
                    return Err(NC_EINVAL);
                }
                let (base_dt, _) = resolve_type_for_write_session(&guard, field_typeid)?;
                validate_c_abi_fixed_udt_member(&base_dt)?;
                let field_dt = if dims.is_empty() {
                    base_dt
                } else {
                    NcType::Array {
                        base: Box::new(base_dt),
                        dims,
                    }
                };
                let field_bytes = c_udt_size(&field_dt)?;
                let offset_u64 = u64::try_from(offset).map_err(|_| NC_EINVAL)?;
                let end = offset.checked_add(field_bytes).ok_or(NC_EINVAL)?;

                let entry = guard.find_user_type_mut(xtype)?;
                if entry.in_use {
                    return Err(NC_EINVAL);
                }
                let NcType::Compound { size, fields } = &mut entry.dtype else {
                    return Err(NC_EBADTYPE);
                };
                if end > *size as usize {
                    return Err(NC_EINVAL);
                }
                if fields.iter().any(|f| f.name == fname) {
                    return Err(NC_ENAMEINUSE);
                }
                fields.push(NcCompoundField {
                    name: fname.to_owned(),
                    offset: offset_u64,
                    dtype: field_dt,
                });
                guard.dirty = true;
                Ok(NC_NOERR)
            }
            WritableHandle::EditClassic(_) => Err(NC_ENOTNC4),
            #[cfg(feature = "netcdf4")]
            WritableHandle::EditNc4(_) => Err(NC_EPERM),
        }
    })
}

/// Insert a scalar (atomic or UDT) field into a NetCDF-4 `NC_COMPOUND` type.
///
/// # Safety
///
/// `name` must be NUL-terminated.
#[no_mangle]
pub unsafe extern "C" fn nc_insert_compound(
    ncid: c_int,
    xtype: c_int,
    name: *const c_char,
    offset: usize,
    field_typeid: c_int,
) -> c_int {
    // SAFETY: forwarded to `insert_compound_field_impl` with `ndims = 0`.
    unsafe { insert_compound_field_impl(ncid, xtype, name, offset, field_typeid, 0, ptr::null()) }
}

/// Insert a fixed-size array field into a NetCDF-4 `NC_COMPOUND` type.
///
/// # Safety
///
/// `name` must be NUL-terminated; when `ndims > 0`, `dim_sizes` must hold `ndims` entries.
#[no_mangle]
pub unsafe extern "C" fn nc_insert_array_compound(
    ncid: c_int,
    xtype: c_int,
    name: *const c_char,
    offset: usize,
    field_typeid: c_int,
    ndims: c_int,
    dim_sizes: *const c_int,
) -> c_int {
    // SAFETY: forwarded to `insert_compound_field_impl`.
    unsafe { insert_compound_field_impl(ncid, xtype, name, offset, field_typeid, ndims, dim_sizes) }
}

/// Query metadata for an `NC_COMPOUND` type.
///
/// # Safety
///
/// Non-NULL `name` must hold `NC_MAX_NAME + 1` bytes; non-NULL output pointers must be writable.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_compound(
    ncid: c_int,
    xtype: c_int,
    name: *mut c_char,
    sizep: *mut usize,
    nfieldsp: *mut usize,
) -> c_int {
    ffi_guard(|| {
        let (_, entry, _, _) = lookup_user_type_in_handle(ncid, xtype)?;
        let NcType::Compound { size, fields } = &entry.dtype else {
            return Err(NC_EBADTYPE);
        };
        // SAFETY: `write_name` and `write_opt` check for NULL.
        unsafe {
            write_name(name, &entry.name)?;
            write_opt(sizep, *size as usize);
            write_opt(nfieldsp, fields.len());
        }
        Ok(NC_NOERR)
    })
}

/// Query the name of an `NC_COMPOUND` type.
///
/// # Safety
///
/// Non-NULL `name` must hold `NC_MAX_NAME + 1` bytes.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_compound_name(
    ncid: c_int,
    xtype: c_int,
    name: *mut c_char,
) -> c_int {
    // SAFETY: delegated to `nc_inq_compound`.
    unsafe { nc_inq_compound(ncid, xtype, name, ptr::null_mut(), ptr::null_mut()) }
}

/// Query the byte size of an `NC_COMPOUND` type.
///
/// # Safety
///
/// Non-NULL `sizep` must be writable.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_compound_size(
    ncid: c_int,
    xtype: c_int,
    sizep: *mut usize,
) -> c_int {
    // SAFETY: delegated to `nc_inq_compound`.
    unsafe { nc_inq_compound(ncid, xtype, ptr::null_mut(), sizep, ptr::null_mut()) }
}

/// Query the field count of an `NC_COMPOUND` type.
///
/// # Safety
///
/// Non-NULL `nfieldsp` must be writable.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_compound_nfields(
    ncid: c_int,
    xtype: c_int,
    nfieldsp: *mut usize,
) -> c_int {
    // SAFETY: delegated to `nc_inq_compound`.
    unsafe { nc_inq_compound(ncid, xtype, ptr::null_mut(), ptr::null_mut(), nfieldsp) }
}

/// Query full metadata for one field of an `NC_COMPOUND` type.
///
/// # Safety
///
/// Non-NULL `name` must hold `NC_MAX_NAME + 1` bytes; non-NULL `dim_sizesp` must hold `ndims` entries.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_compound_field(
    ncid: c_int,
    xtype: c_int,
    fieldid: c_int,
    name: *mut c_char,
    offsetp: *mut usize,
    field_typeidp: *mut c_int,
    ndimsp: *mut c_int,
    dim_sizesp: *mut c_int,
) -> c_int {
    ffi_guard(|| {
        let (gid, entry, user_types, parents) = lookup_user_type_in_handle(ncid, xtype)?;
        let NcType::Compound { fields, .. } = &entry.dtype else {
            return Err(NC_EBADTYPE);
        };
        let idx = usize::try_from(fieldid).map_err(|_| NC_EINVAL)?;
        let field = fields.get(idx).ok_or(NC_EINVAL)?;
        let offset = usize::try_from(field.offset).map_err(|_| NC_EINVAL)?;
        let (ftype_id, dims): (c_int, &[u64]) = match &field.dtype {
            NcType::Array { base, dims } => (
                resolve_nested_type_id(&user_types, &parents, gid, base),
                dims.as_slice(),
            ),
            other => (
                resolve_nested_type_id(&user_types, &parents, gid, other),
                &[],
            ),
        };
        let ndims = c_int::try_from(dims.len()).map_err(|_| NC_EINVAL)?;
        // SAFETY: `write_name` and `write_opt` check for NULL.
        unsafe {
            write_name(name, &field.name)?;
            write_opt(offsetp, offset);
            write_opt(field_typeidp, ftype_id);
            write_opt(ndimsp, ndims);
        }
        if !dim_sizesp.is_null() && !dims.is_empty() {
            for (i, &d) in dims.iter().enumerate() {
                let dv = c_int::try_from(d).map_err(|_| NC_EINVAL)?;
                // SAFETY: caller guarantees `dim_sizesp` holds `ndims` entries.
                unsafe { ptr::write(dim_sizesp.add(i), dv) };
            }
        }
        Ok(NC_NOERR)
    })
}

/// Query the name of a field in an `NC_COMPOUND` type.
///
/// # Safety
///
/// Non-NULL `name` must hold `NC_MAX_NAME + 1` bytes.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_compound_fieldname(
    ncid: c_int,
    xtype: c_int,
    fieldid: c_int,
    name: *mut c_char,
) -> c_int {
    // SAFETY: delegated to `nc_inq_compound_field`.
    unsafe {
        nc_inq_compound_field(
            ncid,
            xtype,
            fieldid,
            name,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
        )
    }
}

/// Look up a compound field's index by name.
///
/// # Safety
///
/// `name` must be NUL-terminated; non-NULL `fieldidp` must be writable.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_compound_fieldindex(
    ncid: c_int,
    xtype: c_int,
    name: *const c_char,
    fieldidp: *mut c_int,
) -> c_int {
    ffi_guard(|| {
        // SAFETY: validated non-NULL inside `read_c_str`.
        let fname = unsafe { read_c_str(name)? };
        let (_, entry, _, _) = lookup_user_type_in_handle(ncid, xtype)?;
        let NcType::Compound { fields, .. } = &entry.dtype else {
            return Err(NC_EBADTYPE);
        };
        let pos = fields
            .iter()
            .position(|f| f.name == fname)
            .ok_or(NC_EINVAL)?;
        let fid = c_int::try_from(pos).map_err(|_| NC_EINVAL)?;
        // SAFETY: `write_opt` checks for NULL.
        unsafe { write_opt(fieldidp, fid) };
        Ok(NC_NOERR)
    })
}

/// Query the byte offset of a compound field.
///
/// # Safety
///
/// Non-NULL `offsetp` must be writable.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_compound_fieldoffset(
    ncid: c_int,
    xtype: c_int,
    fieldid: c_int,
    offsetp: *mut usize,
) -> c_int {
    // SAFETY: delegated to `nc_inq_compound_field`.
    unsafe {
        nc_inq_compound_field(
            ncid,
            xtype,
            fieldid,
            ptr::null_mut(),
            offsetp,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
        )
    }
}

/// Query the element `nc_type` of a compound field.
///
/// # Safety
///
/// Non-NULL `field_typeidp` must be writable.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_compound_fieldtype(
    ncid: c_int,
    xtype: c_int,
    fieldid: c_int,
    field_typeidp: *mut c_int,
) -> c_int {
    // SAFETY: delegated to `nc_inq_compound_field`.
    unsafe {
        nc_inq_compound_field(
            ncid,
            xtype,
            fieldid,
            ptr::null_mut(),
            ptr::null_mut(),
            field_typeidp,
            ptr::null_mut(),
            ptr::null_mut(),
        )
    }
}

/// Query the rank of a compound field (`0` for non-array fields).
///
/// # Safety
///
/// Non-NULL `ndimsp` must be writable.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_compound_fieldndims(
    ncid: c_int,
    xtype: c_int,
    fieldid: c_int,
    ndimsp: *mut c_int,
) -> c_int {
    // SAFETY: delegated to `nc_inq_compound_field`.
    unsafe {
        nc_inq_compound_field(
            ncid,
            xtype,
            fieldid,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            ndimsp,
            ptr::null_mut(),
        )
    }
}

/// Query the dimension sizes of an array field in a compound type.
///
/// # Safety
///
/// Non-NULL `dim_sizes` must hold `ndims` writable `c_int` entries.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_compound_fielddim_sizes(
    ncid: c_int,
    xtype: c_int,
    fieldid: c_int,
    dim_sizes: *mut c_int,
) -> c_int {
    // SAFETY: delegated to `nc_inq_compound_field`.
    unsafe {
        nc_inq_compound_field(
            ncid,
            xtype,
            fieldid,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            dim_sizes,
        )
    }
}

/// Define a new NetCDF-4 variable-length type (`NC_VLEN`).
///
/// # Safety
///
/// `name` must be NUL-terminated; non-NULL `xtypep` must be writable.
#[no_mangle]
pub unsafe extern "C" fn nc_def_vlen(
    ncid: c_int,
    name: *const c_char,
    base_typeid: c_int,
    xtypep: *mut c_int,
) -> c_int {
    ffi_guard(|| {
        let (handle, _, gid) = lookup_writable_handle(ncid)?;
        match handle {
            WritableHandle::Write(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                // SAFETY: validated non-NULL inside `read_object_name_for_format`.
                let tname = unsafe { read_object_name_for_format(name, true)? };
                let (base_dt, _) = resolve_type_for_write_session(&guard, base_typeid)?;
                validate_c_abi_fixed_udt_member(&base_dt)?;
                let dtype = NcType::VLen {
                    base: Box::new(base_dt),
                };
                let tid = define_udt_in_write_session(&mut guard, gid, tname, dtype)?;
                // SAFETY: `write_opt` checks for NULL.
                unsafe { write_opt(xtypep, tid) };
                Ok(NC_NOERR)
            }
            WritableHandle::EditClassic(_) => Err(NC_ENOTNC4),
            #[cfg(feature = "netcdf4")]
            WritableHandle::EditNc4(_) => Err(NC_EPERM),
        }
    })
}

/// Query metadata for an `NC_VLEN` type (`datum_sizep` reports `sizeof(nc_vlen_t)`).
///
/// # Safety
///
/// Non-NULL `name` must hold `NC_MAX_NAME + 1` bytes; non-NULL output pointers must be writable.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_vlen(
    ncid: c_int,
    xtype: c_int,
    name: *mut c_char,
    datum_sizep: *mut usize,
    base_nc_typep: *mut c_int,
) -> c_int {
    ffi_guard(|| {
        let (gid, entry, user_types, parents) = lookup_user_type_in_handle(ncid, xtype)?;
        let NcType::VLen { base } = &entry.dtype else {
            return Err(NC_EBADTYPE);
        };
        let base_id = resolve_nested_type_id(&user_types, &parents, gid, base);
        // SAFETY: `write_name` and `write_opt` check for NULL.
        unsafe {
            write_name(name, &entry.name)?;
            write_opt(datum_sizep, std::mem::size_of::<nc_vlen_t>());
            write_opt(base_nc_typep, base_id);
        }
        Ok(NC_NOERR)
    })
}

/// Free a single `nc_vlen_t` sequence payload allocated by `nc_get_var*`.
///
/// # Safety
///
/// When `vl` is non-NULL, it must point to a valid `nc_vlen_t` struct.
#[no_mangle]
pub unsafe extern "C" fn nc_free_vlen(vl: *mut nc_vlen_t) -> c_int {
    ffi_guard(|| {
        if vl.is_null() {
            return Ok(NC_NOERR);
        }
        // SAFETY: caller guarantees `vl` points to a valid `nc_vlen_t`.
        let slot = unsafe { &mut *vl };
        free_one_vlen(slot);
        Ok(NC_NOERR)
    })
}

/// Free an array of `nelems` `nc_vlen_t` sequence payloads allocated by `nc_get_var*`.
///
/// # Safety
///
/// When `vlens` is non-NULL and `nelems > 0`, `vlens` must point to `nelems` valid `nc_vlen_t` items.
#[no_mangle]
pub unsafe extern "C" fn nc_free_vlens(nelems: usize, vlens: *mut nc_vlen_t) -> c_int {
    ffi_guard(|| {
        if vlens.is_null() || nelems == 0 {
            return Ok(NC_NOERR);
        }
        check_slice_byte_len::<nc_vlen_t>(nelems)?;
        // SAFETY: caller guarantees `vlens` points to `nelems` valid `nc_vlen_t` items.
        let slice = unsafe { std::slice::from_raw_parts_mut(vlens, nelems) };
        for item in slice {
            free_one_vlen(item);
        }
        Ok(NC_NOERR)
    })
}

/// Define a new NetCDF-4 opaque type (`NC_OPAQUE`) of byte width `size`.
///
/// # Safety
///
/// `name` must be NUL-terminated; non-NULL `xtypep` must be writable.
#[no_mangle]
pub unsafe extern "C" fn nc_def_opaque(
    ncid: c_int,
    size: usize,
    name: *const c_char,
    xtypep: *mut c_int,
) -> c_int {
    ffi_guard(|| {
        let size_u32 = u32::try_from(size).map_err(|_| NC_EINVAL)?;
        if size_u32 == 0 {
            return Err(NC_EINVAL);
        }
        let (handle, _, gid) = lookup_writable_handle(ncid)?;
        match handle {
            WritableHandle::Write(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                // SAFETY: validated non-NULL inside `read_object_name_for_format`.
                let tname = unsafe { read_object_name_for_format(name, true)? };
                let dtype = NcType::Opaque {
                    size: size_u32,
                    tag: tname.to_owned(),
                };
                let tid = define_udt_in_write_session(&mut guard, gid, tname, dtype)?;
                // SAFETY: `write_opt` checks for NULL.
                unsafe { write_opt(xtypep, tid) };
                Ok(NC_NOERR)
            }
            WritableHandle::EditClassic(_) => Err(NC_ENOTNC4),
            #[cfg(feature = "netcdf4")]
            WritableHandle::EditNc4(_) => Err(NC_EPERM),
        }
    })
}

/// Query metadata for an `NC_OPAQUE` type.
///
/// # Safety
///
/// Non-NULL `name` must hold `NC_MAX_NAME + 1` bytes; non-NULL `sizep` must be writable.
#[no_mangle]
pub unsafe extern "C" fn nc_inq_opaque(
    ncid: c_int,
    xtype: c_int,
    name: *mut c_char,
    sizep: *mut usize,
) -> c_int {
    ffi_guard(|| {
        let (_, entry, _, _) = lookup_user_type_in_handle(ncid, xtype)?;
        let NcType::Opaque { size, .. } = &entry.dtype else {
            return Err(NC_EBADTYPE);
        };
        // SAFETY: `write_name` and `write_opt` check for NULL.
        unsafe {
            write_name(name, &entry.name)?;
            write_opt(sizep, *size as usize);
        }
        Ok(NC_NOERR)
    })
}

fn checked_elem_range(idx: usize, elem_size: usize) -> Option<(usize, usize)> {
    let off = idx.checked_mul(elem_size)?;
    let end = off.checked_add(elem_size)?;
    Some((off, end))
}

fn free_c_udt_array_prefix(dtype: &NcType, buf: &mut [u8], elem_size: usize, count: usize) {
    for prev in 0..count {
        if let Some((off, end)) = checked_elem_range(prev, elem_size) {
            if end <= buf.len() {
                free_c_udt_allocations(dtype, &mut buf[off..end]);
            }
        }
    }
}

fn free_c_udt_compound_prefix(fields: &[NcCompoundField], dst: &mut [u8]) {
    for prev_field in fields {
        if let (Ok(poff), Ok(pfc)) = (
            usize::try_from(prev_field.offset),
            c_udt_size(&prev_field.dtype),
        ) {
            if let Some(pend) = poff.checked_add(pfc) {
                if pend <= dst.len() {
                    free_c_udt_allocations(&prev_field.dtype, &mut dst[poff..pend]);
                }
            }
        }
    }
}

fn encode_c_udt_element_to_le(dtype: &NcType, src: &[u8], dst: &mut [u8]) -> Result<(), c_int> {
    macro_rules! copy_prim {
        ($t:ty, $n:expr) => {{
            if src.len() < $n || dst.len() < $n {
                return Err(NC_EINVAL);
            }
            let mut arr = [0u8; $n];
            arr.copy_from_slice(&src[..$n]);
            let val = <$t>::from_ne_bytes(arr);
            dst[..$n].copy_from_slice(&val.to_le_bytes());
            Ok(())
        }};
    }
    match dtype {
        NcType::Byte | NcType::Char | NcType::UByte => {
            if src.is_empty() || dst.is_empty() {
                return Err(NC_EINVAL);
            }
            dst[0] = src[0];
            Ok(())
        }
        NcType::Short => copy_prim!(i16, 2),
        NcType::UShort => copy_prim!(u16, 2),
        NcType::Int => copy_prim!(i32, 4),
        NcType::UInt => copy_prim!(u32, 4),
        NcType::Float => copy_prim!(f32, 4),
        NcType::Int64 => copy_prim!(i64, 8),
        NcType::UInt64 => copy_prim!(u64, 8),
        NcType::Double => copy_prim!(f64, 8),
        NcType::Opaque { size, .. } => {
            let n = *size as usize;
            if src.len() < n || dst.len() < n {
                return Err(NC_EINVAL);
            }
            dst[..n].copy_from_slice(&src[..n]);
            Ok(())
        }
        NcType::Enum { base, .. } => encode_c_udt_element_to_le(base, src, dst),
        NcType::Array { base, dims } => {
            let elem_c = c_udt_size(base)?;
            let elem_le = base.size().map_err(|_| NC_EBADTYPE)?;
            let count = dims.iter().try_fold(1usize, |acc, &d| {
                let du = usize::try_from(d).map_err(|_| NC_ENOMEM)?;
                acc.checked_mul(du).ok_or(NC_ENOMEM)
            })?;
            let total_c = count.checked_mul(elem_c).ok_or(NC_ENOMEM)?;
            let total_le = count.checked_mul(elem_le).ok_or(NC_ENOMEM)?;
            if src.len() < total_c || dst.len() < total_le {
                return Err(NC_EINVAL);
            }
            for i in 0..count {
                let (s_off, s_end) = checked_elem_range(i, elem_c).ok_or(NC_ENOMEM)?;
                let (d_off, d_end) = checked_elem_range(i, elem_le).ok_or(NC_ENOMEM)?;
                encode_c_udt_element_to_le(
                    base,
                    src.get(s_off..s_end).ok_or(NC_EINVAL)?,
                    dst.get_mut(d_off..d_end).ok_or(NC_EINVAL)?,
                )?;
            }
            Ok(())
        }
        NcType::Compound { size, fields } => {
            let n = usize::try_from(*size).map_err(|_| NC_ENOMEM)?;
            if src.len() < n || dst.len() < n {
                return Err(NC_EINVAL);
            }
            dst[..n].fill(0);
            for field in fields {
                let off = usize::try_from(field.offset).map_err(|_| NC_EINVAL)?;
                let fc = c_udt_size(&field.dtype)?;
                let fle = field.dtype.size().map_err(|_| NC_EBADTYPE)?;
                let c_end = off.checked_add(fc).ok_or(NC_EINVAL)?;
                let le_end = off.checked_add(fle).ok_or(NC_EINVAL)?;
                if c_end > n || le_end > n {
                    return Err(NC_EINVAL);
                }
                encode_c_udt_element_to_le(&field.dtype, &src[off..c_end], &mut dst[off..le_end])?;
            }
            Ok(())
        }
        NcType::String | NcType::VLen { .. } => Err(NC_EBADTYPE),
    }
}

fn free_c_udt_allocations(dtype: &NcType, bytes: &mut [u8]) {
    match dtype {
        NcType::String => {
            let ptr_size = std::mem::size_of::<*mut c_char>();
            if bytes.len() >= ptr_size {
                // SAFETY: `bytes` holds an initialized `*mut c_char` written by `alloc_c_string` (or NULL).
                let raw = unsafe { ptr::read_unaligned(bytes.as_ptr().cast::<*mut c_char>()) };
                if !raw.is_null() {
                    // SAFETY: `raw` was produced by `CString::into_raw` inside `alloc_c_string`.
                    let _ = unsafe { std::ffi::CString::from_raw(raw) };
                }
                bytes[..ptr_size].fill(0);
            }
        }
        NcType::VLen { base } => {
            let vl_size = std::mem::size_of::<nc_vlen_t>();
            if bytes.len() >= vl_size {
                // SAFETY: `bytes` holds an initialized `nc_vlen_t` written by `decode_nc_value_to_c_bytes`.
                let mut vl = unsafe { ptr::read_unaligned(bytes.as_ptr().cast::<nc_vlen_t>()) };
                if !vl.p.is_null() && vl.len > 0 {
                    if let Ok(elem_c) = c_udt_size(base) {
                        if let Some(byte_len) = vl
                            .len
                            .checked_mul(elem_c)
                            .filter(|&n| isize::try_from(n).is_ok())
                        {
                            // SAFETY: `vl.p` points to `byte_len` bytes allocated by `alloc_vlen_buf`.
                            let inner = unsafe {
                                std::slice::from_raw_parts_mut(vl.p.cast::<u8>(), byte_len)
                            };
                            free_c_udt_array_prefix(base, inner, elem_c, vl.len);
                        }
                    }
                }
                free_one_vlen(&mut vl);
                // SAFETY: `bytes` has `vl_size` writable bytes.
                unsafe { ptr::write_unaligned(bytes.as_mut_ptr().cast::<nc_vlen_t>(), vl) };
            }
        }
        NcType::Array { base, dims } => {
            if let Ok(elem_c) = c_udt_size(base) {
                let count = dims
                    .iter()
                    .try_fold(1usize, |acc, &d| {
                        usize::try_from(d).ok().and_then(|du| acc.checked_mul(du))
                    })
                    .unwrap_or(0);
                free_c_udt_array_prefix(base, bytes, elem_c, count);
            }
        }
        NcType::Compound { fields, .. } => {
            free_c_udt_compound_prefix(fields, bytes);
        }
        _ => {}
    }
}

fn decode_nc_values_to_c_buf<'a>(
    dtype: &NcType,
    values: impl IntoIterator<Item = &'a NcValue>,
    dst: &mut [u8],
) -> Result<(), c_int> {
    let elem_c = c_udt_size(dtype)?;
    for (idx, val) in values.into_iter().enumerate() {
        let Some((off, end)) = checked_elem_range(idx, elem_c) else {
            free_c_udt_array_prefix(dtype, dst, elem_c, idx);
            return Err(NC_ENOMEM);
        };
        if end > dst.len() {
            free_c_udt_array_prefix(dtype, dst, elem_c, idx);
            let start = off.min(dst.len());
            dst[start..].fill(0);
            return Err(NC_EINVAL);
        }
        if let Err(err) = decode_nc_value_to_c_bytes(dtype, val, &mut dst[off..end]) {
            free_c_udt_array_prefix(dtype, dst, elem_c, idx);
            dst[off..].fill(0);
            return Err(err);
        }
    }
    Ok(())
}

/// Encode `total_elems` C `nc_vlen_t` entries at `op` into little-endian byte sequences.
///
/// # Safety
///
/// `op` must point to `total_elems` readable `nc_vlen_t` structs whose non-empty `.p` pointers
/// hold `vl.len * c_udt_size(base)` readable bytes.
unsafe fn encode_vlen_c_to_le_sequences(
    base: &NcType,
    op: *const c_void,
    total_elems: usize,
) -> Result<Vec<Vec<u8>>, c_int> {
    check_slice_byte_len::<nc_vlen_t>(total_elems)?;
    // SAFETY: caller guarantees `op` holds `total_elems` `nc_vlen_t` items.
    let vlens = unsafe { std::slice::from_raw_parts(op.cast::<nc_vlen_t>(), total_elems) };
    let elem_c = c_udt_size(base)?;
    let elem_le = base.size().map_err(|_| NC_EBADTYPE)?;
    let mut sequences = Vec::with_capacity(vlens.len());
    for vl in vlens {
        if vl.len == 0 {
            sequences.push(Vec::new());
            continue;
        }
        if vl.p.is_null() {
            return Err(NC_EINVAL);
        }
        let c_bytes_len = vl.len.checked_mul(elem_c).ok_or(NC_ENOMEM)?;
        check_slice_byte_len::<u8>(c_bytes_len)?;
        let le_bytes_len = vl.len.checked_mul(elem_le).ok_or(NC_ENOMEM)?;
        check_slice_byte_len::<u8>(le_bytes_len)?;
        // SAFETY: `vl.p` holds `c_bytes_len` readable bytes per `<netcdf.h>`.
        let src = unsafe { std::slice::from_raw_parts(vl.p.cast::<u8>(), c_bytes_len) };
        let mut dst = vec![0u8; le_bytes_len];
        for i in 0..vl.len {
            let (s_off, s_end) = checked_elem_range(i, elem_c).ok_or(NC_ENOMEM)?;
            let (d_off, d_end) = checked_elem_range(i, elem_le).ok_or(NC_ENOMEM)?;
            encode_c_udt_element_to_le(base, &src[s_off..s_end], &mut dst[d_off..d_end])?;
        }
        sequences.push(dst);
    }
    Ok(sequences)
}

/// Encode `total_elems` fixed-size C UDT elements at `op` into a packed little-endian buffer.
///
/// # Safety
///
/// `op` must point to `total_elems * c_udt_size(dtype)` readable bytes.
unsafe fn encode_udt_c_slice_to_le(
    dtype: &NcType,
    op: *const c_void,
    total_elems: usize,
) -> Result<(usize, Vec<u8>), c_int> {
    let elem_c = c_udt_size(dtype)?;
    let elem_le = dtype.size().map_err(|_| NC_EBADTYPE)?;
    let total_c = total_elems.checked_mul(elem_c).ok_or(NC_ENOMEM)?;
    let total_le = total_elems.checked_mul(elem_le).ok_or(NC_ENOMEM)?;
    check_slice_byte_len::<u8>(total_c)?;
    check_slice_byte_len::<u8>(total_le)?;
    // SAFETY: caller guarantees `op` holds `total_c` readable bytes.
    let src = unsafe { std::slice::from_raw_parts(op.cast::<u8>(), total_c) };
    let mut le_buf = vec![0u8; total_le];
    for i in 0..total_elems {
        let (s_off, s_end) = checked_elem_range(i, elem_c).ok_or(NC_ENOMEM)?;
        let (d_off, d_end) = checked_elem_range(i, elem_le).ok_or(NC_ENOMEM)?;
        encode_c_udt_element_to_le(dtype, &src[s_off..s_end], &mut le_buf[d_off..d_end])?;
    }
    Ok((elem_le, le_buf))
}

fn decode_nc_value_to_c_bytes(dtype: &NcType, val: &NcValue, dst: &mut [u8]) -> Result<(), c_int> {
    dst.fill(0);
    match (dtype, val) {
        (NcType::Byte, NcValue::Byte(v)) => {
            dst[0] = *v as u8;
            Ok(())
        }
        (NcType::Char, NcValue::Char(v)) | (NcType::UByte, NcValue::UByte(v)) => {
            dst[0] = *v;
            Ok(())
        }
        (NcType::Short, NcValue::Short(v)) => {
            dst[..2].copy_from_slice(&v.to_ne_bytes());
            Ok(())
        }
        (NcType::UShort, NcValue::UShort(v)) => {
            dst[..2].copy_from_slice(&v.to_ne_bytes());
            Ok(())
        }
        (NcType::Int, NcValue::Int(v)) => {
            dst[..4].copy_from_slice(&v.to_ne_bytes());
            Ok(())
        }
        (NcType::UInt, NcValue::UInt(v)) => {
            dst[..4].copy_from_slice(&v.to_ne_bytes());
            Ok(())
        }
        (NcType::Int64, NcValue::Int64(v)) => {
            dst[..8].copy_from_slice(&v.to_ne_bytes());
            Ok(())
        }
        (NcType::UInt64, NcValue::UInt64(v)) => {
            dst[..8].copy_from_slice(&v.to_ne_bytes());
            Ok(())
        }
        (NcType::Float, NcValue::Float(v)) => {
            dst[..4].copy_from_slice(&v.to_ne_bytes());
            Ok(())
        }
        (NcType::Double, NcValue::Double(v)) => {
            dst[..8].copy_from_slice(&v.to_ne_bytes());
            Ok(())
        }
        (NcType::String, NcValue::String(s)) => {
            let ptr = alloc_c_string(s.as_bytes())?;
            let bytes = (ptr as usize).to_ne_bytes();
            dst[..bytes.len()].copy_from_slice(&bytes);
            Ok(())
        }
        (NcType::Enum { .. }, NcValue::Enum(ev)) => {
            // SAFETY: `dst` has `base.size()` writable bytes.
            unsafe { write_enum_value_to_c(ev.value, dst.as_mut_ptr().cast::<c_void>()) }
        }
        (NcType::Opaque { size, .. }, NcValue::Opaque(bytes)) => {
            let n = (*size as usize).min(bytes.len()).min(dst.len());
            dst[..n].copy_from_slice(&bytes[..n]);
            Ok(())
        }
        (NcType::Array { base, .. }, NcValue::Array(arr)) => {
            let elem_c = c_udt_size(base)?;
            for (i, item) in arr.values.iter().enumerate() {
                let Some((off, end)) = checked_elem_range(i, elem_c) else {
                    free_c_udt_array_prefix(base, dst, elem_c, i);
                    return Err(NC_ENOMEM);
                };
                if end > dst.len() {
                    free_c_udt_array_prefix(base, dst, elem_c, i);
                    return Err(NC_EINVAL);
                }
                if let Err(err) = decode_nc_value_to_c_bytes(base, item, &mut dst[off..end]) {
                    free_c_udt_array_prefix(base, dst, elem_c, i);
                    return Err(err);
                }
            }
            Ok(())
        }
        (NcType::Compound { fields, .. }, NcValue::Compound(vals)) => {
            for (idx, field) in fields.iter().enumerate() {
                let Ok(off) = usize::try_from(field.offset) else {
                    free_c_udt_compound_prefix(&fields[..idx], dst);
                    return Err(NC_EINVAL);
                };
                let fc = match c_udt_size(&field.dtype) {
                    Ok(fc) => fc,
                    Err(err) => {
                        free_c_udt_compound_prefix(&fields[..idx], dst);
                        return Err(err);
                    }
                };
                let Some(end) = off.checked_add(fc) else {
                    free_c_udt_compound_prefix(&fields[..idx], dst);
                    return Err(NC_EINVAL);
                };
                if end > dst.len() {
                    free_c_udt_compound_prefix(&fields[..idx], dst);
                    return Err(NC_EINVAL);
                }
                let Some(fval) = vals
                    .iter()
                    .find(|v| v.name == field.name)
                    .or_else(|| vals.get(idx))
                else {
                    free_c_udt_compound_prefix(&fields[..idx], dst);
                    return Err(NC_EINVAL);
                };
                if let Err(err) =
                    decode_nc_value_to_c_bytes(&field.dtype, &fval.value, &mut dst[off..end])
                {
                    free_c_udt_compound_prefix(&fields[..idx], dst);
                    return Err(err);
                }
            }
            Ok(())
        }
        (NcType::VLen { base }, NcValue::VLen(elems)) => {
            let elem_c = c_udt_size(base)?;
            let byte_len = elems.len().checked_mul(elem_c).ok_or(NC_ENOMEM)?;
            check_slice_byte_len::<u8>(byte_len)?;
            let p = alloc_vlen_buf(byte_len)?;
            if byte_len > 0 {
                // SAFETY: `p` was just allocated with `byte_len` writable bytes.
                let buf = unsafe { std::slice::from_raw_parts_mut(p.cast::<u8>(), byte_len) };
                for (i, item) in elems.iter().enumerate() {
                    let Some((off, end)) = checked_elem_range(i, elem_c) else {
                        free_c_udt_array_prefix(base, buf, elem_c, i);
                        let mut tmp = nc_vlen_t {
                            len: elems.len(),
                            p,
                        };
                        free_one_vlen(&mut tmp);
                        return Err(NC_ENOMEM);
                    };
                    if let Err(err) = decode_nc_value_to_c_bytes(base, item, &mut buf[off..end]) {
                        free_c_udt_array_prefix(base, buf, elem_c, i);
                        let mut tmp = nc_vlen_t {
                            len: elems.len(),
                            p,
                        };
                        free_one_vlen(&mut tmp);
                        return Err(err);
                    }
                }
            }
            let vl = nc_vlen_t {
                len: elems.len(),
                p,
            };
            // SAFETY: `dst` is `size_of::<nc_vlen_t>()` bytes; `write_unaligned` handles arbitrary alignment.
            unsafe { ptr::write_unaligned(dst.as_mut_ptr().cast::<nc_vlen_t>(), vl) };
            Ok(())
        }
        _ => Err(NC_EBADTYPE),
    }
}

pub(crate) fn decode_c_bytes_to_nc_value(dtype: &NcType, src: &[u8]) -> Result<NcValue, c_int> {
    macro_rules! read_prim {
        ($t:ty, $n:expr, $var:ident) => {{
            if src.len() < $n {
                return Err(NC_EINVAL);
            }
            let mut arr = [0u8; $n];
            arr.copy_from_slice(&src[..$n]);
            Ok(NcValue::$var(<$t>::from_ne_bytes(arr)))
        }};
    }
    match dtype {
        NcType::Byte => read_prim!(i8, 1, Byte),
        NcType::Char => read_prim!(u8, 1, Char),
        NcType::UByte => read_prim!(u8, 1, UByte),
        NcType::Short => read_prim!(i16, 2, Short),
        NcType::UShort => read_prim!(u16, 2, UShort),
        NcType::Int => read_prim!(i32, 4, Int),
        NcType::UInt => read_prim!(u32, 4, UInt),
        NcType::Int64 => read_prim!(i64, 8, Int64),
        NcType::UInt64 => read_prim!(u64, 8, UInt64),
        NcType::Float => read_prim!(f32, 4, Float),
        NcType::Double => read_prim!(f64, 8, Double),
        NcType::Opaque { size, .. } => {
            let n = *size as usize;
            if src.len() < n {
                return Err(NC_EINVAL);
            }
            Ok(NcValue::Opaque(src[..n].to_vec()))
        }
        NcType::Enum { base, members } => {
            // SAFETY: `src` is checked for `base.size()` inside `read_enum_value_from_c`? Check length here first.
            let bsize = base.size().map_err(|_| NC_EBADTYPE)?;
            if src.len() < bsize {
                return Err(NC_EINVAL);
            }
            // SAFETY: `src` has at least `bsize` readable bytes.
            let iv = unsafe { read_enum_value_from_c(base, src.as_ptr().cast::<c_void>())? };
            let mname = members
                .iter()
                .find(|m| m.value == iv)
                .map(|m| m.name.clone());
            Ok(NcValue::Enum(NcEnumValue {
                value: iv,
                member: mname,
            }))
        }
        NcType::Array { base, dims } => {
            let elem_c = c_udt_size(base)?;
            let count = dims.iter().try_fold(1usize, |acc, &d| {
                let du = usize::try_from(d).map_err(|_| NC_ENOMEM)?;
                acc.checked_mul(du).ok_or(NC_ENOMEM)
            })?;
            let total_c = count.checked_mul(elem_c).ok_or(NC_ENOMEM)?;
            if src.len() < total_c {
                return Err(NC_EINVAL);
            }
            let mut values = Vec::with_capacity(count);
            for i in 0..count {
                let (off, end) = checked_elem_range(i, elem_c).ok_or(NC_ENOMEM)?;
                let slice = src.get(off..end).ok_or(NC_EINVAL)?;
                values.push(decode_c_bytes_to_nc_value(base, slice)?);
            }
            Ok(NcValue::Array(netcdf_core::NcArrayValue {
                dims: dims.clone(),
                values,
            }))
        }
        NcType::Compound { fields, .. } => {
            let mut out = Vec::with_capacity(fields.len());
            for field in fields {
                let off = usize::try_from(field.offset).map_err(|_| NC_EINVAL)?;
                let fc = c_udt_size(&field.dtype)?;
                let end = off.checked_add(fc).ok_or(NC_EINVAL)?;
                let slice = src.get(off..end).ok_or(NC_EINVAL)?;
                out.push(NcCompoundValueField {
                    name: field.name.clone(),
                    value: decode_c_bytes_to_nc_value(&field.dtype, slice)?,
                });
            }
            Ok(NcValue::Compound(out))
        }
        _ => Err(NC_EBADTYPE),
    }
}

/// Write a UDT `_FillValue` (explicit attribute or zeroed default) into `fill_valuep`.
///
/// # Safety
///
/// `fill_valuep` must point to aligned writable storage for one element of `dtype`.
pub(crate) unsafe fn write_udt_fill_to_c(
    dtype: &NcType,
    attr: Option<&NcAttrValue>,
    fill_valuep: *mut c_void,
) -> Result<(), c_int> {
    let c_size = c_udt_size(dtype)?;
    check_slice_byte_len::<u8>(c_size)?;
    if fill_valuep.is_null() {
        return Err(NC_EINVAL);
    }
    // SAFETY: caller guarantees `fill_valuep` holds `c_size` writable bytes.
    let dst = unsafe { std::slice::from_raw_parts_mut(fill_valuep.cast::<u8>(), c_size) };
    if let Some(NcAttrValue::UserDefined { values, .. }) = attr {
        if let Some(first) = values.first() {
            return decode_nc_value_to_c_bytes(dtype, first, dst);
        }
    }
    dst.fill(0);
    Ok(())
}

unsafe fn put_var_generic_impl(
    ncid: c_int,
    varid: c_int,
    sel_mode: WriteSel,
    op: *const c_void,
) -> c_int {
    ffi_guard(|| {
        let (handle, _, gid) = lookup_writable_handle(ncid)?;
        let dtype = match handle {
            WritableHandle::Write(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                let slot = require_var_slot(&guard, gid, varid)?;
                guard.vars[slot].dtype.clone()
            }
            WritableHandle::EditClassic(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                guard.find_var(varid)?.dtype.clone()
            }
            #[cfg(feature = "netcdf4")]
            WritableHandle::EditNc4(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                if guard.in_define_mode {
                    return Err(crate::constants::NC_EINDEFINE);
                }
                let slot = guard.var_slot(gid, varid)?;
                guard.vars[slot].dtype.clone()
            }
        };

        // SAFETY: atomic types delegate to the existing typed writers.
        unsafe {
            match &dtype {
                NcType::Byte => {
                    return Ok(put_var_numeric::<i8>(
                        ncid,
                        varid,
                        NC_BYTE,
                        sel_mode,
                        op.cast(),
                    ))
                }
                NcType::UByte => {
                    return Ok(put_var_numeric::<u8>(
                        ncid,
                        varid,
                        NC_UBYTE,
                        sel_mode,
                        op.cast(),
                    ))
                }
                NcType::Short => {
                    return Ok(put_var_numeric::<i16>(
                        ncid,
                        varid,
                        NC_SHORT,
                        sel_mode,
                        op.cast(),
                    ))
                }
                NcType::UShort => {
                    return Ok(put_var_numeric::<u16>(
                        ncid,
                        varid,
                        NC_USHORT,
                        sel_mode,
                        op.cast(),
                    ))
                }
                NcType::Int => {
                    return Ok(put_var_numeric::<i32>(
                        ncid,
                        varid,
                        NC_INT,
                        sel_mode,
                        op.cast(),
                    ))
                }
                NcType::UInt => {
                    return Ok(put_var_numeric::<u32>(
                        ncid,
                        varid,
                        NC_UINT,
                        sel_mode,
                        op.cast(),
                    ))
                }
                NcType::Int64 => {
                    return Ok(put_var_numeric::<i64>(
                        ncid,
                        varid,
                        NC_INT64,
                        sel_mode,
                        op.cast(),
                    ))
                }
                NcType::UInt64 => {
                    return Ok(put_var_numeric::<u64>(
                        ncid,
                        varid,
                        NC_UINT64,
                        sel_mode,
                        op.cast(),
                    ))
                }
                NcType::Float => {
                    return Ok(put_var_numeric::<f32>(
                        ncid,
                        varid,
                        NC_FLOAT,
                        sel_mode,
                        op.cast(),
                    ))
                }
                NcType::Double => {
                    return Ok(put_var_numeric::<f64>(
                        ncid,
                        varid,
                        NC_DOUBLE,
                        sel_mode,
                        op.cast(),
                    ))
                }
                NcType::Char => return Ok(put_var_text(ncid, varid, sel_mode, op.cast())),
                NcType::String => return Ok(put_var_string(ncid, varid, sel_mode, op.cast())),
                _ => {}
            }
        }

        let (handle, _, gid) = lookup_writable_handle(ncid)?;
        match handle {
            WritableHandle::Write(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                check_data_mode(&guard)?;
                let slot = require_var_slot(&guard, gid, varid)?;
                let var_dtype = guard.vars[slot].dtype.clone();
                // SAFETY: forwarded from enclosing `extern "C"` entrypoint.
                let sel = unsafe { resolve_write_sel(&guard, slot, sel_mode)? };
                if sel.total_elems == 0 {
                    return Ok(NC_NOERR);
                }
                if op.is_null() {
                    return Err(NC_EINVAL);
                }
                let builder_id = guard.vars[slot].builder_id;
                match &var_dtype {
                    NcType::VLen { base } => {
                        // SAFETY: caller guarantees `op` holds `sel.total_elems` `nc_vlen_t` items.
                        let sequences =
                            unsafe { encode_vlen_c_to_le_sequences(base, op, sel.total_elems)? };
                        match &sel.slice {
                            None => guard
                                .builder
                                .write_vlen_variable_bytes(builder_id, &sequences),
                            Some(slice_info) => guard.builder.write_vlen_variable_slice_bytes(
                                builder_id, slice_info, &sequences,
                            ),
                        }
                        .map_err(|e| map_writer_error(&e))?;
                    }
                    _ => {
                        // SAFETY: caller guarantees `op` holds `sel.total_elems` elements of `var_dtype`.
                        let (_, le_buf) =
                            unsafe { encode_udt_c_slice_to_le(&var_dtype, op, sel.total_elems)? };
                        match &sel.slice {
                            None => guard
                                .builder
                                .write_user_defined_variable_bytes(builder_id, &le_buf),
                            Some(slice_info) => {
                                guard.builder.write_user_defined_variable_slice_bytes(
                                    builder_id, slice_info, &le_buf,
                                )
                            }
                        }
                        .map_err(|e| map_writer_error(&e))?;
                    }
                }
                guard.grow_unlimited_dims(slot, &sel.extents);
                Ok(NC_NOERR)
            }
            WritableHandle::EditClassic(_) => Err(NC_ENOTNC4),
            #[cfg(feature = "netcdf4")]
            WritableHandle::EditNc4(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                if guard.in_define_mode {
                    return Err(crate::constants::NC_EINDEFINE);
                }
                let (var_dtype, var_path, shape, unlim) = guard.var_meta_and_shape(gid, varid)?;
                // SAFETY: forwarded from enclosing `extern "C"` entrypoint.
                let Some(sel) = (unsafe {
                    prepare_edit_write_slice(&shape, &unlim, sel_mode, op.cast::<u8>())?
                }) else {
                    return Ok(NC_NOERR);
                };
                match &var_dtype {
                    NcType::VLen { base } => {
                        // SAFETY: caller guarantees `op` holds `sel.total_elems` `nc_vlen_t` items.
                        let sequences =
                            unsafe { encode_vlen_c_to_le_sequences(base, op, sel.total_elems)? };
                        let app = guard.appender_mut()?;
                        dispatch_edit_strided_write(&sel, &shape, 1, |org, shp, range| {
                            app.write_vlen_region(
                                &var_path,
                                var_dtype.clone(),
                                org,
                                shp,
                                &sequences[range],
                            )
                            .map_err(|e| map_writer_error(&e))
                        })?;
                    }
                    _ => {
                        // SAFETY: caller guarantees `op` holds `sel.total_elems` elements of `var_dtype`.
                        let (elem_le, le_buf) =
                            unsafe { encode_udt_c_slice_to_le(&var_dtype, op, sel.total_elems)? };
                        let app = guard.appender_mut()?;
                        dispatch_edit_strided_write(&sel, &shape, elem_le, |org, shp, range| {
                            app.write_region_bytes(
                                &var_path,
                                var_dtype.clone(),
                                org,
                                shp,
                                &le_buf[range],
                            )
                            .map_err(|e| map_writer_error(&e))
                        })?;
                    }
                }
                guard.grow_unlimited_dims(gid, varid, &sel.extents)?;
                Ok(NC_NOERR)
            }
        }
    })
}

unsafe fn get_var_generic_impl(
    ncid: c_int,
    varid: c_int,
    sel_mode: ReadSel,
    ip: *mut c_void,
) -> c_int {
    ffi_guard(|| {
        let (target, gid) = lookup_read_target(ncid)?;
        let dtype = match target {
            ReadTarget::OpenFile(open_file) => {
                let (var, _) = open_file.variable_meta(gid, varid)?;
                var.dtype.clone()
            }
            ReadTarget::ClassicEdit(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                guard.find_var(varid)?.dtype.clone()
            }
        };

        // SAFETY: atomic types delegate to the existing typed readers.
        unsafe {
            match &dtype {
                NcType::Byte => {
                    return Ok(read_var_numeric::<i8>(
                        ncid,
                        varid,
                        NC_BYTE,
                        sel_mode,
                        ip.cast(),
                    ))
                }
                NcType::UByte => {
                    return Ok(read_var_numeric::<u8>(
                        ncid,
                        varid,
                        NC_UBYTE,
                        sel_mode,
                        ip.cast(),
                    ))
                }
                NcType::Short => {
                    return Ok(read_var_numeric::<i16>(
                        ncid,
                        varid,
                        NC_SHORT,
                        sel_mode,
                        ip.cast(),
                    ))
                }
                NcType::UShort => {
                    return Ok(read_var_numeric::<u16>(
                        ncid,
                        varid,
                        NC_USHORT,
                        sel_mode,
                        ip.cast(),
                    ))
                }
                NcType::Int => {
                    return Ok(read_var_numeric::<i32>(
                        ncid,
                        varid,
                        NC_INT,
                        sel_mode,
                        ip.cast(),
                    ))
                }
                NcType::UInt => {
                    return Ok(read_var_numeric::<u32>(
                        ncid,
                        varid,
                        NC_UINT,
                        sel_mode,
                        ip.cast(),
                    ))
                }
                NcType::Int64 => {
                    return Ok(read_var_numeric::<i64>(
                        ncid,
                        varid,
                        NC_INT64,
                        sel_mode,
                        ip.cast(),
                    ))
                }
                NcType::UInt64 => {
                    return Ok(read_var_numeric::<u64>(
                        ncid,
                        varid,
                        NC_UINT64,
                        sel_mode,
                        ip.cast(),
                    ))
                }
                NcType::Float => {
                    return Ok(read_var_numeric::<f32>(
                        ncid,
                        varid,
                        NC_FLOAT,
                        sel_mode,
                        ip.cast(),
                    ))
                }
                NcType::Double => {
                    return Ok(read_var_numeric::<f64>(
                        ncid,
                        varid,
                        NC_DOUBLE,
                        sel_mode,
                        ip.cast(),
                    ))
                }
                NcType::Char => return Ok(read_var_text(ncid, varid, sel_mode, ip.cast())),
                NcType::String => return Ok(read_var_string(ncid, varid, sel_mode, ip.cast())),
                _ => {}
            }
        }

        #[cfg(not(feature = "netcdf4"))]
        {
            let _ = sel_mode;
            let _ = ip;
            Err(NC_ENOTNC4)
        }
        #[cfg(feature = "netcdf4")]
        {
            let (target, gid) = lookup_read_target(ncid)?;
            let open_file = match target {
                ReadTarget::OpenFile(f) => f,
                ReadTarget::ClassicEdit(_) => return Err(NC_ENOTNC4),
            };
            let (var, path) = open_file.variable_meta(gid, varid)?;
            let shape = var.shape();
            // SAFETY: forwarded from enclosing `extern "C"` entrypoint.
            let sel = unsafe { resolve_read_sel(&shape, sel_mode)? };
            if sel.total_elems == 0 {
                return Ok(NC_NOERR);
            }
            if ip.is_null() {
                return Err(NC_EINVAL);
            }
            let elem_c = c_udt_size(&var.dtype)?;
            let total_c = sel.total_elems.checked_mul(elem_c).ok_or(NC_ENOMEM)?;
            if total_c > isize::MAX as usize {
                return Err(NC_ENOMEM);
            }
            let arr = match &sel.slice {
                None => open_file.file.read_variable_user_defined(&path),
                Some(slice_info) => open_file
                    .file
                    .read_variable_user_defined_slice(&path, slice_info),
            }
            .map_err(|e| map_reader_error(&e))?;
            if arr.len() != sel.total_elems {
                return Err(NC_EINVAL);
            }
            // SAFETY: caller guarantees `ip` holds `total_c` writable bytes.
            let dst = unsafe { std::slice::from_raw_parts_mut(ip.cast::<u8>(), total_c) };
            decode_nc_values_to_c_buf(&var.dtype, arr.iter(), dst)?;
            Ok(NC_NOERR)
        }
    })
}

/// Write an entire variable of any atomic or user-defined type.
///
/// # Safety
///
/// `op` must point to readable storage sized for the variable's total elements.
#[no_mangle]
pub unsafe extern "C" fn nc_put_var(ncid: c_int, varid: c_int, op: *const c_void) -> c_int {
    // SAFETY: delegated to `put_var_generic_impl`.
    unsafe { put_var_generic_impl(ncid, varid, WriteSel::Full, op) }
}

/// Write a single element of any atomic or user-defined type.
///
/// # Safety
///
/// When rank > 0, `indexp` must hold `ndims` entries; `op` must point to one element.
#[no_mangle]
pub unsafe extern "C" fn nc_put_var1(
    ncid: c_int,
    varid: c_int,
    indexp: *const usize,
    op: *const c_void,
) -> c_int {
    // SAFETY: delegated to `put_var_generic_impl`.
    unsafe { put_var_generic_impl(ncid, varid, WriteSel::Index { indexp }, op) }
}

/// Write a contiguous hyperslab of any atomic or user-defined type.
///
/// # Safety
///
/// `startp`, `countp`, and `op` must satisfy `<netcdf.h>` size guarantees.
#[no_mangle]
pub unsafe extern "C" fn nc_put_vara(
    ncid: c_int,
    varid: c_int,
    startp: *const usize,
    countp: *const usize,
    op: *const c_void,
) -> c_int {
    // SAFETY: delegated to `put_var_generic_impl`.
    unsafe {
        put_var_generic_impl(
            ncid,
            varid,
            WriteSel::Slice {
                startp,
                countp,
                stridep: ptr::null(),
            },
            op,
        )
    }
}

/// Write a strided hyperslab of any atomic or user-defined type.
///
/// # Safety
///
/// `startp`, `countp`, optional `stridep`, and `op` must satisfy `<netcdf.h>` size guarantees.
#[no_mangle]
pub unsafe extern "C" fn nc_put_vars(
    ncid: c_int,
    varid: c_int,
    startp: *const usize,
    countp: *const usize,
    stridep: *const isize,
    op: *const c_void,
) -> c_int {
    // SAFETY: delegated to `put_var_generic_impl`.
    unsafe {
        put_var_generic_impl(
            ncid,
            varid,
            WriteSel::Slice {
                startp,
                countp,
                stridep,
            },
            op,
        )
    }
}

/// Read an entire variable of any atomic or user-defined type.
///
/// # Safety
///
/// `ip` must point to writable storage sized for the variable's total elements.
#[no_mangle]
pub unsafe extern "C" fn nc_get_var(ncid: c_int, varid: c_int, ip: *mut c_void) -> c_int {
    // SAFETY: delegated to `get_var_generic_impl`.
    unsafe { get_var_generic_impl(ncid, varid, ReadSel::Full, ip) }
}

/// Read a single element of any atomic or user-defined type.
///
/// # Safety
///
/// When rank > 0, `indexp` must hold `ndims` entries; `ip` must point to one element.
#[no_mangle]
pub unsafe extern "C" fn nc_get_var1(
    ncid: c_int,
    varid: c_int,
    indexp: *const usize,
    ip: *mut c_void,
) -> c_int {
    // SAFETY: delegated to `get_var_generic_impl`.
    unsafe { get_var_generic_impl(ncid, varid, ReadSel::Index { indexp }, ip) }
}

/// Read a contiguous hyperslab of any atomic or user-defined type.
///
/// # Safety
///
/// `startp`, `countp`, and `ip` must satisfy `<netcdf.h>` size guarantees.
#[no_mangle]
pub unsafe extern "C" fn nc_get_vara(
    ncid: c_int,
    varid: c_int,
    startp: *const usize,
    countp: *const usize,
    ip: *mut c_void,
) -> c_int {
    // SAFETY: delegated to `get_var_generic_impl`.
    unsafe {
        get_var_generic_impl(
            ncid,
            varid,
            ReadSel::Slice {
                startp,
                countp,
                stridep: ptr::null(),
            },
            ip,
        )
    }
}

/// Read a strided hyperslab of any atomic or user-defined type.
///
/// # Safety
///
/// `startp`, `countp`, optional `stridep`, and `ip` must satisfy `<netcdf.h>` size guarantees.
#[no_mangle]
pub unsafe extern "C" fn nc_get_vars(
    ncid: c_int,
    varid: c_int,
    startp: *const usize,
    countp: *const usize,
    stridep: *const isize,
    ip: *mut c_void,
) -> c_int {
    // SAFETY: delegated to `get_var_generic_impl`.
    unsafe {
        get_var_generic_impl(
            ncid,
            varid,
            ReadSel::Slice {
                startp,
                countp,
                stridep,
            },
            ip,
        )
    }
}

/// Write an attribute of any atomic or user-defined type.
///
/// # Safety
///
/// `name` must be NUL-terminated; when `len > 0`, `op` must hold `len` elements of `xtype`.
#[no_mangle]
pub unsafe extern "C" fn nc_put_att(
    ncid: c_int,
    varid: c_int,
    name: *const c_char,
    xtype: c_int,
    len: usize,
    op: *const c_void,
) -> c_int {
    if xtype < NC_FIRSTUSERTYPEID {
        // SAFETY: forwarded to typed atomic attribute writers.
        unsafe {
            return match xtype {
                NC_BYTE => crate::write::nc_put_att_schar(ncid, varid, name, xtype, len, op.cast()),
                NC_UBYTE => {
                    crate::write::nc_put_att_uchar(ncid, varid, name, xtype, len, op.cast())
                }
                NC_SHORT => {
                    crate::write::nc_put_att_short(ncid, varid, name, xtype, len, op.cast())
                }
                NC_USHORT => {
                    crate::write::nc_put_att_ushort(ncid, varid, name, xtype, len, op.cast())
                }
                NC_INT => crate::write::nc_put_att_int(ncid, varid, name, xtype, len, op.cast()),
                NC_UINT => crate::write::nc_put_att_uint(ncid, varid, name, xtype, len, op.cast()),
                NC_INT64 => {
                    crate::write::nc_put_att_longlong(ncid, varid, name, xtype, len, op.cast())
                }
                NC_UINT64 => {
                    crate::write::nc_put_att_ulonglong(ncid, varid, name, xtype, len, op.cast())
                }
                NC_FLOAT => {
                    crate::write::nc_put_att_float(ncid, varid, name, xtype, len, op.cast())
                }
                NC_DOUBLE => {
                    crate::write::nc_put_att_double(ncid, varid, name, xtype, len, op.cast())
                }
                NC_CHAR => crate::write::nc_put_att_text(ncid, varid, name, len, op.cast()),
                NC_STRING => crate::write::nc_put_att_string(ncid, varid, name, len, op.cast()),
                _ => NC_EBADTYPE,
            };
        }
    }
    ffi_guard(|| {
        let (handle, _, gid) = lookup_writable_handle(ncid)?;
        match handle {
            WritableHandle::Write(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                check_define_mode(&guard)?;
                if !guard.is_netcdf4() {
                    return Err(NC_ENOTNC4);
                }
                // SAFETY: validated non-NULL inside `read_object_name_for_format`.
                let att_name = unsafe { read_object_name_for_format(name, true)? };
                let (dtype, _) = resolve_type_for_write_session(&guard, xtype)?;
                let elem_c = c_udt_size(&dtype)?;
                let total_c = len.checked_mul(elem_c).ok_or(NC_ENOMEM)?;
                if len > 0 && op.is_null() {
                    return Err(NC_EINVAL);
                }
                if total_c > isize::MAX as usize {
                    return Err(NC_ENOMEM);
                }
                let src: &[u8] = if len == 0 {
                    &[]
                } else {
                    // SAFETY: caller guarantees `op` holds `total_c` readable bytes.
                    unsafe { std::slice::from_raw_parts(op.cast::<u8>(), total_c) }
                };
                let mut values = Vec::with_capacity(len);
                for i in 0..len {
                    let (off, end) = checked_elem_range(i, elem_c).ok_or(NC_ENOMEM)?;
                    values.push(decode_c_bytes_to_nc_value(&dtype, &src[off..end])?);
                }
                let attr_val = NcAttrValue::UserDefined {
                    dtype: dtype.clone(),
                    values,
                };
                if att_name == "_FillValue" && varid != NC_GLOBAL {
                    let slot = guard.var_slot(gid, varid)?;
                    if guard.vars[slot].has_written_data {
                        return Err(NC_EINVAL);
                    }
                    if guard.vars[slot].dtype != dtype {
                        return Err(NC_EBADTYPE);
                    }
                    if len != 1 {
                        return Err(NC_EINVAL);
                    }
                    let builder_id = guard.vars[slot].builder_id;
                    #[cfg(feature = "netcdf4")]
                    {
                        guard
                            .builder
                            .set_variable_attribute(builder_id, "_FillValue", attr_val.clone())
                            .map_err(|e| map_writer_error(&e))?;
                    }
                    #[cfg(not(feature = "netcdf4"))]
                    {
                        let _ = builder_id;
                    }
                    guard.record_synced_fill_attr(slot, attr_val);
                    return Ok(NC_NOERR);
                }
                guard.upsert_attr(gid, varid, att_name.to_owned(), attr_val, false)?;
                Ok(NC_NOERR)
            }
            WritableHandle::EditClassic(_) => Err(NC_ENOTNC4),
            #[cfg(feature = "netcdf4")]
            WritableHandle::EditNc4(_) => Err(NC_EPERM),
        }
    })
}

/// Read an attribute of any atomic or user-defined type.
///
/// # Safety
///
/// `name` must be NUL-terminated; `ip` must hold enough writable storage for the attribute's native values.
#[no_mangle]
pub unsafe extern "C" fn nc_get_att(
    ncid: c_int,
    varid: c_int,
    name: *const c_char,
    ip: *mut c_void,
) -> c_int {
    let mut xtype: c_int = 0;
    let mut len: usize = 0;
    // SAFETY: `name` is forwarded; `xtype` and `len` are local stack variables.
    let status = unsafe { nc_inq_att(ncid, varid, name, &mut xtype, &mut len) };
    if status != NC_NOERR {
        return status;
    }
    if xtype < NC_FIRSTUSERTYPEID {
        // SAFETY: forwarded to typed atomic attribute readers.
        unsafe {
            return match xtype {
                NC_BYTE => nc_get_att_schar(ncid, varid, name, ip.cast()),
                NC_UBYTE => nc_get_att_uchar(ncid, varid, name, ip.cast()),
                NC_SHORT => nc_get_att_short(ncid, varid, name, ip.cast()),
                NC_USHORT => nc_get_att_ushort(ncid, varid, name, ip.cast()),
                NC_INT => nc_get_att_int(ncid, varid, name, ip.cast()),
                NC_UINT => nc_get_att_uint(ncid, varid, name, ip.cast()),
                NC_INT64 => nc_get_att_longlong(ncid, varid, name, ip.cast()),
                NC_UINT64 => nc_get_att_ulonglong(ncid, varid, name, ip.cast()),
                NC_FLOAT => nc_get_att_float(ncid, varid, name, ip.cast()),
                NC_DOUBLE => nc_get_att_double(ncid, varid, name, ip.cast()),
                NC_CHAR => nc_get_att_text(ncid, varid, name, ip.cast()),
                NC_STRING => nc_get_att_string(ncid, varid, name, ip.cast()),
                _ => NC_EBADTYPE,
            };
        }
    }
    ffi_guard(|| {
        if len == 0 {
            return Ok(NC_NOERR);
        }
        if ip.is_null() {
            return Err(NC_EINVAL);
        }
        let (target, gid) = lookup_read_target(ncid)?;
        // SAFETY: validated non-NULL inside `read_c_str`.
        let att_name = unsafe { read_c_str(name)? };
        let open_file = match target {
            ReadTarget::OpenFile(f) => f,
            ReadTarget::ClassicEdit(_) => return Err(NC_ENOTNC4),
        };
        let (_, attr) = open_file.find_attr_by_name(gid, varid, att_name)?;
        let NcAttrValue::UserDefined { dtype, values } = &attr.value else {
            return Err(NC_EBADTYPE);
        };
        let elem_c = c_udt_size(dtype)?;
        let total_c = values.len().checked_mul(elem_c).ok_or(NC_ENOMEM)?;
        if total_c > isize::MAX as usize {
            return Err(NC_ENOMEM);
        }
        // SAFETY: caller guarantees `ip` holds `total_c` writable bytes.
        let dst = unsafe { std::slice::from_raw_parts_mut(ip.cast::<u8>(), total_c) };
        decode_nc_values_to_c_buf(dtype, values, dst)?;
        Ok(NC_NOERR)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::NC_EBADID;
    #[cfg(feature = "netcdf4")]
    use crate::constants::{NC_CLOBBER, NC_EINDEFINE, NC_NETCDF4, NC_WRITE};
    #[cfg(feature = "netcdf4")]
    use crate::{
        nc_close, nc_create, nc_def_dim, nc_def_var, nc_def_vlen, nc_enddef, nc_inq_dimid, nc_open,
        nc_redef,
    };

    #[cfg(feature = "netcdf4")]
    fn unique_temp_nc_path(label: &str) -> std::path::PathBuf {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "netcdf_c_abi_udt_unit_{label}_{}_{id}.nc",
            std::process::id()
        ))
    }

    #[test]
    fn c_udt_size_and_fill_reject_above_isize_max() {
        let oversized_array = NcType::Array {
            base: Box::new(NcType::Double),
            dims: vec![(isize::MAX as u64 / 8) + 1],
        };
        assert_eq!(c_udt_size(&oversized_array), Err(NC_ENOMEM));

        let mut dummy = [0u8; 8];
        // SAFETY: `c_udt_size` returns `Err(NC_ENOMEM)` before dereferencing `fill_valuep`.
        let fill_err = unsafe {
            write_udt_fill_to_c(&oversized_array, None, dummy.as_mut_ptr().cast::<c_void>())
        };
        assert_eq!(fill_err, Err(NC_ENOMEM));

        // SAFETY: passing NULL `fill_valuep` is explicitly rejected with `NC_EINVAL`.
        let null_err = unsafe { write_udt_fill_to_c(&NcType::Int, None, ptr::null_mut()) };
        assert_eq!(null_err, Err(NC_EINVAL));
    }

    #[test]
    fn encode_vlen_c_to_le_sequences_rejects_above_isize_max() {
        let mut sentinel = 1u8;
        let vl = nc_vlen_t {
            len: (isize::MAX as usize) + 1,
            p: (&mut sentinel as *mut u8).cast::<c_void>(),
        };
        // SAFETY: `vl` points to a single valid `nc_vlen_t` on the stack; `encode_vlen_c_to_le_sequences`
        // must reject `c_bytes_len > isize::MAX as usize` with `NC_ENOMEM` before reading `vl.p`.
        let res = unsafe {
            encode_vlen_c_to_le_sequences(
                &NcType::UByte,
                (&vl as *const nc_vlen_t).cast::<c_void>(),
                1,
            )
        };
        assert_eq!(res, Err(NC_ENOMEM));
    }

    #[test]
    fn udt_encode_decode_checked_offsets_reject_overflow_and_short_buffers() {
        let huge_array_field = NcType::Array {
            base: Box::new(NcType::UByte),
            dims: vec![isize::MAX as u64],
        };
        let overflow_compound = NcType::Compound {
            size: 16,
            fields: vec![NcCompoundField {
                name: "big".to_string(),
                dtype: huge_array_field,
                offset: u64::from(u32::MAX),
            }],
        };
        let wrap_compound = NcType::Compound {
            size: 16,
            fields: vec![NcCompoundField {
                name: "wrap".to_string(),
                dtype: NcType::Int,
                offset: u64::MAX - 1,
            }],
        };
        let buf = [0u8; 16];
        let mut dst = [0u8; 16];
        assert_eq!(
            encode_c_udt_element_to_le(&overflow_compound, &buf, &mut dst),
            Err(NC_EINVAL)
        );
        assert_eq!(
            decode_c_bytes_to_nc_value(&overflow_compound, &buf),
            Err(NC_EINVAL)
        );
        assert_eq!(
            encode_c_udt_element_to_le(&wrap_compound, &buf, &mut dst),
            Err(NC_EINVAL)
        );
        assert_eq!(
            decode_c_bytes_to_nc_value(&wrap_compound, &buf),
            Err(NC_EINVAL)
        );
        let dummy_val = NcValue::Compound(vec![NcCompoundValueField {
            name: "big".to_string(),
            value: NcValue::Array(netcdf_core::NcArrayValue {
                dims: vec![0],
                values: Vec::new(),
            }),
        }]);
        assert_eq!(
            decode_nc_value_to_c_bytes(&overflow_compound, &dummy_val, &mut dst),
            Err(NC_EINVAL)
        );
        let wrap_val = NcValue::Compound(vec![NcCompoundValueField {
            name: "wrap".to_string(),
            value: NcValue::Int(1),
        }]);
        assert_eq!(
            decode_nc_value_to_c_bytes(&wrap_compound, &wrap_val, &mut dst),
            Err(NC_EINVAL)
        );

        // Short buffers for fixed-size Array must return Err(NC_EINVAL) without panicking.
        let arr_dt = NcType::Array {
            base: Box::new(NcType::Int),
            dims: vec![4],
        };
        let short = [0u8; 8];
        let mut short_dst = [0u8; 8];
        assert_eq!(
            encode_c_udt_element_to_le(&arr_dt, &short, &mut short_dst),
            Err(NC_EINVAL)
        );
        assert_eq!(decode_c_bytes_to_nc_value(&arr_dt, &short), Err(NC_EINVAL));
        let arr_val = NcValue::Array(netcdf_core::NcArrayValue {
            dims: vec![4],
            values: vec![
                NcValue::Int(1),
                NcValue::Int(2),
                NcValue::Int(3),
                NcValue::Int(4),
            ],
        });
        assert_eq!(
            decode_nc_value_to_c_bytes(&arr_dt, &arr_val, &mut short_dst),
            Err(NC_EINVAL)
        );
    }

    #[cfg(feature = "netcdf4")]
    #[test]
    fn edit_nc4_put_var_generic_pending_var_in_define_mode_returns_ein_define() {
        let path = unique_temp_nc_path("edit_nc4_ein_define");
        let cpath = std::ffi::CString::new(path.to_str().unwrap()).unwrap();
        let mut ncid = -1;
        let mut dimid = -1;
        let mut init_var = -1;
        let mut vlen_tid = -1;
        let mut vlen_var = -1;

        // SAFETY: all pointers reference live stack variables and NUL-terminated strings.
        unsafe {
            assert_eq!(
                nc_create(cpath.as_ptr(), NC_CLOBBER | NC_NETCDF4, &mut ncid),
                NC_NOERR
            );
            assert_eq!(nc_def_dim(ncid, c"x".as_ptr(), 2, &mut dimid), NC_NOERR);
            assert_eq!(
                nc_def_var(ncid, c"init".as_ptr(), NC_INT, 1, &dimid, &mut init_var),
                NC_NOERR
            );
            assert_eq!(
                nc_def_vlen(ncid, c"u8_vlen".as_ptr(), NC_UBYTE, &mut vlen_tid),
                NC_NOERR
            );
            assert_eq!(
                nc_def_var(
                    ncid,
                    c"vl".as_ptr(),
                    vlen_tid,
                    0,
                    ptr::null(),
                    &mut vlen_var
                ),
                NC_NOERR
            );
            assert_eq!(nc_enddef(ncid), NC_NOERR);

            // Oversized vlen sequence via nc_put_var must return NC_ENOMEM without reading `.p`.
            let mut dummy_byte = 1u8;
            let bad_vl = nc_vlen_t {
                len: (isize::MAX as usize) + 1,
                p: (&mut dummy_byte as *mut u8).cast::<c_void>(),
            };
            assert_eq!(
                nc_put_var(
                    ncid,
                    vlen_var,
                    (&bad_vl as *const nc_vlen_t).cast::<c_void>()
                ),
                NC_ENOMEM
            );

            let mut ok_byte = 42u8;
            let ok_vl = nc_vlen_t {
                len: 1,
                p: (&mut ok_byte as *mut u8).cast::<c_void>(),
            };
            assert_eq!(
                nc_put_var(
                    ncid,
                    vlen_var,
                    (&ok_vl as *const nc_vlen_t).cast::<c_void>()
                ),
                NC_NOERR
            );

            let init_vals = [10i32, 20i32];
            assert_eq!(
                nc_put_var(ncid, init_var, init_vals.as_ptr().cast::<c_void>()),
                NC_NOERR
            );
            assert_eq!(nc_close(ncid), NC_NOERR);

            // Reopen with NC_WRITE (EditNc4), enter define mode, define pending vars, and check nc_put_var.
            let mut encid = -1;
            assert_eq!(nc_open(cpath.as_ptr(), NC_WRITE, &mut encid), NC_NOERR);
            assert_eq!(nc_redef(encid), NC_NOERR);
            let mut edim = -1;
            assert_eq!(nc_inq_dimid(encid, c"x".as_ptr(), &mut edim), NC_NOERR);
            let mut pending_var = -1;
            assert_eq!(
                nc_def_var(
                    encid,
                    c"pending_i32".as_ptr(),
                    NC_INT,
                    1,
                    &edim,
                    &mut pending_var
                ),
                NC_NOERR
            );
            let vals = [1i32, 2i32];
            assert_eq!(
                nc_put_var(encid, pending_var, vals.as_ptr().cast::<c_void>()),
                NC_EINDEFINE
            );

            assert_eq!(nc_enddef(encid), NC_NOERR);
            assert_eq!(
                nc_put_var(encid, pending_var, vals.as_ptr().cast::<c_void>()),
                NC_NOERR
            );
            assert_eq!(nc_close(encid), NC_NOERR);
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn generic_var_bad_ncid_guarded_inside_ffi_guard() {
        let mut val = 0i32;
        // SAFETY: invalid ncid must return NC_EBADID cleanly through ffi_guard.
        unsafe {
            assert_eq!(
                nc_put_var(-999, 0, (&val as *const i32).cast::<c_void>()),
                NC_EBADID
            );
            assert_eq!(
                nc_get_var(-999, 0, (&mut val as *mut i32).cast::<c_void>()),
                NC_EBADID
            );
        }
    }
}
