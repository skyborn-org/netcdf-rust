//! File creation, schema definition, and variable/attribute write C-ABI entrypoints.

use std::ffi::{
    c_char, c_int, c_longlong, c_schar, c_short, c_uchar, c_uint, c_ulonglong, c_ushort, c_void,
};
use std::fs::OpenOptions;
use std::path::Path;
use std::ptr;

use netcdf_core::{NcAttrValue, NcAttribute, NcSliceInfo, NcType};
#[cfg(feature = "netcdf4")]
use netcdf_writer::{
    ClassicEnddefParams, NcEndianness, NcFileBuilder, NcFillValueType, NcWriteFormat, NcWriteType,
    QuantizeConfig, QuantizeFloatType, QuantizeMode, VariableId,
};
#[cfg(not(feature = "netcdf4"))]
use netcdf_writer::{
    ClassicEnddefParams, NcFileBuilder, NcFillValueType, NcWriteFormat, NcWriteType, VariableId,
};

use crate::constants::{
    map_writer_error, nc_type_code, nc_type_from_code, NC_64BIT_DATA, NC_64BIT_OFFSET, NC_BYTE,
    NC_CHUNKED, NC_CLASSIC_MODEL, NC_CONTIGUOUS, NC_DOUBLE, NC_EBADDIM, NC_EBADTYPE,
    NC_ECANTCREATE, NC_ECHAR, NC_EEXIST, NC_EGLOBAL, NC_EINDEFINE, NC_EINVAL, NC_ENAMEINUSE,
    NC_ENDIAN_BIG, NC_ENDIAN_LITTLE, NC_ENDIAN_NATIVE, NC_ENOMEM, NC_ENOTINDEFINE, NC_ENOTNC4,
    NC_EPERM, NC_ERANGE, NC_EUNLIMIT, NC_FILL, NC_FLETCHER32, NC_FLOAT, NC_GLOBAL, NC_INT,
    NC_INT64, NC_NETCDF4, NC_NOCHECKSUM, NC_NOCLOBBER, NC_NOERR, NC_NOFILL, NC_NOQUANTIZE,
    NC_SHORT, NC_UBYTE, NC_UINT, NC_UINT64, NC_USHORT,
};
#[cfg(feature = "netcdf4")]
use crate::constants::{NC_QUANTIZE_BITGROOM, NC_QUANTIZE_BITROUND, NC_QUANTIZE_GRANULARBR};
use crate::convert::{convert_to_vec, NcCastFrom, NcCastSource};
use crate::ffi_guard;
use crate::handles::{
    encode_ncid, insert_write_session, lookup_handle, lookup_writable_handle, ClassicEditSession,
    OpenHandle, WritableHandle, WriteDim, WriteGroup, WriteSession, WriteVar, MAX_GROUPS_PER_FILE,
};
#[cfg(feature = "netcdf4")]
use crate::handles::{Nc4EditSession, PendingNc4Var};
use crate::inquiry::{read_c_str, read_object_name_for_format, write_opt};
use crate::read::{
    check_slice_byte_len, extract_origin_shape_steps, for_each_strided_write_chunk,
    resolve_index_selection, resolve_selection, ResolvedSelection,
};

/// Hyperslab selection style for shared variable write entrypoints.
pub(crate) enum WriteSel {
    Full,
    Slice {
        startp: *const usize,
        countp: *const usize,
        stridep: *const isize,
    },
    Index {
        indexp: *const usize,
    },
}

/// Parse `cmode` flags passed to `nc_create`.
fn parse_create_mode(cmode: c_int) -> Result<(NcWriteFormat, bool), c_int> {
    let want_nc4 = (cmode & NC_NETCDF4) != 0;
    let want_off64 = (cmode & NC_64BIT_OFFSET) != 0;
    let want_cdf5 = (cmode & NC_64BIT_DATA) != 0;
    let want_classic_model = (cmode & NC_CLASSIC_MODEL) != 0;
    let noclobber = (cmode & NC_NOCLOBBER) != 0;

    let fmt_bits = usize::from(want_nc4) + usize::from(want_off64) + usize::from(want_cdf5);
    if fmt_bits > 1 {
        return Err(NC_EINVAL);
    }
    if want_cdf5 && want_classic_model {
        return Err(NC_EINVAL);
    }
    let format = if want_nc4 {
        if !cfg!(feature = "netcdf4") {
            return Err(NC_ENOTNC4);
        }
        if want_classic_model {
            NcWriteFormat::Nc4Classic
        } else {
            NcWriteFormat::Nc4
        }
    } else if want_cdf5 {
        NcWriteFormat::Cdf5
    } else if want_off64 {
        NcWriteFormat::Offset64
    } else {
        NcWriteFormat::Classic
    };
    Ok((format, noclobber))
}

/// Probe and create the target file atomically for `NC_NOCLOBBER` / `NC_CLOBBER`.
fn create_target_file(path: &Path, noclobber: bool) -> Result<(), c_int> {
    let mut opts = OpenOptions::new();
    opts.write(true);
    if noclobber {
        opts.create_new(true);
    } else {
        opts.create(true).truncate(true);
    }
    match opts.open(path) {
        Ok(file) => {
            drop(file);
            Ok(())
        }
        Err(err) => match err.kind() {
            std::io::ErrorKind::AlreadyExists => Err(NC_EEXIST),
            std::io::ErrorKind::PermissionDenied => Err(NC_EPERM),
            _ => Err(NC_ECANTCREATE),
        },
    }
}

/// Validate `ncid` refers to a live write session in define mode and return its lock handle.
pub(crate) fn check_define_mode(guard: &WriteSession) -> Result<(), c_int> {
    if !guard.in_define_mode {
        return Err(NC_ENOTINDEFINE);
    }
    Ok(())
}

/// Validate `ncid` refers to a live write session in data mode.
pub(crate) fn check_data_mode(guard: &WriteSession) -> Result<(), c_int> {
    if guard.in_define_mode {
        return Err(NC_EINDEFINE);
    }
    Ok(())
}

/// Resolve a non-global `varid` on a write session.
pub(crate) fn require_var_slot(
    guard: &WriteSession,
    group_id: u16,
    varid: c_int,
) -> Result<usize, c_int> {
    if varid == NC_GLOBAL {
        return Err(NC_EGLOBAL);
    }
    guard.var_slot(group_id, varid)
}

/// Verify an atomic type is valid for the target write format.
fn validate_type_for_session(guard: &WriteSession, dtype: &NcType) -> Result<(), c_int> {
    match dtype {
        NcType::String if !guard.is_netcdf4() => Err(NC_ENOTNC4),
        NcType::UByte | NcType::UShort | NcType::UInt | NcType::Int64 | NcType::UInt64
            if !guard.supports_extended_ints() =>
        {
            Err(NC_EBADTYPE)
        }
        NcType::Byte
        | NcType::Char
        | NcType::Short
        | NcType::Int
        | NcType::Float
        | NcType::Double
        | NcType::UByte
        | NcType::UShort
        | NcType::UInt
        | NcType::Int64
        | NcType::UInt64
        | NcType::String => Ok(()),
        _ => Err(NC_EBADTYPE),
    }
}

/// Set a numeric fill value directly on `NcFileBuilder` and record metadata on `WriteSession`.
fn apply_numeric_fill<T: NcFillValueType>(
    guard: &mut WriteSession,
    slot: usize,
    value: T,
    attr_val: NcAttrValue,
) -> Result<(), c_int> {
    let builder_id = guard.vars[slot].builder_id;
    guard
        .builder
        .set_variable_fill_value(builder_id, value)
        .map_err(|e| map_writer_error(&e))?;
    guard.record_synced_fill_attr(slot, attr_val);
    Ok(())
}

/// Apply a variable `_FillValue` from a decoded `NcAttrValue` after type/length validation.
fn apply_fill_from_attr_value(
    guard: &mut WriteSession,
    group_id: u16,
    varid: c_int,
    slot: usize,
    attr_val: NcAttrValue,
) -> Result<(), c_int> {
    if guard.vars[slot].has_written_data {
        return Err(NC_EINVAL);
    }
    match attr_val {
        NcAttrValue::Bytes(ref v) if v.len() == 1 => {
            apply_numeric_fill(guard, slot, v[0], attr_val)
        }
        NcAttrValue::UBytes(ref v) if v.len() == 1 => {
            apply_numeric_fill(guard, slot, v[0], attr_val)
        }
        NcAttrValue::Shorts(ref v) if v.len() == 1 => {
            apply_numeric_fill(guard, slot, v[0], attr_val)
        }
        NcAttrValue::UShorts(ref v) if v.len() == 1 => {
            apply_numeric_fill(guard, slot, v[0], attr_val)
        }
        NcAttrValue::Ints(ref v) if v.len() == 1 => apply_numeric_fill(guard, slot, v[0], attr_val),
        NcAttrValue::UInts(ref v) if v.len() == 1 => {
            apply_numeric_fill(guard, slot, v[0], attr_val)
        }
        NcAttrValue::Int64s(ref v) if v.len() == 1 => {
            apply_numeric_fill(guard, slot, v[0], attr_val)
        }
        NcAttrValue::UInt64s(ref v) if v.len() == 1 => {
            apply_numeric_fill(guard, slot, v[0], attr_val)
        }
        NcAttrValue::Floats(ref v) if v.len() == 1 => {
            apply_numeric_fill(guard, slot, v[0], attr_val)
        }
        NcAttrValue::Doubles(ref v) if v.len() == 1 => {
            apply_numeric_fill(guard, slot, v[0], attr_val)
        }
        NcAttrValue::Chars(ref s) if s.len() == 1 => {
            let saved = attr_val.clone();
            guard.upsert_attr(group_id, varid, "_FillValue".to_owned(), attr_val, false)?;
            guard.vars[slot].fill_value = Some(saved);
            Ok(())
        }
        NcAttrValue::Strings(ref v) if v.len() == 1 => {
            if v[0].as_bytes().contains(&0) {
                return Err(NC_EINVAL);
            }
            let builder_id = guard.vars[slot].builder_id;
            guard
                .builder
                .set_variable_fill_value_string(builder_id, v[0].clone())
                .map_err(|e| map_writer_error(&e))?;
            guard.record_synced_fill_attr(slot, attr_val);
            Ok(())
        }
        NcAttrValue::UserDefined {
            dtype: ref attr_dt,
            ref values,
        } => {
            if values.len() != 1 {
                return Err(NC_EINVAL);
            }
            if !matches!(
                attr_dt,
                NcType::Enum { .. }
                    | NcType::Compound { .. }
                    | NcType::Opaque { .. }
                    | NcType::Array { .. }
            ) || *attr_dt != guard.vars[slot].dtype
            {
                return Err(NC_EBADTYPE);
            }
            let builder_id = guard.vars[slot].builder_id;
            guard
                .builder
                .set_variable_attribute(builder_id, "_FillValue", attr_val.clone())
                .map_err(|e| map_writer_error(&e))?;
            guard.record_synced_fill_attr(slot, attr_val);
            Ok(())
        }
        _ => Err(NC_EINVAL),
    }
}

/// Convert a typed numeric source slice into an `NcAttrValue` matching `target`.
fn convert_slice_to_attr<Src: NcCastSource>(
    src: &[Src],
    target: &NcType,
) -> Result<(NcAttrValue, bool), c_int> {
    match target {
        NcType::Byte => {
            let (v, r) = convert_to_vec::<Src, i8>(src);
            Ok((NcAttrValue::Bytes(v), r))
        }
        NcType::UByte => {
            let (v, r) = convert_to_vec::<Src, u8>(src);
            Ok((NcAttrValue::UBytes(v), r))
        }
        NcType::Short => {
            let (v, r) = convert_to_vec::<Src, i16>(src);
            Ok((NcAttrValue::Shorts(v), r))
        }
        NcType::UShort => {
            let (v, r) = convert_to_vec::<Src, u16>(src);
            Ok((NcAttrValue::UShorts(v), r))
        }
        NcType::Int => {
            let (v, r) = convert_to_vec::<Src, i32>(src);
            Ok((NcAttrValue::Ints(v), r))
        }
        NcType::UInt => {
            let (v, r) = convert_to_vec::<Src, u32>(src);
            Ok((NcAttrValue::UInts(v), r))
        }
        NcType::Int64 => {
            let (v, r) = convert_to_vec::<Src, i64>(src);
            Ok((NcAttrValue::Int64s(v), r))
        }
        NcType::UInt64 => {
            let (v, r) = convert_to_vec::<Src, u64>(src);
            Ok((NcAttrValue::UInt64s(v), r))
        }
        NcType::Float => {
            let (v, r) = convert_to_vec::<Src, f32>(src);
            Ok((NcAttrValue::Floats(v), r))
        }
        NcType::Double => {
            let (v, r) = convert_to_vec::<Src, f64>(src);
            Ok((NcAttrValue::Doubles(v), r))
        }
        NcType::Char => Err(NC_ECHAR),
        _ => Err(NC_EBADTYPE),
    }
}

/// Convert `src` to `Dst` and write full or sliced variable data to `NcFileBuilder`.
fn write_converted_typed<Src, Dst>(
    builder: &mut NcFileBuilder,
    builder_id: VariableId,
    slice: Option<&NcSliceInfo>,
    src: &[Src],
) -> Result<bool, c_int>
where
    Src: NcCastSource,
    Dst: NcWriteType + NcCastFrom,
{
    let (converted, range_err) = convert_to_vec::<Src, Dst>(src);
    match slice {
        None => builder.write_variable(builder_id, &converted),
        Some(sel) => builder.write_variable_slice(builder_id, sel, &converted),
    }
    .map_err(|e| map_writer_error(&e))?;
    Ok(range_err)
}

fn convert_slice_to_wire_bytes<Src: NcCastSource>(
    src: &[Src],
    target: &NcType,
    big_endian: bool,
) -> Result<(Vec<u8>, bool), c_int> {
    macro_rules! enc {
        ($dst:ty) => {{
            let (vals, range_err) = convert_to_vec::<Src, $dst>(src);
            let mut out = Vec::with_capacity(std::mem::size_of_val(vals.as_slice()));
            if big_endian {
                <$dst>::write_slice_be(&vals, &mut out);
            } else {
                <$dst>::write_slice_le(&vals, &mut out);
            }
            Ok((out, range_err))
        }};
    }
    match target {
        NcType::Byte => enc!(i8),
        NcType::UByte => enc!(u8),
        NcType::Short => enc!(i16),
        NcType::UShort => enc!(u16),
        NcType::Int => enc!(i32),
        NcType::UInt => enc!(u32),
        NcType::Int64 => enc!(i64),
        NcType::UInt64 => enc!(u64),
        NcType::Float => enc!(f32),
        NcType::Double => enc!(f64),
        NcType::Char => Err(NC_ECHAR),
        _ => Err(NC_EBADTYPE),
    }
}

fn attr_value_nc_type(attr: &NcAttrValue) -> Option<NcType> {
    match attr {
        NcAttrValue::Bytes(_) => Some(NcType::Byte),
        NcAttrValue::UBytes(_) => Some(NcType::UByte),
        NcAttrValue::Shorts(_) => Some(NcType::Short),
        NcAttrValue::UShorts(_) => Some(NcType::UShort),
        NcAttrValue::Ints(_) => Some(NcType::Int),
        NcAttrValue::UInts(_) => Some(NcType::UInt),
        NcAttrValue::Int64s(_) => Some(NcType::Int64),
        NcAttrValue::UInt64s(_) => Some(NcType::UInt64),
        NcAttrValue::Floats(_) => Some(NcType::Float),
        NcAttrValue::Doubles(_) => Some(NcType::Double),
        NcAttrValue::Chars(_) => Some(NcType::Char),
        NcAttrValue::Strings(_) => Some(NcType::String),
        NcAttrValue::UserDefined { dtype, .. } => Some(dtype.clone()),
    }
}

fn attr_value_to_pending_fill_le(attr: &NcAttrValue) -> Result<Option<Vec<u8>>, c_int> {
    let mut le = Vec::new();
    match attr {
        NcAttrValue::Bytes(v) if v.len() == 1 => v[0].write_one_le(&mut le),
        NcAttrValue::UBytes(v) if v.len() == 1 => v[0].write_one_le(&mut le),
        NcAttrValue::Shorts(v) if v.len() == 1 => v[0].write_one_le(&mut le),
        NcAttrValue::UShorts(v) if v.len() == 1 => v[0].write_one_le(&mut le),
        NcAttrValue::Ints(v) if v.len() == 1 => v[0].write_one_le(&mut le),
        NcAttrValue::UInts(v) if v.len() == 1 => v[0].write_one_le(&mut le),
        NcAttrValue::Int64s(v) if v.len() == 1 => v[0].write_one_le(&mut le),
        NcAttrValue::UInt64s(v) if v.len() == 1 => v[0].write_one_le(&mut le),
        NcAttrValue::Floats(v) if v.len() == 1 => v[0].write_one_le(&mut le),
        NcAttrValue::Doubles(v) if v.len() == 1 => v[0].write_one_le(&mut le),
        NcAttrValue::Chars(s) if s.len() == 1 => le.push(s.as_bytes()[0]),
        NcAttrValue::Strings(v) if v.len() == 1 => {
            if v[0].as_bytes().contains(&0) {
                return Err(NC_EINVAL);
            }
            return Ok(None);
        }
        NcAttrValue::UserDefined { dtype, values }
            if values.len() == 1
                && matches!(
                    dtype,
                    NcType::Enum { .. }
                        | NcType::Compound { .. }
                        | NcType::Opaque { .. }
                        | NcType::Array { .. }
                ) =>
        {
            return Ok(None);
        }
        _ => return Err(NC_EINVAL),
    }
    Ok(Some(le))
}

fn validate_fill_attr(dtype: &NcType, attr_val: &NcAttrValue) -> Result<Option<Vec<u8>>, c_int> {
    if attr_value_nc_type(attr_val).as_ref() != Some(dtype) {
        return Err(NC_EBADTYPE);
    }
    attr_value_to_pending_fill_le(attr_val)
}

#[cfg(feature = "netcdf4")]
fn set_pending_nc4_fill(pv: &mut PendingNc4Var, attr_val: NcAttrValue) -> Result<(), c_int> {
    let le = validate_fill_attr(&pv.dtype, &attr_val)?;
    pv.fill_value = Some(attr_val.clone());
    pv.fill_value_le = le;
    pv.attrs.retain(|a| a.name != "_FillValue");
    pv.attrs.push(NcAttribute {
        name: "_FillValue".to_owned(),
        value: attr_val,
    });
    Ok(())
}

fn decode_fill_c_void(dtype: &NcType, fill_value: *const c_void) -> Result<NcAttrValue, c_int> {
    // SAFETY: caller guarantees `fill_value` points to one element of `dtype`.
    unsafe {
        match dtype {
            NcType::Byte => Ok(NcAttrValue::Bytes(vec![ptr::read_unaligned(
                fill_value.cast::<i8>(),
            )])),
            NcType::UByte => Ok(NcAttrValue::UBytes(vec![ptr::read_unaligned(
                fill_value.cast::<u8>(),
            )])),
            NcType::Short => Ok(NcAttrValue::Shorts(vec![ptr::read_unaligned(
                fill_value.cast::<i16>(),
            )])),
            NcType::UShort => Ok(NcAttrValue::UShorts(vec![ptr::read_unaligned(
                fill_value.cast::<u16>(),
            )])),
            NcType::Int => Ok(NcAttrValue::Ints(vec![ptr::read_unaligned(
                fill_value.cast::<i32>(),
            )])),
            NcType::UInt => Ok(NcAttrValue::UInts(vec![ptr::read_unaligned(
                fill_value.cast::<u32>(),
            )])),
            NcType::Int64 => Ok(NcAttrValue::Int64s(vec![ptr::read_unaligned(
                fill_value.cast::<i64>(),
            )])),
            NcType::UInt64 => Ok(NcAttrValue::UInt64s(vec![ptr::read_unaligned(
                fill_value.cast::<u64>(),
            )])),
            NcType::Float => Ok(NcAttrValue::Floats(vec![ptr::read_unaligned(
                fill_value.cast::<f32>(),
            )])),
            NcType::Double => Ok(NcAttrValue::Doubles(vec![ptr::read_unaligned(
                fill_value.cast::<f64>(),
            )])),
            NcType::Char => {
                let ch = ptr::read_unaligned(fill_value.cast::<u8>());
                let s = std::str::from_utf8(std::slice::from_ref(&ch))
                    .map_err(|_| NC_EINVAL)?
                    .to_owned();
                Ok(NcAttrValue::Chars(s))
            }
            NcType::String => {
                let inner = ptr::read_unaligned(fill_value.cast::<*const c_char>());
                let s = read_c_str(inner)?;
                Ok(NcAttrValue::Strings(vec![s.to_owned()]))
            }
            dtype @ (NcType::Enum { .. }
            | NcType::Compound { .. }
            | NcType::Opaque { .. }
            | NcType::Array { .. }) => {
                let elem_c = crate::udt::c_udt_size(dtype)?;
                check_slice_byte_len::<u8>(elem_c)?;
                // SAFETY: caller guarantees `fill_value` holds `elem_c` readable bytes.
                let src = std::slice::from_raw_parts(fill_value.cast::<u8>(), elem_c);
                let val = crate::udt::decode_c_bytes_to_nc_value(dtype, src)?;
                Ok(NcAttrValue::UserDefined {
                    dtype: dtype.clone(),
                    values: vec![val],
                })
            }
            _ => Err(NC_EBADTYPE),
        }
    }
}

unsafe fn parse_chunk_shape(rank: usize, chunksizesp: *const usize) -> Result<Vec<u64>, c_int> {
    if rank == 0 || chunksizesp.is_null() {
        return Err(NC_EINVAL);
    }
    check_slice_byte_len::<usize>(rank)?;
    // SAFETY: caller guarantees `chunksizesp` holds `rank` readable entries.
    let raw = unsafe { std::slice::from_raw_parts(chunksizesp, rank) };
    if raw.contains(&0) {
        return Err(NC_EINVAL);
    }
    Ok(raw.iter().map(|&c| c as u64).collect())
}

fn validate_contiguous(
    has_unlim: bool,
    has_chunking: bool,
    has_filters: bool,
) -> Result<(), c_int> {
    if has_unlim || has_chunking || has_filters {
        return Err(NC_EINVAL);
    }
    Ok(())
}

fn classic_edit_write_meta(
    guard: &ClassicEditSession,
    varid: c_int,
) -> Result<(String, NcType, Vec<u64>, Vec<bool>), c_int> {
    let var = guard.find_var(varid)?;
    let (shape, unlim) = guard.var_shape_and_unlim(varid)?;
    Ok((var.name.clone(), var.dtype.clone(), shape, unlim))
}

pub(crate) unsafe fn prepare_edit_write_slice<T>(
    shape: &[u64],
    unlim: &[bool],
    sel_mode: WriteSel,
    op: *const T,
) -> Result<Option<ResolvedSelection>, c_int> {
    // SAFETY: forwarded from enclosing `extern "C"` entrypoint.
    let sel = unsafe { resolve_write_sel_shape(shape, unlim, sel_mode)? };
    if sel.total_elems == 0 {
        return Ok(None);
    }
    if op.is_null() {
        return Err(NC_EINVAL);
    }
    check_slice_byte_len::<T>(sel.total_elems)?;
    Ok(Some(sel))
}

pub(crate) fn dispatch_edit_strided_write(
    sel: &ResolvedSelection,
    shape: &[u64],
    elem_bytes: usize,
    on_chunk: impl FnMut(&[u64], &[u64], std::ops::Range<usize>) -> Result<(), c_int>,
) -> Result<(), c_int> {
    let (origin, slice_shape, steps) = extract_origin_shape_steps(sel.slice.as_ref(), shape)?;
    for_each_strided_write_chunk(&origin, &slice_shape, &steps, elem_bytes, on_chunk)
}

/// Resolve a `WriteSel` against explicit `(shape, unlim)`.
///
/// # Safety
///
/// Callers must uphold the pointer bounds of `resolve_selection` / `resolve_index_selection`.
unsafe fn resolve_write_sel_shape(
    shape: &[u64],
    unlim: &[bool],
    sel: WriteSel,
) -> Result<ResolvedSelection, c_int> {
    // SAFETY: pointer validity is forwarded from the enclosing `extern "C"` entrypoint.
    unsafe {
        match sel {
            WriteSel::Full => resolve_selection(
                shape,
                unlim,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                false,
                true,
            ),
            WriteSel::Slice {
                startp,
                countp,
                stridep,
            } => resolve_selection(shape, unlim, startp, countp, stridep, true, true),
            WriteSel::Index { indexp } => resolve_index_selection(shape, unlim, indexp),
        }
    }
}

/// Resolve a `WriteSel` against a variable's current shape and unlimited flags.
///
/// # Safety
///
/// Callers must uphold the pointer bounds of `resolve_selection` / `resolve_index_selection`.
pub(crate) unsafe fn resolve_write_sel(
    guard: &WriteSession,
    slot: usize,
    sel: WriteSel,
) -> Result<ResolvedSelection, c_int> {
    let (shape, unlim) = guard.var_shape_and_unlim(slot);
    // SAFETY: pointer validity is forwarded from the enclosing `extern "C"` entrypoint.
    unsafe { resolve_write_sel_shape(&shape, &unlim, sel) }
}

/// Read an array of `len` NUL-terminated UTF-8 C string pointers into owned `Vec<String>`.
///
/// # Safety
///
/// When `len > 0`, `ptr` must point to `len` readable `*const c_char` slots, each non-NULL
/// element pointing to a valid NUL-terminated byte string.
unsafe fn read_c_string_slice(ptr: *const *const c_char, len: usize) -> Result<Vec<String>, c_int> {
    if len == 0 {
        return Ok(Vec::new());
    }
    if ptr.is_null() {
        return Err(NC_EINVAL);
    }
    check_slice_byte_len::<*const c_char>(len)?;
    // SAFETY: caller guarantees `ptr` is readable for `len` pointer slots.
    let raw_ptrs = unsafe { std::slice::from_raw_parts(ptr, len) };
    let mut out = Vec::with_capacity(len);
    for &item in raw_ptrs {
        // SAFETY: validated non-NULL inside `read_c_str`.
        let s = unsafe { read_c_str(item)? };
        out.push(s.to_owned());
    }
    Ok(out)
}

/// Create a new NetCDF file in define mode.
///
/// # Safety
///
/// `path` must be a valid NUL-terminated path string and `ncidp` must be a valid writable pointer.
#[no_mangle]
pub unsafe extern "C" fn nc_create(path: *const c_char, cmode: c_int, ncidp: *mut c_int) -> c_int {
    ffi_guard(|| {
        if ncidp.is_null() {
            return Err(NC_EINVAL);
        }
        // SAFETY: validated non-NULL inside `read_c_str`.
        let path_str = unsafe { read_c_str(path)? };
        if path_str.is_empty() {
            return Err(NC_EINVAL);
        }
        let (format, noclobber) = parse_create_mode(cmode)?;
        let target = Path::new(path_str);
        create_target_file(target, noclobber)?;
        let session = WriteSession::new(target.to_path_buf(), format);
        let ncid = insert_write_session(session)?;
        // SAFETY: `ncidp` was verified non-NULL above.
        unsafe { ptr::write(ncidp, ncid) };
        Ok(NC_NOERR)
    })
}

/// Re-enter define mode on a writable NetCDF file handle.
#[no_mangle]
pub extern "C" fn nc_redef(ncid: c_int) -> c_int {
    ffi_guard(|| {
        let (handle, _, _) = lookup_writable_handle(ncid)?;
        match handle {
            WritableHandle::Write(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                if guard.in_define_mode {
                    return Err(NC_EINDEFINE);
                }
                guard.in_define_mode = true;
            }
            WritableHandle::EditClassic(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                let ed = guard.editor_mut()?;
                if ed.in_define_mode() {
                    return Err(NC_EINDEFINE);
                }
                ed.redef().map_err(|e| map_writer_error(&e))?;
            }
            #[cfg(feature = "netcdf4")]
            WritableHandle::EditNc4(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                if guard.in_define_mode {
                    return Err(NC_EINDEFINE);
                }
                guard.in_define_mode = true;
            }
        }
        Ok(NC_NOERR)
    })
}

/// Leave define mode and enter data mode on a writable NetCDF file handle.
#[no_mangle]
pub extern "C" fn nc_enddef(ncid: c_int) -> c_int {
    ffi_guard(|| {
        let (handle, _) = lookup_handle(ncid)?;
        match handle {
            OpenHandle::Read(_) => Err(NC_ENOTINDEFINE),
            OpenHandle::Write(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                if !guard.in_define_mode {
                    return Err(NC_ENOTINDEFINE);
                }
                guard.in_define_mode = false;
                Ok(NC_NOERR)
            }
            OpenHandle::EditClassic(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                let ed = guard.editor_mut()?;
                if !ed.in_define_mode() {
                    return Err(NC_ENOTINDEFINE);
                }
                ed.enddef(ClassicEnddefParams::default())
                    .map_err(|e| map_writer_error(&e))?;
                Ok(NC_NOERR)
            }
            #[cfg(feature = "netcdf4")]
            OpenHandle::EditNc4(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                if !guard.in_define_mode {
                    return Err(NC_ENOTINDEFINE);
                }
                guard.flush_pending_vars()?;
                guard.in_define_mode = false;
                Ok(NC_NOERR)
            }
        }
    })
}

/// Synchronize pending writes on a handle in data mode to disk.
#[no_mangle]
pub extern "C" fn nc_sync(ncid: c_int) -> c_int {
    ffi_guard(|| {
        let (handle, _) = lookup_handle(ncid)?;
        match handle {
            OpenHandle::Read(_) => Ok(NC_NOERR),
            OpenHandle::Write(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                check_data_mode(&guard)?;
                guard.flush()?;
                Ok(NC_NOERR)
            }
            OpenHandle::EditClassic(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                let ed = guard.editor_mut()?;
                if ed.in_define_mode() {
                    return Err(NC_EINDEFINE);
                }
                ed.sync().map_err(|e| map_writer_error(&e))?;
                Ok(NC_NOERR)
            }
            #[cfg(feature = "netcdf4")]
            OpenHandle::EditNc4(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                if guard.in_define_mode {
                    return Err(NC_EINDEFINE);
                }
                guard
                    .appender_mut()?
                    .sync()
                    .map_err(|e| map_writer_error(&e))?;
                Ok(NC_NOERR)
            }
        }
    })
}

/// Define a new child group inside a NetCDF-4 write handle.
///
/// # Safety
///
/// `name` must be a valid NUL-terminated string; non-NULL `new_ncid` must be writable.
#[no_mangle]
pub unsafe extern "C" fn nc_def_grp(
    parent_ncid: c_int,
    name: *const c_char,
    new_ncid: *mut c_int,
) -> c_int {
    ffi_guard(|| {
        let (handle, file_id, gid) = lookup_writable_handle(parent_ncid)?;
        match handle {
            WritableHandle::Write(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                if !guard.is_netcdf4() {
                    return Err(NC_ENOTNC4);
                }
                // SAFETY: validated non-NULL inside `read_object_name_for_format`.
                let grp_name = unsafe { read_object_name_for_format(name, true)? };
                check_define_mode(&guard)?;
                if guard.groups.len() >= MAX_GROUPS_PER_FILE {
                    return Err(NC_ENOMEM);
                }
                let parent = guard.group(gid)?;
                if parent
                    .children
                    .iter()
                    .any(|(existing, _)| existing == grp_name)
                {
                    return Err(NC_ENAMEINUSE);
                }
                let child_path = guard.child_path(gid, grp_name)?;
                let child_gid = u16::try_from(guard.groups.len()).map_err(|_| NC_ENOMEM)?;
                guard
                    .builder
                    .add_group(&child_path)
                    .map_err(|e| map_writer_error(&e))?;
                guard.groups.push(WriteGroup {
                    path: child_path,
                    parent: Some(gid),
                    children: Vec::new(),
                    local_dim_ids: Vec::new(),
                    local_dim_by_name: std::collections::HashMap::new(),
                    var_ids: Vec::new(),
                    var_by_name: std::collections::HashMap::new(),
                    attrs: Vec::new(),
                    att_by_name: std::collections::HashMap::new(),
                });
                guard
                    .group_mut(gid)?
                    .children
                    .push((grp_name.to_owned(), child_gid));
                guard.dirty = true;
                // SAFETY: `write_opt` skips NULL pointers.
                unsafe { write_opt(new_ncid, encode_ncid(file_id, child_gid)) };
                Ok(NC_NOERR)
            }
            WritableHandle::EditClassic(_) => Err(NC_ENOTNC4),
            #[cfg(feature = "netcdf4")]
            WritableHandle::EditNc4(session) => {
                // SAFETY: validated non-NULL inside `read_object_name_for_format`.
                let grp_name = unsafe { read_object_name_for_format(name, true)? };
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                if !guard.in_define_mode {
                    return Err(NC_ENOTINDEFINE);
                }
                let parent_grp = guard.group_entry(gid)?;
                if parent_grp
                    .children
                    .iter()
                    .any(|(existing, _)| existing == grp_name)
                {
                    return Err(NC_ENAMEINUSE);
                }
                let child_path = if parent_grp.path.is_empty() {
                    grp_name.to_owned()
                } else {
                    format!("{}/{}", parent_grp.path, grp_name)
                };
                guard
                    .appender_mut()?
                    .create_group(&child_path)
                    .map_err(|e| map_writer_error(&e))?;
                let child_gid = guard.add_group(gid, grp_name.to_owned(), child_path)?;
                // SAFETY: `write_opt` skips NULL pointers.
                unsafe { write_opt(new_ncid, encode_ncid(file_id, child_gid)) };
                Ok(NC_NOERR)
            }
        }
    })
}

/// Define a new dimension in the group identified by `ncid`.
///
/// # Safety
///
/// `name` must be a valid NUL-terminated string; non-NULL `idp` must be writable.
#[no_mangle]
pub unsafe extern "C" fn nc_def_dim(
    ncid: c_int,
    name: *const c_char,
    len: usize,
    idp: *mut c_int,
) -> c_int {
    ffi_guard(|| {
        let (handle, _, gid) = lookup_writable_handle(ncid)?;
        match handle {
            WritableHandle::Write(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                let allow_long = guard.supports_nc4_storage();
                // SAFETY: validated non-NULL inside `read_object_name_for_format`.
                let dim_name = unsafe { read_object_name_for_format(name, allow_long)? };
                check_define_mode(&guard)?;
                if guard.group(gid)?.local_dim_by_name.contains_key(dim_name) {
                    return Err(NC_ENAMEINUSE);
                }
                let is_unlimited = len == 0;
                if is_unlimited && !guard.is_netcdf4() && guard.dims.iter().any(|d| d.is_unlimited)
                {
                    return Err(NC_EUNLIMIT);
                }
                let dim_id = guard.dims.len();
                let out_id = c_int::try_from(dim_id).map_err(|_| NC_ENOMEM)?;
                let size = len as u64;
                let full_path = guard.child_path(gid, dim_name)?;
                let builder_id = match (gid == 0, is_unlimited) {
                    (true, true) => guard.builder.add_unlimited_dimension(dim_name),
                    (true, false) => guard.builder.add_dimension(dim_name, size),
                    (false, true) => guard.builder.add_unlimited_dimension_path(full_path),
                    (false, false) => guard.builder.add_dimension_path(full_path, size),
                }
                .map_err(|e| map_writer_error(&e))?;
                guard.dims.push(WriteDim {
                    name: dim_name.to_owned(),
                    builder_id,
                    size,
                    is_unlimited,
                });
                let group = guard.group_mut(gid)?;
                group.local_dim_ids.push(dim_id);
                group.local_dim_by_name.insert(dim_name.to_owned(), dim_id);
                guard.dirty = true;
                // SAFETY: `write_opt` skips NULL pointers.
                unsafe { write_opt(idp, out_id) };
                Ok(NC_NOERR)
            }
            WritableHandle::EditClassic(_) => Err(NC_EPERM),
            #[cfg(feature = "netcdf4")]
            WritableHandle::EditNc4(session) => {
                // SAFETY: validated non-NULL inside `read_object_name_for_format`.
                let dim_name = unsafe { read_object_name_for_format(name, true)? };
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                if !guard.in_define_mode {
                    return Err(NC_ENOTINDEFINE);
                }
                let grp = guard.group_entry(gid)?;
                if grp.local_dim_by_name.contains_key(dim_name) {
                    return Err(NC_ENAMEINUSE);
                }
                let full_path = if grp.path.is_empty() {
                    dim_name.to_owned()
                } else {
                    format!("{}/{}", grp.path, dim_name)
                };
                let is_unlimited = len == 0;
                guard
                    .appender_mut()?
                    .add_dimension(&full_path, len as u64, is_unlimited)
                    .map_err(|e| map_writer_error(&e))?;
                let dim_id = guard.add_dim(gid, dim_name.to_owned(), len as u64, is_unlimited)?;
                let out_id = c_int::try_from(dim_id).map_err(|_| NC_ENOMEM)?;
                // SAFETY: `write_opt` skips NULL pointers.
                unsafe { write_opt(idp, out_id) };
                Ok(NC_NOERR)
            }
        }
    })
}

/// Define a new variable in the group identified by `ncid`.
///
/// # Safety
///
/// `name` must be NUL-terminated; when `ndims > 0`, `dimidsp` must hold `ndims` entries;
/// non-NULL `varidp` must be writable.
#[no_mangle]
pub unsafe extern "C" fn nc_def_var(
    ncid: c_int,
    name: *const c_char,
    xtype: c_int,
    ndims: c_int,
    dimidsp: *const c_int,
    varidp: *mut c_int,
) -> c_int {
    ffi_guard(|| {
        let (handle, _, gid) = lookup_writable_handle(ncid)?;
        let rank = usize::try_from(ndims).map_err(|_| NC_EINVAL)?;
        if rank > 0 && dimidsp.is_null() {
            return Err(NC_EINVAL);
        }
        check_slice_byte_len::<c_int>(rank)?;
        let raw_dimids: &[c_int] = if rank == 0 {
            &[]
        } else {
            // SAFETY: caller guarantees `dimidsp` holds `rank` readable entries.
            unsafe { std::slice::from_raw_parts(dimidsp, rank) }
        };

        match handle {
            WritableHandle::Write(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                let allow_long = guard.supports_nc4_storage();
                // SAFETY: validated non-NULL inside `read_object_name_for_format`.
                let var_name = unsafe { read_object_name_for_format(name, allow_long)? };
                check_define_mode(&guard)?;
                let (dtype, user_typeid) =
                    crate::udt::resolve_type_for_write_session(&guard, xtype)?;
                if user_typeid.is_none() {
                    validate_type_for_session(&guard, &dtype)?;
                } else if !guard.is_netcdf4() {
                    return Err(NC_ENOTNC4);
                }
                if guard.group(gid)?.var_by_name.contains_key(var_name) {
                    return Err(NC_ENAMEINUSE);
                }
                let mut dim_ids = Vec::with_capacity(rank);
                let mut builder_dims = Vec::with_capacity(rank);
                for &raw in raw_dimids {
                    let dim_idx = usize::try_from(raw).map_err(|_| NC_EBADDIM)?;
                    let dim = guard.dims.get(dim_idx).ok_or(NC_EBADDIM)?;
                    if !guard.is_dim_visible(gid, dim_idx) {
                        return Err(NC_EBADDIM);
                    }
                    dim_ids.push(dim_idx);
                    builder_dims.push(dim.builder_id);
                }
                let full_path = guard.child_path(gid, var_name)?;
                let builder_id = add_builder_var(
                    &mut guard.builder,
                    gid == 0,
                    var_name,
                    &full_path,
                    &builder_dims,
                    &dtype,
                )
                .map_err(|e| map_writer_error(&e))?;
                if let Some(utid) = user_typeid {
                    crate::udt::mark_type_in_use(&mut guard, utid);
                }
                let slot = guard.vars.len();
                let local_id = guard.group(gid)?.var_ids.len();
                let out_id = c_int::try_from(local_id).map_err(|_| NC_ENOMEM)?;
                guard.vars.push(WriteVar {
                    name: var_name.to_owned(),
                    builder_id,
                    dtype,
                    user_typeid,
                    dim_ids,
                    attrs: Vec::new(),
                    att_by_name: std::collections::HashMap::new(),
                    no_fill: false,
                    fill_value: None,
                    chunking: None,
                    shuffle: false,
                    deflate_level: None,
                    fletcher32: false,
                    zstd_level: None,
                    zstd_synced: false,
                    quantize: None,
                    quantize_synced: false,
                    endianness: None,
                    has_written_data: false,
                });
                let group = guard.group_mut(gid)?;
                group.var_ids.push(slot);
                group.var_by_name.insert(var_name.to_owned(), local_id);
                guard.dirty = true;
                // SAFETY: `write_opt` skips NULL pointers.
                unsafe { write_opt(varidp, out_id) };
                Ok(NC_NOERR)
            }
            WritableHandle::EditClassic(_) => Err(NC_EPERM),
            #[cfg(feature = "netcdf4")]
            WritableHandle::EditNc4(session) => {
                // SAFETY: validated non-NULL inside `read_object_name_for_format`.
                let var_name = unsafe { read_object_name_for_format(name, true)? };
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                if !guard.in_define_mode {
                    return Err(NC_ENOTINDEFINE);
                }
                let (dtype, user_typeid) = crate::udt::resolve_type_for_nc4_edit(&guard, xtype)?;
                let grp = guard.group_entry(gid)?;
                if grp.var_by_name.contains_key(var_name)
                    || guard
                        .pending_vars
                        .iter()
                        .any(|pv| pv.group_id == gid && pv.name == var_name)
                {
                    return Err(NC_ENAMEINUSE);
                }
                let parent_path = grp.path.clone();
                let base_len = grp.var_ids.len();
                let mut dim_ids = Vec::with_capacity(rank);
                let mut dim_names = Vec::with_capacity(rank);
                for &raw in raw_dimids {
                    let dim_idx = usize::try_from(raw).map_err(|_| NC_EBADDIM)?;
                    let dim = guard.dims.get(dim_idx).ok_or(NC_EBADDIM)?;
                    let mut visible_full_name = None;
                    let mut cur = Some(gid);
                    while let Some(cgid) = cur {
                        let g = guard.group_entry(cgid)?;
                        if g.local_dim_ids.contains(&dim_idx) {
                            visible_full_name = Some(if g.path.is_empty() {
                                dim.name.clone()
                            } else {
                                format!("{}/{}", g.path, dim.name)
                            });
                            break;
                        }
                        cur = g.parent;
                    }
                    let dim_full_name = visible_full_name.ok_or(NC_EBADDIM)?;
                    dim_ids.push(dim_idx);
                    dim_names.push(dim_full_name);
                }
                let full_path = if parent_path.is_empty() {
                    var_name.to_owned()
                } else {
                    format!("{parent_path}/{var_name}")
                };
                let rel = guard.pending_vars_in_group(gid);
                let out_id = c_int::try_from(base_len + rel).map_err(|_| NC_ENOMEM)?;
                guard.pending_vars.push(PendingNc4Var {
                    name: var_name.to_owned(),
                    full_path,
                    group_id: gid,
                    dtype,
                    user_typeid,
                    dim_names,
                    dim_ids,
                    attrs: Vec::new(),
                    chunk_shape: None,
                    shuffle: false,
                    deflate_level: None,
                    fletcher32: false,
                    zstd_level: None,
                    endianness: NcEndianness::Native,
                    no_fill: false,
                    fill_value: None,
                    fill_value_le: None,
                });
                // SAFETY: `write_opt` skips NULL pointers.
                unsafe { write_opt(varidp, out_id) };
                Ok(NC_NOERR)
            }
        }
    })
}

fn add_builder_var(
    builder: &mut NcFileBuilder,
    is_root: bool,
    name: &str,
    path: &str,
    dims: &[netcdf_writer::DimensionId],
    dtype: &NcType,
) -> netcdf_writer::Result<VariableId> {
    macro_rules! def_typed {
        ($t:ty) => {
            if is_root {
                builder.add_variable::<$t>(name, dims)
            } else {
                builder.add_variable_path::<$t>(path, dims)
            }
        };
    }
    match dtype {
        NcType::Byte => def_typed!(i8),
        NcType::UByte => def_typed!(u8),
        NcType::Short => def_typed!(i16),
        NcType::UShort => def_typed!(u16),
        NcType::Int => def_typed!(i32),
        NcType::UInt => def_typed!(u32),
        NcType::Int64 => def_typed!(i64),
        NcType::UInt64 => def_typed!(u64),
        NcType::Float => def_typed!(f32),
        NcType::Double => def_typed!(f64),
        NcType::Char => {
            if is_root {
                builder.add_char_variable(name, dims)
            } else {
                builder.add_char_variable_path(path, dims)
            }
        }
        NcType::String => {
            if is_root {
                builder.add_string_variable(name, dims)
            } else {
                builder.add_string_variable_path(path, dims)
            }
        }
        NcType::Enum { .. }
        | NcType::Compound { .. }
        | NcType::Opaque { .. }
        | NcType::Array { .. }
        | NcType::VLen { .. } => {
            if is_root {
                builder.add_user_defined_variable(name, dims, dtype.clone())
            } else {
                builder.add_user_defined_variable_path(path, dims, dtype.clone())
            }
        }
    }
}

/// Configure storage chunking for a NetCDF-4 variable.
///
/// # Safety
///
/// When `storage == NC_CHUNKED`, `chunksizesp` must hold `ndims` readable entries.
#[no_mangle]
pub unsafe extern "C" fn nc_def_var_chunking(
    ncid: c_int,
    varid: c_int,
    storage: c_int,
    chunksizesp: *const usize,
) -> c_int {
    ffi_guard(|| {
        let (handle, _, gid) = lookup_writable_handle(ncid)?;
        match handle {
            WritableHandle::Write(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                check_define_mode(&guard)?;
                let slot = require_var_slot(&guard, gid, varid)?;
                if !guard.supports_nc4_storage() {
                    return Err(NC_ENOTNC4);
                }
                if guard.vars[slot].has_written_data {
                    return Err(NC_EINVAL);
                }
                match storage {
                    NC_CHUNKED => {
                        let rank = guard.vars[slot].dim_ids.len();
                        // SAFETY: forwarded from enclosing `extern "C"` entrypoint.
                        let chunks = unsafe { parse_chunk_shape(rank, chunksizesp)? };
                        let builder_id = guard.vars[slot].builder_id;
                        guard
                            .builder
                            .set_variable_chunking(builder_id, chunks.clone())
                            .map_err(|e| map_writer_error(&e))?;
                        guard.vars[slot].chunking = Some(chunks);
                        guard.dirty = true;
                        Ok(NC_NOERR)
                    }
                    NC_CONTIGUOUS => {
                        let var = &guard.vars[slot];
                        let has_unlim = var.dim_ids.iter().any(|&d| guard.dims[d].is_unlimited);
                        validate_contiguous(has_unlim, var.chunking.is_some(), var.has_filters())?;
                        guard.dirty = true;
                        Ok(NC_NOERR)
                    }
                    _ => Err(NC_EINVAL),
                }
            }
            WritableHandle::EditClassic(_) => Err(NC_ENOTNC4),
            #[cfg(feature = "netcdf4")]
            WritableHandle::EditNc4(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                if !guard.in_define_mode {
                    return Err(NC_ENOTINDEFINE);
                }
                let pidx = guard.pending_var_index(gid, varid)?.ok_or(NC_EINVAL)?;
                match storage {
                    NC_CHUNKED => {
                        let rank = guard.pending_vars[pidx].dim_ids.len();
                        // SAFETY: forwarded from enclosing `extern "C"` entrypoint.
                        let chunks = unsafe { parse_chunk_shape(rank, chunksizesp)? };
                        guard.pending_vars[pidx].chunk_shape = Some(chunks);
                        Ok(NC_NOERR)
                    }
                    NC_CONTIGUOUS => {
                        let pv = &guard.pending_vars[pidx];
                        let has_unlim = pv.dim_ids.iter().any(|&d| guard.dims[d].is_unlimited);
                        let has_filters = pv.shuffle
                            || pv.deflate_level.is_some()
                            || pv.fletcher32
                            || pv.zstd_level.is_some();
                        validate_contiguous(has_unlim, pv.chunk_shape.is_some(), has_filters)?;
                        Ok(NC_NOERR)
                    }
                    _ => Err(NC_EINVAL),
                }
            }
        }
    })
}

/// Configure shuffle and deflate compression filters for a NetCDF-4 variable.
#[no_mangle]
pub extern "C" fn nc_def_var_deflate(
    ncid: c_int,
    varid: c_int,
    shuffle: c_int,
    deflate: c_int,
    deflate_level: c_int,
) -> c_int {
    ffi_guard(|| {
        let (handle, _, gid) = lookup_writable_handle(ncid)?;
        let level = if deflate != 0 {
            if !(0..=9).contains(&deflate_level) {
                return Err(NC_EINVAL);
            }
            Some(deflate_level as u8)
        } else {
            None
        };
        let shuffle_on = shuffle != 0;
        match handle {
            WritableHandle::Write(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                check_define_mode(&guard)?;
                let slot = require_var_slot(&guard, gid, varid)?;
                if !guard.supports_nc4_storage() {
                    return Err(NC_ENOTNC4);
                }
                if guard.vars[slot].has_written_data || guard.vars[slot].dim_ids.is_empty() {
                    return Err(NC_EINVAL);
                }
                let builder_id = guard.vars[slot].builder_id;
                guard
                    .builder
                    .set_variable_deflate(builder_id, level, shuffle_on)
                    .map_err(|e| map_writer_error(&e))?;
                guard.vars[slot].shuffle = shuffle_on;
                guard.vars[slot].deflate_level = level;
                guard.dirty = true;
                Ok(NC_NOERR)
            }
            WritableHandle::EditClassic(_) => Err(NC_ENOTNC4),
            #[cfg(feature = "netcdf4")]
            WritableHandle::EditNc4(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                if !guard.in_define_mode {
                    return Err(NC_ENOTINDEFINE);
                }
                let pidx = guard.pending_var_index(gid, varid)?.ok_or(NC_EINVAL)?;
                if guard.pending_vars[pidx].dim_ids.is_empty() {
                    return Err(NC_EINVAL);
                }
                guard.pending_vars[pidx].shuffle = shuffle_on;
                guard.pending_vars[pidx].deflate_level = level;
                Ok(NC_NOERR)
            }
        }
    })
}

/// Configure Zstandard compression for a NetCDF-4 variable (`level` in `0..=22`).
#[no_mangle]
pub extern "C" fn nc_def_var_zstd(ncid: c_int, varid: c_int, level: c_int) -> c_int {
    ffi_guard(|| {
        if !(0..=22).contains(&level) {
            return Err(NC_EINVAL);
        }
        let (handle, _, gid) = lookup_writable_handle(ncid)?;
        match handle {
            WritableHandle::Write(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                check_define_mode(&guard)?;
                let slot = require_var_slot(&guard, gid, varid)?;
                if !guard.supports_nc4_storage() {
                    return Err(NC_ENOTNC4);
                }
                if guard.vars[slot].has_written_data || guard.vars[slot].dim_ids.is_empty() {
                    return Err(NC_EINVAL);
                }
                if guard.vars[slot].zstd_synced {
                    return Err(NC_EPERM);
                }
                guard.vars[slot].zstd_level = Some(level);
                guard.dirty = true;
                Ok(NC_NOERR)
            }
            WritableHandle::EditClassic(_) => Err(NC_ENOTNC4),
            #[cfg(feature = "netcdf4")]
            WritableHandle::EditNc4(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                if !guard.in_define_mode {
                    return Err(NC_ENOTINDEFINE);
                }
                let pidx = guard.pending_var_index(gid, varid)?.ok_or(NC_EINVAL)?;
                if guard.pending_vars[pidx].dim_ids.is_empty() {
                    return Err(NC_EINVAL);
                }
                guard.pending_vars[pidx].zstd_level = Some(level);
                Ok(NC_NOERR)
            }
        }
    })
}

/// Alias for `nc_def_var_zstd` matching `<netcdf_filter.h>`.
#[no_mangle]
pub extern "C" fn nc_def_var_zstandard(ncid: c_int, varid: c_int, level: c_int) -> c_int {
    nc_def_var_zstd(ncid, varid, level)
}

/// Configure IEEE-754 lossy quantization (`NC_NOQUANTIZE` or `NC_QUANTIZE_*`) on a float/double variable.
#[no_mangle]
pub extern "C" fn nc_def_var_quantize(
    ncid: c_int,
    varid: c_int,
    quantize_mode: c_int,
    nsd: c_int,
) -> c_int {
    ffi_guard(|| {
        let (handle, _, gid) = lookup_writable_handle(ncid)?;
        match handle {
            WritableHandle::Write(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                check_define_mode(&guard)?;
                let slot = require_var_slot(&guard, gid, varid)?;
                if !guard.is_netcdf4() {
                    return Err(NC_ENOTNC4);
                }
                if guard.vars[slot].has_written_data || guard.vars[slot].quantize_synced {
                    return Err(NC_EINVAL);
                }
                if quantize_mode == NC_NOQUANTIZE {
                    guard.vars[slot].quantize = None;
                    guard.dirty = true;
                    return Ok(NC_NOERR);
                }
                #[cfg(feature = "netcdf4")]
                {
                    let qtype = match guard.vars[slot].dtype {
                        NcType::Float => QuantizeFloatType::F32,
                        NcType::Double => QuantizeFloatType::F64,
                        _ => return Err(NC_EINVAL),
                    };
                    let mode = match quantize_mode {
                        NC_QUANTIZE_BITGROOM => QuantizeMode::BitGroom,
                        NC_QUANTIZE_GRANULARBR => QuantizeMode::GranularBitRound,
                        NC_QUANTIZE_BITROUND => QuantizeMode::BitRound,
                        _ => return Err(NC_EINVAL),
                    };
                    let prec = u8::try_from(nsd).map_err(|_| NC_EINVAL)?;
                    QuantizeConfig::new(mode, prec)
                        .validate(qtype)
                        .map_err(|_| NC_EINVAL)?;
                    guard.vars[slot].quantize = Some((quantize_mode, nsd));
                    guard.dirty = true;
                    Ok(NC_NOERR)
                }
                #[cfg(not(feature = "netcdf4"))]
                {
                    let _ = nsd;
                    Err(NC_ENOTNC4)
                }
            }
            WritableHandle::EditClassic(_) => Err(NC_ENOTNC4),
            #[cfg(feature = "netcdf4")]
            WritableHandle::EditNc4(_) => Err(NC_EINVAL),
        }
    })
}

/// Configure Fletcher-32 checksum filter (`NC_NOCHECKSUM` or `NC_FLETCHER32`) for a NetCDF-4 variable.
#[no_mangle]
pub extern "C" fn nc_def_var_fletcher32(ncid: c_int, varid: c_int, fletcher32: c_int) -> c_int {
    ffi_guard(|| {
        if fletcher32 != NC_NOCHECKSUM && fletcher32 != NC_FLETCHER32 {
            return Err(NC_EINVAL);
        }
        let enabled = fletcher32 == NC_FLETCHER32;
        let (handle, _, gid) = lookup_writable_handle(ncid)?;
        match handle {
            WritableHandle::Write(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                check_define_mode(&guard)?;
                let slot = require_var_slot(&guard, gid, varid)?;
                if !guard.supports_nc4_storage() {
                    return Err(NC_ENOTNC4);
                }
                if guard.vars[slot].has_written_data || guard.vars[slot].dim_ids.is_empty() {
                    return Err(NC_EINVAL);
                }
                let builder_id = guard.vars[slot].builder_id;
                guard
                    .builder
                    .set_variable_fletcher32(builder_id, enabled)
                    .map_err(|e| map_writer_error(&e))?;
                guard.vars[slot].fletcher32 = enabled;
                guard.dirty = true;
                Ok(NC_NOERR)
            }
            WritableHandle::EditClassic(_) => Err(NC_ENOTNC4),
            #[cfg(feature = "netcdf4")]
            WritableHandle::EditNc4(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                if !guard.in_define_mode {
                    return Err(NC_ENOTINDEFINE);
                }
                let pidx = guard.pending_var_index(gid, varid)?.ok_or(NC_EINVAL)?;
                if guard.pending_vars[pidx].dim_ids.is_empty() {
                    return Err(NC_EINVAL);
                }
                guard.pending_vars[pidx].fletcher32 = enabled;
                Ok(NC_NOERR)
            }
        }
    })
}

#[cfg(feature = "netcdf4")]
fn c_endian_to_writer_endian(endian: c_int) -> Result<NcEndianness, c_int> {
    match endian {
        NC_ENDIAN_NATIVE => Ok(NcEndianness::Native),
        NC_ENDIAN_LITTLE => Ok(NcEndianness::Little),
        NC_ENDIAN_BIG => Ok(NcEndianness::Big),
        _ => Err(NC_EINVAL),
    }
}

/// Configure on-disk endianness (`NC_ENDIAN_NATIVE`, `NC_ENDIAN_LITTLE`, `NC_ENDIAN_BIG`) for a NetCDF-4 variable.
#[no_mangle]
pub extern "C" fn nc_def_var_endian(ncid: c_int, varid: c_int, endian: c_int) -> c_int {
    ffi_guard(|| {
        if endian != NC_ENDIAN_NATIVE && endian != NC_ENDIAN_LITTLE && endian != NC_ENDIAN_BIG {
            return Err(NC_EINVAL);
        }
        let (handle, _, gid) = lookup_writable_handle(ncid)?;
        match handle {
            WritableHandle::Write(session) => {
                #[cfg(not(feature = "netcdf4"))]
                {
                    let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                    check_define_mode(&guard)?;
                    let _ = require_var_slot(&guard, gid, varid)?;
                    Err(NC_ENOTNC4)
                }
                #[cfg(feature = "netcdf4")]
                {
                    let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                    check_define_mode(&guard)?;
                    let slot = require_var_slot(&guard, gid, varid)?;
                    if !guard.supports_nc4_storage() {
                        return Err(NC_ENOTNC4);
                    }
                    if guard.vars[slot].has_written_data {
                        return Err(NC_EINVAL);
                    }
                    let enc = c_endian_to_writer_endian(endian)?;
                    let builder_id = guard.vars[slot].builder_id;
                    guard
                        .builder
                        .set_variable_endianness(builder_id, enc)
                        .map_err(|e| map_writer_error(&e))?;
                    guard.vars[slot].endianness = Some(endian);
                    guard.dirty = true;
                    Ok(NC_NOERR)
                }
            }
            WritableHandle::EditClassic(_) => Err(NC_ENOTNC4),
            #[cfg(feature = "netcdf4")]
            WritableHandle::EditNc4(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                if !guard.in_define_mode {
                    return Err(NC_ENOTINDEFINE);
                }
                let pidx = guard.pending_var_index(gid, varid)?.ok_or(NC_EINVAL)?;
                guard.pending_vars[pidx].endianness = c_endian_to_writer_endian(endian)?;
                Ok(NC_NOERR)
            }
        }
    })
}
/// Configure fill mode (`NC_FILL` / `NC_NOFILL`) and optional fill value for a variable.
///
/// # Safety
///
/// When `fill_value` is non-NULL, it must point to one readable element of the variable's native type.
/// (For `NC_STRING`, it must point to a `*const c_char`.)
#[no_mangle]
pub unsafe extern "C" fn nc_def_var_fill(
    ncid: c_int,
    varid: c_int,
    no_fill: c_int,
    fill_value: *const c_void,
) -> c_int {
    ffi_guard(|| {
        if no_fill != NC_FILL && no_fill != 1 && no_fill != NC_NOFILL {
            return Err(NC_EINVAL);
        }
        let is_no_fill = no_fill != NC_FILL;
        let (handle, _, gid) = lookup_writable_handle(ncid)?;
        match handle {
            WritableHandle::Write(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                check_define_mode(&guard)?;
                let slot = require_var_slot(&guard, gid, varid)?;
                if guard.vars[slot].has_written_data {
                    return Err(NC_EINVAL);
                }
                let dtype = guard.vars[slot].dtype.clone();
                if is_no_fill && dtype == NcType::String {
                    return Err(NC_EINVAL);
                }
                let decoded_fill = if fill_value.is_null() {
                    None
                } else {
                    Some(decode_fill_c_void(&dtype, fill_value)?)
                };

                if let Some(attr_val) = decoded_fill {
                    apply_fill_from_attr_value(&mut guard, gid, varid, slot, attr_val)?;
                }
                let builder_id = guard.vars[slot].builder_id;
                guard
                    .builder
                    .set_variable_no_fill(builder_id, is_no_fill)
                    .map_err(|e| map_writer_error(&e))?;
                guard.vars[slot].no_fill = is_no_fill;
                guard.dirty = true;
                Ok(NC_NOERR)
            }
            WritableHandle::EditClassic(_) => Err(NC_ENOTNC4),
            #[cfg(feature = "netcdf4")]
            WritableHandle::EditNc4(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                if !guard.in_define_mode {
                    return Err(NC_ENOTINDEFINE);
                }
                let pidx = guard.pending_var_index(gid, varid)?.ok_or(NC_EINVAL)?;
                let dtype = guard.pending_vars[pidx].dtype.clone();
                if is_no_fill && dtype == NcType::String {
                    return Err(NC_EINVAL);
                }
                if !fill_value.is_null() {
                    let attr_val = decode_fill_c_void(&dtype, fill_value)?;
                    set_pending_nc4_fill(&mut guard.pending_vars[pidx], attr_val)?;
                }
                guard.pending_vars[pidx].no_fill = is_no_fill;
                Ok(NC_NOERR)
            }
        }
    })
}

/// Core generic numeric attribute writer with type conversion and `_FillValue` handling.
///
/// # Safety
///
/// `name` must be NUL-terminated; when `len > 0`, `op` must be readable for `len` elements.
pub(crate) unsafe fn put_att_numeric<Src: NcCastSource>(
    ncid: c_int,
    varid: c_int,
    name: *const c_char,
    xtype: c_int,
    len: usize,
    op: *const Src,
) -> c_int {
    ffi_guard(|| {
        let (handle, _, gid) = lookup_writable_handle(ncid)?;
        let target = nc_type_from_code(xtype)?;
        if target == NcType::Char {
            return Err(NC_ECHAR);
        }
        if target == NcType::String {
            return Err(NC_EBADTYPE);
        }
        let src: &[Src] = if len == 0 {
            &[]
        } else {
            if op.is_null() {
                return Err(NC_EINVAL);
            }
            check_slice_byte_len::<Src>(len)?;
            // SAFETY: caller guarantees `op` holds `len` readable `Src` elements.
            unsafe { std::slice::from_raw_parts(op, len) }
        };
        let (attr_val, range_err) = convert_slice_to_attr(src, &target)?;
        match handle {
            WritableHandle::Write(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                let allow_long = guard.supports_nc4_storage();
                // SAFETY: validated non-NULL inside `read_object_name_for_format`.
                let att_name = unsafe { read_object_name_for_format(name, allow_long)? };
                check_define_mode(&guard)?;
                validate_type_for_session(&guard, &target)?;
                let slot_opt = if varid == NC_GLOBAL {
                    None
                } else {
                    Some(guard.var_slot(gid, varid)?)
                };
                if att_name == "_FillValue" {
                    if let Some(slot) = slot_opt {
                        if nc_type_code(&guard.vars[slot].dtype) != xtype {
                            return Err(NC_EBADTYPE);
                        }
                        if len != 1 {
                            return Err(NC_EINVAL);
                        }
                        apply_fill_from_attr_value(&mut guard, gid, varid, slot, attr_val)?;
                        return Ok(if range_err { NC_ERANGE } else { NC_NOERR });
                    }
                }
                guard.upsert_attr(gid, varid, att_name.to_owned(), attr_val, false)?;
                Ok(if range_err { NC_ERANGE } else { NC_NOERR })
            }
            other => {
                // SAFETY: forwarded from enclosing `extern "C"` entrypoint.
                unsafe { put_attr_for_edit_handle(other, gid, varid, name, attr_val, true)? };
                Ok(if range_err { NC_ERANGE } else { NC_NOERR })
            }
        }
    })
}

pub(crate) unsafe fn put_attr_for_edit_handle(
    handle: WritableHandle,
    gid: u16,
    varid: c_int,
    name: *const c_char,
    attr_val: NcAttrValue,
    allow_classic: bool,
) -> Result<(), c_int> {
    #[cfg(not(feature = "netcdf4"))]
    let _ = gid;
    match handle {
        WritableHandle::EditClassic(session) => {
            if !allow_classic {
                return Err(NC_ENOTNC4);
            }
            // SAFETY: validated non-NULL inside `read_object_name_for_format`.
            let att_name = unsafe { read_object_name_for_format(name, false)? };
            let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
            let (var_name, var_dtype) = if varid == NC_GLOBAL {
                (None, None)
            } else {
                let var = guard.find_var(varid)?;
                (Some(var.name.clone()), Some(var.dtype.clone()))
            };
            let ed = guard.editor_mut()?;
            if !ed.in_define_mode() {
                return Err(NC_ENOTINDEFINE);
            }
            if att_name == "_FillValue" {
                if let Some(ref dtype) = var_dtype {
                    validate_fill_attr(dtype, &attr_val)?;
                }
            }
            ed.set_attribute(
                var_name.as_deref(),
                NcAttribute {
                    name: att_name.to_owned(),
                    value: attr_val,
                },
            )
            .map_err(|e| map_writer_error(&e))?;
            Ok(())
        }
        #[cfg(feature = "netcdf4")]
        WritableHandle::EditNc4(session) => {
            // SAFETY: validated non-NULL inside `read_object_name_for_format`.
            let att_name = unsafe { read_object_name_for_format(name, true)? };
            let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
            if !guard.in_define_mode {
                return Err(NC_ENOTINDEFINE);
            }
            put_nc4_edit_attr(&mut guard, gid, varid, att_name, attr_val)
        }
        WritableHandle::Write(_) => unreachable!("handled by caller"),
    }
}

#[cfg(feature = "netcdf4")]
fn put_nc4_edit_attr(
    guard: &mut Nc4EditSession,
    gid: u16,
    varid: c_int,
    att_name: &str,
    attr_val: NcAttrValue,
) -> Result<(), c_int> {
    if varid != NC_GLOBAL {
        if let Some(pidx) = guard.pending_var_index(gid, varid)? {
            let pv = &mut guard.pending_vars[pidx];
            if att_name == "_FillValue" {
                return set_pending_nc4_fill(pv, attr_val);
            }
            if let Some(existing) = pv.attrs.iter_mut().find(|a| a.name == att_name) {
                existing.value = attr_val;
            } else {
                pv.attrs.push(NcAttribute {
                    name: att_name.to_owned(),
                    value: attr_val,
                });
            }
            return Ok(());
        }
    }
    let target_path = if varid == NC_GLOBAL {
        let p = &guard.group_entry(gid)?.path;
        (!p.is_empty()).then(|| p.clone())
    } else {
        let slot = guard.var_slot(gid, varid)?;
        let var = &guard.vars[slot];
        if att_name == "_FillValue" {
            validate_fill_attr(&var.dtype, &attr_val)?;
        }
        Some(var.full_path.clone())
    };
    let attr_obj = NcAttribute {
        name: att_name.to_owned(),
        value: attr_val,
    };
    guard
        .appender_mut()?
        .set_attribute(target_path.as_deref(), &attr_obj)
        .map_err(|e| map_writer_error(&e))?;
    guard.upsert_attr(gid, varid, attr_obj)
}

/// Core generic numeric variable writer supporting full, `vara`, `vars`, and `var1`.
///
/// # Safety
///
/// Pointer arguments must satisfy the `<netcdf.h>` contract for the selected write mode.
pub(crate) unsafe fn put_var_numeric<Src: NcWriteType + NcCastSource>(
    ncid: c_int,
    varid: c_int,
    expected_code: c_int,
    sel_mode: WriteSel,
    op: *const Src,
) -> c_int {
    ffi_guard(|| {
        let (handle, _, gid) = lookup_writable_handle(ncid)?;
        match handle {
            WritableHandle::Write(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                check_data_mode(&guard)?;
                let slot = require_var_slot(&guard, gid, varid)?;
                let dtype = guard.vars[slot].dtype.clone();
                if dtype == NcType::Char {
                    return Err(NC_ECHAR);
                }
                let var_code = nc_type_code(&dtype);
                if !matches!(
                    dtype,
                    NcType::Byte
                        | NcType::UByte
                        | NcType::Short
                        | NcType::UShort
                        | NcType::Int
                        | NcType::UInt
                        | NcType::Int64
                        | NcType::UInt64
                        | NcType::Float
                        | NcType::Double
                ) {
                    return Err(NC_EBADTYPE);
                }
                // SAFETY: forwarded from enclosing `extern "C"` entrypoint.
                let sel = unsafe { resolve_write_sel(&guard, slot, sel_mode)? };
                if sel.total_elems == 0 {
                    return Ok(NC_NOERR);
                }
                if op.is_null() {
                    return Err(NC_EINVAL);
                }
                check_slice_byte_len::<Src>(sel.total_elems)?;
                // SAFETY: caller guarantees `op` holds `sel.total_elems` readable elements.
                let src = unsafe { std::slice::from_raw_parts(op, sel.total_elems) };
                let builder_id = guard.vars[slot].builder_id;
                let range_err = if var_code == expected_code {
                    match &sel.slice {
                        None => guard.builder.write_variable(builder_id, src),
                        Some(slice_info) => guard
                            .builder
                            .write_variable_slice(builder_id, slice_info, src),
                    }
                    .map_err(|e| map_writer_error(&e))?;
                    false
                } else {
                    let slice = sel.slice.as_ref();
                    match dtype {
                        NcType::Byte => write_converted_typed::<Src, i8>(
                            &mut guard.builder,
                            builder_id,
                            slice,
                            src,
                        )?,
                        NcType::UByte => write_converted_typed::<Src, u8>(
                            &mut guard.builder,
                            builder_id,
                            slice,
                            src,
                        )?,
                        NcType::Short => write_converted_typed::<Src, i16>(
                            &mut guard.builder,
                            builder_id,
                            slice,
                            src,
                        )?,
                        NcType::UShort => write_converted_typed::<Src, u16>(
                            &mut guard.builder,
                            builder_id,
                            slice,
                            src,
                        )?,
                        NcType::Int => write_converted_typed::<Src, i32>(
                            &mut guard.builder,
                            builder_id,
                            slice,
                            src,
                        )?,
                        NcType::UInt => write_converted_typed::<Src, u32>(
                            &mut guard.builder,
                            builder_id,
                            slice,
                            src,
                        )?,
                        NcType::Int64 => write_converted_typed::<Src, i64>(
                            &mut guard.builder,
                            builder_id,
                            slice,
                            src,
                        )?,
                        NcType::UInt64 => write_converted_typed::<Src, u64>(
                            &mut guard.builder,
                            builder_id,
                            slice,
                            src,
                        )?,
                        NcType::Float => write_converted_typed::<Src, f32>(
                            &mut guard.builder,
                            builder_id,
                            slice,
                            src,
                        )?,
                        NcType::Double => write_converted_typed::<Src, f64>(
                            &mut guard.builder,
                            builder_id,
                            slice,
                            src,
                        )?,
                        _ => return Err(NC_EBADTYPE),
                    }
                };
                guard.grow_unlimited_dims(slot, &sel.extents);
                Ok(if range_err { NC_ERANGE } else { NC_NOERR })
            }
            WritableHandle::EditClassic(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                if guard.editor()?.in_define_mode() {
                    return Err(NC_EINDEFINE);
                }
                let (var_name, dtype, shape, unlim) = classic_edit_write_meta(&guard, varid)?;
                if dtype == NcType::Char {
                    return Err(NC_ECHAR);
                }
                let elem_bytes = dtype.size().map_err(|_| NC_EBADTYPE)?;
                let var_code = nc_type_code(&dtype);
                // SAFETY: forwarded from enclosing `extern "C"` entrypoint.
                let Some(sel) =
                    (unsafe { prepare_edit_write_slice(&shape, &unlim, sel_mode, op)? })
                else {
                    return Ok(NC_NOERR);
                };
                // SAFETY: caller guarantees `op` holds `sel.total_elems` readable elements.
                let src = unsafe { std::slice::from_raw_parts(op, sel.total_elems) };
                let (be_bytes, range_err) = convert_slice_to_wire_bytes(src, &dtype, true)?;
                let ed = guard.editor_mut()?;
                dispatch_edit_strided_write(&sel, &shape, elem_bytes, |org, shp, range| {
                    ed.write_variable_be_bytes(&var_name, org, shp, &be_bytes[range])
                        .map_err(|e| map_writer_error(&e))
                })?;
                let report_range = range_err && var_code != expected_code;
                Ok(if report_range { NC_ERANGE } else { NC_NOERR })
            }
            #[cfg(feature = "netcdf4")]
            WritableHandle::EditNc4(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                if guard.in_define_mode {
                    return Err(NC_EINDEFINE);
                }
                let (var_dtype, var_path, shape, unlim) = guard.var_meta_and_shape(gid, varid)?;
                if var_dtype == NcType::Char {
                    return Err(NC_ECHAR);
                }
                let elem_bytes = var_dtype.size().map_err(|_| NC_EBADTYPE)?;
                let var_code = nc_type_code(&var_dtype);
                // SAFETY: forwarded from enclosing `extern "C"` entrypoint.
                let Some(sel) =
                    (unsafe { prepare_edit_write_slice(&shape, &unlim, sel_mode, op)? })
                else {
                    return Ok(NC_NOERR);
                };
                // SAFETY: caller guarantees `op` holds `sel.total_elems` readable elements.
                let src = unsafe { std::slice::from_raw_parts(op, sel.total_elems) };
                let (le_bytes, range_err) = convert_slice_to_wire_bytes(src, &var_dtype, false)?;
                let app = guard.appender_mut()?;
                dispatch_edit_strided_write(&sel, &shape, elem_bytes, |org, shp, range| {
                    app.write_region_bytes(&var_path, var_dtype.clone(), org, shp, &le_bytes[range])
                        .map_err(|e| map_writer_error(&e))
                })?;
                guard.grow_unlimited_dims(gid, varid, &sel.extents)?;
                let report_range = range_err && var_code != expected_code;
                Ok(if report_range { NC_ERANGE } else { NC_NOERR })
            }
        }
    })
}

macro_rules! define_numeric_write_fns {
    ($ty:ty, $nc_code:expr, $var_fn:ident, $vara_fn:ident, $vars_fn:ident, $var1_fn:ident, $att_fn:ident) => {
        /// Write all elements of a variable with type conversion.
        ///
        /// # Safety
        ///
        /// `op` must be readable for the variable's current element count.
        #[no_mangle]
        pub unsafe extern "C" fn $var_fn(ncid: c_int, varid: c_int, op: *const $ty) -> c_int {
            // SAFETY: delegates pointer checks and writes to `put_var_numeric`.
            unsafe { put_var_numeric::<$ty>(ncid, varid, $nc_code, WriteSel::Full, op) }
        }

        /// Write a contiguous hyperslab of a variable with type conversion.
        ///
        /// # Safety
        ///
        /// `startp` and `countp` must hold `ndims` entries; `op` must hold the selected count.
        #[no_mangle]
        pub unsafe extern "C" fn $vara_fn(
            ncid: c_int,
            varid: c_int,
            startp: *const usize,
            countp: *const usize,
            op: *const $ty,
        ) -> c_int {
            // SAFETY: delegates pointer checks and writes to `put_var_numeric`.
            unsafe {
                put_var_numeric::<$ty>(
                    ncid,
                    varid,
                    $nc_code,
                    WriteSel::Slice {
                        startp,
                        countp,
                        stridep: ptr::null(),
                    },
                    op,
                )
            }
        }

        /// Write a strided hyperslab of a variable with type conversion.
        ///
        /// # Safety
        ///
        /// `startp`, `countp`, and optional `stridep` must hold `ndims` entries; `op` must hold the selected count.
        #[no_mangle]
        pub unsafe extern "C" fn $vars_fn(
            ncid: c_int,
            varid: c_int,
            startp: *const usize,
            countp: *const usize,
            stridep: *const isize,
            op: *const $ty,
        ) -> c_int {
            // SAFETY: delegates pointer checks and writes to `put_var_numeric`.
            unsafe {
                put_var_numeric::<$ty>(
                    ncid,
                    varid,
                    $nc_code,
                    WriteSel::Slice {
                        startp,
                        countp,
                        stridep,
                    },
                    op,
                )
            }
        }

        /// Write a single element of a variable with type conversion.
        ///
        /// # Safety
        ///
        /// When rank > 0, `indexp` must hold `ndims` entries; `op` must point to one readable element.
        #[no_mangle]
        pub unsafe extern "C" fn $var1_fn(
            ncid: c_int,
            varid: c_int,
            indexp: *const usize,
            op: *const $ty,
        ) -> c_int {
            // SAFETY: delegates pointer checks and writes to `put_var_numeric`.
            unsafe { put_var_numeric::<$ty>(ncid, varid, $nc_code, WriteSel::Index { indexp }, op) }
        }

        /// Write a numeric attribute converting from the caller's type into `xtype`.
        ///
        /// # Safety
        ///
        /// `name` must be NUL-terminated; when `len > 0`, `op` must hold `len` readable elements.
        #[no_mangle]
        pub unsafe extern "C" fn $att_fn(
            ncid: c_int,
            varid: c_int,
            name: *const c_char,
            xtype: c_int,
            len: usize,
            op: *const $ty,
        ) -> c_int {
            // SAFETY: delegates pointer checks and conversion to `put_att_numeric`.
            unsafe { put_att_numeric::<$ty>(ncid, varid, name, xtype, len, op) }
        }
    };
}

define_numeric_write_fns!(
    c_schar,
    NC_BYTE,
    nc_put_var_schar,
    nc_put_vara_schar,
    nc_put_vars_schar,
    nc_put_var1_schar,
    nc_put_att_schar
);
define_numeric_write_fns!(
    c_uchar,
    NC_UBYTE,
    nc_put_var_uchar,
    nc_put_vara_uchar,
    nc_put_vars_uchar,
    nc_put_var1_uchar,
    nc_put_att_uchar
);
define_numeric_write_fns!(
    c_short,
    NC_SHORT,
    nc_put_var_short,
    nc_put_vara_short,
    nc_put_vars_short,
    nc_put_var1_short,
    nc_put_att_short
);
define_numeric_write_fns!(
    c_ushort,
    NC_USHORT,
    nc_put_var_ushort,
    nc_put_vara_ushort,
    nc_put_vars_ushort,
    nc_put_var1_ushort,
    nc_put_att_ushort
);
define_numeric_write_fns!(
    c_int,
    NC_INT,
    nc_put_var_int,
    nc_put_vara_int,
    nc_put_vars_int,
    nc_put_var1_int,
    nc_put_att_int
);
define_numeric_write_fns!(
    c_uint,
    NC_UINT,
    nc_put_var_uint,
    nc_put_vara_uint,
    nc_put_vars_uint,
    nc_put_var1_uint,
    nc_put_att_uint
);
define_numeric_write_fns!(
    c_longlong,
    NC_INT64,
    nc_put_var_longlong,
    nc_put_vara_longlong,
    nc_put_vars_longlong,
    nc_put_var1_longlong,
    nc_put_att_longlong
);
define_numeric_write_fns!(
    c_ulonglong,
    NC_UINT64,
    nc_put_var_ulonglong,
    nc_put_vara_ulonglong,
    nc_put_vars_ulonglong,
    nc_put_var1_ulonglong,
    nc_put_att_ulonglong
);
define_numeric_write_fns!(
    f32,
    NC_FLOAT,
    nc_put_var_float,
    nc_put_vara_float,
    nc_put_vars_float,
    nc_put_var1_float,
    nc_put_att_float
);
define_numeric_write_fns!(
    f64,
    NC_DOUBLE,
    nc_put_var_double,
    nc_put_vara_double,
    nc_put_vars_double,
    nc_put_var1_double,
    nc_put_att_double
);

/// Shared `NC_CHAR` variable writer.
///
/// # Safety
///
/// Pointer arguments follow the `<netcdf.h>` contract for the selected write mode.
pub(crate) unsafe fn put_var_text(
    ncid: c_int,
    varid: c_int,
    sel_mode: WriteSel,
    tp: *const c_char,
) -> c_int {
    ffi_guard(|| {
        let (handle, _, gid) = lookup_writable_handle(ncid)?;
        match handle {
            WritableHandle::Write(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                check_data_mode(&guard)?;
                let slot = require_var_slot(&guard, gid, varid)?;
                if guard.vars[slot].dtype != NcType::Char {
                    return Err(NC_ECHAR);
                }
                // SAFETY: forwarded from enclosing `extern "C"` entrypoint.
                let sel = unsafe { resolve_write_sel(&guard, slot, sel_mode)? };
                if sel.total_elems == 0 {
                    return Ok(NC_NOERR);
                }
                if tp.is_null() {
                    return Err(NC_EINVAL);
                }
                check_slice_byte_len::<u8>(sel.total_elems)?;
                // SAFETY: caller guarantees `tp` holds `sel.total_elems` readable bytes.
                let bytes = unsafe { std::slice::from_raw_parts(tp.cast::<u8>(), sel.total_elems) };
                let builder_id = guard.vars[slot].builder_id;
                match &sel.slice {
                    None => guard.builder.write_char_variable(builder_id, bytes),
                    Some(slice_info) => guard
                        .builder
                        .write_char_variable_slice(builder_id, slice_info, bytes),
                }
                .map_err(|e| map_writer_error(&e))?;
                guard.grow_unlimited_dims(slot, &sel.extents);
                Ok(NC_NOERR)
            }
            WritableHandle::EditClassic(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                if guard.editor()?.in_define_mode() {
                    return Err(NC_EINDEFINE);
                }
                let (var_name, dtype, shape, unlim) = classic_edit_write_meta(&guard, varid)?;
                if dtype != NcType::Char {
                    return Err(NC_ECHAR);
                }
                // SAFETY: forwarded from enclosing `extern "C"` entrypoint.
                let Some(sel) = (unsafe {
                    prepare_edit_write_slice(&shape, &unlim, sel_mode, tp.cast::<u8>())?
                }) else {
                    return Ok(NC_NOERR);
                };
                // SAFETY: caller guarantees `tp` holds `sel.total_elems` readable bytes.
                let bytes = unsafe { std::slice::from_raw_parts(tp.cast::<u8>(), sel.total_elems) };
                let ed = guard.editor_mut()?;
                dispatch_edit_strided_write(&sel, &shape, 1, |org, shp, range| {
                    ed.write_variable_be_bytes(&var_name, org, shp, &bytes[range])
                        .map_err(|e| map_writer_error(&e))
                })?;
                Ok(NC_NOERR)
            }
            #[cfg(feature = "netcdf4")]
            WritableHandle::EditNc4(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                if guard.in_define_mode {
                    return Err(NC_EINDEFINE);
                }
                let (dtype, var_path, shape, unlim) = guard.var_meta_and_shape(gid, varid)?;
                if dtype != NcType::Char {
                    return Err(NC_ECHAR);
                }
                // SAFETY: forwarded from enclosing `extern "C"` entrypoint.
                let Some(sel) = (unsafe {
                    prepare_edit_write_slice(&shape, &unlim, sel_mode, tp.cast::<u8>())?
                }) else {
                    return Ok(NC_NOERR);
                };
                // SAFETY: caller guarantees `tp` holds `sel.total_elems` readable bytes.
                let bytes = unsafe { std::slice::from_raw_parts(tp.cast::<u8>(), sel.total_elems) };
                let app = guard.appender_mut()?;
                dispatch_edit_strided_write(&sel, &shape, 1, |org, shp, range| {
                    app.write_region_bytes(&var_path, NcType::Char, org, shp, &bytes[range])
                        .map_err(|e| map_writer_error(&e))
                })?;
                guard.grow_unlimited_dims(gid, varid, &sel.extents)?;
                Ok(NC_NOERR)
            }
        }
    })
}

/// Write all bytes of an `NC_CHAR` variable.
///
/// # Safety
///
/// `tp` must hold the variable's total byte count.
#[no_mangle]
pub unsafe extern "C" fn nc_put_var_text(ncid: c_int, varid: c_int, tp: *const c_char) -> c_int {
    // SAFETY: delegated to `put_var_text`.
    unsafe { put_var_text(ncid, varid, WriteSel::Full, tp) }
}

/// Write a contiguous hyperslab of an `NC_CHAR` variable.
///
/// # Safety
///
/// `startp`, `countp`, and `tp` must satisfy `<netcdf.h>` size guarantees.
#[no_mangle]
pub unsafe extern "C" fn nc_put_vara_text(
    ncid: c_int,
    varid: c_int,
    startp: *const usize,
    countp: *const usize,
    tp: *const c_char,
) -> c_int {
    // SAFETY: delegated to `put_var_text`.
    unsafe {
        put_var_text(
            ncid,
            varid,
            WriteSel::Slice {
                startp,
                countp,
                stridep: ptr::null(),
            },
            tp,
        )
    }
}

/// Write a strided hyperslab of an `NC_CHAR` variable.
///
/// # Safety
///
/// `startp`, `countp`, optional `stridep`, and `tp` must satisfy `<netcdf.h>` size guarantees.
#[no_mangle]
pub unsafe extern "C" fn nc_put_vars_text(
    ncid: c_int,
    varid: c_int,
    startp: *const usize,
    countp: *const usize,
    stridep: *const isize,
    tp: *const c_char,
) -> c_int {
    // SAFETY: delegated to `put_var_text`.
    unsafe {
        put_var_text(
            ncid,
            varid,
            WriteSel::Slice {
                startp,
                countp,
                stridep,
            },
            tp,
        )
    }
}

/// Write a single byte of an `NC_CHAR` variable.
///
/// # Safety
///
/// When rank > 0, `indexp` must hold `ndims` entries; `tp` must point to one readable byte.
#[no_mangle]
pub unsafe extern "C" fn nc_put_var1_text(
    ncid: c_int,
    varid: c_int,
    indexp: *const usize,
    tp: *const c_char,
) -> c_int {
    // SAFETY: delegated to `put_var_text`.
    unsafe { put_var_text(ncid, varid, WriteSel::Index { indexp }, tp) }
}

/// Write an `NC_CHAR` attribute from `len` raw UTF-8 bytes (without appending a NUL terminator).
///
/// # Safety
///
/// `name` must be NUL-terminated; when `len > 0`, `op` must hold `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn nc_put_att_text(
    ncid: c_int,
    varid: c_int,
    name: *const c_char,
    len: usize,
    op: *const c_char,
) -> c_int {
    ffi_guard(|| {
        let (handle, _, gid) = lookup_writable_handle(ncid)?;
        let bytes: &[u8] = if len == 0 {
            &[]
        } else {
            if op.is_null() {
                return Err(NC_EINVAL);
            }
            check_slice_byte_len::<u8>(len)?;
            // SAFETY: caller guarantees `op` holds `len` readable bytes.
            unsafe { std::slice::from_raw_parts(op.cast::<u8>(), len) }
        };
        let text = std::str::from_utf8(bytes)
            .map_err(|_| NC_EINVAL)?
            .to_owned();
        let attr_val = NcAttrValue::Chars(text);
        match handle {
            WritableHandle::Write(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                let allow_long = guard.supports_nc4_storage();
                // SAFETY: validated non-NULL inside `read_object_name_for_format`.
                let att_name = unsafe { read_object_name_for_format(name, allow_long)? };
                check_define_mode(&guard)?;
                if att_name == "_FillValue" && varid != NC_GLOBAL {
                    let slot = guard.var_slot(gid, varid)?;
                    if guard.vars[slot].dtype != NcType::Char {
                        return Err(NC_EBADTYPE);
                    }
                    if len != 1 {
                        return Err(NC_EINVAL);
                    }
                    apply_fill_from_attr_value(&mut guard, gid, varid, slot, attr_val)?;
                    return Ok(NC_NOERR);
                }
                guard.upsert_attr(gid, varid, att_name.to_owned(), attr_val, false)?;
                Ok(NC_NOERR)
            }
            other => {
                // SAFETY: forwarded from enclosing `extern "C"` entrypoint.
                unsafe { put_attr_for_edit_handle(other, gid, varid, name, attr_val, true)? };
                Ok(NC_NOERR)
            }
        }
    })
}

/// Shared `NC_STRING` variable writer.
///
/// # Safety
///
/// Pointer arguments follow the `<netcdf.h>` contract for the selected write mode.
pub(crate) unsafe fn put_var_string(
    ncid: c_int,
    varid: c_int,
    sel_mode: WriteSel,
    op: *const *const c_char,
) -> c_int {
    ffi_guard(|| {
        let (handle, _, gid) = lookup_writable_handle(ncid)?;
        match handle {
            WritableHandle::Write(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                check_data_mode(&guard)?;
                let slot = require_var_slot(&guard, gid, varid)?;
                let dtype = guard.vars[slot].dtype.clone();
                if dtype == NcType::Char {
                    return Err(NC_ECHAR);
                }
                if dtype != NcType::String {
                    return Err(NC_EBADTYPE);
                }
                // SAFETY: forwarded from enclosing `extern "C"` entrypoint.
                let sel = unsafe { resolve_write_sel(&guard, slot, sel_mode)? };
                if sel.total_elems == 0 {
                    return Ok(NC_NOERR);
                }
                // SAFETY: validated inside `read_c_string_slice`.
                let items = unsafe { read_c_string_slice(op, sel.total_elems)? };
                let builder_id = guard.vars[slot].builder_id;
                match &sel.slice {
                    None => guard.builder.write_string_variable(builder_id, &items),
                    Some(slice_info) => guard
                        .builder
                        .write_string_variable_slice(builder_id, slice_info, &items),
                }
                .map_err(|e| map_writer_error(&e))?;
                guard.grow_unlimited_dims(slot, &sel.extents);
                Ok(NC_NOERR)
            }
            WritableHandle::EditClassic(_) => Err(NC_ENOTNC4),
            #[cfg(feature = "netcdf4")]
            WritableHandle::EditNc4(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                if guard.in_define_mode {
                    return Err(NC_EINDEFINE);
                }
                let (dtype, var_path, shape, unlim) = guard.var_meta_and_shape(gid, varid)?;
                if dtype == NcType::Char {
                    return Err(NC_ECHAR);
                }
                if dtype != NcType::String {
                    return Err(NC_EBADTYPE);
                }
                // SAFETY: forwarded from enclosing `extern "C"` entrypoint.
                let Some(sel) =
                    (unsafe { prepare_edit_write_slice(&shape, &unlim, sel_mode, op)? })
                else {
                    return Ok(NC_NOERR);
                };
                // SAFETY: validated inside `read_c_string_slice`.
                let items = unsafe { read_c_string_slice(op, sel.total_elems)? };
                let app = guard.appender_mut()?;
                dispatch_edit_strided_write(&sel, &shape, 1, |org, shp, range| {
                    app.write_string_region(&var_path, org, shp, &items[range])
                        .map_err(|e| map_writer_error(&e))
                })?;
                guard.grow_unlimited_dims(gid, varid, &sel.extents)?;
                Ok(NC_NOERR)
            }
        }
    })
}

/// Write all elements of an `NC_STRING` variable.
///
/// # Safety
///
/// `op` must hold the variable's total count of readable NUL-terminated string pointers.
#[no_mangle]
pub unsafe extern "C" fn nc_put_var_string(
    ncid: c_int,
    varid: c_int,
    op: *const *const c_char,
) -> c_int {
    // SAFETY: delegated to `put_var_string`.
    unsafe { put_var_string(ncid, varid, WriteSel::Full, op) }
}

/// Write a contiguous hyperslab of an `NC_STRING` variable.
///
/// # Safety
///
/// `startp`, `countp`, and `op` must satisfy `<netcdf.h>` size guarantees.
#[no_mangle]
pub unsafe extern "C" fn nc_put_vara_string(
    ncid: c_int,
    varid: c_int,
    startp: *const usize,
    countp: *const usize,
    op: *const *const c_char,
) -> c_int {
    // SAFETY: delegated to `put_var_string`.
    unsafe {
        put_var_string(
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

/// Write a strided hyperslab of an `NC_STRING` variable.
///
/// # Safety
///
/// `startp`, `countp`, optional `stridep`, and `op` must satisfy `<netcdf.h>` size guarantees.
#[no_mangle]
pub unsafe extern "C" fn nc_put_vars_string(
    ncid: c_int,
    varid: c_int,
    startp: *const usize,
    countp: *const usize,
    stridep: *const isize,
    op: *const *const c_char,
) -> c_int {
    // SAFETY: delegated to `put_var_string`.
    unsafe {
        put_var_string(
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

/// Write a single element of an `NC_STRING` variable.
///
/// # Safety
///
/// When rank > 0, `indexp` must hold `ndims` entries; `op` must point to one readable string pointer.
#[no_mangle]
pub unsafe extern "C" fn nc_put_var1_string(
    ncid: c_int,
    varid: c_int,
    indexp: *const usize,
    op: *const *const c_char,
) -> c_int {
    // SAFETY: delegated to `put_var_string`.
    unsafe { put_var_string(ncid, varid, WriteSel::Index { indexp }, op) }
}

/// Write a NetCDF-4 `NC_STRING` attribute from `len` NUL-terminated C string pointers.
///
/// # Safety
///
/// `name` must be NUL-terminated; when `len > 0`, `op` must hold `len` readable string pointers.
#[no_mangle]
pub unsafe extern "C" fn nc_put_att_string(
    ncid: c_int,
    varid: c_int,
    name: *const c_char,
    len: usize,
    op: *const *const c_char,
) -> c_int {
    ffi_guard(|| {
        let (handle, _, gid) = lookup_writable_handle(ncid)?;
        // SAFETY: validated inside `read_c_string_slice`.
        let items = unsafe { read_c_string_slice(op, len)? };
        let attr_val = NcAttrValue::Strings(items);
        match handle {
            WritableHandle::Write(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                let allow_long = guard.supports_nc4_storage();
                // SAFETY: validated non-NULL inside `read_object_name_for_format`.
                let att_name = unsafe { read_object_name_for_format(name, allow_long)? };
                check_define_mode(&guard)?;
                if !guard.is_netcdf4() {
                    return Err(NC_ENOTNC4);
                }
                if att_name == "_FillValue" && varid != NC_GLOBAL {
                    let slot = guard.var_slot(gid, varid)?;
                    if guard.vars[slot].dtype != NcType::String {
                        return Err(NC_EBADTYPE);
                    }
                    if len != 1 {
                        return Err(NC_EINVAL);
                    }
                    apply_fill_from_attr_value(&mut guard, gid, varid, slot, attr_val)?;
                    return Ok(NC_NOERR);
                }
                guard.upsert_attr(gid, varid, att_name.to_owned(), attr_val, false)?;
                Ok(NC_NOERR)
            }
            other => {
                // SAFETY: forwarded from enclosing `extern "C"` entrypoint.
                unsafe { put_attr_for_edit_handle(other, gid, varid, name, attr_val, false)? };
                Ok(NC_NOERR)
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_fill_c_void_rejects_oversized_udt_array() {
        let oversized_array = NcType::Array {
            base: Box::new(NcType::Double),
            dims: vec![(isize::MAX as u64 / 8) + 1],
        };
        let dummy = [0u8; 8];
        assert_eq!(
            decode_fill_c_void(&oversized_array, dummy.as_ptr().cast::<c_void>()),
            Err(NC_ENOMEM)
        );
    }
}
