//! Variable and attribute read C-ABI entrypoints with type conversion and string management.

use std::ffi::{
    c_char, c_int, c_longlong, c_schar, c_short, c_uchar, c_uint, c_ulonglong, c_ushort, CString,
};
use std::ptr;

use netcdf_core::{NcAttrValue, NcSliceInfo, NcSliceInfoElem, NcType};
use netcdf_reader::NcReadable;

use crate::constants::{
    map_reader_error, map_writer_error, nc_type_code, NC_EBADTYPE, NC_ECHAR, NC_EEDGE, NC_EINVAL,
    NC_EINVALCOORDS, NC_ENOMEM, NC_ERANGE, NC_ESTRIDE, NC_NOERR,
};
use crate::convert::{convert_attr_numeric, convert_slice, NcCastFrom};
use crate::ffi_guard;
use crate::handles::{lookup_read_target, ClassicEditSession, ReadTarget};
use crate::inquiry::read_c_str;

/// Validated hyperslab selection, total element count, and resulting extents.
pub(crate) struct ResolvedSelection {
    pub(crate) slice: Option<NcSliceInfo>,
    pub(crate) total_elems: usize,
    pub(crate) extents: Vec<u64>,
}

/// Guard `from_raw_parts(_mut)` against byte lengths exceeding `isize::MAX`.
pub(crate) fn check_slice_byte_len<T>(len: usize) -> Result<(), c_int> {
    let bytes = len.checked_mul(std::mem::size_of::<T>()).ok_or(NC_ENOMEM)?;
    if bytes > isize::MAX as usize {
        return Err(NC_ENOMEM);
    }
    Ok(())
}

/// Allocate a NUL-terminated C string via Rust's allocator (freed by `nc_free_string`).
pub(crate) fn alloc_c_string(bytes: &[u8]) -> Result<*mut c_char, c_int> {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    let head = bytes.get(..end).unwrap_or(b"");
    let cstr = CString::new(head).map_err(|_| NC_EINVAL)?;
    Ok(cstr.into_raw())
}

/// Write raw byte vectors as heap-allocated C strings into `out`, freeing all
/// prior allocations on error so callers never leak memory.
///
/// # Safety
///
/// `out` must be non-NULL and writable for `items.len()` `*mut c_char` slots.
unsafe fn write_c_string_array(items: Vec<Vec<u8>>, out: *mut *mut c_char) -> Result<(), c_int> {
    let mut written = 0usize;
    for item in items {
        match alloc_c_string(&item) {
            Ok(ptr) => {
                // SAFETY: caller guarantees `out` has `items.len()` writable slots.
                unsafe { ptr::write(out.add(written), ptr) };
                written += 1;
            }
            Err(err) => {
                for idx in 0..written {
                    // SAFETY: each slot `0..written` holds a live `CString::into_raw` pointer.
                    unsafe {
                        let slot = out.add(idx);
                        let ptr = ptr::read(slot);
                        if !ptr.is_null() {
                            drop(CString::from_raw(ptr));
                            ptr::write(slot, ptr::null_mut());
                        }
                    }
                }
                return Err(err);
            }
        }
    }
    Ok(())
}

/// Build and bounds-check an `NcSliceInfo` from optional C hyperslab pointers.
///
/// When `for_write` is true, unlimited dimensions may grow past their current extent.
///
/// # Safety
///
/// When `startp` / `countp` / `stridep` are non-NULL and `shape` is non-empty,
/// they must be readable for `shape.len()` elements.
pub(crate) unsafe fn resolve_selection(
    shape: &[u64],
    is_unlimited: &[bool],
    startp: *const usize,
    countp: *const usize,
    stridep: *const isize,
    use_slice: bool,
    for_write: bool,
) -> Result<ResolvedSelection, c_int> {
    if !use_slice || shape.is_empty() {
        let mut total = 1usize;
        for &dim in shape {
            let dim_usize = usize::try_from(dim).map_err(|_| NC_ENOMEM)?;
            total = total.checked_mul(dim_usize).ok_or(NC_ENOMEM)?;
        }
        return Ok(ResolvedSelection {
            slice: None,
            total_elems: total,
            extents: shape.to_vec(),
        });
    }
    if startp.is_null() || countp.is_null() {
        return Err(NC_EINVAL);
    }
    // SAFETY: caller guarantees non-NULL pointers are readable for `shape.len()` elements.
    let starts = unsafe { std::slice::from_raw_parts(startp, shape.len()) };
    // SAFETY: caller guarantees non-NULL pointers are readable for `shape.len()` elements.
    let counts = unsafe { std::slice::from_raw_parts(countp, shape.len()) };
    let strides = if stridep.is_null() {
        None
    } else {
        // SAFETY: caller guarantees non-NULL `stridep` is readable for `shape.len()` elements.
        Some(unsafe { std::slice::from_raw_parts(stridep, shape.len()) })
    };

    let mut selections = Vec::with_capacity(shape.len());
    let mut extents = shape.to_vec();
    let mut total_elems = 1usize;
    let mut empty = false;
    for (axis, &dim_len) in shape.iter().enumerate() {
        let start = starts[axis] as u64;
        let count = counts[axis];
        let step_signed = strides.map_or(1isize, |s| s[axis]);
        if step_signed <= 0 {
            return Err(NC_ESTRIDE);
        }
        let step = step_signed as u64;
        let can_grow = for_write && is_unlimited.get(axis).copied().unwrap_or(false);
        if count == 0 {
            if !can_grow && start > dim_len {
                return Err(NC_EINVALCOORDS);
            }
            empty = true;
            continue;
        }
        if !can_grow && start >= dim_len {
            return Err(NC_EINVALCOORDS);
        }
        let span = ((count - 1) as u64).checked_mul(step).ok_or(NC_EEDGE)?;
        let last = start.checked_add(span).ok_or(NC_EEDGE)?;
        if !can_grow && last >= dim_len {
            return Err(NC_EEDGE);
        }
        let end = last.checked_add(1).ok_or(NC_EEDGE)?;
        if can_grow && end > extents[axis] {
            extents[axis] = end;
        }
        total_elems = total_elems.checked_mul(count).ok_or(NC_ENOMEM)?;
        selections.push(NcSliceInfoElem::Slice { start, end, step });
    }
    if empty {
        return Ok(ResolvedSelection {
            slice: None,
            total_elems: 0,
            extents: shape.to_vec(),
        });
    }
    Ok(ResolvedSelection {
        slice: Some(NcSliceInfo { selections }),
        total_elems,
        extents,
    })
}

pub(crate) type OriginShapeSteps = (Vec<u64>, Vec<u64>, Vec<u64>);

pub(crate) fn extract_origin_shape_steps(
    slice: Option<&NcSliceInfo>,
    shape: &[u64],
) -> Result<OriginShapeSteps, c_int> {
    let Some(slice) = slice else {
        return Ok((vec![0; shape.len()], shape.to_vec(), vec![1; shape.len()]));
    };
    let mut origin = Vec::with_capacity(slice.selections.len());
    let mut out_shape = Vec::with_capacity(slice.selections.len());
    let mut steps = Vec::with_capacity(slice.selections.len());
    for elem in &slice.selections {
        match *elem {
            NcSliceInfoElem::Index(idx) => {
                origin.push(idx);
                out_shape.push(1);
                steps.push(1);
            }
            NcSliceInfoElem::Slice { start, end, step } => {
                let count = if start >= end {
                    0
                } else {
                    (end - start).div_ceil(step)
                };
                origin.push(start);
                out_shape.push(count);
                steps.push(step);
            }
        }
    }
    Ok((origin, out_shape, steps))
}

fn access_strided_slabs(
    origin: &[u64],
    shape: &[u64],
    steps: &[u64],
    elem_bytes: usize,
    mut on_chunk: impl FnMut(&[u64], &[u64], std::ops::Range<usize>) -> Result<(), c_int>,
) -> Result<(), c_int> {
    if shape.contains(&0) {
        return Ok(());
    }
    if steps.iter().all(|&s| s == 1) || shape.is_empty() {
        let elems = shape.iter().try_fold(1usize, |acc, &d| {
            let du = usize::try_from(d).map_err(|_| NC_ENOMEM)?;
            acc.checked_mul(du).ok_or(NC_ENOMEM)
        })?;
        let total = elems.checked_mul(elem_bytes).ok_or(NC_ENOMEM)?;
        return on_chunk(origin, shape, 0..total);
    }
    let rank = shape.len();
    let mut split = rank;
    while split > 0 && steps[split - 1] == 1 {
        split -= 1;
    }
    let inner_elems = shape[split..].iter().try_fold(1usize, |acc, &d| {
        let du = usize::try_from(d).map_err(|_| NC_ENOMEM)?;
        acc.checked_mul(du).ok_or(NC_ENOMEM)
    })?;
    let inner_bytes = inner_elems.checked_mul(elem_bytes).ok_or(NC_ENOMEM)?;
    let outer_elems = shape[..split].iter().try_fold(1usize, |acc, &d| {
        let du = usize::try_from(d).map_err(|_| NC_ENOMEM)?;
        acc.checked_mul(du).ok_or(NC_ENOMEM)
    })?;
    let _ = outer_elems.checked_mul(inner_bytes).ok_or(NC_ENOMEM)?;
    if outer_elems == 0 || inner_bytes == 0 {
        return Ok(());
    }
    let mut coords = vec![0u64; split];
    let mut cur_origin = origin.to_vec();
    let mut cur_shape = vec![1u64; rank];
    cur_shape[split..].copy_from_slice(&shape[split..]);
    let mut off = 0usize;
    loop {
        for axis in 0..split {
            cur_origin[axis] = origin[axis] + coords[axis] * steps[axis];
        }
        let end = off + inner_bytes;
        on_chunk(&cur_origin, &cur_shape, off..end)?;
        off = end;
        if !netcdf_core::advance_row_major_coords(&mut coords, &shape[..split]) {
            break;
        }
    }
    Ok(())
}

pub(crate) fn for_each_strided_write_chunk(
    origin: &[u64],
    shape: &[u64],
    steps: &[u64],
    elem_bytes: usize,
    on_chunk: impl FnMut(&[u64], &[u64], std::ops::Range<usize>) -> Result<(), c_int>,
) -> Result<(), c_int> {
    access_strided_slabs(origin, shape, steps, elem_bytes, on_chunk)
}

fn read_classic_edit_be_bytes(
    guard: &mut netcdf_writer::ClassicFileEditor<std::fs::File>,
    var_name: &str,
    full_shape: &[u64],
    slice: Option<&NcSliceInfo>,
    elem_bytes: usize,
    total_elems: usize,
) -> Result<Vec<u8>, c_int> {
    let (origin, shape, steps) = extract_origin_shape_steps(slice, full_shape)?;
    let total_bytes = total_elems.checked_mul(elem_bytes).ok_or(NC_ENOMEM)?;
    let mut out = vec![0u8; total_bytes];
    access_strided_slabs(&origin, &shape, &steps, elem_bytes, |org, shp, range| {
        guard
            .read_variable_be_bytes_into(var_name, org, shp, &mut out[range])
            .map_err(|e| map_writer_error(&e))
    })?;
    Ok(out)
}

pub(crate) unsafe fn resolve_read_sel(
    shape: &[u64],
    sel: ReadSel,
) -> Result<ResolvedSelection, c_int> {
    // SAFETY: pointer validity is forwarded from the enclosing `extern "C"` entrypoint.
    unsafe {
        match sel {
            ReadSel::Full => resolve_selection(
                shape,
                &[],
                ptr::null(),
                ptr::null(),
                ptr::null(),
                false,
                false,
            ),
            ReadSel::Slice {
                startp,
                countp,
                stridep,
            } => resolve_selection(shape, &[], startp, countp, stridep, true, false),
            ReadSel::Index { indexp } => resolve_index_selection(shape, &[], indexp),
        }
    }
}

unsafe fn prepare_var_read_slice<T>(
    shape: &[u64],
    sel: ReadSel,
    out_ptr: *const T,
) -> Result<Option<ResolvedSelection>, c_int> {
    // SAFETY: validated inside `resolve_read_sel`.
    let resolved = unsafe { resolve_read_sel(shape, sel)? };
    if resolved.total_elems == 0 {
        return Ok(None);
    }
    if out_ptr.is_null() {
        return Err(NC_EINVAL);
    }
    check_slice_byte_len::<T>(resolved.total_elems)?;
    Ok(Some(resolved))
}

fn validate_numeric_var_dtype(dtype: &NcType) -> Result<c_int, c_int> {
    if *dtype == NcType::Char {
        return Err(NC_ECHAR);
    }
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
    Ok(nc_type_code(dtype))
}

fn classic_edit_var_info(
    guard: &ClassicEditSession,
    varid: c_int,
) -> Result<(String, NcType, Vec<u64>), c_int> {
    let var = guard.find_var(varid)?;
    let (shape, _) = guard.var_shape_and_unlim(varid)?;
    Ok((var.name.clone(), var.dtype.clone(), shape))
}

fn convert_be_bytes_to_dst<Dst: NcCastFrom>(
    dtype: &NcType,
    be_bytes: &[u8],
    dst: &mut [Dst],
) -> Result<bool, c_int> {
    macro_rules! dec {
        ($src_ty:ty, $n:expr, $cast:expr) => {{
            let vals: Vec<$src_ty> = be_bytes
                .chunks_exact($n)
                .map(|c| {
                    let mut arr = [0u8; $n];
                    arr.copy_from_slice(c);
                    <$src_ty>::from_be_bytes(arr)
                })
                .collect();
            Ok(convert_slice(&vals, dst, $cast))
        }};
    }
    match dtype {
        NcType::Byte => dec!(i8, 1, Dst::cast_from_i8),
        NcType::UByte => dec!(u8, 1, Dst::cast_from_u8),
        NcType::Short => dec!(i16, 2, Dst::cast_from_i16),
        NcType::UShort => dec!(u16, 2, Dst::cast_from_u16),
        NcType::Int => dec!(i32, 4, Dst::cast_from_i32),
        NcType::UInt => dec!(u32, 4, Dst::cast_from_u32),
        NcType::Int64 => dec!(i64, 8, Dst::cast_from_i64),
        NcType::UInt64 => dec!(u64, 8, Dst::cast_from_u64),
        NcType::Float => dec!(f32, 4, Dst::cast_from_f32),
        NcType::Double => dec!(f64, 8, Dst::cast_from_f64),
        _ => Err(NC_EBADTYPE),
    }
}

/// Build and bounds-check a single-element selection for `nc_put_var1_*`.
///
/// # Safety
///
/// When `shape` is non-empty and `indexp` is non-NULL, it must be readable for `shape.len()` items.
pub(crate) unsafe fn resolve_index_selection(
    shape: &[u64],
    is_unlimited: &[bool],
    indexp: *const usize,
) -> Result<ResolvedSelection, c_int> {
    if shape.is_empty() {
        return Ok(ResolvedSelection {
            slice: None,
            total_elems: 1,
            extents: Vec::new(),
        });
    }
    if indexp.is_null() {
        return Err(NC_EINVAL);
    }
    // SAFETY: caller guarantees non-NULL `indexp` is readable for `shape.len()` entries.
    let indices = unsafe { std::slice::from_raw_parts(indexp, shape.len()) };
    let mut selections = Vec::with_capacity(shape.len());
    let mut extents = shape.to_vec();
    for (axis, &dim_len) in shape.iter().enumerate() {
        let idx = indices[axis] as u64;
        let can_grow = is_unlimited.get(axis).copied().unwrap_or(false);
        if !can_grow && idx >= dim_len {
            return Err(NC_EINVALCOORDS);
        }
        let end = idx.checked_add(1).ok_or(NC_EEDGE)?;
        if can_grow && end > extents[axis] {
            extents[axis] = end;
        }
        selections.push(NcSliceInfoElem::Index(idx));
    }
    Ok(ResolvedSelection {
        slice: Some(NcSliceInfo { selections }),
        total_elems: 1,
        extents,
    })
}

/// Copy elements into `dst`, preferring a contiguous slice copy when available.
fn copy_into<T: Copy>(
    len: usize,
    contiguous: Option<&[T]>,
    iter: impl Iterator<Item = T>,
    dst: &mut [T],
) -> Result<(), c_int> {
    if len != dst.len() {
        return Err(NC_EINVAL);
    }
    if let Some(slice) = contiguous {
        dst.copy_from_slice(slice);
    } else {
        for (out, val) in dst.iter_mut().zip(iter) {
            *out = val;
        }
    }
    Ok(())
}

/// Read a variable slice of native numeric type `Src` and convert into `dst`.
fn read_convert_typed<Src, Dst>(
    file: &netcdf_reader::NcFile,
    path: &str,
    selection: Option<&NcSliceInfo>,
    dst: &mut [Dst],
    cast: impl Fn(Src) -> (Dst, bool),
) -> Result<bool, c_int>
where
    Src: NcReadable + Copy,
    Dst: NcCastFrom,
{
    let arr = match selection {
        None => file.read_variable::<Src>(path),
        Some(sel) => file.read_variable_slice::<Src>(path, sel),
    }
    .map_err(|e| map_reader_error(&e))?;
    if arr.len() != dst.len() {
        return Err(NC_EINVAL);
    }
    if let Some(src) = arr.as_slice() {
        return Ok(convert_slice(src, dst, cast));
    }
    let mut range_error = false;
    for (out, &val) in dst.iter_mut().zip(arr.iter()) {
        let (converted, overflow) = cast(val);
        *out = converted;
        range_error |= overflow;
    }
    Ok(range_error)
}

/// Hyperslab pointer bundle shared by numeric variable reader entrypoints.
pub(crate) enum ReadSel {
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

/// Core generic numeric variable reader supporting full, `vara`, `vars`, and `var1` access.
///
/// # Safety
///
/// Pointer arguments must satisfy the `<netcdf.h>` contract for the selected read mode.
/// When the selected element count is non-zero, `out` must be writable for that many `Dst` items.
pub(crate) unsafe fn read_var_numeric<Dst: NcReadable + NcCastFrom>(
    ncid: c_int,
    varid: c_int,
    expected_code: c_int,
    sel: ReadSel,
    out: *mut Dst,
) -> c_int {
    ffi_guard(|| {
        let (target, gid) = lookup_read_target(ncid)?;
        match target {
            ReadTarget::OpenFile(open_file) => {
                let (var, path) = open_file.variable_meta(gid, varid)?;
                let var_code = validate_numeric_var_dtype(&var.dtype)?;
                let shape = var.shape();
                // SAFETY: forwarded from enclosing `extern "C"` entrypoint.
                let Some(sel) = (unsafe { prepare_var_read_slice(&shape, sel, out)? }) else {
                    return Ok(NC_NOERR);
                };
                // SAFETY: caller guarantees `out` is valid and writable for `sel.total_elems` elements.
                let dst = unsafe { std::slice::from_raw_parts_mut(out, sel.total_elems) };
                if var_code == expected_code {
                    match &sel.slice {
                        None => open_file
                            .file
                            .read_variable_into::<Dst>(&path, dst)
                            .map_err(|e| map_reader_error(&e))?,
                        Some(slice_info) => {
                            let arr = open_file
                                .file
                                .read_variable_slice::<Dst>(&path, slice_info)
                                .map_err(|e| map_reader_error(&e))?;
                            copy_into(arr.len(), arr.as_slice(), arr.iter().copied(), dst)?;
                        }
                    }
                    return Ok(NC_NOERR);
                }
                let range_err = match &var.dtype {
                    NcType::Byte => read_convert_typed(
                        &open_file.file,
                        &path,
                        sel.slice.as_ref(),
                        dst,
                        Dst::cast_from_i8,
                    )?,
                    NcType::UByte => read_convert_typed(
                        &open_file.file,
                        &path,
                        sel.slice.as_ref(),
                        dst,
                        Dst::cast_from_u8,
                    )?,
                    NcType::Short => read_convert_typed(
                        &open_file.file,
                        &path,
                        sel.slice.as_ref(),
                        dst,
                        Dst::cast_from_i16,
                    )?,
                    NcType::UShort => read_convert_typed(
                        &open_file.file,
                        &path,
                        sel.slice.as_ref(),
                        dst,
                        Dst::cast_from_u16,
                    )?,
                    NcType::Int => read_convert_typed(
                        &open_file.file,
                        &path,
                        sel.slice.as_ref(),
                        dst,
                        Dst::cast_from_i32,
                    )?,
                    NcType::UInt => read_convert_typed(
                        &open_file.file,
                        &path,
                        sel.slice.as_ref(),
                        dst,
                        Dst::cast_from_u32,
                    )?,
                    NcType::Int64 => read_convert_typed(
                        &open_file.file,
                        &path,
                        sel.slice.as_ref(),
                        dst,
                        Dst::cast_from_i64,
                    )?,
                    NcType::UInt64 => read_convert_typed(
                        &open_file.file,
                        &path,
                        sel.slice.as_ref(),
                        dst,
                        Dst::cast_from_u64,
                    )?,
                    NcType::Float => read_convert_typed(
                        &open_file.file,
                        &path,
                        sel.slice.as_ref(),
                        dst,
                        Dst::cast_from_f32,
                    )?,
                    NcType::Double => read_convert_typed(
                        &open_file.file,
                        &path,
                        sel.slice.as_ref(),
                        dst,
                        Dst::cast_from_f64,
                    )?,
                    _ => return Err(NC_EBADTYPE),
                };
                Ok(if range_err { NC_ERANGE } else { NC_NOERR })
            }
            ReadTarget::ClassicEdit(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                let (var_name, dtype, shape) = classic_edit_var_info(&guard, varid)?;
                let var_code = validate_numeric_var_dtype(&dtype)?;
                let elem_bytes = dtype.size().map_err(|_| NC_EBADTYPE)?;
                // SAFETY: forwarded from enclosing `extern "C"` entrypoint.
                let Some(sel) = (unsafe { prepare_var_read_slice(&shape, sel, out)? }) else {
                    return Ok(NC_NOERR);
                };
                let ed = guard.editor_mut()?;
                let be_bytes = read_classic_edit_be_bytes(
                    ed,
                    &var_name,
                    &shape,
                    sel.slice.as_ref(),
                    elem_bytes,
                    sel.total_elems,
                )?;
                // SAFETY: caller guarantees `out` holds `sel.total_elems` writable items.
                let dst = unsafe { std::slice::from_raw_parts_mut(out, sel.total_elems) };
                let range_err = convert_be_bytes_to_dst(&dtype, &be_bytes, dst)?;
                let report_range = range_err && var_code != expected_code;
                Ok(if report_range { NC_ERANGE } else { NC_NOERR })
            }
        }
    })
}

/// Core generic numeric attribute reader.
///
/// # Safety
///
/// `name` must be NUL-terminated; when attribute length > 0, `out` must be writable.
pub(crate) unsafe fn read_att_numeric<Dst: NcCastFrom>(
    ncid: c_int,
    varid: c_int,
    name: *const c_char,
    out: *mut Dst,
) -> c_int {
    ffi_guard(|| {
        let (target, gid) = lookup_read_target(ncid)?;
        // SAFETY: validated non-NULL inside `read_c_str`.
        let att_name = unsafe { read_c_str(name)? };
        match target {
            ReadTarget::OpenFile(open_file) => {
                let (_, attr) = open_file.find_attr_by_name(gid, varid, att_name)?;
                // SAFETY: forwarded from caller.
                unsafe { read_att_numeric_from_attr(attr, out) }
            }
            ReadTarget::ClassicEdit(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                let (_, attr) = guard.find_attr_by_name(varid, att_name)?;
                // SAFETY: forwarded from caller.
                unsafe { read_att_numeric_from_attr(attr, out) }
            }
        }
    })
}

/// # Safety
///
/// When `len > 0`, `out` must be writable for `len` elements of `Dst`.
unsafe fn read_att_numeric_from_attr<Dst: NcCastFrom>(
    attr: &netcdf_core::NcAttribute,
    out: *mut Dst,
) -> Result<c_int, c_int> {
    let (_, len) = crate::inquiry::attr_type_and_len(&attr.value);
    if len == 0 {
        return match &attr.value {
            NcAttrValue::Chars(_) => Err(NC_ECHAR),
            NcAttrValue::Strings(_) | NcAttrValue::UserDefined { .. } => Err(NC_EBADTYPE),
            _ => Ok(NC_NOERR),
        };
    }
    if out.is_null() {
        return Err(NC_EINVAL);
    }
    check_slice_byte_len::<Dst>(len)?;
    // SAFETY: caller guarantees `out` is writable for `len` elements of `Dst`.
    let dst = unsafe { std::slice::from_raw_parts_mut(out, len) };
    let range_err = convert_attr_numeric(&attr.value, dst)?;
    Ok(if range_err { NC_ERANGE } else { NC_NOERR })
}

macro_rules! define_numeric_read_fns {
    ($ty:ty, $nc_code:expr, $var_fn:ident, $vara_fn:ident, $vars_fn:ident, $var1_fn:ident, $att_fn:ident) => {
        /// Read all elements of a variable into caller-provided storage with type conversion.
        ///
        /// # Safety
        ///
        /// `ip` must be writable for the variable's total element count.
        #[no_mangle]
        pub unsafe extern "C" fn $var_fn(ncid: c_int, varid: c_int, ip: *mut $ty) -> c_int {
            // SAFETY: delegates pointer checks and reads to `read_var_numeric`.
            unsafe { read_var_numeric::<$ty>(ncid, varid, $nc_code, ReadSel::Full, ip) }
        }

        /// Read a contiguous hyperslab of a variable with type conversion.
        ///
        /// # Safety
        ///
        /// `startp` and `countp` must hold `ndims` entries; `ip` must hold the selected count.
        #[no_mangle]
        pub unsafe extern "C" fn $vara_fn(
            ncid: c_int,
            varid: c_int,
            startp: *const usize,
            countp: *const usize,
            ip: *mut $ty,
        ) -> c_int {
            // SAFETY: delegates pointer checks and reads to `read_var_numeric`.
            unsafe {
                read_var_numeric::<$ty>(
                    ncid,
                    varid,
                    $nc_code,
                    ReadSel::Slice {
                        startp,
                        countp,
                        stridep: ptr::null(),
                    },
                    ip,
                )
            }
        }

        /// Read a strided hyperslab of a variable with type conversion.
        ///
        /// # Safety
        ///
        /// `startp`, `countp`, and optional `stridep` must hold `ndims` entries; `ip` must hold the selected count.
        #[no_mangle]
        pub unsafe extern "C" fn $vars_fn(
            ncid: c_int,
            varid: c_int,
            startp: *const usize,
            countp: *const usize,
            stridep: *const isize,
            ip: *mut $ty,
        ) -> c_int {
            // SAFETY: delegates pointer checks and reads to `read_var_numeric`.
            unsafe {
                read_var_numeric::<$ty>(
                    ncid,
                    varid,
                    $nc_code,
                    ReadSel::Slice {
                        startp,
                        countp,
                        stridep,
                    },
                    ip,
                )
            }
        }

        /// Read a single element of a variable with type conversion.
        ///
        /// # Safety
        ///
        /// When rank > 0, `indexp` must hold `ndims` entries; `ip` must hold one writable element.
        #[no_mangle]
        pub unsafe extern "C" fn $var1_fn(
            ncid: c_int,
            varid: c_int,
            indexp: *const usize,
            ip: *mut $ty,
        ) -> c_int {
            // SAFETY: delegates pointer checks and reads to `read_var_numeric`.
            unsafe { read_var_numeric::<$ty>(ncid, varid, $nc_code, ReadSel::Index { indexp }, ip) }
        }

        /// Read an attribute's values with type conversion.
        ///
        /// # Safety
        ///
        /// `name` must be NUL-terminated; `ip` must hold the attribute's element count.
        #[no_mangle]
        pub unsafe extern "C" fn $att_fn(
            ncid: c_int,
            varid: c_int,
            name: *const c_char,
            ip: *mut $ty,
        ) -> c_int {
            // SAFETY: delegates pointer checks and reads to `read_att_numeric`.
            unsafe { read_att_numeric::<$ty>(ncid, varid, name, ip) }
        }
    };
}

define_numeric_read_fns!(
    c_schar,
    crate::constants::NC_BYTE,
    nc_get_var_schar,
    nc_get_vara_schar,
    nc_get_vars_schar,
    nc_get_var1_schar,
    nc_get_att_schar
);
define_numeric_read_fns!(
    c_uchar,
    crate::constants::NC_UBYTE,
    nc_get_var_uchar,
    nc_get_vara_uchar,
    nc_get_vars_uchar,
    nc_get_var1_uchar,
    nc_get_att_uchar
);
define_numeric_read_fns!(
    c_short,
    crate::constants::NC_SHORT,
    nc_get_var_short,
    nc_get_vara_short,
    nc_get_vars_short,
    nc_get_var1_short,
    nc_get_att_short
);
define_numeric_read_fns!(
    c_ushort,
    crate::constants::NC_USHORT,
    nc_get_var_ushort,
    nc_get_vara_ushort,
    nc_get_vars_ushort,
    nc_get_var1_ushort,
    nc_get_att_ushort
);
define_numeric_read_fns!(
    c_int,
    crate::constants::NC_INT,
    nc_get_var_int,
    nc_get_vara_int,
    nc_get_vars_int,
    nc_get_var1_int,
    nc_get_att_int
);
define_numeric_read_fns!(
    c_uint,
    crate::constants::NC_UINT,
    nc_get_var_uint,
    nc_get_vara_uint,
    nc_get_vars_uint,
    nc_get_var1_uint,
    nc_get_att_uint
);
define_numeric_read_fns!(
    c_longlong,
    crate::constants::NC_INT64,
    nc_get_var_longlong,
    nc_get_vara_longlong,
    nc_get_vars_longlong,
    nc_get_var1_longlong,
    nc_get_att_longlong
);
define_numeric_read_fns!(
    c_ulonglong,
    crate::constants::NC_UINT64,
    nc_get_var_ulonglong,
    nc_get_vara_ulonglong,
    nc_get_vars_ulonglong,
    nc_get_var1_ulonglong,
    nc_get_att_ulonglong
);
define_numeric_read_fns!(
    f32,
    crate::constants::NC_FLOAT,
    nc_get_var_float,
    nc_get_vara_float,
    nc_get_vars_float,
    nc_get_var1_float,
    nc_get_att_float
);
define_numeric_read_fns!(
    f64,
    crate::constants::NC_DOUBLE,
    nc_get_var_double,
    nc_get_vara_double,
    nc_get_vars_double,
    nc_get_var1_double,
    nc_get_att_double
);

/// Shared `NC_CHAR` variable reader.
///
/// # Safety
///
/// Pointer arguments follow the `<netcdf.h>` `nc_get_vars_text` contract.
pub(crate) unsafe fn read_var_text(
    ncid: c_int,
    varid: c_int,
    sel: ReadSel,
    tp: *mut c_char,
) -> c_int {
    ffi_guard(|| {
        let (target, gid) = lookup_read_target(ncid)?;
        match target {
            ReadTarget::OpenFile(open_file) => {
                let (var, path) = open_file.variable_meta(gid, varid)?;
                if var.dtype != NcType::Char {
                    return Err(NC_ECHAR);
                }
                let shape = var.shape();
                // SAFETY: forwarded from enclosing `extern "C"` entrypoint.
                let Some(sel) = (unsafe { prepare_var_read_slice(&shape, sel, tp.cast::<u8>())? })
                else {
                    return Ok(NC_NOERR);
                };
                let arr = match &sel.slice {
                    None => open_file.file.read_char_bytes(&path),
                    Some(slice_info) => open_file.file.read_char_slice(&path, slice_info),
                }
                .map_err(|e| map_reader_error(&e))?;
                // SAFETY: caller guarantees `tp` is writable for `sel.total_elems` bytes.
                let dst =
                    unsafe { std::slice::from_raw_parts_mut(tp.cast::<u8>(), sel.total_elems) };
                copy_into(arr.len(), arr.as_slice(), arr.iter().copied(), dst)?;
                Ok(NC_NOERR)
            }
            ReadTarget::ClassicEdit(session) => {
                let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
                let (var_name, dtype, shape) = classic_edit_var_info(&guard, varid)?;
                if dtype != NcType::Char {
                    return Err(NC_ECHAR);
                }
                // SAFETY: forwarded from enclosing `extern "C"` entrypoint.
                let Some(sel) = (unsafe { prepare_var_read_slice(&shape, sel, tp.cast::<u8>())? })
                else {
                    return Ok(NC_NOERR);
                };
                let ed = guard.editor_mut()?;
                let be_bytes = read_classic_edit_be_bytes(
                    ed,
                    &var_name,
                    &shape,
                    sel.slice.as_ref(),
                    1,
                    sel.total_elems,
                )?;
                // SAFETY: caller guarantees `tp` is writable for `sel.total_elems` bytes.
                let dst =
                    unsafe { std::slice::from_raw_parts_mut(tp.cast::<u8>(), sel.total_elems) };
                dst.copy_from_slice(&be_bytes);
                Ok(NC_NOERR)
            }
        }
    })
}

/// Read all bytes of an `NC_CHAR` variable.
///
/// # Safety
///
/// `tp` must hold the variable's total byte count.
#[no_mangle]
pub unsafe extern "C" fn nc_get_var_text(ncid: c_int, varid: c_int, tp: *mut c_char) -> c_int {
    // SAFETY: delegated to `read_var_text`.
    unsafe { read_var_text(ncid, varid, ReadSel::Full, tp) }
}

/// Read a contiguous hyperslab of an `NC_CHAR` variable.
///
/// # Safety
///
/// `startp`, `countp`, and `tp` must satisfy `<netcdf.h>` size guarantees.
#[no_mangle]
pub unsafe extern "C" fn nc_get_vara_text(
    ncid: c_int,
    varid: c_int,
    startp: *const usize,
    countp: *const usize,
    tp: *mut c_char,
) -> c_int {
    // SAFETY: delegated to `read_var_text`.
    unsafe {
        read_var_text(
            ncid,
            varid,
            ReadSel::Slice {
                startp,
                countp,
                stridep: ptr::null(),
            },
            tp,
        )
    }
}

/// Read a strided hyperslab of an `NC_CHAR` variable.
///
/// # Safety
///
/// `startp`, `countp`, optional `stridep`, and `tp` must satisfy `<netcdf.h>` size guarantees.
#[no_mangle]
pub unsafe extern "C" fn nc_get_vars_text(
    ncid: c_int,
    varid: c_int,
    startp: *const usize,
    countp: *const usize,
    stridep: *const isize,
    tp: *mut c_char,
) -> c_int {
    // SAFETY: delegated to `read_var_text`.
    unsafe {
        read_var_text(
            ncid,
            varid,
            ReadSel::Slice {
                startp,
                countp,
                stridep,
            },
            tp,
        )
    }
}

/// Read a single character from an `NC_CHAR` variable.
///
/// # Safety
///
/// When rank > 0, `indexp` must hold `ndims` entries; `tp` must hold one writable byte.
#[no_mangle]
pub unsafe extern "C" fn nc_get_var1_text(
    ncid: c_int,
    varid: c_int,
    indexp: *const usize,
    tp: *mut c_char,
) -> c_int {
    // SAFETY: delegated to `read_var_text`.
    unsafe { read_var_text(ncid, varid, ReadSel::Index { indexp }, tp) }
}

/// Read raw bytes of an `NC_CHAR` attribute (without appending a NUL terminator).
///
/// # Safety
///
/// `name` must be NUL-terminated; `tp` must hold `attlen` bytes when non-empty.
#[no_mangle]
pub unsafe extern "C" fn nc_get_att_text(
    ncid: c_int,
    varid: c_int,
    name: *const c_char,
    tp: *mut c_char,
) -> c_int {
    ffi_guard(|| {
        let (target, gid) = lookup_read_target(ncid)?;
        // SAFETY: validated non-NULL inside `read_c_str`.
        let att_name = unsafe { read_c_str(name)? };
        match target {
            ReadTarget::OpenFile(open_file) => {
                let (_, attr) = open_file.find_attr_by_name(gid, varid, att_name)?;
                let NcAttrValue::Chars(text) = &attr.value else {
                    return Err(NC_ECHAR);
                };
                // SAFETY: forwarded from caller.
                unsafe { copy_att_text(text, tp) }
            }
            ReadTarget::ClassicEdit(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                let (_, attr) = guard.find_attr_by_name(varid, att_name)?;
                let NcAttrValue::Chars(text) = &attr.value else {
                    return Err(NC_ECHAR);
                };
                // SAFETY: forwarded from caller.
                unsafe { copy_att_text(text, tp) }
            }
        }
    })
}

/// # Safety
///
/// When `text` is non-empty, `tp` must hold `text.len()` writable bytes.
unsafe fn copy_att_text(text: &str, tp: *mut c_char) -> Result<c_int, c_int> {
    let bytes = text.as_bytes();
    if bytes.is_empty() {
        return Ok(NC_NOERR);
    }
    if tp.is_null() {
        return Err(NC_EINVAL);
    }
    // SAFETY: caller guarantees `tp` holds at least `bytes.len()` writable bytes.
    unsafe { ptr::copy_nonoverlapping(bytes.as_ptr().cast::<c_char>(), tp, bytes.len()) };
    Ok(NC_NOERR)
}

/// Shared `NC_STRING` variable reader allocating C strings freed by `nc_free_string`.
///
/// # Safety
///
/// Pointer arguments follow the `<netcdf.h>` `nc_get_vars_string` contract.
pub(crate) unsafe fn read_var_string(
    ncid: c_int,
    varid: c_int,
    sel: ReadSel,
    ip: *mut *mut c_char,
) -> c_int {
    ffi_guard(|| {
        let (target, gid) = lookup_read_target(ncid)?;
        let open_file = match target {
            ReadTarget::OpenFile(open_file) => open_file,
            ReadTarget::ClassicEdit(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                let var = guard.find_var(varid)?;
                return Err(if var.dtype == NcType::Char {
                    NC_ECHAR
                } else {
                    NC_EBADTYPE
                });
            }
        };
        let (var, path) = open_file.variable_meta(gid, varid)?;
        if var.dtype == NcType::Char {
            return Err(NC_ECHAR);
        }
        if var.dtype != NcType::String {
            return Err(NC_EBADTYPE);
        }
        let shape = var.shape();
        // SAFETY: validated inside `resolve_read_sel`.
        let sel = unsafe { resolve_read_sel(&shape, sel)? };
        if sel.total_elems == 0 {
            return Ok(NC_NOERR);
        }
        if ip.is_null() {
            return Err(NC_EINVAL);
        }
        let items = match &sel.slice {
            None => open_file.file.read_variable_string_bytes(&path),
            Some(slice_info) => open_file
                .file
                .read_variable_string_bytes_slice(&path, slice_info),
        }
        .map_err(|e| map_reader_error(&e))?;
        if items.len() != sel.total_elems {
            return Err(NC_EINVAL);
        }
        // SAFETY: caller guarantees `ip` holds `sel.total_elems` writable pointer slots.
        unsafe { write_c_string_array(items, ip)? };
        Ok(NC_NOERR)
    })
}

/// Read all elements of an `NC_STRING` variable into caller-supplied pointer array.
///
/// # Safety
///
/// `ip` must hold the variable's total element count; release entries via `nc_free_string`.
#[no_mangle]
pub unsafe extern "C" fn nc_get_var_string(
    ncid: c_int,
    varid: c_int,
    ip: *mut *mut c_char,
) -> c_int {
    // SAFETY: delegated to `read_var_string`.
    unsafe { read_var_string(ncid, varid, ReadSel::Full, ip) }
}

/// Read a contiguous hyperslab of an `NC_STRING` variable.
///
/// # Safety
///
/// `startp`, `countp`, and `ip` must satisfy `<netcdf.h>` size guarantees.
#[no_mangle]
pub unsafe extern "C" fn nc_get_vara_string(
    ncid: c_int,
    varid: c_int,
    startp: *const usize,
    countp: *const usize,
    ip: *mut *mut c_char,
) -> c_int {
    // SAFETY: delegated to `read_var_string`.
    unsafe {
        read_var_string(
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

/// Read a strided hyperslab of an `NC_STRING` variable.
///
/// # Safety
///
/// `startp`, `countp`, optional `stridep`, and `ip` must satisfy `<netcdf.h>` size guarantees.
#[no_mangle]
pub unsafe extern "C" fn nc_get_vars_string(
    ncid: c_int,
    varid: c_int,
    startp: *const usize,
    countp: *const usize,
    stridep: *const isize,
    ip: *mut *mut c_char,
) -> c_int {
    // SAFETY: delegated to `read_var_string`.
    unsafe {
        read_var_string(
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

/// Read a single element of an `NC_STRING` variable.
///
/// # Safety
///
/// When rank > 0, `indexp` must hold `ndims` entries; `ip` must hold one writable pointer slot.
#[no_mangle]
pub unsafe extern "C" fn nc_get_var1_string(
    ncid: c_int,
    varid: c_int,
    indexp: *const usize,
    ip: *mut *mut c_char,
) -> c_int {
    // SAFETY: delegated to `read_var_string`.
    unsafe { read_var_string(ncid, varid, ReadSel::Index { indexp }, ip) }
}

/// Read an `NC_STRING` attribute into a caller-supplied array of `char*` pointers.
///
/// # Safety
///
/// `name` must be NUL-terminated; `ip` must hold `attlen` pointer slots; free with `nc_free_string`.
#[no_mangle]
pub unsafe extern "C" fn nc_get_att_string(
    ncid: c_int,
    varid: c_int,
    name: *const c_char,
    ip: *mut *mut c_char,
) -> c_int {
    ffi_guard(|| {
        let (target, gid) = lookup_read_target(ncid)?;
        // SAFETY: validated non-NULL inside `read_c_str`.
        let att_name = unsafe { read_c_str(name)? };
        let items: Vec<Vec<u8>> = match target {
            ReadTarget::OpenFile(open_file) => {
                let (_, attr) = open_file.find_attr_by_name(gid, varid, att_name)?;
                match &attr.value {
                    NcAttrValue::Strings(v) => v.iter().map(|s| s.as_bytes().to_vec()).collect(),
                    NcAttrValue::Chars(_) => return Err(NC_ECHAR),
                    _ => return Err(NC_EBADTYPE),
                }
            }
            ReadTarget::ClassicEdit(session) => {
                let guard = session.lock().unwrap_or_else(|e| e.into_inner());
                let (_, attr) = guard.find_attr_by_name(varid, att_name)?;
                match &attr.value {
                    NcAttrValue::Chars(_) => return Err(NC_ECHAR),
                    _ => return Err(NC_EBADTYPE),
                }
            }
        };
        if items.is_empty() {
            return Ok(NC_NOERR);
        }
        if ip.is_null() {
            return Err(NC_EINVAL);
        }
        // SAFETY: caller guarantees `ip` holds `items.len()` writable pointer slots.
        unsafe { write_c_string_array(items, ip)? };
        Ok(NC_NOERR)
    })
}

/// Release an array of C strings previously allocated by `nc_get_*_string` or `nc_inq_var_fill`.
///
/// # Safety
///
/// Non-NULL `data` must hold `size` slots previously returned by this library (or NULL entries).
#[no_mangle]
pub unsafe extern "C" fn nc_free_string(size: usize, data: *mut *mut c_char) -> c_int {
    ffi_guard(|| {
        if data.is_null() || size == 0 {
            return Ok(NC_NOERR);
        }
        for idx in 0..size {
            // SAFETY: caller guarantees `data` holds `size` entries allocated by `alloc_c_string`.
            unsafe {
                let slot = data.add(idx);
                let ptr = ptr::read(slot);
                if !ptr.is_null() {
                    drop(CString::from_raw(ptr));
                    ptr::write(slot, ptr::null_mut());
                }
            }
        }
        Ok(NC_NOERR)
    })
}
