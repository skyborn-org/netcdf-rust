//! Shared little-endian and big-endian parsing helpers with strict bounds checks.

use crate::error::{Error, Result};

#[inline]
pub fn read_u16_le(bytes: &[u8], offset: usize, context: &str) -> Result<u16> {
    let slice = slice_range(bytes, offset, 2, context)?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

#[inline]
pub fn read_u32_le(bytes: &[u8], offset: usize, context: &str) -> Result<u32> {
    let slice = slice_range(bytes, offset, 4, context)?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

#[inline]
pub fn read_u64_le(bytes: &[u8], offset: usize, context: &str) -> Result<u64> {
    let slice = slice_range(bytes, offset, 8, context)?;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

#[inline]
pub fn slice_range<'a>(
    bytes: &'a [u8],
    offset: usize,
    len: usize,
    context: &str,
) -> Result<&'a [u8]> {
    let end = offset
        .checked_add(len)
        .ok_or_else(|| Error::InvalidShape(format!("{context}: offset overflow")))?;
    bytes.get(offset..end).ok_or_else(|| {
        Error::InvalidShape(format!(
            "{context}: truncated buffer (need {end} bytes, got {})",
            bytes.len()
        ))
    })
}

/// Swap element byte order in place for element widths 2, 4, 8 (and 16).
pub fn swap_endian_in_place(data: &mut [u8], elem_size: usize) -> Result<()> {
    if elem_size <= 1 {
        return Ok(());
    }
    if data.len() % elem_size != 0 {
        return Err(Error::InvalidShape(format!(
            "buffer length {} is not a multiple of element size {elem_size}",
            data.len()
        )));
    }
    for elem in data.chunks_exact_mut(elem_size) {
        elem.reverse();
    }
    Ok(())
}

/// Checked product of a dimension or chunk shape as `usize`.
pub fn checked_product_usize(dims: &[u64], context: &str) -> Result<usize> {
    let total = netcdf_core::checked_shape_elements(dims, context)?;
    usize::try_from(total)
        .map_err(|_| Error::InvalidShape(format!("{context}: element count exceeds usize")))
}

/// Checked ceiling division `ceil(a / b)` rejecting `b == 0`.
pub fn checked_div_ceil_u64(a: u64, b: u64, context: &str) -> Result<u64> {
    if b == 0 {
        return Err(Error::InvalidShape(format!(
            "{context}: chunk extent must be greater than zero"
        )));
    }
    if a == 0 {
        return Ok(0);
    }
    Ok(a.div_ceil(b))
}

/// Convert flat row-major index into N-D coordinates within `dims`.
pub fn unravel_index(mut flat: usize, dims: &[usize]) -> Vec<usize> {
    let mut coords = vec![0usize; dims.len()];
    for i in (0..dims.len()).rev() {
        let d = dims[i].max(1);
        coords[i] = flat % d;
        flat /= d;
    }
    coords
}

/// Compute row-major element strides for `shape` (returns `Vec` of length `shape.len()`).
pub fn row_major_strides(shape: &[usize]) -> Result<Vec<usize>> {
    let mut strides = vec![1usize; shape.len()];
    for i in (0..shape.len()).rev() {
        if i + 1 < shape.len() {
            strides[i] = strides[i + 1]
                .checked_mul(shape[i + 1])
                .ok_or_else(|| Error::InvalidShape("stride overflow".to_string()))?;
        }
    }
    Ok(strides)
}

/// Convert N-D coordinates to a flat row-major offset given `strides`.
pub fn ravel_with_strides(coords: &[usize], strides: &[usize]) -> Result<usize> {
    let mut out = 0usize;
    for (&c, &s) in coords.iter().zip(strides.iter()) {
        let term = c
            .checked_mul(s)
            .ok_or_else(|| Error::InvalidShape("index stride overflow".to_string()))?;
        out = out
            .checked_add(term)
            .ok_or_else(|| Error::InvalidShape("index offset overflow".to_string()))?;
    }
    Ok(out)
}

/// Validate that a decoded payload matches its expected byte length.
pub fn ensure_decoded_len(kind: &str, actual: usize, expected: usize) -> Result<()> {
    if actual != expected {
        return Err(Error::Codec(format!(
            "decoded {kind} length {actual} != expected {expected}"
        )));
    }
    Ok(())
}
