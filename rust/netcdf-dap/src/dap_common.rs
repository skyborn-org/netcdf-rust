//! Shared wire-decoding, CRC32, and constraint-expression slice helpers for DAP2 and DAP4.

use crate::error::{Error, Result};
use crate::limits::DapLimits;
use netcdf_core::{NcSliceInfo, NcSliceInfoElem};

/// Byte order of a multi-byte binary payload stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ByteOrder {
    Big,
    Little,
}

/// Validated inclusive DAP hyperslab range along one dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DapSliceRange {
    /// Single-index selection `[index]`.
    Index(u64),
    /// Inclusive strided range `[start:stride:stop]`.
    Range { start: u64, stride: u64, stop: u64 },
}

impl DapSliceRange {
    /// Number of elements selected by this dimension range.
    pub fn element_count(self) -> Result<u64> {
        match self {
            DapSliceRange::Index(_) => Ok(1),
            DapSliceRange::Range {
                start,
                stride,
                stop,
            } => {
                if stride == 0 {
                    return Err(Error::InvalidConstraint(
                        "slice stride must be positive".to_string(),
                    ));
                }
                if stop < start {
                    return Err(Error::InvalidConstraint(format!(
                        "slice stop ({stop}) precedes start ({start})"
                    )));
                }
                (stop - start)
                    .checked_div(stride)
                    .and_then(|q| q.checked_add(1))
                    .ok_or_else(|| Error::InvalidConstraint("slice length overflow".to_string()))
            }
        }
    }

    /// Format this selection using DAP bracket syntax (`[idx]` or `[start:stride:stop]`).
    pub fn format_bracket(self) -> String {
        match self {
            DapSliceRange::Index(idx) => format!("[{idx}]"),
            DapSliceRange::Range {
                start,
                stride,
                stop,
            } => format!("[{start}:{stride}:{stop}]"),
        }
    }
}

/// Convert `NcSliceInfo` against concrete dimension extents into inclusive DAP ranges
/// and return `(ranges, expected_output_shape)`.
pub fn resolve_dap_slices(
    dim_sizes: &[u64],
    slice: &NcSliceInfo,
) -> Result<(Vec<DapSliceRange>, Vec<u64>)> {
    if slice.selections.len() != dim_sizes.len() {
        return Err(Error::InvalidConstraint(format!(
            "slice rank {} does not match variable rank {}",
            slice.selections.len(),
            dim_sizes.len()
        )));
    }
    let mut ranges = Vec::with_capacity(dim_sizes.len());
    let mut out_shape = Vec::with_capacity(dim_sizes.len());
    for (axis, (&dim_size, elem)) in dim_sizes.iter().zip(slice.selections.iter()).enumerate() {
        if dim_size == 0 {
            return Err(Error::InvalidConstraint(format!(
                "cannot slice zero-length axis {axis}"
            )));
        }
        let range = match *elem {
            NcSliceInfoElem::Index(idx) => {
                if idx >= dim_size {
                    return Err(Error::InvalidConstraint(format!(
                        "axis {axis} index {idx} out of bounds for size {dim_size}"
                    )));
                }
                DapSliceRange::Index(idx)
            }
            NcSliceInfoElem::Slice { start, end, step } => {
                if step == 0 {
                    return Err(Error::InvalidConstraint(format!(
                        "axis {axis} slice stride must be positive"
                    )));
                }
                let eff_end = end.min(dim_size);
                if start >= eff_end {
                    return Err(Error::InvalidConstraint(format!(
                        "axis {axis} slice [{start}:{eff_end}:{step}] is empty for size {dim_size}"
                    )));
                }
                let span = eff_end - 1 - start;
                let stop = start + (span / step) * step;
                DapSliceRange::Range {
                    start,
                    stride: step,
                    stop,
                }
            }
        };
        let selected_len = range.element_count()?;
        ranges.push(range);
        if !matches!(range, DapSliceRange::Index(_)) {
            out_shape.push(selected_len);
        }
    }
    Ok((ranges, out_shape))
}

/// Format a slice sequence into concatenated DAP bracket notation.
pub fn format_slices(ranges: &[DapSliceRange]) -> String {
    let mut out = String::new();
    for range in ranges {
        out.push_str(&range.format_bracket());
    }
    out
}

/// Build joined DAP constraint-expression clauses and expected subset shapes.
pub fn build_constraint_expression(
    meta: &crate::model::DapDatasetMeta,
    requests: &[(&str, Option<&NcSliceInfo>)],
    separator: &str,
    canonicalize: impl Fn(&str, &str) -> String,
) -> Result<(String, Vec<Vec<u64>>)> {
    if requests.is_empty() {
        return Err(Error::InvalidConstraint(
            "constraint expression requires at least one variable".to_string(),
        ));
    }
    let mut clauses = Vec::with_capacity(requests.len());
    let mut expected_shapes = Vec::with_capacity(requests.len());
    for &(path, opt_slice) in requests {
        let var = meta
            .variable(path)
            .ok_or_else(|| Error::NotFound(format!("variable '{path}'")))?;
        let label = canonicalize(path, &var.name);
        let dims = var.shape();
        match opt_slice {
            Some(slice) => {
                let (ranges, out_shape) = resolve_dap_slices(&dims, slice)?;
                clauses.push(format!("{label}{}", format_slices(&ranges)));
                expected_shapes.push(out_shape);
            }
            None => {
                clauses.push(label);
                expected_shapes.push(dims);
            }
        }
    }
    Ok((clauses.join(separator), expected_shapes))
}

/// Parse an ASCII floating-point literal including `NaN`, `Inf`, and `-Inf`.
pub fn parse_dap_float(raw: &str) -> Option<f64> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "nan" => Some(f64::NAN),
        "inf" | "+inf" | "infinity" | "+infinity" => Some(f64::INFINITY),
        "-inf" | "-infinity" => Some(f64::NEG_INFINITY),
        other => other.parse::<f64>().ok(),
    }
}

/// Checked element-product calculation enforcing `limits.max_elements`.
pub fn checked_element_count(shape: &[u64], limits: &DapLimits, context: &str) -> Result<usize> {
    let total = netcdf_core::checked_shape_elements(shape, context)?;
    limits.check_elements(total)?;
    usize::try_from(total)
        .map_err(|_| Error::InvalidPayload(format!("{context}: element count exceeds usize")))
}

/// Compute checked total byte length `count * elem_size` and verify `limits.max_read_bytes`.
pub fn checked_byte_len(
    count: usize,
    elem_size: usize,
    limits: &DapLimits,
    context: &str,
) -> Result<usize> {
    let total = count
        .checked_mul(elem_size)
        .ok_or_else(|| Error::InvalidPayload(format!("{context}: byte size overflow")))?;
    limits.check_read_bytes(u64::try_from(total).unwrap_or(u64::MAX))?;
    Ok(total)
}

/// Bounds-checked binary cursor over an immutable byte slice.
pub struct ByteCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    pub fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    pub fn slice_from(&self, start: usize) -> &'a [u8] {
        self.bytes.get(start..self.pos).unwrap_or(&[])
    }

    pub fn read_bytes(&mut self, len: usize, context: &str) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| Error::InvalidPayload(format!("{context}: offset overflow")))?;
        let slice = self.bytes.get(self.pos..end).ok_or_else(|| {
            Error::InvalidPayload(format!(
                "{context}: truncated stream (need {len} bytes at {}, {} remaining)",
                self.pos,
                self.remaining()
            ))
        })?;
        self.pos = end;
        Ok(slice)
    }

    pub fn read_u8(&mut self, context: &str) -> Result<u8> {
        let s = self.read_bytes(1, context)?;
        s.first()
            .copied()
            .ok_or_else(|| Error::InvalidPayload(format!("{context}: truncated u8")))
    }

    pub fn read_u16(&mut self, order: ByteOrder, context: &str) -> Result<u16> {
        let s = self.read_bytes(2, context)?;
        let arr: [u8; 2] = s
            .try_into()
            .map_err(|_| Error::InvalidPayload(format!("{context}: truncated u16")))?;
        Ok(match order {
            ByteOrder::Big => u16::from_be_bytes(arr),
            ByteOrder::Little => u16::from_le_bytes(arr),
        })
    }

    pub fn read_u32(&mut self, order: ByteOrder, context: &str) -> Result<u32> {
        let s = self.read_bytes(4, context)?;
        let arr: [u8; 4] = s
            .try_into()
            .map_err(|_| Error::InvalidPayload(format!("{context}: truncated u32")))?;
        Ok(match order {
            ByteOrder::Big => u32::from_be_bytes(arr),
            ByteOrder::Little => u32::from_le_bytes(arr),
        })
    }

    pub fn read_u64(&mut self, order: ByteOrder, context: &str) -> Result<u64> {
        let s = self.read_bytes(8, context)?;
        let arr: [u8; 8] = s
            .try_into()
            .map_err(|_| Error::InvalidPayload(format!("{context}: truncated u64")))?;
        Ok(match order {
            ByteOrder::Big => u64::from_be_bytes(arr),
            ByteOrder::Little => u64::from_le_bytes(arr),
        })
    }

    pub fn read_array_packed<T>(
        &mut self,
        count: usize,
        elem_size: usize,
        order: ByteOrder,
        limits: &DapLimits,
        context: &str,
        decode: impl Fn(&[u8], ByteOrder) -> Result<T>,
    ) -> Result<Vec<T>> {
        let total_bytes = checked_byte_len(count, elem_size, limits, context)?;
        let raw = self.read_bytes(total_bytes, context)?;
        let mut out = Vec::with_capacity(count);
        for chunk in raw.chunks_exact(elem_size) {
            out.push(decode(chunk, order)?);
        }
        Ok(out)
    }

    pub fn skip_xdr_padding(&mut self, len: usize, context: &str) -> Result<()> {
        let pad = netcdf_core::padding_to_4(len);
        if pad > 0 {
            let _ = self.read_bytes(pad, context)?;
        }
        Ok(())
    }
}

/// Decode a 2-byte integer into `u16` according to `order`.
pub fn decode_u16(chunk: &[u8], order: ByteOrder) -> Result<u16> {
    let arr: [u8; 2] = chunk
        .try_into()
        .map_err(|_| Error::InvalidPayload("invalid 2-byte slice".to_string()))?;
    Ok(match order {
        ByteOrder::Big => u16::from_be_bytes(arr),
        ByteOrder::Little => u16::from_le_bytes(arr),
    })
}

/// Decode a 4-byte integer into `u32` according to `order`.
pub fn decode_u32(chunk: &[u8], order: ByteOrder) -> Result<u32> {
    let arr: [u8; 4] = chunk
        .try_into()
        .map_err(|_| Error::InvalidPayload("invalid 4-byte slice".to_string()))?;
    Ok(match order {
        ByteOrder::Big => u32::from_be_bytes(arr),
        ByteOrder::Little => u32::from_le_bytes(arr),
    })
}

/// Decode an 8-byte integer into `u64` according to `order`.
pub fn decode_u64(chunk: &[u8], order: ByteOrder) -> Result<u64> {
    let arr: [u8; 8] = chunk
        .try_into()
        .map_err(|_| Error::InvalidPayload("invalid 8-byte slice".to_string()))?;
    Ok(match order {
        ByteOrder::Big => u64::from_be_bytes(arr),
        ByteOrder::Little => u64::from_le_bytes(arr),
    })
}

/// Standard IEEE 802.3 CRC32 (reflected polynomial `0xEDB8_8320`) used by DAP4 checksums.
/// Uses a compact 16-entry nibble lookup table.
pub fn crc32_dap4(data: &[u8]) -> u32 {
    const NIBBLE_LUT: [u32; 16] = [
        0x0000_0000,
        0x1db7_1064,
        0x3b6e_20c8,
        0x26d9_30ac,
        0x76dc_4190,
        0x6b6b_51f4,
        0x4db2_6158,
        0x5005_713c,
        0xedb8_8320,
        0xf00f_9344,
        0xd6d6_a3e8,
        0xcb61_b38c,
        0x9b64_c2b0,
        0x86d3_d2d4,
        0xa00a_e278,
        0xbdbd_f21c,
    ];
    let mut state = !0u32;
    for &byte in data {
        state ^= u32::from(byte);
        let lo = (state & 0x0f) as usize;
        state = (state >> 4) ^ NIBBLE_LUT.get(lo).copied().unwrap_or(0);
        let hi = (state & 0x0f) as usize;
        state = (state >> 4) ^ NIBBLE_LUT.get(hi).copied().unwrap_or(0);
    }
    !state
}
