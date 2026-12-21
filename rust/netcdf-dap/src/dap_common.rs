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
/// and return `(ranges, expected_wire_shape)`.
///
/// Per the DAP2/DAP4 wire specifications, single-index `[idx]` selections preserve rank
/// with length `1` on the wire.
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
        out_shape.push(selected_len);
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

/// Parse an ASCII single-precision floating-point literal directly into `f32`
/// to avoid double rounding through `f64`.
pub fn parse_dap_f32(raw: &str) -> Option<f32> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "nan" => Some(f32::NAN),
        "inf" | "+inf" | "infinity" | "+infinity" => Some(f32::INFINITY),
        "-inf" | "-infinity" => Some(f32::NEG_INFINITY),
        other => other.parse::<f32>().ok(),
    }
}

/// Ensure at least `count * min_bytes_each` bytes remain in `cursor` before decoding
/// variable-length items.
pub fn check_min_remaining(
    cursor: &ByteCursor<'_>,
    count: usize,
    min_bytes_each: usize,
    context: &str,
) -> Result<()> {
    if min_bytes_each == 0 || count == 0 {
        return Ok(());
    }
    let need = count
        .checked_mul(min_bytes_each)
        .ok_or_else(|| Error::InvalidPayload(format!("{context}: wire size overflow")))?;
    if need > cursor.remaining() {
        return Err(Error::InvalidPayload(format!(
            "{context}: truncated stream (need at least {need} bytes for {count} elements, {} remaining)",
            cursor.remaining()
        )));
    }
    Ok(())
}

/// Return a conservative upfront `Vec::with_capacity` bound so crafted counts cannot OOM.
pub fn bounded_capacity(count: usize, remaining: usize, min_bytes_each: usize) -> usize {
    let by_stream = remaining.checked_div(min_bytes_each).unwrap_or(count);
    count.min(by_stream).min(1024)
}

/// Minimum encoded wire bytes required by one variable entry when computing allocation bounds.
pub fn min_var_wire_bytes(var: &crate::model::DapVar, is_dap4: bool) -> usize {
    use crate::model::{DapPrimitive, DapVarKind};
    let elem_min = match &var.kind {
        DapVarKind::Primitive(p) => {
            if is_dap4 {
                p.wire_size_dap4().unwrap_or(8)
            } else {
                match p {
                    DapPrimitive::Float64 => 8,
                    DapPrimitive::Byte if !var.dims.is_empty() => 1,
                    _ => 4,
                }
            }
        }
        DapVarKind::Opaque => 8,
        DapVarKind::Enum { base_type, .. } => base_type.wire_size_dap4().unwrap_or(1),
        DapVarKind::Structure { fields } => fields.iter().fold(0usize, |acc, f| {
            acc.saturating_add(min_var_wire_bytes(f, is_dap4))
        }),
        DapVarKind::Sequence { .. } => {
            if is_dap4 {
                8
            } else {
                4
            }
        }
        DapVarKind::Grid { array, maps } => maps
            .iter()
            .fold(min_var_wire_bytes(array, is_dap4), |acc, m| {
                acc.saturating_add(min_var_wire_bytes(m, is_dap4))
            }),
    };
    if matches!(
        var.kind,
        DapVarKind::Sequence { .. } | DapVarKind::Grid { .. }
    ) {
        return elem_min;
    }
    let count = var.shape().into_iter().fold(1usize, |acc, d| {
        acc.saturating_mul(usize::try_from(d).unwrap_or(usize::MAX))
    });
    count.saturating_mul(elem_min)
}

/// Checked element-product calculation enforcing `limits.max_elements`.
pub fn checked_element_count(shape: &[u64], limits: &DapLimits, context: &str) -> Result<usize> {
    let total = netcdf_core::checked_shape_elements(shape, context)?;
    limits.check_elements(total)?;
    Ok(netcdf_core::checked_usize_from_u64(total, context)?)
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
        decode_u16(self.read_bytes(2, context)?, order)
    }

    pub fn read_u32(&mut self, order: ByteOrder, context: &str) -> Result<u32> {
        decode_u32(self.read_bytes(4, context)?, order)
    }

    pub fn read_u64(&mut self, order: ByteOrder, context: &str) -> Result<u64> {
        decode_u64(self.read_bytes(8, context)?, order)
    }

    /// Read `count` packed scalar elements in `order` into a native-endian
    /// `Vec<T>` using portable SIMD byte-swapping.
    pub fn read_packed_vec<T: netcdf_core::byteswap::EndianScalar>(
        &mut self,
        count: usize,
        order: ByteOrder,
        limits: &DapLimits,
        context: &str,
    ) -> Result<Vec<T>> {
        let total_bytes = checked_byte_len(count, std::mem::size_of::<T>(), limits, context)?;
        if total_bytes == 0 {
            return Ok(Vec::new());
        }
        let raw = self.read_bytes(total_bytes, context)?;
        Ok(netcdf_core::byteswap::decode_packed_scalar_vec::<T>(
            raw,
            count,
            order == ByteOrder::Big,
        ))
    }

    pub fn read_array_packed<T>(
        &mut self,
        count: usize,
        elem_size: usize,
        order: ByteOrder,
        limits: &DapLimits,
        context: &str,
        decode: fn(&[u8], ByteOrder) -> Result<T>,
    ) -> Result<Vec<T>> {
        let total_bytes = checked_byte_len(count, elem_size, limits, context)?;
        let raw = self.read_bytes(total_bytes, context)?;
        let mut out = Vec::with_capacity(count);
        for chunk in raw.chunks_exact(elem_size) {
            out.push(
                decode(chunk, order)
                    .map_err(|err| Error::InvalidPayload(format!("{context}: {err}")))?,
            );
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
/// Uses a slicing-by-8 lookup table for multi-GB/s pure-Rust throughput.
pub fn crc32_dap4(data: &[u8]) -> u32 {
    const fn build_slice8_tables() -> [[u32; 256]; 8] {
        let mut tables = [[0u32; 256]; 8];
        let mut i = 0usize;
        while i < 256 {
            let mut c = i as u32;
            let mut b = 0;
            while b < 8 {
                c = if c & 1 != 0 {
                    (c >> 1) ^ 0xedb8_8320
                } else {
                    c >> 1
                };
                b += 1;
            }
            tables[0][i] = c;
            i += 1;
        }
        let mut t = 1usize;
        while t < 8 {
            let mut j = 0usize;
            while j < 256 {
                let prev = tables[t - 1][j];
                tables[t][j] = (prev >> 8) ^ tables[0][(prev & 0xff) as usize];
                j += 1;
            }
            t += 1;
        }
        tables
    }

    static TABLES: [[u32; 256]; 8] = build_slice8_tables();
    let mut crc = !0u32;
    let mut chunks = data.chunks_exact(8);
    for block in &mut chunks {
        let lo = u32::from_le_bytes([block[0], block[1], block[2], block[3]]) ^ crc;
        let hi = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
        crc = TABLES[7][(lo & 0xff) as usize]
            ^ TABLES[6][((lo >> 8) & 0xff) as usize]
            ^ TABLES[5][((lo >> 16) & 0xff) as usize]
            ^ TABLES[4][(lo >> 24) as usize]
            ^ TABLES[3][(hi & 0xff) as usize]
            ^ TABLES[2][((hi >> 8) & 0xff) as usize]
            ^ TABLES[1][((hi >> 16) & 0xff) as usize]
            ^ TABLES[0][(hi >> 24) as usize];
    }
    for &byte in chunks.remainder() {
        crc = (crc >> 8) ^ TABLES[0][((crc ^ u32::from(byte)) & 0xff) as usize];
    }
    !crc
}
