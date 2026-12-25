//! Shared HDF5 Virtual Dataset (VDS) mapping model and binary codec.
//!
//! Encodes and decodes layout message version 4, class 3 (`Virtual`), and the
//! global-heap VDS mapping table (`H5S_SEL_ALL` and regular `H5S_SEL_HYPERSLABS`
//! selections, including `%b` block-template names and `UNLIMITED` counts).

use crate::{jenkins_lookup3, Error, Result, UNLIMITED};

/// HDF5 layout message version and class for virtual datasets.
pub const VDS_LAYOUT_VERSION: u8 = 4;
pub const VDS_LAYOUT_CLASS: u8 = 3;
/// VDS global-heap mapping table format version.
pub const VDS_MAPPING_VERSION: u8 = 0;

/// HDF5 serialized dataspace selection type tags.
const SEL_TYPE_NONE: u32 = 0;
const SEL_TYPE_HYPERSLABS: u32 = 2;
const SEL_TYPE_ALL: u32 = 3;

const SEL_VERSION_1: u32 = 1;
const SEL_VERSION_2: u32 = 2;
const SEL_VERSION_3: u32 = 3;

const SEL_FLAG_REGULAR: u8 = 0x01;

/// Safety bounds for decoding untrusted VDS mapping tables.
pub const MAX_VDS_RANK: usize = 32;
pub const MAX_VDS_MAPPINGS: usize = 1_000_000;
pub const MAX_VDS_PATH_BYTES: usize = 65_536;

/// Missing-source handling policy for virtual dataset definitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MissingSourcePolicy {
    /// Return the virtual dataset's declared fill value when a source file or
    /// dataset is unavailable (matches HDF5 default behavior).
    #[default]
    FillValue,
}

/// Virtual dataset view bound semantics (`H5D_vds_view_t`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VdsView {
    /// Include all blocks up to the first missing block (`H5D_VDS_FIRST_MISSING`).
    FirstMissing,
    /// Include all blocks up to the last available block (`H5D_VDS_LAST_AVAILABLE`).
    #[default]
    LastAvailable,
}

/// Dataspace selection attached to one side (source or virtual) of a VDS mapping.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VirtualSelection {
    /// Entire dataspace (`H5S_SEL_ALL`).
    All,
    /// Regular N-D hyperslab (`start`, `stride`, `count`, `block`).
    ///
    /// A `count[d]` equal to [`UNLIMITED`] marks an unbounded sequence of
    /// blocks along axis `d` (used with `%b` printf-style source paths).
    Hyperslab {
        start: Vec<u64>,
        stride: Vec<u64>,
        count: Vec<u64>,
        block: Vec<u64>,
    },
}

impl VirtualSelection {
    /// Construct a contiguous single-block hyperslab (`stride = 1, count = 1`).
    pub fn slice_block(start: Vec<u64>, block: Vec<u64>) -> Result<Self> {
        if start.is_empty() || start.len() != block.len() {
            return Err(Error::InvalidData(
                "VDS slice hyperslab start and block must be non-empty and match in rank".into(),
            ));
        }
        let rank = start.len();
        let sel = Self::Hyperslab {
            start,
            stride: vec![1; rank],
            count: vec![1; rank],
            block,
        };
        sel.validate()?;
        Ok(sel)
    }

    /// Validate rank consistency, non-zero strides/blocks, and bounds.
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::All => Ok(()),
            Self::Hyperslab {
                start,
                stride,
                count,
                block,
            } => {
                let rank = start.len();
                if rank == 0 || rank > MAX_VDS_RANK {
                    return Err(Error::InvalidData(format!(
                        "VDS hyperslab rank {rank} must be in 1..={MAX_VDS_RANK}"
                    )));
                }
                if stride.len() != rank || count.len() != rank || block.len() != rank {
                    return Err(Error::InvalidData(
                        "VDS hyperslab start/stride/count/block ranks must match".into(),
                    ));
                }
                for d in 0..rank {
                    if start[d] == UNLIMITED {
                        return Err(Error::InvalidData(format!(
                            "VDS hyperslab start[{d}] cannot be UNLIMITED"
                        )));
                    }
                    if stride[d] == 0 || stride[d] == UNLIMITED {
                        return Err(Error::InvalidData(format!(
                            "VDS hyperslab stride[{d}] must be finite and non-zero"
                        )));
                    }
                    if block[d] == 0 || block[d] == UNLIMITED {
                        return Err(Error::InvalidData(format!(
                            "VDS hyperslab block[{d}] must be finite and non-zero"
                        )));
                    }
                    if count[d] == 0 {
                        return Err(Error::InvalidData(format!(
                            "VDS hyperslab count[{d}] must be non-zero"
                        )));
                    }
                    if count[d] > 1 && stride[d] < block[d] {
                        return Err(Error::InvalidData(format!(
                            "VDS hyperslab overlapping stride[{d}]={} < block[{d}]={}",
                            stride[d], block[d]
                        )));
                    }
                }
                Ok(())
            }
        }
    }

    /// Return the axis with an [`UNLIMITED`] count, if any (at most one is
    /// permitted for `%b` template expansion).
    pub fn unlimited_axis(&self) -> Option<usize> {
        match self {
            Self::All => None,
            Self::Hyperslab { count, .. } => count.iter().position(|&c| c == UNLIMITED),
        }
    }
}

/// One source-to-virtual mapping entry stored in the VDS global-heap object.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VirtualMapping {
    /// Source HDF5/NetCDF-4 file path (may contain `%b` for unlimited mappings).
    pub source_file: String,
    /// Source dataset path inside `source_file`.
    pub source_dataset: String,
    /// Selection within `source_dataset`.
    pub source_selection: VirtualSelection,
    /// Selection within the virtual dataset.
    pub virtual_selection: VirtualSelection,
}

impl VirtualMapping {
    /// Validate path strings and both selections.
    pub fn validate(&self) -> Result<()> {
        validate_c_string(&self.source_file, "source file")?;
        validate_c_string(&self.source_dataset, "source dataset")?;
        self.source_selection.validate()?;
        self.virtual_selection.validate()?;
        if self.source_selection.unlimited_axis().is_some() {
            return Err(Error::InvalidData(
                "VDS source selection cannot use UNLIMITED count".into(),
            ));
        }
        if let VirtualSelection::Hyperslab { count, .. } = &self.virtual_selection {
            let unlim_count = count.iter().filter(|&&c| c == UNLIMITED).count();
            if unlim_count > 1 {
                return Err(Error::InvalidData(
                    "VDS mapping supports at most one UNLIMITED axis".into(),
                ));
            }
            if unlim_count == 1 && !has_printf_block_token(&self.source_file) {
                return Err(Error::InvalidData(
                    "UNLIMITED VDS mapping source_file must contain '%b'".into(),
                ));
            }
        }
        Ok(())
    }
}

/// Return `true` when `path` contains an unescaped `%b` block placeholder.
pub fn has_printf_block_token(path: &str) -> bool {
    let bytes = path.as_bytes();
    let mut i = 0;
    while i + 1 < bytes.len() {
        if bytes[i] == b'%' {
            if bytes[i + 1] == b'%' {
                i += 2;
                continue;
            }
            if bytes[i + 1] == b'b' {
                return true;
            }
        }
        i += 1;
    }
    false
}

/// Return `true` when `path` is absolute, rooted (`/` or `\`), or carries a
/// drive/UNC prefix (e.g. `C:\...`, `C:/...`, `\\server\share`) on any host OS.
pub fn is_absolute_or_rooted_vds_path(path: &str) -> bool {
    if path.starts_with('/') || path.starts_with('\\') {
        return true;
    }
    let bytes = path.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return true;
    }
    std::path::Path::new(path).components().any(|c| {
        matches!(
            c,
            std::path::Component::RootDir | std::path::Component::Prefix(_)
        )
    })
}

/// Return `true` when `path` contains a `..` parent-directory segment using
/// either POSIX `/` or Windows `\` separators.
pub fn has_parent_dir_traversal(path: &str) -> bool {
    path.split(['/', '\\']).any(|seg| seg == "..")
}

/// Substitute unescaped `%b` tokens in `template` with decimal `block_index`
/// and unescape `%%` to `%`.
pub fn expand_vds_block_template(template: &str, block_index: u64) -> Result<String> {
    let bytes = template.as_bytes();
    let mut out = String::with_capacity(template.len().saturating_add(8));
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 1 >= bytes.len() {
                return Err(Error::InvalidData(
                    "dangling '%' in VDS source file template".into(),
                ));
            }
            match bytes[i + 1] {
                b'%' => out.push('%'),
                b'b' => out.push_str(&block_index.to_string()),
                other => {
                    return Err(Error::InvalidData(format!(
                        "unsupported format specifier '%{}' in VDS source template",
                        other as char
                    )));
                }
            }
            i += 2;
        } else {
            let ch = template[i..]
                .chars()
                .next()
                .ok_or_else(|| Error::InvalidData("invalid UTF-8 in VDS template".into()))?;
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    Ok(out)
}

fn validate_c_string(s: &str, label: &str) -> Result<()> {
    if s.is_empty() {
        return Err(Error::InvalidData(format!("VDS {label} must not be empty")));
    }
    if s.len() > MAX_VDS_PATH_BYTES {
        return Err(Error::InvalidData(format!(
            "VDS {label} exceeds maximum length of {MAX_VDS_PATH_BYTES} bytes"
        )));
    }
    if s.as_bytes().contains(&0) {
        return Err(Error::InvalidData(format!(
            "VDS {label} cannot contain NUL bytes"
        )));
    }
    Ok(())
}

/// Encode the 14-byte HDF5 data layout message (version 4, class 3: Virtual).
pub fn encode_virtual_layout_message(heap_address: u64, heap_index: u32) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(14);
    bytes.push(VDS_LAYOUT_VERSION);
    bytes.push(VDS_LAYOUT_CLASS);
    bytes.extend_from_slice(&heap_address.to_le_bytes());
    bytes.extend_from_slice(&heap_index.to_le_bytes());
    bytes
}

/// Encode the VDS mapping table object payload stored inside a `GCOL` heap.
pub fn encode_virtual_mappings(mappings: &[VirtualMapping]) -> Result<Vec<u8>> {
    if mappings.is_empty() {
        return Err(Error::InvalidData(
            "virtual dataset must contain at least one mapping".into(),
        ));
    }
    if mappings.len() > MAX_VDS_MAPPINGS {
        return Err(Error::InvalidData(format!(
            "virtual dataset mapping count {} exceeds limit {MAX_VDS_MAPPINGS}",
            mappings.len()
        )));
    }
    let count = u64::try_from(mappings.len())
        .map_err(|_| Error::InvalidData("VDS mapping count overflow".into()))?;
    let mut bytes = Vec::with_capacity(16 + mappings.len().saturating_mul(96));
    bytes.push(VDS_MAPPING_VERSION);
    bytes.extend_from_slice(&count.to_le_bytes());
    for mapping in mappings {
        mapping.validate()?;
        bytes.extend_from_slice(mapping.source_file.as_bytes());
        bytes.push(0);
        bytes.extend_from_slice(mapping.source_dataset.as_bytes());
        bytes.push(0);
        encode_selection(&mapping.source_selection, &mut bytes)?;
        encode_selection(&mapping.virtual_selection, &mut bytes)?;
    }
    let checksum = jenkins_lookup3(&bytes);
    bytes.extend_from_slice(&checksum.to_le_bytes());
    Ok(bytes)
}

fn encode_selection(sel: &VirtualSelection, out: &mut Vec<u8>) -> Result<()> {
    match sel {
        VirtualSelection::All => {
            out.extend_from_slice(&SEL_TYPE_ALL.to_le_bytes());
            out.extend_from_slice(&SEL_VERSION_1.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            Ok(())
        }
        VirtualSelection::Hyperslab {
            start,
            stride,
            count,
            block,
        } => {
            sel.validate()?;
            let rank = u32::try_from(start.len())
                .map_err(|_| Error::InvalidData("VDS rank overflow".into()))?;
            let max_finite = start
                .iter()
                .chain(stride.iter())
                .chain(count.iter())
                .chain(block.iter())
                .copied()
                .filter(|&v| v != UNLIMITED)
                .max()
                .unwrap_or(0);
            let enc_size: u8 = if max_finite < u16::MAX as u64 {
                2
            } else if max_finite < u32::MAX as u64 {
                4
            } else {
                8
            };
            out.extend_from_slice(&SEL_TYPE_HYPERSLABS.to_le_bytes());
            out.extend_from_slice(&SEL_VERSION_3.to_le_bytes());
            out.push(SEL_FLAG_REGULAR);
            out.push(enc_size);
            out.extend_from_slice(&rank.to_le_bytes());
            for d in 0..start.len() {
                for val in [start[d], stride[d], count[d], block[d]] {
                    write_sel_value(val, enc_size, out);
                }
            }
            Ok(())
        }
    }
}

fn write_sel_value(val: u64, enc_size: u8, out: &mut Vec<u8>) {
    match enc_size {
        2 => {
            let encoded = if val == UNLIMITED {
                u16::MAX
            } else {
                val as u16
            };
            out.extend_from_slice(&encoded.to_le_bytes());
        }
        4 => {
            let encoded = if val == UNLIMITED {
                u32::MAX
            } else {
                val as u32
            };
            out.extend_from_slice(&encoded.to_le_bytes());
        }
        _ => out.extend_from_slice(&val.to_le_bytes()),
    }
}

/// Decode and checksum-verify a VDS mapping table from a `GCOL` object payload.
pub fn decode_virtual_mappings(bytes: &[u8]) -> Result<Vec<VirtualMapping>> {
    if bytes.len() < 1 + 8 + 4 {
        return Err(Error::InvalidData(
            "VDS mapping table payload is too short".into(),
        ));
    }
    let body_len = bytes.len() - 4;
    let body = &bytes[..body_len];
    let stored_checksum = u32::from_le_bytes([
        bytes[body_len],
        bytes[body_len + 1],
        bytes[body_len + 2],
        bytes[body_len + 3],
    ]);
    let computed_checksum = jenkins_lookup3(body);
    if stored_checksum != computed_checksum {
        return Err(Error::InvalidData(format!(
            "VDS mapping table checksum mismatch: expected {stored_checksum:#010x}, got {computed_checksum:#010x}"
        )));
    }

    let mut pos = 0usize;
    let version = read_u8(body, &mut pos)?;
    if version != VDS_MAPPING_VERSION {
        return Err(Error::InvalidData(format!(
            "unsupported VDS mapping table version {version}"
        )));
    }
    let raw_count = read_u64_le(body, &mut pos)?;
    let count = usize::try_from(raw_count)
        .map_err(|_| Error::InvalidData("VDS mapping count overflows usize".into()))?;
    if count > MAX_VDS_MAPPINGS {
        return Err(Error::InvalidData(format!(
            "VDS mapping count {count} exceeds limit {MAX_VDS_MAPPINGS}"
        )));
    }
    // Each entry needs at least 2 NUL-terminated non-empty strings + 2 selections (36+ bytes).
    let min_bytes_per_entry = 36usize;
    let remaining = body.len().saturating_sub(pos);
    if count.saturating_mul(min_bytes_per_entry) > remaining {
        return Err(Error::InvalidData(
            "VDS mapping count exceeds remaining payload size".into(),
        ));
    }

    let mut mappings = Vec::with_capacity(count);
    for _ in 0..count {
        let source_file = read_c_string(body, &mut pos, "source file")?;
        let source_dataset = read_c_string(body, &mut pos, "source dataset")?;
        let source_selection = decode_selection(body, &mut pos)?;
        let virtual_selection = decode_selection(body, &mut pos)?;
        let mapping = VirtualMapping {
            source_file,
            source_dataset,
            source_selection,
            virtual_selection,
        };
        mapping.validate()?;
        mappings.push(mapping);
    }
    if pos != body.len() {
        return Err(Error::InvalidData(format!(
            "VDS mapping table has {} trailing unparsed byte(s)",
            body.len() - pos
        )));
    }
    Ok(mappings)
}

fn decode_selection(data: &[u8], pos: &mut usize) -> Result<VirtualSelection> {
    let sel_type = read_u32_le(data, pos)?;
    let version = read_u32_le(data, pos)?;
    match sel_type {
        SEL_TYPE_ALL => {
            if version != SEL_VERSION_1 {
                return Err(Error::InvalidData(format!(
                    "unsupported H5S_SEL_ALL selection version {version}"
                )));
            }
            let _padding = read_u32_le(data, pos)?;
            let _length = read_u32_le(data, pos)?;
            Ok(VirtualSelection::All)
        }
        SEL_TYPE_HYPERSLABS => match version {
            SEL_VERSION_3 => {
                let flags = read_u8(data, pos)?;
                if (flags & SEL_FLAG_REGULAR) == 0 {
                    return Err(Error::InvalidData(
                        "irregular VDS hyperslab selections are not supported".into(),
                    ));
                }
                let enc_size = read_u8(data, pos)?;
                if !matches!(enc_size, 1 | 2 | 4 | 8) {
                    return Err(Error::InvalidData(format!(
                        "unsupported VDS hyperslab encode_size {enc_size}"
                    )));
                }
                let rank_u32 = read_u32_le(data, pos)?;
                decode_regular_hyperslab(data, pos, rank_u32, enc_size)
            }
            SEL_VERSION_2 => {
                let flags = read_u8(data, pos)?;
                if (flags & SEL_FLAG_REGULAR) == 0 {
                    return Err(Error::InvalidData(
                        "irregular v2 VDS hyperslab selections are not supported".into(),
                    ));
                }
                let _length = read_u32_le(data, pos)?;
                let rank_u32 = read_u32_le(data, pos)?;
                decode_regular_hyperslab(data, pos, rank_u32, 8)
            }
            SEL_VERSION_1 => {
                let _padding = read_u32_le(data, pos)?;
                let _length = read_u32_le(data, pos)?;
                let rank_u32 = read_u32_le(data, pos)?;
                let rank = checked_rank(rank_u32)?;
                let num_blocks = read_u32_le(data, pos)?;
                if num_blocks == 0 {
                    return Err(Error::InvalidData(
                        "v1 VDS hyperslab selection has zero blocks".into(),
                    ));
                }
                if num_blocks > 1 {
                    return Err(Error::InvalidData(format!(
                        "multi-block v1 VDS hyperslab selections (num_blocks = {num_blocks}) are not supported"
                    )));
                }
                let mut start = Vec::with_capacity(rank);
                let mut end = Vec::with_capacity(rank);
                for _ in 0..rank {
                    start.push(u64::from(read_u32_le(data, pos)?));
                }
                for _ in 0..rank {
                    end.push(u64::from(read_u32_le(data, pos)?));
                }
                let mut block = Vec::with_capacity(rank);
                for d in 0..rank {
                    let span = end[d]
                        .checked_sub(start[d])
                        .and_then(|v| v.checked_add(1))
                        .ok_or_else(|| {
                            Error::InvalidData("invalid v1 VDS hyperslab bounds".into())
                        })?;
                    block.push(span);
                }
                let sel = VirtualSelection::Hyperslab {
                    start,
                    stride: vec![1; rank],
                    count: vec![1; rank],
                    block,
                };
                sel.validate()?;
                Ok(sel)
            }
            other => Err(Error::InvalidData(format!(
                "unsupported H5S_SEL_HYPERSLABS selection version {other}"
            ))),
        },
        SEL_TYPE_NONE => Err(Error::InvalidData(
            "H5S_SEL_NONE is not supported in VDS mappings".into(),
        )),
        other => Err(Error::InvalidData(format!(
            "unsupported HDF5 dataspace selection type {other}"
        ))),
    }
}

fn decode_regular_hyperslab(
    data: &[u8],
    pos: &mut usize,
    rank_u32: u32,
    enc_size: u8,
) -> Result<VirtualSelection> {
    let rank = checked_rank(rank_u32)?;
    let mut start = Vec::with_capacity(rank);
    let mut stride = Vec::with_capacity(rank);
    let mut count = Vec::with_capacity(rank);
    let mut block = Vec::with_capacity(rank);
    for _ in 0..rank {
        start.push(read_sel_value(data, pos, enc_size)?);
        stride.push(read_sel_value(data, pos, enc_size)?);
        count.push(read_sel_value(data, pos, enc_size)?);
        block.push(read_sel_value(data, pos, enc_size)?);
    }
    let sel = VirtualSelection::Hyperslab {
        start,
        stride,
        count,
        block,
    };
    sel.validate()?;
    Ok(sel)
}

fn checked_rank(rank_u32: u32) -> Result<usize> {
    let rank =
        usize::try_from(rank_u32).map_err(|_| Error::InvalidData("VDS rank overflow".into()))?;
    if rank == 0 || rank > MAX_VDS_RANK {
        return Err(Error::InvalidData(format!(
            "VDS hyperslab rank {rank} must be in 1..={MAX_VDS_RANK}"
        )));
    }
    Ok(rank)
}

fn read_sel_value(data: &[u8], pos: &mut usize, enc_size: u8) -> Result<u64> {
    match enc_size {
        1 => {
            let v = read_u8(data, pos)?;
            Ok(if v == u8::MAX {
                UNLIMITED
            } else {
                u64::from(v)
            })
        }
        2 => {
            let slice = take_slice(data, pos, 2)?;
            let v = u16::from_le_bytes([slice[0], slice[1]]);
            Ok(if v == u16::MAX {
                UNLIMITED
            } else {
                u64::from(v)
            })
        }
        4 => {
            let slice = take_slice(data, pos, 4)?;
            let v = u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]);
            Ok(if v == u32::MAX {
                UNLIMITED
            } else {
                u64::from(v)
            })
        }
        8 => read_u64_le(data, pos),
        _ => Err(Error::InvalidData(format!(
            "invalid VDS selection width {enc_size}"
        ))),
    }
}

fn take_slice<'a>(data: &'a [u8], pos: &mut usize, len: usize) -> Result<&'a [u8]> {
    let end = pos
        .checked_add(len)
        .ok_or_else(|| Error::InvalidData("VDS payload offset overflow".into()))?;
    let slice = data
        .get(*pos..end)
        .ok_or_else(|| Error::InvalidData("truncated VDS mapping payload".into()))?;
    *pos = end;
    Ok(slice)
}

fn read_u8(data: &[u8], pos: &mut usize) -> Result<u8> {
    Ok(take_slice(data, pos, 1)?[0])
}

fn read_u32_le(data: &[u8], pos: &mut usize) -> Result<u32> {
    let s = take_slice(data, pos, 4)?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_u64_le(data: &[u8], pos: &mut usize) -> Result<u64> {
    let s = take_slice(data, pos, 8)?;
    Ok(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

fn read_c_string(data: &[u8], pos: &mut usize, label: &str) -> Result<String> {
    let rem = data
        .get(*pos..)
        .ok_or_else(|| Error::InvalidData("truncated VDS string".into()))?;
    let nul = rem
        .iter()
        .position(|&b| b == 0)
        .ok_or_else(|| Error::InvalidData(format!("unterminated VDS {label}")))?;
    if nul > MAX_VDS_PATH_BYTES {
        return Err(Error::InvalidData(format!(
            "VDS {label} exceeds maximum length of {MAX_VDS_PATH_BYTES} bytes"
        )));
    }
    let s = std::str::from_utf8(&rem[..nul])
        .map_err(|_| Error::InvalidData(format!("non-UTF-8 VDS {label}")))?
        .to_string();
    *pos = pos
        .checked_add(nul + 1)
        .ok_or_else(|| Error::InvalidData("VDS string offset overflow".into()))?;
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn from_hex(hex: &str) -> Vec<u8> {
        let mut out = Vec::with_capacity(hex.len() / 2);
        let b = hex.as_bytes();
        let mut i = 0;
        while i + 1 < b.len() {
            let s = std::str::from_utf8(&b[i..i + 2]).unwrap();
            out.push(u8::from_str_radix(s, 16).unwrap());
            i += 2;
        }
        out
    }

    #[test]
    fn matches_hdf5_reference_vds_concat_bytes() {
        let mappings = vec![
            VirtualMapping {
                source_file: "src_0.h5".into(),
                source_dataset: "x".into(),
                source_selection: VirtualSelection::All,
                virtual_selection: VirtualSelection::slice_block(vec![0, 0], vec![2, 3]).unwrap(),
            },
            VirtualMapping {
                source_file: "src_1.h5".into(),
                source_dataset: "x".into(),
                source_selection: VirtualSelection::All,
                virtual_selection: VirtualSelection::slice_block(vec![2, 0], vec![2, 3]).unwrap(),
            },
        ];
        let encoded = encode_virtual_mappings(&mappings).unwrap();
        let expected = from_hex(
            "0002000000000000007372635f302e6835007800030000000100000000000000000000000200000003000000010202000000000001000100020000000100010003007372635f312e6835007800030000000100000000000000000000000200000003000000010202000000020001000100020000000100010003004125c288",
        );
        assert_eq!(encoded, expected);
        assert_eq!(decode_virtual_mappings(&encoded).unwrap(), mappings);
    }

    #[test]
    fn matches_hdf5_reference_vds_all_and_unlimited_bytes() {
        let all_map = vec![VirtualMapping {
            source_file: "src_0.h5".into(),
            source_dataset: "x".into(),
            source_selection: VirtualSelection::All,
            virtual_selection: VirtualSelection::All,
        }];
        let all_enc = encode_virtual_mappings(&all_map).unwrap();
        let all_ref = from_hex(
            "0001000000000000007372635f302e683500780003000000010000000000000000000000030000000100000000000000000000008c211064",
        );
        assert_eq!(all_enc, all_ref);
        assert_eq!(decode_virtual_mappings(&all_enc).unwrap(), all_map);

        let unlim_map = vec![VirtualMapping {
            source_file: "src_%b.h5".into(),
            source_dataset: "x".into(),
            source_selection: VirtualSelection::All,
            virtual_selection: VirtualSelection::Hyperslab {
                start: vec![0, 0],
                stride: vec![2, 1],
                count: vec![UNLIMITED, 1],
                block: vec![2, 3],
            },
        }];
        let unlim_enc = encode_virtual_mappings(&unlim_map).unwrap();
        let unlim_ref = from_hex(
            "0001000000000000007372635f25622e683500780003000000010000000000000000000000020000000300000001020200000000000200ffff02000000010001000300ce71e26f",
        );
        assert_eq!(unlim_enc, unlim_ref);
        assert_eq!(decode_virtual_mappings(&unlim_enc).unwrap(), unlim_map);
    }

    #[test]
    fn template_expansion_and_checksum_validation() {
        assert_eq!(
            expand_vds_block_template("dir/100%%_src_%b.nc", 42).unwrap(),
            "dir/100%_src_42.nc"
        );
        assert!(expand_vds_block_template("bad_%d.nc", 0).is_err());
        assert!(!has_printf_block_token("literal_%%b.nc"));
        assert!(has_printf_block_token("part_%b.nc"));
        let mut corrupt = from_hex(
            "0001000000000000007372635f302e683500780003000000010000000000000000000000030000000100000000000000000000008c211064",
        );
        corrupt[10] ^= 0xFF;
        assert!(decode_virtual_mappings(&corrupt).is_err());

        // Trailing unparsed bytes inside the checksummed body must be rejected.
        let mut padded_body = from_hex(
            "0001000000000000007372635f302e68350078000300000001000000000000000000000003000000010000000000000000000000",
        );
        padded_body.push(0x00);
        let cksum = jenkins_lookup3(&padded_body);
        padded_body.extend_from_slice(&cksum.to_le_bytes());
        assert!(decode_virtual_mappings(&padded_body).is_err());
    }

    fn build_v1_vds_mapping_table(
        rank: u32,
        num_blocks: u32,
        blocks: &[(&[u32], &[u32])],
    ) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.push(VDS_MAPPING_VERSION);
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.extend_from_slice(b"src_0.h5\0");
        bytes.extend_from_slice(b"x\0");
        // source_selection = H5S_SEL_ALL
        bytes.extend_from_slice(&SEL_TYPE_ALL.to_le_bytes());
        bytes.extend_from_slice(&SEL_VERSION_1.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        // virtual_selection = H5S_SEL_HYPERSLABS v1
        let body_len = 8u32 + num_blocks * rank * 8;
        bytes.extend_from_slice(&SEL_TYPE_HYPERSLABS.to_le_bytes());
        bytes.extend_from_slice(&SEL_VERSION_1.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes()); // reserved
        bytes.extend_from_slice(&body_len.to_le_bytes());
        bytes.extend_from_slice(&rank.to_le_bytes());
        bytes.extend_from_slice(&num_blocks.to_le_bytes());
        for (starts, ends) in blocks {
            for &s in *starts {
                bytes.extend_from_slice(&s.to_le_bytes());
            }
            for &e in *ends {
                bytes.extend_from_slice(&e.to_le_bytes());
            }
        }
        let cksum = jenkins_lookup3(&bytes);
        bytes.extend_from_slice(&cksum.to_le_bytes());
        bytes
    }

    #[test]
    fn decodes_v1_single_block_hyperslab_and_rejects_zero_or_multi_block_v1() {
        let payload = build_v1_vds_mapping_table(2, 1, &[(&[0, 0], &[3, 3])]);
        let decoded = decode_virtual_mappings(&payload).unwrap();
        assert_eq!(
            decoded,
            vec![VirtualMapping {
                source_file: "src_0.h5".into(),
                source_dataset: "x".into(),
                source_selection: VirtualSelection::All,
                virtual_selection: VirtualSelection::Hyperslab {
                    start: vec![0, 0],
                    stride: vec![1, 1],
                    count: vec![1, 1],
                    block: vec![4, 4],
                },
            }]
        );

        let zero_blocks = build_v1_vds_mapping_table(2, 0, &[]);
        assert!(matches!(
            decode_virtual_mappings(&zero_blocks),
            Err(Error::InvalidData(_))
        ));

        let multi_blocks =
            build_v1_vds_mapping_table(2, 2, &[(&[0, 0], &[1, 1]), (&[2, 2], &[3, 3])]);
        assert!(matches!(
            decode_virtual_mappings(&multi_blocks),
            Err(Error::InvalidData(_))
        ));
    }
}
