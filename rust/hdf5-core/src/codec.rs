//! Shared codec error, filter registry metadata, bitstream I/O, and bounds-checked slice helpers.

use std::fmt;

/// Standard and registered community HDF5 filter IDs.
pub const FILTER_DEFLATE: u16 = 1;
pub const FILTER_SHUFFLE: u16 = 2;
pub const FILTER_FLETCHER32: u16 = 3;
pub const FILTER_SZIP: u16 = 4;
pub const FILTER_NBIT: u16 = 5;
pub const FILTER_SCALEOFFSET: u16 = 6;
/// HDF Group registered BZip2 filter (`H5Z-bzip2`).
pub const FILTER_BZIP2: u16 = 307;
/// HDF Group registered LZF filter (`h5py`).
pub const FILTER_LZF: u16 = 32000;
/// HDF Group registered Blosc1 filter (`c-blosc`).
pub const FILTER_BLOSC: u16 = 32001;
/// HDF Group registered MAFISC filter.
pub const FILTER_MAFISC: u16 = 32002;
/// HDF Group registered Snappy filter.
pub const FILTER_SNAPPY: u16 = 32003;
/// HDF Group registered LZ4 filter (`H5Z-lz4`).
pub const FILTER_LZ4: u16 = 32004;
/// HDF Group registered Bitshuffle filter (`kiyo-masui/bitshuffle`).
pub const FILTER_BITSHUFFLE: u16 = 32008;
/// HDF Group registered FCIDECOMP (JPEG-LS) filter.
pub const FILTER_FCIDECOMP: u16 = 32011;
/// HDF Group registered ZFP filter (`H5Z-ZFP`).
pub const FILTER_ZFP: u16 = 32013;
/// HDF Group registered Zstandard filter (`H5Z-zstd`, NetCDF-C 4.9+).
pub const FILTER_ZSTD: u16 = 32015;
/// HDF Group registered SZ (v2) filter.
pub const FILTER_SZ: u16 = 32017;
/// HDF Group registered JPEG filter.
pub const FILTER_JPEG: u16 = 32019;
/// HDF Group registered VBZ filter.
pub const FILTER_VBZ: u16 = 32020;
/// HDF Group registered NDZIP filter.
pub const FILTER_NDZIP: u16 = 32021;
/// HDF Group registered SPERR filter.
pub const FILTER_SPERR: u16 = 32023;
/// HDF Group registered SZ3 filter (`szcompressor/SZ3`).
pub const FILTER_SZ3: u16 = 32024;
/// HDF Group registered Blosc2 filter (`c-blosc2`).
pub const FILTER_BLOSC2: u16 = 32026;
/// HDF Group registered ZFP-bit-rate/legacy alias table entry (see HDF Group registry).
pub const FILTER_LZO: u16 = 305;

/// Look up the canonical name for a standard or HDF Group registered filter ID.
pub fn registered_filter_name(id: u16) -> Option<&'static str> {
    Some(match id {
        FILTER_DEFLATE => "deflate",
        FILTER_SHUFFLE => "shuffle",
        FILTER_FLETCHER32 => "fletcher32",
        FILTER_SZIP => "szip",
        FILTER_NBIT => "nbit",
        FILTER_SCALEOFFSET => "scaleoffset",
        FILTER_LZO => "lzo",
        FILTER_BZIP2 => "bzip2",
        FILTER_LZF => "lzf",
        FILTER_BLOSC => "blosc",
        FILTER_MAFISC => "mafisc",
        FILTER_SNAPPY => "snappy",
        FILTER_LZ4 => "lz4",
        FILTER_BITSHUFFLE => "bitshuffle",
        FILTER_FCIDECOMP => "fcidecomp",
        FILTER_ZFP => "zfp",
        FILTER_ZSTD => "zstd",
        FILTER_SZ => "sz",
        FILTER_JPEG => "jpeg",
        FILTER_VBZ => "vbz",
        FILTER_NDZIP => "ndzip",
        FILTER_SPERR => "sperr",
        FILTER_SZ3 => "sz3",
        FILTER_BLOSC2 => "blosc2",
        _ => return None,
    })
}

/// Format a filter ID with its registered name when known.
pub fn format_filter_id(id: u16) -> String {
    match registered_filter_name(id) {
        Some(name) => format!("filter id {id} ({name})"),
        None => format!("filter id {id}"),
    }
}

/// Errors produced by shared pure-Rust codec primitives.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CodecError {
    #[error("{0}")]
    Invalid(String),
    #[error("{0}")]
    Unsupported(String),
    #[error("checksum mismatch: expected 0x{expected:08x}, got 0x{actual:08x}")]
    ChecksumMismatch { expected: u32, actual: u32 },
}

pub type CodecResult<T> = std::result::Result<T, CodecError>;

/// Callback decoding a compressed block with a strict output byte ceiling.
pub type BlockDecompressFn<'a> = &'a dyn Fn(&[u8], usize) -> CodecResult<Vec<u8>>;
/// Callback encoding a raw block without a tunable level argument.
pub type BlockCompressFn<'a> = &'a dyn Fn(&[u8]) -> Vec<u8>;
/// Callback encoding a raw block with a compression level argument.
pub type LeveledCompressFn<'a> = &'a dyn Fn(&[u8], u32) -> CodecResult<Vec<u8>>;

/// Allocate a zero-filled output buffer fallibly so untrusted lengths cannot abort.
pub fn try_zeroed_vec(len: usize, context: &str) -> CodecResult<Vec<u8>> {
    let mut out = Vec::new();
    out.try_reserve_exact(len).map_err(|_| {
        CodecError::Invalid(format!("{context}: cannot allocate {len} output bytes"))
    })?;
    out.resize(len, 0);
    Ok(out)
}

/// Slice `bytes[offset..offset + len]` with checked arithmetic.
#[inline]
pub fn slice_checked<'a>(
    bytes: &'a [u8],
    offset: usize,
    len: usize,
    context: &str,
) -> CodecResult<&'a [u8]> {
    let end = offset
        .checked_add(len)
        .ok_or_else(|| CodecError::Invalid(format!("{context}: offset overflow")))?;
    bytes.get(offset..end).ok_or_else(|| {
        CodecError::Invalid(format!(
            "{context}: truncated buffer (need {end} bytes, got {})",
            bytes.len()
        ))
    })
}

/// Read a little-endian `u16` at `offset`.
#[inline]
pub fn read_u16_le(bytes: &[u8], offset: usize, context: &str) -> CodecResult<u16> {
    let s = slice_checked(bytes, offset, 2, context)?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

/// Read a little-endian `u32` at `offset`.
#[inline]
pub fn read_u32_le(bytes: &[u8], offset: usize, context: &str) -> CodecResult<u32> {
    let s = slice_checked(bytes, offset, 4, context)?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

/// Read a little-endian `u64` at `offset`.
#[inline]
pub fn read_u64_le(bytes: &[u8], offset: usize, context: &str) -> CodecResult<u64> {
    let s = slice_checked(bytes, offset, 8, context)?;
    Ok(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

/// Low-bit mask for `bits` in `0..=8`.
#[inline]
pub fn low_mask_u8(bits: usize) -> u8 {
    if bits >= 8 {
        u8::MAX
    } else {
        (1u8 << bits).wrapping_sub(1)
    }
}

/// MSB-first bit reader shared across bit-packed HDF5 codecs.
pub struct MsbBitReader<'a> {
    data: &'a [u8],
    byte_idx: usize,
    bits_left: u8,
}

impl<'a> MsbBitReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_idx: 0,
            bits_left: 8,
        }
    }

    /// Read up to 8 bits (MSB-first) as a right-aligned byte.
    pub fn read_bits_u8(&mut self, count: usize, context: &str) -> CodecResult<u8> {
        if count > 8 {
            return Err(CodecError::Invalid(format!(
                "{context}: bit read width {count} exceeds 8"
            )));
        }
        if count == 0 {
            return Ok(0);
        }
        let mut remaining = count as u8;
        let mut value = 0u16;
        while remaining > 0 {
            let current = *self.data.get(self.byte_idx).ok_or_else(|| {
                CodecError::Invalid(format!("{context}: packed stream ended early"))
            })?;
            let take = remaining.min(self.bits_left);
            let shift = self.bits_left - take;
            let chunk = (current >> shift) & low_mask_u8(usize::from(take));
            value = (value << take) | u16::from(chunk);
            self.bits_left -= take;
            remaining -= take;
            if self.bits_left == 0 {
                self.byte_idx = self.byte_idx.saturating_add(1);
                self.bits_left = 8;
            }
        }
        Ok(value as u8)
    }

    /// Read up to 32 bits (MSB-first) as a right-aligned `u32`.
    pub fn read_bits_u32(&mut self, count: u32, context: &str) -> CodecResult<u32> {
        if count > 32 {
            return Err(CodecError::Invalid(format!(
                "{context}: bit read width {count} exceeds 32"
            )));
        }
        let mut remaining = count as usize;
        let mut value = 0u32;
        while remaining > 0 {
            let take = remaining.min(8);
            let chunk = u32::from(self.read_bits_u8(take, context)?);
            value = (value << take) | chunk;
            remaining -= take;
        }
        Ok(value)
    }
}

/// MSB-first bit writer shared across bit-packed HDF5 codecs and codec tests.
pub struct MsbBitWriter {
    data: Vec<u8>,
    bits_left: u8,
}

impl Default for MsbBitWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl MsbBitWriter {
    pub fn new() -> Self {
        Self {
            data: vec![0],
            bits_left: 8,
        }
    }

    /// Write the lowest `count` bits (`0..=8`) of `value` MSB-first.
    pub fn write_bits_u8(&mut self, value: u8, count: usize) {
        if count == 0 {
            return;
        }
        let mut remaining = count.min(8);
        while remaining > 0 {
            let take = remaining.min(usize::from(self.bits_left));
            let shift = remaining - take;
            let chunk = (value >> shift) & low_mask_u8(take);
            if let Some(last) = self.data.last_mut() {
                *last |= chunk << (usize::from(self.bits_left) - take);
            }
            self.bits_left -= take as u8;
            remaining -= take;
            if self.bits_left == 0 {
                self.data.push(0);
                self.bits_left = 8;
            }
        }
    }

    /// Write the lowest `count` bits (`0..=32`) of `value` MSB-first.
    pub fn write_bits_u32(&mut self, value: u32, count: u32) {
        let mut remaining = count as usize;
        while remaining > 0 {
            let take = remaining.min(8);
            let shift = remaining - take;
            let chunk = ((value >> shift) & u32::from(low_mask_u8(take))) as u8;
            self.write_bits_u8(chunk, take);
            remaining -= take;
        }
    }

    /// Write a single bit (`0` or `1`).
    #[inline]
    pub fn write_bit(&mut self, bit: bool) {
        self.write_bits_u8(u8::from(bit), 1);
    }

    /// Flush partial trailing byte (zero-padded in LSBs) and return owned buffer.
    pub fn finish(mut self) -> Vec<u8> {
        if self.bits_left == 8 {
            self.data.pop();
        }
        self.data
    }
}

/// Capability descriptor for a built-in HDF5 filter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FilterCapability {
    pub id: u16,
    pub name: &'static str,
    pub can_read: bool,
    pub can_write: bool,
}

impl fmt::Display for FilterCapability {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} ({}): read={}, write={}",
            self.name, self.id, self.can_read, self.can_write
        )
    }
}

/// Canonical built-in read/write filter capability table shared by reader and writer crates.
pub fn builtin_filter_capabilities(lz4_enabled: bool) -> Vec<FilterCapability> {
    let mut caps = vec![
        FilterCapability {
            id: FILTER_DEFLATE,
            name: "deflate",
            can_read: true,
            can_write: true,
        },
        FilterCapability {
            id: FILTER_SHUFFLE,
            name: "shuffle",
            can_read: true,
            can_write: true,
        },
        FilterCapability {
            id: FILTER_FLETCHER32,
            name: "fletcher32",
            can_read: true,
            can_write: true,
        },
        FilterCapability {
            id: FILTER_SZIP,
            name: "szip",
            can_read: true,
            can_write: true,
        },
        FilterCapability {
            id: FILTER_NBIT,
            name: "nbit",
            can_read: true,
            can_write: true,
        },
        FilterCapability {
            id: FILTER_SCALEOFFSET,
            name: "scaleoffset",
            can_read: true,
            can_write: true,
        },
        FilterCapability {
            id: FILTER_BZIP2,
            name: "bzip2",
            can_read: true,
            can_write: true,
        },
        FilterCapability {
            id: FILTER_BLOSC,
            name: "blosc",
            can_read: true,
            can_write: true,
        },
        FilterCapability {
            id: FILTER_BLOSC2,
            name: "blosc2",
            can_read: true,
            can_write: true,
        },
        FilterCapability {
            id: FILTER_BITSHUFFLE,
            name: "bitshuffle",
            can_read: true,
            can_write: true,
        },
        FilterCapability {
            id: FILTER_ZSTD,
            name: "zstd",
            can_read: true,
            can_write: true,
        },
    ];
    if lz4_enabled {
        caps.push(FilterCapability {
            id: FILTER_LZ4,
            name: "lz4",
            can_read: true,
            can_write: true,
        });
    }
    caps
}
