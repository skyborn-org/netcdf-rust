//! Pure-Rust HDF4 compression codecs (`crle`, `cnbit`, `cskphuff`, `deflate`, `szip`).
//!
//! Every decoder operates strictly on `&[u8]` -> `Vec<u8>` without generic monomorphization.

use std::io::Read;

use flate2::read::ZlibDecoder;
use hdf5_reader::filters::szip;

use crate::error::{Error, Result};

pub(crate) const COMP_CODE_NONE: u16 = 0;
pub(crate) const COMP_CODE_RLE: u16 = 1;
pub(crate) const COMP_CODE_NBIT: u16 = 2;
pub(crate) const COMP_CODE_SKPHUFF: u16 = 3;
pub(crate) const COMP_CODE_DEFLATE: u16 = 4;
pub(crate) const COMP_CODE_SZIP: u16 = 5;

const DFNT_LITEND: u32 = 0x4000;
const DFNT_MASK: u32 = 0x0FFF;

const MAX_SKPHUFF_SKIP_SIZE: usize = 1024;
const SKPHUFF_SUCCMAX: usize = 256;
const SKPHUFF_TWICEMAX: usize = 2 * SKPHUFF_SUCCMAX + 1;
const SKPHUFF_ROOT: usize = 0;

/// Parameters for `COMP_CODE_NBIT`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct NbitParams {
    pub(crate) nt: u32,
    pub(crate) sign_ext: bool,
    pub(crate) fill_one: bool,
    pub(crate) start_bit: u32,
    pub(crate) bit_len: u32,
}

/// Parameters for `COMP_CODE_SZIP`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SzipParams {
    pub(crate) options_mask: u32,
    pub(crate) pixels_per_block: u32,
    pub(crate) pixels_per_scanline: u32,
    pub(crate) bits_per_pixel: u32,
}

/// Parsed HDF4 compression specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CompSpec {
    None,
    Rle,
    Nbit(NbitParams),
    Skphuff { skip_size: usize },
    Deflate,
    Szip(SzipParams),
}

impl CompSpec {
    pub(crate) fn deflate_level_hint(self) -> Option<u32> {
        match self {
            Self::Deflate => Some(6),
            _ => None,
        }
    }
}

/// Decompress `compressed` according to `spec`, validating output size against `max_bytes`.
pub(crate) fn decompress_stream(
    compressed: &[u8],
    spec: &CompSpec,
    expected_len: usize,
    max_bytes: usize,
) -> Result<Vec<u8>> {
    if expected_len > max_bytes {
        return Err(Error::InvalidData(format!(
            "HDF4 decompressed size {expected_len} exceeds limit {max_bytes}"
        )));
    }
    if expected_len == 0 {
        return Ok(Vec::new());
    }
    match *spec {
        CompSpec::None => {
            if compressed.len() < expected_len {
                return Err(Error::InvalidData(format!(
                    "HDF4 uncompressed stream truncated: expected {expected_len} bytes, got {}",
                    compressed.len()
                )));
            }
            Ok(compressed[..expected_len].to_vec())
        }
        CompSpec::Rle => decompress_rle(compressed, expected_len),
        CompSpec::Nbit(params) => decompress_nbit(compressed, expected_len, params),
        CompSpec::Skphuff { skip_size } => decompress_skphuff(compressed, expected_len, skip_size),
        CompSpec::Deflate => decompress_deflate(compressed, expected_len),
        CompSpec::Szip(params) => decompress_szip(compressed, expected_len, params),
    }
}

/// HDF4 byte-level RLE decoder (`crle.c`).
pub(crate) fn decompress_rle(src: &[u8], expected_len: usize) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    out.try_reserve_exact(expected_len).map_err(|_| {
        Error::InvalidData(format!("cannot allocate {expected_len} bytes for HDF4 RLE"))
    })?;

    let mut pos = 0usize;
    while out.len() < expected_len {
        let &ctrl = src.get(pos).ok_or_else(|| {
            Error::InvalidData(format!(
                "HDF4 RLE stream ended at {} of {expected_len} bytes",
                out.len()
            ))
        })?;
        pos += 1;

        if (ctrl & 0x80) != 0 {
            let run_len = usize::from(ctrl & 0x7F) + 3;
            let &val = src
                .get(pos)
                .ok_or_else(|| Error::InvalidData("HDF4 RLE stream ended mid-run".to_string()))?;
            pos += 1;
            let take = run_len.min(expected_len - out.len());
            out.resize(out.len() + take, val);
        } else {
            let lit_len = usize::from(ctrl & 0x7F) + 1;
            let end = pos.checked_add(lit_len).ok_or_else(|| {
                Error::InvalidData("HDF4 RLE literal length overflow".to_string())
            })?;
            let lit = src.get(pos..end).ok_or_else(|| {
                Error::InvalidData("HDF4 RLE stream ended mid-literal".to_string())
            })?;
            pos = end;
            let take = lit.len().min(expected_len - out.len());
            out.extend_from_slice(&lit[..take]);
        }
    }
    Ok(out)
}

fn nbit_element_bytes(nt: u32) -> Result<usize> {
    match nt & DFNT_MASK {
        3 | 4 | 20 | 21 => Ok(1),
        22 | 23 => Ok(2),
        5 | 24 | 25 => Ok(4),
        6 | 26 | 27 => Ok(8),
        other => Err(Error::UnsupportedFeature(format!(
            "unsupported HDF4 N-bit number type {other}"
        ))),
    }
}

struct MsbBitReader<'a> {
    data: &'a [u8],
    byte_idx: usize,
    bit_buf: u64,
    buffered: u32,
}

impl<'a> MsbBitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_idx: 0,
            bit_buf: 0,
            buffered: 0,
        }
    }

    #[inline]
    fn refill(&mut self) {
        while self.buffered <= 56 {
            let Some(&b) = self.data.get(self.byte_idx) else {
                break;
            };
            self.bit_buf |= u64::from(b) << (56 - self.buffered);
            self.buffered += 8;
            self.byte_idx += 1;
        }
    }

    #[inline]
    fn read_bit(&mut self) -> Result<u8> {
        if self.buffered == 0 {
            self.refill();
            if self.buffered == 0 {
                return Err(Error::InvalidData(
                    "HDF4 compressed bitstream ended unexpectedly".to_string(),
                ));
            }
        }
        let bit = ((self.bit_buf >> 63) & 1) as u8;
        self.bit_buf <<= 1;
        self.buffered -= 1;
        Ok(bit)
    }

    fn read_bits_u64(&mut self, nbits: u32) -> Result<u64> {
        if nbits == 0 {
            return Ok(0);
        }
        if nbits > 64 {
            return Err(Error::InvalidData(
                "HDF4 N-bit field width exceeds 64 bits".to_string(),
            ));
        }
        if nbits <= 32 {
            return self.read_bits_le32(nbits).map(u64::from);
        }
        let hi = self.read_bits_le32(32)?;
        let lo_bits = nbits - 32;
        let lo = self.read_bits_le32(lo_bits)?;
        Ok((u64::from(hi) << lo_bits) | u64::from(lo))
    }

    fn read_bits_le32(&mut self, nbits: u32) -> Result<u32> {
        if nbits == 0 {
            return Ok(0);
        }
        if self.buffered < nbits {
            self.refill();
            if self.buffered < nbits {
                return Err(Error::InvalidData(
                    "HDF4 N-bit compressed bitstream ended early".to_string(),
                ));
            }
        }
        let val = (self.bit_buf >> (64 - nbits)) as u32;
        self.bit_buf = if nbits == 64 {
            0
        } else {
            self.bit_buf << nbits
        };
        self.buffered -= nbits;
        Ok(val)
    }
}

/// HDF4 N-bit unpacker (`cnbit.c`).
pub(crate) fn decompress_nbit(
    src: &[u8],
    expected_len: usize,
    params: NbitParams,
) -> Result<Vec<u8>> {
    let elem_bytes = nbit_element_bytes(params.nt)?;
    let elem_bits = (elem_bytes * 8) as u32;
    if params.bit_len == 0 || params.bit_len > elem_bits || params.start_bit >= elem_bits {
        return Err(Error::InvalidData(format!(
            "invalid HDF4 N-bit parameters: start_bit={}, bit_len={}, elem_bits={elem_bits}",
            params.start_bit, params.bit_len
        )));
    }
    if params.start_bit + 1 < params.bit_len {
        return Err(Error::InvalidData(format!(
            "HDF4 N-bit start_bit {} is smaller than bit_len - 1 ({})",
            params.start_bit,
            params.bit_len - 1
        )));
    }
    if !expected_len.is_multiple_of(elem_bytes) {
        return Err(Error::InvalidData(format!(
            "HDF4 N-bit output length {expected_len} is not a multiple of element width {elem_bytes}"
        )));
    }

    let num_elems = expected_len / elem_bytes;
    let mut out = Vec::new();
    out.try_reserve_exact(expected_len).map_err(|_| {
        Error::InvalidData(format!(
            "cannot allocate {expected_len} bytes for HDF4 N-bit"
        ))
    })?;

    let mut bits = MsbBitReader::new(src);
    let little_endian = (params.nt & DFNT_LITEND) != 0;
    let low_shift = params.start_bit + 1 - params.bit_len;
    let bit_mask = if params.bit_len == 64 {
        u64::MAX
    } else {
        (1u64 << params.bit_len) - 1
    };
    let field_mask = bit_mask << low_shift;
    let base_fill = if params.fill_one { u64::MAX } else { 0 };
    let elem_mask = if elem_bits == 64 {
        u64::MAX
    } else {
        (1u64 << elem_bits) - 1
    };
    let above_shift = params.start_bit + 1;
    let above_mask = if above_shift >= 64 {
        0
    } else {
        (u64::MAX << above_shift) & elem_mask
    };

    for _ in 0..num_elems {
        let raw = bits.read_bits_u64(params.bit_len)? & bit_mask;
        let mut val = (base_fill & !field_mask) | (raw << low_shift);
        if params.sign_ext && above_mask != 0 {
            let sign_is_set = ((raw >> (params.bit_len - 1)) & 1) != 0;
            if sign_is_set {
                val |= above_mask;
            } else {
                val &= !above_mask;
            }
        }
        val &= elem_mask;
        if little_endian {
            out.extend_from_slice(&val.to_le_bytes()[..elem_bytes]);
        } else {
            out.extend_from_slice(&val.to_be_bytes()[8 - elem_bytes..]);
        }
    }

    Ok(out)
}

#[derive(Clone)]
struct SplayTree {
    up: Vec<u16>,
    left: Vec<u16>,
    right: Vec<u16>,
}

impl SplayTree {
    fn new() -> Self {
        let up = (0..SKPHUFF_TWICEMAX).map(|i| (i >> 1) as u16).collect();
        let left = (0..SKPHUFF_SUCCMAX).map(|j| (2 * j) as u16).collect();
        let right = (0..SKPHUFF_SUCCMAX).map(|j| (2 * j + 1) as u16).collect();
        Self { up, left, right }
    }

    #[inline]
    fn decode_symbol(&mut self, bits: &mut MsbBitReader<'_>) -> Result<u8> {
        let mut node = SKPHUFF_ROOT;
        while node < SKPHUFF_SUCCMAX {
            let bit = bits.read_bit()?;
            node = if bit != 0 {
                self.right[node] as usize
            } else {
                self.left[node] as usize
            };
        }
        let sym = (node - SKPHUFF_SUCCMAX) as u8;
        self.splay(node);
        Ok(sym)
    }

    #[inline]
    fn splay(&mut self, mut a: usize) {
        while a != SKPHUFF_ROOT {
            let c = self.up[a] as usize;
            if c != SKPHUFF_ROOT {
                let d = self.up[c] as usize;
                let mut b = self.left[d] as usize;
                if c == b {
                    b = self.right[d] as usize;
                    self.right[d] = a as u16;
                } else {
                    self.left[d] = a as u16;
                }
                if self.left[c] as usize == a {
                    self.left[c] = b as u16;
                } else {
                    self.right[c] = b as u16;
                }
                self.up[a] = d as u16;
                self.up[b] = c as u16;
                a = d;
            } else {
                a = c;
            }
        }
    }
}

/// HDF4 Skipping-Huffman adaptive splay-tree decoder (`cskphuff.c`).
pub(crate) fn decompress_skphuff(
    src: &[u8],
    expected_len: usize,
    skip_size: usize,
) -> Result<Vec<u8>> {
    if skip_size == 0 || skip_size > MAX_SKPHUFF_SKIP_SIZE {
        return Err(Error::InvalidData(format!(
            "invalid HDF4 Skipping-Huffman skip_size {skip_size}"
        )));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(expected_len).map_err(|_| {
        Error::InvalidData(format!(
            "cannot allocate {expected_len} bytes for HDF4 Skipping-Huffman"
        ))
    })?;

    let mut trees = vec![SplayTree::new(); skip_size];
    let mut bits = MsbBitReader::new(src);
    let mut lane = 0usize;
    for _ in 0..expected_len {
        let sym = trees[lane].decode_symbol(&mut bits)?;
        out.push(sym);
        lane += 1;
        if lane == skip_size {
            lane = 0;
        }
    }
    Ok(out)
}

/// HDF4 zlib DEFLATE decoder.
pub(crate) fn decompress_deflate(src: &[u8], expected_len: usize) -> Result<Vec<u8>> {
    let mut decoder = ZlibDecoder::new(src);
    let mut out = Vec::new();
    out.try_reserve_exact(expected_len).map_err(|_| {
        Error::InvalidData(format!(
            "cannot allocate {expected_len} bytes for HDF4 DEFLATE"
        ))
    })?;
    let cap = u64::try_from(expected_len)
        .unwrap_or(u64::MAX)
        .saturating_add(1);
    decoder
        .by_ref()
        .take(cap)
        .read_to_end(&mut out)
        .map_err(|e| Error::InvalidData(format!("HDF4 DEFLATE decompression failed: {e}")))?;
    if out.len() != expected_len {
        return Err(Error::InvalidData(format!(
            "HDF4 DEFLATE output length mismatch: expected {expected_len}, got {}",
            out.len()
        )));
    }
    Ok(out)
}

/// HDF4 SZIP decoder delegating to `hdf5_reader::filters::szip`.
pub(crate) fn decompress_szip(
    src: &[u8],
    expected_len: usize,
    params: SzipParams,
) -> Result<Vec<u8>> {
    let orig_len_u32 = u32::try_from(expected_len)
        .map_err(|_| Error::InvalidData("HDF4 SZIP output size exceeds u32::MAX".to_string()))?;
    let mut framed = Vec::new();
    framed
        .try_reserve_exact(4 + src.len())
        .map_err(|_| Error::InvalidData("HDF4 SZIP buffer allocation failed".into()))?;
    framed.extend_from_slice(&orig_len_u32.to_le_bytes());
    framed.extend_from_slice(src);

    let client_data = [
        params.options_mask & 0xFFFF,
        params.pixels_per_block,
        params.bits_per_pixel,
        params.pixels_per_scanline,
    ];
    let out = szip::decompress_with_limit(&framed, &client_data, expected_len)?;
    if out.len() != expected_len {
        return Err(Error::InvalidData(format!(
            "HDF4 SZIP output length mismatch: expected {expected_len}, got {}",
            out.len()
        )));
    }
    Ok(out)
}
