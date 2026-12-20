//! Pure-Rust Blosc1 container decoder and encoder (`lz4`, `lz4hc`, `zlib`, `zstd`, `blosclz`).
//!
//! Supports `noshuffle` (0), byte `shuffle` (1), and `bitshuffle` (2) filters matching
//! `numcodecs.Blosc` (Zarr v2) and the Zarr v3 `blosc` codec.

use crate::codec::zstd;
use crate::error::{Error, Result};
use crate::io_util::{read_u32_le, slice_range};
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use flate2::Compression;
use std::io::{Read, Write};

const BLOSC_HEADER_LEN: usize = 16;
const BLOSC_DOSHUFFLE: u8 = 0x01;
const BLOSC_MEMCPYED: u8 = 0x02;
const BLOSC_DOBITSHUFFLE: u8 = 0x04;
const BLOSC_SPLIT_FLAG: u8 = 0x10;
const BLOSC_MIN_HEADER_VERSION: u8 = 2;
const BLOSC_DEFAULT_BLOCKSIZE: usize = 256 * 1024;
const BLOSC_SPLIT_MIN_BYTES: usize = 128;

/// Blosc internal shuffle filter mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BloscShuffle {
    NoShuffle,
    #[default]
    Shuffle,
    BitShuffle,
    Auto,
}

impl BloscShuffle {
    pub fn from_v2_int(v: i64) -> Result<Self> {
        match v {
            -1 => Ok(Self::Auto),
            0 => Ok(Self::NoShuffle),
            1 => Ok(Self::Shuffle),
            2 => Ok(Self::BitShuffle),
            other => Err(Error::InvalidMetadata(format!(
                "unsupported Blosc shuffle value {other}"
            ))),
        }
    }

    pub fn to_v2_int(self) -> i64 {
        match self {
            Self::Auto => -1,
            Self::NoShuffle => 0,
            Self::Shuffle => 1,
            Self::BitShuffle => 2,
        }
    }

    pub fn from_v3_str(s: &str) -> Result<Self> {
        match s {
            "noshuffle" => Ok(Self::NoShuffle),
            "shuffle" => Ok(Self::Shuffle),
            "bitshuffle" => Ok(Self::BitShuffle),
            other => Err(Error::InvalidMetadata(format!(
                "unsupported Zarr v3 Blosc shuffle '{other}'"
            ))),
        }
    }

    pub fn to_v3_str(self) -> &'static str {
        match self {
            Self::NoShuffle => "noshuffle",
            Self::Shuffle | Self::Auto => "shuffle",
            Self::BitShuffle => "bitshuffle",
        }
    }
}

/// Blosc internal compressor name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BloscCname {
    #[default]
    Lz4,
    Lz4Hc,
    Zlib,
    Zstd,
    BloscLz,
}

impl BloscCname {
    pub fn parse(name: &str) -> Result<Self> {
        match name.to_ascii_lowercase().as_str() {
            "lz4" => Ok(Self::Lz4),
            "lz4hc" => Ok(Self::Lz4Hc),
            "zlib" => Ok(Self::Zlib),
            "zstd" => Ok(Self::Zstd),
            "blosclz" => Ok(Self::BloscLz),
            other => Err(Error::UnsupportedCodec(format!(
                "unsupported Blosc compressor '{other}'"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Lz4 => "lz4",
            Self::Lz4Hc => "lz4hc",
            Self::Zlib => "zlib",
            Self::Zstd => "zstd",
            Self::BloscLz => "blosclz",
        }
    }

    fn format_code(self) -> u8 {
        match self {
            Self::BloscLz => 0,
            Self::Lz4 | Self::Lz4Hc => 1,
            Self::Zlib => 3,
            Self::Zstd => 4,
        }
    }

    fn from_flags(flags: u8) -> Result<Self> {
        match flags >> 5 {
            0 => Ok(Self::BloscLz),
            1 => Ok(Self::Lz4),
            3 => Ok(Self::Zlib),
            4 => Ok(Self::Zstd),
            other => Err(Error::UnsupportedCodec(format!(
                "unsupported Blosc compressor format code {other}"
            ))),
        }
    }
}

/// Byte shuffle (`elementsize` wide) transforming AoS bytes into SoA byte planes.
pub fn byte_shuffle(input: &[u8], elem_size: usize) -> Vec<u8> {
    if elem_size <= 1 || input.len() < elem_size {
        return input.to_vec();
    }
    let nelem = input.len() / elem_size;
    let tail = input.len() % elem_size;
    let mut out = vec![0u8; input.len()];
    for i in 0..nelem {
        let base = i * elem_size;
        for j in 0..elem_size {
            out[j * nelem + i] = input[base + j];
        }
    }
    if tail > 0 {
        let start = nelem * elem_size;
        out[start..].copy_from_slice(&input[start..]);
    }
    out
}

/// Inverse byte shuffle restoring AoS element layout.
pub fn byte_unshuffle(input: &[u8], elem_size: usize) -> Vec<u8> {
    if elem_size <= 1 || input.len() < elem_size {
        return input.to_vec();
    }
    let nelem = input.len() / elem_size;
    let tail = input.len() % elem_size;
    let mut out = vec![0u8; input.len()];
    for i in 0..nelem {
        let base = i * elem_size;
        for j in 0..elem_size {
            out[base + j] = input[j * nelem + i];
        }
    }
    if tail > 0 {
        let start = nelem * elem_size;
        out[start..].copy_from_slice(&input[start..]);
    }
    out
}

/// Blosc-compatible bitshuffle (groups of 8 elements transposed bit-by-bit; tail byte-shuffled).
pub fn bit_shuffle(input: &[u8], elem_size: usize) -> Vec<u8> {
    if elem_size == 0 || input.len() < elem_size * 8 {
        return input.to_vec();
    }
    let total_elems = input.len() / elem_size;
    let groups = total_elems / 8;
    let aligned_bytes = groups * 8 * elem_size;
    let mut out = vec![0u8; input.len()];
    for b in 0..elem_size {
        for bit in 0..8usize {
            let dst_base = (b * 8 + bit) * groups;
            for g in 0..groups {
                let mut packed = 0u8;
                for e in 0..8usize {
                    let src_idx = (g * 8 + e) * elem_size + b;
                    packed |= ((input[src_idx] >> bit) & 1) << e;
                }
                out[dst_base + g] = packed;
            }
        }
    }
    if aligned_bytes < input.len() {
        let rem = byte_shuffle(&input[aligned_bytes..], elem_size);
        out[aligned_bytes..].copy_from_slice(&rem);
    }
    out
}

/// Inverse Blosc-compatible bitshuffle.
pub fn bit_unshuffle(input: &[u8], elem_size: usize) -> Vec<u8> {
    if elem_size == 0 || input.len() < elem_size * 8 {
        return input.to_vec();
    }
    let total_elems = input.len() / elem_size;
    let groups = total_elems / 8;
    let aligned_bytes = groups * 8 * elem_size;
    let mut out = vec![0u8; input.len()];
    for b in 0..elem_size {
        for bit in 0..8usize {
            let src_base = (b * 8 + bit) * groups;
            for g in 0..groups {
                let packed = input[src_base + g];
                for e in 0..8usize {
                    let dst_idx = (g * 8 + e) * elem_size + b;
                    out[dst_idx] |= ((packed >> e) & 1) << bit;
                }
            }
        }
    }
    if aligned_bytes < input.len() {
        let rem = byte_unshuffle(&input[aligned_bytes..], elem_size);
        out[aligned_bytes..].copy_from_slice(&rem);
    }
    out
}

/// Decompress a Blosc1 buffer with strict bounds enforcement.
pub fn decompress(input: &[u8], max_output_bytes: usize) -> Result<Vec<u8>> {
    if input.len() < BLOSC_HEADER_LEN {
        return Err(Error::Codec("truncated Blosc header".to_string()));
    }
    let version = input[0];
    if version < BLOSC_MIN_HEADER_VERSION {
        return Err(Error::Codec(format!(
            "unsupported Blosc format version {version}"
        )));
    }
    let flags = input[2];
    let typesize = usize::from(input[3]).max(1);
    let nbytes = read_u32_le(input, 4, "Blosc nbytes")? as usize;
    let blocksize = read_u32_le(input, 8, "Blosc blocksize")? as usize;
    let cbytes = read_u32_le(input, 12, "Blosc cbytes")? as usize;

    if nbytes > max_output_bytes {
        return Err(Error::Codec(format!(
            "decompressed Blosc chunk ({nbytes} bytes) exceeds max_chunk_bytes ({max_output_bytes})"
        )));
    }
    if cbytes > input.len() || cbytes < BLOSC_HEADER_LEN {
        return Err(Error::Codec(format!(
            "invalid Blosc cbytes {cbytes} for input length {}",
            input.len()
        )));
    }
    let frame = &input[..cbytes];
    if (flags & BLOSC_MEMCPYED) != 0 {
        let payload = slice_range(frame, BLOSC_HEADER_LEN, nbytes, "Blosc memcpy payload")?;
        return Ok(payload.to_vec());
    }
    if nbytes == 0 {
        return Ok(Vec::new());
    }
    if blocksize == 0 {
        return Err(Error::Codec("Blosc blocksize must be nonzero".to_string()));
    }

    let cname = BloscCname::from_flags(flags)?;
    let nblocks = nbytes.div_ceil(blocksize);
    let bstarts_bytes = nblocks
        .checked_mul(4)
        .ok_or_else(|| Error::Codec("Blosc block table size overflow".to_string()))?;
    let _ = slice_range(frame, BLOSC_HEADER_LEN, bstarts_bytes, "Blosc bstarts")?;

    let do_shuffle = (flags & BLOSC_DOSHUFFLE) != 0;
    let do_bitshuffle = (flags & BLOSC_DOBITSHUFFLE) != 0;
    let split_block = (flags & BLOSC_SPLIT_FLAG) == 0
        && (do_shuffle || do_bitshuffle)
        && typesize > 1
        && (blocksize / typesize) >= BLOSC_SPLIT_MIN_BYTES;

    let mut output = Vec::with_capacity(nbytes);
    for blk_idx in 0..nblocks {
        let bstart = read_u32_le(frame, BLOSC_HEADER_LEN + blk_idx * 4, "Blosc bstart")? as usize;
        let out_block_len = if blk_idx + 1 == nblocks {
            nbytes - blk_idx * blocksize
        } else {
            blocksize
        };
        if bstart >= frame.len() {
            return Err(Error::Codec(
                "Blosc block offset exceeds buffer length".to_string(),
            ));
        }

        let use_split = split_block && out_block_len == blocksize;
        let raw_block = if use_split && (typesize > 1) && (blocksize % typesize == 0) {
            let mut joined = Vec::with_capacity(out_block_len);
            let sub_len = blocksize / typesize;
            let mut cursor = bstart;
            for _ in 0..typesize {
                let csize = read_u32_le(frame, cursor, "Blosc split csize")? as usize;
                cursor = cursor
                    .checked_add(4)
                    .ok_or_else(|| Error::Codec("Blosc split cursor overflow".to_string()))?;
                if csize == 0 || csize > frame.len() {
                    return Err(Error::Codec("invalid Blosc split stream size".to_string()));
                }
                let payload = slice_range(frame, cursor, csize, "Blosc split payload")?;
                cursor = cursor
                    .checked_add(csize)
                    .ok_or_else(|| Error::Codec("Blosc split cursor overflow".to_string()))?;
                if csize == sub_len {
                    // Per c-blosc format, csize == sub_len denotes a raw uncompressed split stream.
                    joined.extend_from_slice(payload);
                } else {
                    let dec = decompress_stream(cname, payload, sub_len)?;
                    joined.extend_from_slice(&dec);
                }
            }
            joined
        } else {
            let csize_raw = read_u32_le(frame, bstart, "Blosc block csize")? as i32;
            let data_start = bstart
                .checked_add(4)
                .ok_or_else(|| Error::Codec("Blosc block offset overflow".to_string()))?;
            if csize_raw < 0 {
                let copy_len = out_block_len;
                slice_range(frame, data_start, copy_len, "Blosc raw block")?.to_vec()
            } else {
                let csize = csize_raw as usize;
                if csize == 0 {
                    return Err(Error::Codec(
                        "Blosc compressed block size is zero".to_string(),
                    ));
                }
                let payload = slice_range(frame, data_start, csize, "Blosc compressed block")?;
                if csize == out_block_len {
                    // Per c-blosc format, csize == block_len denotes a raw uncompressed block.
                    payload.to_vec()
                } else {
                    decompress_stream(cname, payload, out_block_len)?
                }
            }
        };

        if raw_block.len() != out_block_len {
            return Err(Error::Codec(format!(
                "Blosc block length mismatch: expected {out_block_len}, got {}",
                raw_block.len()
            )));
        }

        let unshuffled = if do_bitshuffle {
            bit_unshuffle(&raw_block, typesize)
        } else if do_shuffle {
            byte_unshuffle(&raw_block, typesize)
        } else {
            raw_block
        };
        output.extend_from_slice(&unshuffled);
    }

    Ok(output)
}

fn decompress_stream(cname: BloscCname, payload: &[u8], expected_len: usize) -> Result<Vec<u8>> {
    match cname {
        BloscCname::Lz4 | BloscCname::Lz4Hc => lz4_flex::block::decompress(payload, expected_len)
            .map_err(|e| Error::Codec(format!("Blosc LZ4 decode error: {e}"))),
        BloscCname::Zlib => {
            let mut dec = ZlibDecoder::new(payload);
            let mut out = Vec::with_capacity(expected_len);
            dec.by_ref()
                .take((expected_len as u64).saturating_add(1))
                .read_to_end(&mut out)?;
            if out.len() != expected_len {
                return Err(Error::Codec(format!(
                    "Blosc zlib decoded {len} bytes, expected {expected_len}",
                    len = out.len()
                )));
            }
            Ok(out)
        }
        BloscCname::Zstd => {
            let out = zstd::decompress(payload, expected_len)?;
            if out.len() != expected_len {
                return Err(Error::Codec(format!(
                    "Blosc zstd decoded {len} bytes, expected {expected_len}",
                    len = out.len()
                )));
            }
            Ok(out)
        }
        BloscCname::BloscLz => decompress_blosclz(payload, expected_len),
    }
}

/// Pure-Rust BloscLZ block decoder (matches `c-blosc` `blosclz_decompress`).
fn decompress_blosclz(input: &[u8], expected_len: usize) -> Result<Vec<u8>> {
    let mut ip = 0usize;
    let mut out = Vec::with_capacity(expected_len);
    if input.is_empty() {
        return if expected_len == 0 {
            Ok(out)
        } else {
            Err(Error::Codec("empty BloscLZ stream".to_string()))
        };
    }

    let mut ctrl = input[ip] & 0x1f;
    ip += 1;
    let mut loop_next = true;
    while loop_next {
        let mut ref_ctrl = ctrl;
        if ref_ctrl >= 32 {
            // Back-reference match
            let mut len = usize::from(ref_ctrl >> 5);
            let mut ofs = usize::from(ref_ctrl & 0x1f) << 8;
            if len == 7 {
                loop {
                    let extra = *input.get(ip).ok_or_else(|| {
                        Error::Codec("truncated BloscLZ match length".to_string())
                    })?;
                    ip += 1;
                    len = len
                        .checked_add(usize::from(extra))
                        .ok_or_else(|| Error::Codec("BloscLZ match length overflow".to_string()))?;
                    if extra != 255 {
                        break;
                    }
                }
            }
            let low = *input
                .get(ip)
                .ok_or_else(|| Error::Codec("truncated BloscLZ match offset".to_string()))?;
            ip += 1;
            ofs += usize::from(low);
            if ofs == 0x1fff {
                let hi = *input
                    .get(ip)
                    .ok_or_else(|| Error::Codec("truncated BloscLZ long offset".to_string()))?;
                ip += 1;
                let lo = *input
                    .get(ip)
                    .ok_or_else(|| Error::Codec("truncated BloscLZ long offset".to_string()))?;
                ip += 1;
                ofs += (usize::from(hi) << 8) + usize::from(lo);
            }
            let back = ofs + 1;
            if back > out.len() {
                return Err(Error::Codec(
                    "BloscLZ match offset exceeds output length".to_string(),
                ));
            }
            let match_len = len
                .checked_add(2)
                .ok_or_else(|| Error::Codec("BloscLZ match length overflow".to_string()))?;
            if out.len().saturating_add(match_len) > expected_len {
                return Err(Error::Codec("BloscLZ match overflows output".to_string()));
            }
            for _ in 0..match_len {
                let b = out[out.len() - back];
                out.push(b);
            }
        } else {
            // Literal run
            ref_ctrl += 1;
            let count = usize::from(ref_ctrl);
            let lit = slice_range(input, ip, count, "BloscLZ literal run")?;
            ip += count;
            if out.len().saturating_add(count) > expected_len {
                return Err(Error::Codec("BloscLZ literal overflows output".to_string()));
            }
            out.extend_from_slice(lit);
        }

        if ip < input.len() {
            ctrl = input[ip];
            ip += 1;
        } else {
            loop_next = false;
        }
    }
    if out.len() != expected_len {
        return Err(Error::Codec(format!(
            "BloscLZ output mismatch: expected {expected_len}, got {}",
            out.len()
        )));
    }
    Ok(out)
}

/// Compress bytes into a Blosc1 container (non-split blocks for maximal decoder clarity).
pub fn compress(
    input: &[u8],
    cname: BloscCname,
    clevel: u32,
    shuffle: BloscShuffle,
    typesize: usize,
    blocksize_override: usize,
) -> Result<Vec<u8>> {
    let ts = typesize.clamp(1, 255);
    let nbytes_u32 = u32::try_from(input.len())
        .map_err(|_| Error::Codec("Blosc input exceeds 4 GiB limit".to_string()))?;
    let effective_shuffle = match shuffle {
        BloscShuffle::Auto => {
            if ts > 1 {
                BloscShuffle::Shuffle
            } else {
                BloscShuffle::NoShuffle
            }
        }
        other => other,
    };
    let shuffle_flag = match effective_shuffle {
        BloscShuffle::NoShuffle | BloscShuffle::Auto => 0u8,
        BloscShuffle::Shuffle => BLOSC_DOSHUFFLE,
        BloscShuffle::BitShuffle => BLOSC_DOBITSHUFFLE,
    };

    if input.is_empty() || clevel == 0 {
        let cbytes_u32 = u32::try_from(BLOSC_HEADER_LEN + input.len())
            .map_err(|_| Error::Codec("Blosc output exceeds 4 GiB".to_string()))?;
        let mut out = Vec::with_capacity(BLOSC_HEADER_LEN + input.len());
        out.push(2);
        out.push(1);
        out.push(BLOSC_MEMCPYED | BLOSC_SPLIT_FLAG);
        out.push(ts as u8);
        out.extend_from_slice(&nbytes_u32.to_le_bytes());
        out.extend_from_slice(&nbytes_u32.max(1).to_le_bytes());
        out.extend_from_slice(&cbytes_u32.to_le_bytes());
        out.extend_from_slice(input);
        return Ok(out);
    }

    let raw_blocksize = if blocksize_override > 0 {
        blocksize_override
    } else {
        BLOSC_DEFAULT_BLOCKSIZE.min(input.len().max(ts))
    };
    let blocksize = (raw_blocksize / ts).max(1) * ts;
    let blocksize_u32 = u32::try_from(blocksize)
        .map_err(|_| Error::Codec("Blosc blocksize exceeds u32".to_string()))?;
    let nblocks = input.len().div_ceil(blocksize);
    let header_and_table = BLOSC_HEADER_LEN + nblocks * 4;
    let mut bstarts = Vec::with_capacity(nblocks);
    let mut body = Vec::new();
    let enc_cname = if matches!(cname, BloscCname::BloscLz) {
        BloscCname::Lz4
    } else {
        cname
    };

    for blk_idx in 0..nblocks {
        let start = blk_idx * blocksize;
        let end = (start + blocksize).min(input.len());
        let slice = &input[start..end];
        let transformed = match effective_shuffle {
            BloscShuffle::BitShuffle => bit_shuffle(slice, ts),
            BloscShuffle::Shuffle => byte_shuffle(slice, ts),
            BloscShuffle::NoShuffle | BloscShuffle::Auto => slice.to_vec(),
        };
        let compressed = match enc_cname {
            BloscCname::Lz4 | BloscCname::Lz4Hc => lz4_flex::block::compress(&transformed),
            BloscCname::Zlib => {
                let mut enc = ZlibEncoder::new(Vec::new(), Compression::new(clevel.min(9)));
                enc.write_all(&transformed)?;
                enc.finish()?
            }
            BloscCname::Zstd => zstd::compress(&transformed, false)?,
            BloscCname::BloscLz => unreachable!(),
        };
        let offset = u32::try_from(header_and_table + body.len())
            .map_err(|_| Error::Codec("Blosc block offset exceeds u32".to_string()))?;
        bstarts.push(offset);
        if compressed.len() < transformed.len() {
            let clen = u32::try_from(compressed.len())
                .map_err(|_| Error::Codec("Blosc compressed block exceeds u32".to_string()))?;
            body.extend_from_slice(&clen.to_le_bytes());
            body.extend_from_slice(&compressed);
        } else {
            // Negative csize marks an uncompressed block in Blosc1.
            let raw_tag = -(transformed.len() as i32);
            body.extend_from_slice(&raw_tag.to_le_bytes());
            body.extend_from_slice(&transformed);
        }
    }

    let cbytes = header_and_table + body.len();
    let cbytes_u32 = u32::try_from(cbytes)
        .map_err(|_| Error::Codec("Blosc container exceeds 4 GiB".to_string()))?;
    let flags = shuffle_flag | BLOSC_SPLIT_FLAG | (enc_cname.format_code() << 5);
    let mut out = Vec::with_capacity(cbytes);
    out.push(2); // Blosc format version
    out.push(1); // compressor version
    out.push(flags);
    out.push(ts as u8);
    out.extend_from_slice(&nbytes_u32.to_le_bytes());
    out.extend_from_slice(&blocksize_u32.to_le_bytes());
    out.extend_from_slice(&cbytes_u32.to_le_bytes());
    for bstart in bstarts {
        out.extend_from_slice(&bstart.to_le_bytes());
    }
    out.extend_from_slice(&body);
    Ok(out)
}
