//! Pure-Rust Blosc1 (filter ID 32001) and Blosc2 (filter ID 32026) container
//! decoder and encoder (`blosclz`, `lz4`, `lz4hc`, `zlib`, `zstd`).
//!
//! Reuses [`crate::shuffle`] (SIMD byte shuffle) and [`crate::bitshuffle`]
//! (SWAR 8×8 bit shuffle), plus [`crate::zstd`]. External `lz4_flex` and
//! `flate2` calls are supplied via [`BloscCodecs`] so `hdf5-core` remains
//! zero-external-codec-dependency.

use crate::bitshuffle::{bit_shuffle, bit_unshuffle};
use crate::codec::{read_u32_le, slice_checked, try_zeroed_vec, CodecError, CodecResult};
use crate::zstd;

const BLOSC1_HEADER_LEN: usize = 16;
const BLOSC2_EXT_HEADER_LEN: usize = 32;
const BLOSC_DOSHUFFLE: u8 = 0x01;
const BLOSC_MEMCPYED: u8 = 0x02;
const BLOSC_DOBITSHUFFLE: u8 = 0x04;
const BLOSC_SPLIT_FLAG: u8 = 0x10;
const BLOSC_MIN_HEADER_VERSION: u8 = 2;
const BLOSC2_VERSION_FORMAT: u8 = 5;
const BLOSC2_EXTENDED_HEADER_FLAG: u8 = 0x02;
const BLOSC2_SPECIAL_MASK: u8 = 0x70;
const BLOSC2_SPECIAL_ZERO: u8 = 0x10;
const BLOSC2_SPECIAL_NAN: u8 = 0x20;
const BLOSC2_SPECIAL_UNINIT: u8 = 0x40;
const BLOSC2_FILTER_NONE: u8 = 0;
const BLOSC2_FILTER_SHUFFLE: u8 = 1;
const BLOSC2_FILTER_BITSHUFFLE: u8 = 2;
const BLOSC2_FILTER_DELTA: u8 = 3;
const BLOSC_DEFAULT_BLOCKSIZE: usize = 256 * 1024;
const BLOSC_MAX_TYPESIZE: usize = 255;

/// Optional external block codecs (`lz4`/`lz4hc` and `zlib`).
#[derive(Default)]
pub struct BloscCodecs<'a> {
    pub lz4_decompress: Option<crate::codec::BlockDecompressFn<'a>>,
    pub lz4_compress: Option<crate::codec::BlockCompressFn<'a>>,
    pub zlib_decompress: Option<crate::codec::BlockDecompressFn<'a>>,
    pub zlib_compress: Option<crate::codec::LeveledCompressFn<'a>>,
}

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
    pub fn from_v2_int(v: i64) -> CodecResult<Self> {
        match v {
            -1 => Ok(Self::Auto),
            0 => Ok(Self::NoShuffle),
            1 => Ok(Self::Shuffle),
            2 => Ok(Self::BitShuffle),
            other => Err(CodecError::Invalid(format!(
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

    pub fn from_v3_str(s: &str) -> CodecResult<Self> {
        match s {
            "noshuffle" => Ok(Self::NoShuffle),
            "shuffle" => Ok(Self::Shuffle),
            "bitshuffle" => Ok(Self::BitShuffle),
            other => Err(CodecError::Invalid(format!(
                "unsupported Blosc shuffle '{other}'"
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
    pub fn parse(name: &str) -> CodecResult<Self> {
        match name.to_ascii_lowercase().as_str() {
            "lz4" => Ok(Self::Lz4),
            "lz4hc" => Ok(Self::Lz4Hc),
            "zlib" => Ok(Self::Zlib),
            "zstd" => Ok(Self::Zstd),
            "blosclz" => Ok(Self::BloscLz),
            other => Err(CodecError::Unsupported(format!(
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

    /// Map HDF5 Blosc `cd_values[6]` compressor code to [`BloscCname`].
    ///
    /// Matches `blosc_filter.c`: 0=blosclz, 1=lz4, 2=lz4hc, 3=snappy, 4=zlib, 5=zstd.
    pub fn from_hdf5_compcode(code: u32) -> CodecResult<Self> {
        match code {
            0 => Ok(Self::BloscLz),
            1 => Ok(Self::Lz4),
            2 => Ok(Self::Lz4Hc),
            4 => Ok(Self::Zlib),
            5 => Ok(Self::Zstd),
            3 => Err(CodecError::Unsupported(
                "Blosc snappy compressor (code 3) is not built in".into(),
            )),
            other => Err(CodecError::Unsupported(format!(
                "unsupported Blosc HDF5 compressor code {other}"
            ))),
        }
    }

    pub fn to_hdf5_compcode(self) -> u32 {
        match self {
            Self::BloscLz => 0,
            Self::Lz4 => 1,
            Self::Lz4Hc => 2,
            Self::Zlib => 4,
            Self::Zstd => 5,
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

    fn from_flags(flags: u8) -> CodecResult<Self> {
        match flags >> 5 {
            0 => Ok(Self::BloscLz),
            1 => Ok(Self::Lz4),
            3 => Ok(Self::Zlib),
            4 => Ok(Self::Zstd),
            other => Err(CodecError::Unsupported(format!(
                "unsupported Blosc compressor format code {other}"
            ))),
        }
    }
}

/// Byte shuffle (`elem_size` wide) backed by [`crate::shuffle`].
pub fn byte_shuffle(input: &[u8], elem_size: usize) -> Vec<u8> {
    let mut out = Vec::new();
    crate::shuffle::shuffle_into(input, elem_size, &mut out);
    out
}

/// Inverse byte shuffle backed by [`crate::shuffle`].
pub fn byte_unshuffle(input: &[u8], elem_size: usize) -> Vec<u8> {
    crate::shuffle::unshuffle(input, elem_size)
}

/// Decompress a Blosc1 or Blosc2 buffer with strict pre-allocation bounds enforcement.
pub fn decompress(
    input: &[u8],
    max_output_bytes: usize,
    codecs: &BloscCodecs<'_>,
) -> CodecResult<Vec<u8>> {
    if input.len() < BLOSC1_HEADER_LEN {
        return Err(CodecError::Invalid("truncated Blosc header".into()));
    }
    let version = input[0];
    if version < BLOSC_MIN_HEADER_VERSION {
        return Err(CodecError::Invalid(format!(
            "unsupported Blosc format version {version}"
        )));
    }
    let flags = input[2];
    let typesize = usize::from(input[3]).max(1);
    let nbytes = read_u32_le(input, 4, "Blosc nbytes")? as usize;
    let blocksize = read_u32_le(input, 8, "Blosc blocksize")? as usize;
    let cbytes = read_u32_le(input, 12, "Blosc cbytes")? as usize;

    if nbytes > max_output_bytes {
        return Err(CodecError::Invalid(format!(
            "decompressed Blosc chunk ({nbytes} bytes) exceeds limit ({max_output_bytes})"
        )));
    }

    let is_blosc2_ext = version >= BLOSC2_VERSION_FORMAT
        && (flags & (BLOSC_DOSHUFFLE | BLOSC_DOBITSHUFFLE))
            == (BLOSC_DOSHUFFLE | BLOSC_DOBITSHUFFLE);

    let header_len = if is_blosc2_ext {
        if input.len() < BLOSC2_EXT_HEADER_LEN {
            return Err(CodecError::Invalid(
                "truncated Blosc2 extended header".into(),
            ));
        }
        BLOSC2_EXT_HEADER_LEN
    } else {
        BLOSC1_HEADER_LEN
    };

    if cbytes > input.len() || cbytes < header_len {
        return Err(CodecError::Invalid(format!(
            "invalid Blosc cbytes {cbytes} for input length {}",
            input.len()
        )));
    }

    if is_blosc2_ext {
        let blosc2_flags = input[17];
        if (blosc2_flags & 0x01) != 0 {
            return Err(CodecError::Unsupported(
                "Blosc2 dictionary-encoded chunks are not supported".into(),
            ));
        }
        match blosc2_flags & BLOSC2_SPECIAL_MASK {
            0 => {}
            BLOSC2_SPECIAL_ZERO | BLOSC2_SPECIAL_UNINIT => {
                return try_zeroed_vec(nbytes, "Blosc2 special zero chunk");
            }
            BLOSC2_SPECIAL_NAN => {
                let mut out = try_zeroed_vec(nbytes, "Blosc2 special NaN chunk")?;
                fill_nan_pattern(&mut out, typesize);
                return Ok(out);
            }
            other => {
                return Err(CodecError::Unsupported(format!(
                    "unsupported Blosc2 special chunk flag {other:#04x}"
                )));
            }
        }
    }

    let frame = &input[..cbytes];
    if (flags & BLOSC_MEMCPYED) != 0 {
        let payload = slice_checked(frame, header_len, nbytes, "Blosc memcpy payload")?;
        return Ok(payload.to_vec());
    }
    if nbytes == 0 {
        return Ok(Vec::new());
    }
    if blocksize == 0 {
        return Err(CodecError::Invalid(
            "Blosc blocksize must be nonzero".into(),
        ));
    }

    let cname = BloscCname::from_flags(flags)?;
    let nblocks = nbytes.div_ceil(blocksize);
    let bstarts_bytes = nblocks
        .checked_mul(4)
        .ok_or_else(|| CodecError::Invalid("Blosc block table size overflow".into()))?;
    let header_and_table = header_len
        .checked_add(bstarts_bytes)
        .ok_or_else(|| CodecError::Invalid("Blosc block table size overflow".into()))?;
    let _ = slice_checked(frame, header_len, bstarts_bytes, "Blosc bstarts")?;

    let ext_filters: Option<([u8; 6], [u8; 6])> = if is_blosc2_ext {
        let filters = [
            input[16], input[21], input[22], input[23], input[24], input[25],
        ];
        let meta = [
            input[26], input[27], input[28], input[29], input[30], input[31],
        ];
        Some((filters, meta))
    } else {
        None
    };

    let do_shuffle = !is_blosc2_ext && (flags & BLOSC_DOSHUFFLE) != 0;
    let do_bitshuffle = !is_blosc2_ext && (flags & BLOSC_DOBITSHUFFLE) != 0;
    let split_block = (flags & BLOSC_SPLIT_FLAG) == 0 && typesize > 1;

    let mut output = try_zeroed_vec(nbytes, "Blosc")?;
    let mut write_pos = 0usize;
    for blk_idx in 0..nblocks {
        let bstart_raw = i32::from_ne_bytes(
            read_u32_le(frame, header_len + blk_idx * 4, "Blosc bstart")?.to_ne_bytes(),
        );
        if bstart_raw < 0 {
            return Err(CodecError::Invalid("Blosc block offset is negative".into()));
        }
        let bstart = bstart_raw as usize;
        let out_block_len = if blk_idx + 1 == nblocks {
            nbytes - blk_idx * blocksize
        } else {
            blocksize
        };
        if bstart < header_and_table || bstart >= frame.len() {
            return Err(CodecError::Invalid(
                "Blosc block offset out of bounds".into(),
            ));
        }

        let use_split = split_block && out_block_len == blocksize;
        let raw_block = if use_split && (blocksize % typesize == 0) {
            let mut joined = Vec::with_capacity(out_block_len);
            let sub_len = blocksize / typesize;
            let mut cursor = bstart;
            for _ in 0..typesize {
                let csize = read_positive_csize(frame, cursor, "Blosc split csize")?;
                cursor = cursor
                    .checked_add(4)
                    .ok_or_else(|| CodecError::Invalid("Blosc split cursor overflow".into()))?;
                let payload = slice_checked(frame, cursor, csize, "Blosc split payload")?;
                cursor = cursor
                    .checked_add(csize)
                    .ok_or_else(|| CodecError::Invalid("Blosc split cursor overflow".into()))?;
                if csize == sub_len {
                    joined.extend_from_slice(payload);
                } else {
                    joined.extend_from_slice(&decompress_stream(cname, payload, sub_len, codecs)?);
                }
            }
            joined
        } else {
            let csize = read_positive_csize(frame, bstart, "Blosc block csize")?;
            let data_start = bstart
                .checked_add(4)
                .ok_or_else(|| CodecError::Invalid("Blosc block offset overflow".into()))?;
            let payload = slice_checked(frame, data_start, csize, "Blosc compressed block")?;
            if csize == out_block_len {
                payload.to_vec()
            } else {
                decompress_stream(cname, payload, out_block_len, codecs)?
            }
        };

        if raw_block.len() != out_block_len {
            return Err(CodecError::Invalid(format!(
                "Blosc block length mismatch: expected {out_block_len}, got {}",
                raw_block.len()
            )));
        }

        let restored = if let Some((filters, meta)) = ext_filters {
            apply_blosc2_filters_inverse(raw_block, &filters, &meta, typesize)?
        } else if do_bitshuffle {
            bit_unshuffle(&raw_block, typesize, true)
        } else if do_shuffle {
            byte_unshuffle(&raw_block, typesize)
        } else {
            raw_block
        };
        output[write_pos..write_pos + out_block_len].copy_from_slice(&restored);
        write_pos += out_block_len;
    }

    Ok(output)
}

fn read_positive_csize(frame: &[u8], offset: usize, label: &str) -> CodecResult<usize> {
    let raw = i32::from_ne_bytes(read_u32_le(frame, offset, label)?.to_ne_bytes());
    if raw < 0 {
        return Err(CodecError::Invalid(format!("{label} is negative ({raw})")));
    }
    if raw == 0 {
        return Err(CodecError::Invalid(format!("{label} is zero")));
    }
    Ok(raw as usize)
}

fn fill_nan_pattern(out: &mut [u8], typesize: usize) {
    match typesize {
        4 => {
            for slot in out.chunks_exact_mut(4) {
                slot.copy_from_slice(&f32::NAN.to_le_bytes());
            }
        }
        8 => {
            for slot in out.chunks_exact_mut(8) {
                slot.copy_from_slice(&f64::NAN.to_le_bytes());
            }
        }
        _ => out.fill(0xff),
    }
}

fn apply_blosc2_filters_inverse(
    mut buf: Vec<u8>,
    filters: &[u8; 6],
    meta: &[u8; 6],
    typesize: usize,
) -> CodecResult<Vec<u8>> {
    for idx in (0..6).rev() {
        let fid = filters[idx];
        let fmeta = usize::from(meta[idx]);
        match fid {
            BLOSC2_FILTER_NONE => {}
            BLOSC2_FILTER_SHUFFLE => {
                let width = if fmeta == 0 { typesize } else { fmeta };
                buf = byte_unshuffle(&buf, width);
            }
            BLOSC2_FILTER_BITSHUFFLE => {
                let width = if fmeta == 0 { typesize } else { fmeta };
                buf = bit_unshuffle(&buf, width, true);
            }
            BLOSC2_FILTER_DELTA => {
                let ts = typesize.max(1);
                if buf.len() >= ts {
                    let (first, rest) = buf.split_at_mut(ts);
                    for chunk in rest.chunks_mut(ts) {
                        for (b, &r) in chunk.iter_mut().zip(first.iter()) {
                            *b ^= r;
                        }
                    }
                }
            }
            other => {
                return Err(CodecError::Unsupported(format!(
                    "unsupported Blosc2 internal filter id {other}"
                )));
            }
        }
    }
    Ok(buf)
}

fn decompress_stream(
    cname: BloscCname,
    payload: &[u8],
    expected_len: usize,
    codecs: &BloscCodecs<'_>,
) -> CodecResult<Vec<u8>> {
    match cname {
        BloscCname::Lz4 | BloscCname::Lz4Hc => {
            let f = codecs.lz4_decompress.ok_or_else(|| {
                CodecError::Unsupported("Blosc LZ4 codec is disabled (enable `lz4` feature)".into())
            })?;
            let out = f(payload, expected_len)?;
            if out.len() != expected_len {
                return Err(CodecError::Invalid(format!(
                    "Blosc LZ4 decoded {} bytes, expected {expected_len}",
                    out.len()
                )));
            }
            Ok(out)
        }
        BloscCname::Zlib => {
            let f = codecs.zlib_decompress.ok_or_else(|| {
                CodecError::Unsupported("Blosc zlib codec callback missing".into())
            })?;
            let out = f(payload, expected_len)?;
            if out.len() != expected_len {
                return Err(CodecError::Invalid(format!(
                    "Blosc zlib decoded {} bytes, expected {expected_len}",
                    out.len()
                )));
            }
            Ok(out)
        }
        BloscCname::Zstd => {
            let out = zstd::decompress(payload, expected_len)?;
            if out.len() != expected_len {
                return Err(CodecError::Invalid(format!(
                    "Blosc zstd decoded {} bytes, expected {expected_len}",
                    out.len()
                )));
            }
            Ok(out)
        }
        BloscCname::BloscLz => decompress_blosclz(payload, expected_len),
    }
}

/// Pure-Rust BloscLZ block decoder (matches `c-blosc` `blosclz_decompress`).
fn decompress_blosclz(input: &[u8], expected_len: usize) -> CodecResult<Vec<u8>> {
    let mut ip = 0usize;
    let mut out = try_zeroed_vec(0, "BloscLZ")?;
    out.try_reserve_exact(expected_len.min(input.len().saturating_mul(256)))
        .map_err(|_| CodecError::Invalid("BloscLZ: output reservation failed".into()))?;
    if input.is_empty() {
        return if expected_len == 0 {
            Ok(out)
        } else {
            Err(CodecError::Invalid("empty BloscLZ stream".into()))
        };
    }

    let mut ctrl = input[ip] & 0x1f;
    ip += 1;
    let mut loop_next = true;
    while loop_next {
        let mut ref_ctrl = ctrl;
        if ref_ctrl >= 32 {
            let mut len = usize::from(ref_ctrl >> 5);
            let mut ofs = usize::from(ref_ctrl & 0x1f) << 8;
            if len == 7 {
                loop {
                    let extra = *input.get(ip).ok_or_else(|| {
                        CodecError::Invalid("truncated BloscLZ match length".into())
                    })?;
                    ip += 1;
                    len = len.checked_add(usize::from(extra)).ok_or_else(|| {
                        CodecError::Invalid("BloscLZ match length overflow".into())
                    })?;
                    if extra != 255 {
                        break;
                    }
                }
            }
            let low = *input
                .get(ip)
                .ok_or_else(|| CodecError::Invalid("truncated BloscLZ match offset".into()))?;
            ip += 1;
            ofs += usize::from(low);
            if ofs == 0x1fff {
                let hi = *input
                    .get(ip)
                    .ok_or_else(|| CodecError::Invalid("truncated BloscLZ long offset".into()))?;
                ip += 1;
                let lo = *input
                    .get(ip)
                    .ok_or_else(|| CodecError::Invalid("truncated BloscLZ long offset".into()))?;
                ip += 1;
                ofs += (usize::from(hi) << 8) + usize::from(lo);
            }
            let back = ofs + 1;
            if back > out.len() {
                return Err(CodecError::Invalid(
                    "BloscLZ match offset exceeds output length".into(),
                ));
            }
            let match_len = len
                .checked_add(2)
                .ok_or_else(|| CodecError::Invalid("BloscLZ match length overflow".into()))?;
            if out.len().saturating_add(match_len) > expected_len {
                return Err(CodecError::Invalid("BloscLZ match overflows output".into()));
            }
            for _ in 0..match_len {
                let b = out[out.len() - back];
                out.push(b);
            }
        } else {
            ref_ctrl += 1;
            let count = usize::from(ref_ctrl);
            let lit = slice_checked(input, ip, count, "BloscLZ literal run")?;
            ip += count;
            if out.len().saturating_add(count) > expected_len {
                return Err(CodecError::Invalid(
                    "BloscLZ literal overflows output".into(),
                ));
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
        return Err(CodecError::Invalid(format!(
            "BloscLZ output mismatch: expected {expected_len}, got {}",
            out.len()
        )));
    }
    Ok(out)
}

/// Compress bytes into a Blosc1 container (non-split blocks).
pub fn compress(
    input: &[u8],
    cname: BloscCname,
    clevel: u32,
    shuffle: BloscShuffle,
    typesize: usize,
    blocksize_override: usize,
    codecs: &BloscCodecs<'_>,
) -> CodecResult<Vec<u8>> {
    compress_inner(
        input,
        cname,
        clevel,
        shuffle,
        typesize,
        blocksize_override,
        codecs,
        false,
    )
}

/// Compress bytes into a Blosc2 container (32-byte extended header).
pub fn compress_blosc2(
    input: &[u8],
    cname: BloscCname,
    clevel: u32,
    shuffle: BloscShuffle,
    typesize: usize,
    blocksize_override: usize,
    codecs: &BloscCodecs<'_>,
) -> CodecResult<Vec<u8>> {
    compress_inner(
        input,
        cname,
        clevel,
        shuffle,
        typesize,
        blocksize_override,
        codecs,
        true,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal Blosc/Blosc2 compression helper"
)]
fn compress_inner(
    input: &[u8],
    cname: BloscCname,
    clevel: u32,
    shuffle: BloscShuffle,
    typesize: usize,
    blocksize_override: usize,
    codecs: &BloscCodecs<'_>,
    use_blosc2: bool,
) -> CodecResult<Vec<u8>> {
    let ts = if typesize == 0 || typesize > BLOSC_MAX_TYPESIZE {
        1
    } else {
        typesize
    };
    let nbytes_u32 = u32::try_from(input.len())
        .map_err(|_| CodecError::Invalid("Blosc input exceeds 4 GiB limit".into()))?;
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
    let header_len = if use_blosc2 {
        BLOSC2_EXT_HEADER_LEN
    } else {
        BLOSC1_HEADER_LEN
    };
    let version = if use_blosc2 { BLOSC2_VERSION_FORMAT } else { 2 };

    let shuffle_flag = if use_blosc2 {
        BLOSC_DOSHUFFLE | BLOSC_DOBITSHUFFLE
    } else {
        match effective_shuffle {
            BloscShuffle::NoShuffle | BloscShuffle::Auto => 0u8,
            BloscShuffle::Shuffle => BLOSC_DOSHUFFLE,
            BloscShuffle::BitShuffle => BLOSC_DOBITSHUFFLE,
        }
    };

    if input.is_empty() || clevel == 0 {
        let cbytes_u32 = u32::try_from(header_len + input.len())
            .map_err(|_| CodecError::Invalid("Blosc output exceeds 4 GiB".into()))?;
        let mut out = Vec::with_capacity(header_len + input.len());
        out.push(version);
        out.push(1);
        out.push(if use_blosc2 {
            shuffle_flag | BLOSC_MEMCPYED | BLOSC_SPLIT_FLAG
        } else {
            BLOSC_MEMCPYED | BLOSC_SPLIT_FLAG
        });
        out.push(ts as u8);
        out.extend_from_slice(&nbytes_u32.to_le_bytes());
        out.extend_from_slice(&nbytes_u32.max(1).to_le_bytes());
        out.extend_from_slice(&cbytes_u32.to_le_bytes());
        if use_blosc2 {
            out.resize(BLOSC2_EXT_HEADER_LEN, 0);
            out[17] = BLOSC2_EXTENDED_HEADER_FLAG;
        }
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
        .map_err(|_| CodecError::Invalid("Blosc blocksize exceeds u32".into()))?;
    let nblocks = input.len().div_ceil(blocksize);
    let header_and_table = header_len + nblocks * 4;
    let mut bstarts = Vec::with_capacity(nblocks);
    let mut body = Vec::with_capacity(input.len().saturating_add(nblocks.saturating_mul(16)));
    // BloscLZ decode is native pure-Rust; encoding emits LZ4 (when available) or Zstd
    // with the matching codec identifier in the Blosc header for full c-blosc interop.
    let enc_cname = if matches!(cname, BloscCname::BloscLz) {
        if codecs.lz4_compress.is_some() {
            BloscCname::Lz4
        } else {
            BloscCname::Zstd
        }
    } else {
        cname
    };

    for blk_idx in 0..nblocks {
        let start = blk_idx * blocksize;
        let end = (start + blocksize).min(input.len());
        let slice = &input[start..end];
        let transformed: std::borrow::Cow<'_, [u8]> = match effective_shuffle {
            BloscShuffle::BitShuffle => std::borrow::Cow::Owned(bit_shuffle(slice, ts, true)),
            BloscShuffle::Shuffle => std::borrow::Cow::Owned(byte_shuffle(slice, ts)),
            BloscShuffle::NoShuffle | BloscShuffle::Auto => std::borrow::Cow::Borrowed(slice),
        };
        let compressed = match enc_cname {
            BloscCname::Lz4 | BloscCname::Lz4Hc => {
                let f = codecs.lz4_compress.ok_or_else(|| {
                    CodecError::Unsupported(
                        "Blosc LZ4 compression is disabled (enable `lz4` feature)".into(),
                    )
                })?;
                f(transformed.as_ref())
            }
            BloscCname::Zlib => {
                let f = codecs.zlib_compress.ok_or_else(|| {
                    CodecError::Unsupported("Blosc zlib compression callback missing".into())
                })?;
                f(transformed.as_ref(), clevel.min(9))?
            }
            BloscCname::Zstd | BloscCname::BloscLz => zstd::compress_with_level(
                transformed.as_ref(),
                i32::try_from(clevel).unwrap_or(i32::MAX),
                false,
            )?,
        };
        let offset = u32::try_from(header_and_table + body.len())
            .map_err(|_| CodecError::Invalid("Blosc block offset exceeds u32".into()))?;
        bstarts.push(offset);
        if compressed.len() < transformed.len() {
            let clen = u32::try_from(compressed.len())
                .map_err(|_| CodecError::Invalid("Blosc compressed block exceeds u32".into()))?;
            body.extend_from_slice(&clen.to_le_bytes());
            body.extend_from_slice(&compressed);
        } else {
            let raw_len = u32::try_from(transformed.len())
                .map_err(|_| CodecError::Invalid("Blosc raw block exceeds u32".into()))?;
            body.extend_from_slice(&raw_len.to_le_bytes());
            body.extend_from_slice(&transformed);
        }
    }

    let cbytes = header_and_table + body.len();
    let cbytes_u32 = u32::try_from(cbytes)
        .map_err(|_| CodecError::Invalid("Blosc container exceeds 4 GiB".into()))?;
    let flags = shuffle_flag | BLOSC_SPLIT_FLAG | (enc_cname.format_code() << 5);
    let mut out = Vec::with_capacity(cbytes);
    out.push(version);
    out.push(1);
    out.push(flags);
    out.push(ts as u8);
    out.extend_from_slice(&nbytes_u32.to_le_bytes());
    out.extend_from_slice(&blocksize_u32.to_le_bytes());
    out.extend_from_slice(&cbytes_u32.to_le_bytes());
    if use_blosc2 {
        let mut ext = [0u8; 16];
        ext[1] = BLOSC2_EXTENDED_HEADER_FLAG;
        let filter_id = match effective_shuffle {
            BloscShuffle::NoShuffle | BloscShuffle::Auto => BLOSC2_FILTER_NONE,
            BloscShuffle::Shuffle => BLOSC2_FILTER_SHUFFLE,
            BloscShuffle::BitShuffle => BLOSC2_FILTER_BITSHUFFLE,
        };
        ext[9] = filter_id; // slot 5 applied last on encode, first reversed on decode
        out.extend_from_slice(&ext);
    }
    for bstart in bstarts {
        out.extend_from_slice(&bstart.to_le_bytes());
    }
    out.extend_from_slice(&body);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blosc1_and_blosc2_zstd_round_trip() {
        let data: Vec<u8> = (0..1024u32).flat_map(|i| (i / 16).to_le_bytes()).collect();
        let codecs = BloscCodecs::default();
        for shuffle in [
            BloscShuffle::NoShuffle,
            BloscShuffle::Shuffle,
            BloscShuffle::BitShuffle,
        ] {
            let b1 = compress(&data, BloscCname::Zstd, 5, shuffle, 4, 0, &codecs).unwrap();
            assert_eq!(decompress(&b1, data.len(), &codecs).unwrap(), data);
            let b2 = compress_blosc2(&data, BloscCname::Zstd, 5, shuffle, 4, 0, &codecs).unwrap();
            assert_eq!(decompress(&b2, data.len(), &codecs).unwrap(), data);
        }

        let low = compress(
            &data,
            BloscCname::Zstd,
            1,
            BloscShuffle::Shuffle,
            4,
            0,
            &codecs,
        )
        .unwrap();
        let high = compress(
            &data,
            BloscCname::Zstd,
            9,
            BloscShuffle::Shuffle,
            4,
            0,
            &codecs,
        )
        .unwrap();
        assert!(low.len() * 2 < data.len());
        assert!(high.len() <= low.len());
        assert_eq!(decompress(&low, data.len(), &codecs).unwrap(), data);
        assert_eq!(decompress(&high, data.len(), &codecs).unwrap(), data);
    }

    #[test]
    fn blosc_rejects_oversized_nbytes_before_allocating() {
        let mut buf = [0u8; 16];
        buf[0] = 2;
        buf[3] = 4;
        buf[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
        buf[12..16].copy_from_slice(&16u32.to_le_bytes());
        let err = decompress(&buf, 1024, &BloscCodecs::default()).unwrap_err();
        assert!(err.to_string().contains("exceeds limit"), "{err}");
    }

    #[test]
    fn non_extended_blosc2_ignores_bstarts_bit_0x02_and_special_bits() {
        // Non-extended Blosc2 (version == 5, flags = 0x10 -> split off, shuffle bits != 0x05)
        // whose first bstart lies in 0x0200..=0x12ff so input[17] carries 0x02 and 0x12.
        for pad_len in [0x0200usize, 0x1200usize] {
            let payload: Vec<u8> = (0..64u8).collect();
            let block_len = payload.len();
            let bstart = 16 + 4 + pad_len;
            let cbytes = bstart + 4 + block_len;
            let mut frame = vec![0u8; cbytes];
            frame[0] = BLOSC2_VERSION_FORMAT;
            frame[1] = 1;
            // Raw Blosc2 16-byte header: split disabled flag set, shuffle flags == 0x00 (not 0x05).
            frame[2] = BLOSC_SPLIT_FLAG | (BloscCname::Zstd.format_code() << 5);
            frame[3] = 1;
            frame[4..8].copy_from_slice(&(block_len as u32).to_le_bytes());
            frame[8..12].copy_from_slice(&(block_len as u32).to_le_bytes());
            frame[12..16].copy_from_slice(&(cbytes as u32).to_le_bytes());
            frame[16..20].copy_from_slice(&(bstart as u32).to_le_bytes());
            assert_ne!(frame[17] & BLOSC2_EXTENDED_HEADER_FLAG, 0);
            frame[bstart..bstart + 4].copy_from_slice(&(block_len as u32).to_le_bytes());
            frame[bstart + 4..bstart + 4 + block_len].copy_from_slice(&payload);
            let decoded = decompress(&frame, block_len, &BloscCodecs::default()).unwrap();
            assert_eq!(decoded, payload);
        }
    }

    #[test]
    fn blosc2_clevel0_and_empty_preserve_extended_header_and_bytes() {
        let codecs = BloscCodecs::default();
        let input = [1u8, 2, 3, 4];
        let frame = compress_blosc2(
            &input,
            BloscCname::Zstd,
            0,
            BloscShuffle::Shuffle,
            4,
            0,
            &codecs,
        )
        .unwrap();
        assert_eq!(frame[2] & (BLOSC_DOSHUFFLE | BLOSC_DOBITSHUFFLE), 0x05);
        assert_eq!(frame.len(), BLOSC2_EXT_HEADER_LEN + input.len());
        assert_eq!(decompress(&frame, input.len(), &codecs).unwrap(), input);

        let empty = compress_blosc2(
            &[],
            BloscCname::Zstd,
            5,
            BloscShuffle::NoShuffle,
            4,
            0,
            &codecs,
        )
        .unwrap();
        assert_eq!(empty[2] & (BLOSC_DOSHUFFLE | BLOSC_DOBITSHUFFLE), 0x05);
        assert_eq!(empty.len(), BLOSC2_EXT_HEADER_LEN);
        assert!(decompress(&empty, 16, &codecs).unwrap().is_empty());

        let b1_zero = compress(
            &input,
            BloscCname::Zstd,
            0,
            BloscShuffle::Shuffle,
            4,
            0,
            &codecs,
        )
        .unwrap();
        assert_eq!(b1_zero[2] & (BLOSC_DOSHUFFLE | BLOSC_DOBITSHUFFLE), 0);
        assert_eq!(decompress(&b1_zero, input.len(), &codecs).unwrap(), input);
    }

    #[test]
    fn blosc_typesize_over_max_falls_back_to_one() {
        let codecs = BloscCodecs::default();
        for ts in [0usize, 256, 512] {
            let big = vec![0xABu8; 512];
            let b1 = compress(
                &big,
                BloscCname::Zstd,
                5,
                BloscShuffle::Auto,
                ts,
                0,
                &codecs,
            )
            .unwrap();
            assert_eq!(b1[3], 1, "typesize={ts} should fall back to 1");
            assert_eq!(big.len() % usize::from(b1[3]), 0);
            assert_eq!(decompress(&b1, big.len(), &codecs).unwrap(), big);
        }
    }

    #[test]
    fn blosc_decoder_handles_small_split_blocks() {
        // typesize=4, blocksize=64 -> blocksize/typesize = 16 (< 128) with split flag cleared.
        let codecs = BloscCodecs::default();
        let typesize = 4usize;
        let sub_len = 16usize;
        let blocksize = typesize * sub_len;
        let streams: Vec<Vec<u8>> = (0..typesize)
            .map(|s| (0..sub_len).map(|i| (s * 32 + i) as u8).collect())
            .collect();
        let mut expected = Vec::with_capacity(blocksize);
        for stream in &streams {
            expected.extend_from_slice(stream);
        }
        let bstart = BLOSC1_HEADER_LEN + 4;
        let mut frame = vec![0u8; bstart];
        frame[0] = 2;
        frame[1] = 1;
        frame[2] = BloscCname::Zstd.format_code() << 5; // split flag cleared (0x10 == 0)
        frame[3] = typesize as u8;
        frame[4..8].copy_from_slice(&(blocksize as u32).to_le_bytes());
        frame[8..12].copy_from_slice(&(blocksize as u32).to_le_bytes());
        frame[16..20].copy_from_slice(&(bstart as u32).to_le_bytes());
        for stream in &streams {
            frame.extend_from_slice(&(stream.len() as u32).to_le_bytes());
            frame.extend_from_slice(stream);
        }
        let cbytes = frame.len() as u32;
        frame[12..16].copy_from_slice(&cbytes.to_le_bytes());
        assert_eq!(decompress(&frame, blocksize, &codecs).unwrap(), expected);
    }

    #[test]
    fn blosc_decoder_rejects_negative_and_zero_csize_and_bad_bstarts() {
        let codecs = BloscCodecs::default();
        // Non-split negative csize (-1).
        let mut bad = vec![
            2,
            1,
            BLOSC_SPLIT_FLAG | (BloscCname::Zstd.format_code() << 5),
            1,
        ];
        bad.extend_from_slice(&4u32.to_le_bytes());
        bad.extend_from_slice(&4u32.to_le_bytes());
        bad.extend_from_slice(&28u32.to_le_bytes());
        bad.extend_from_slice(&20u32.to_le_bytes());
        bad.extend_from_slice(&((-1i32) as u32).to_le_bytes());
        bad.extend_from_slice(&[9, 8, 7, 6]);
        assert!(decompress(&bad, 4, &codecs).is_err());

        // Non-split zero csize.
        let mut bad_zero = bad.clone();
        bad_zero[20..24].copy_from_slice(&0u32.to_le_bytes());
        assert!(decompress(&bad_zero, 4, &codecs).is_err());

        // Split negative and zero csize.
        let mut bad_split = vec![2, 1, BloscCname::Zstd.format_code() << 5, 2];
        bad_split.extend_from_slice(&8u32.to_le_bytes());
        bad_split.extend_from_slice(&8u32.to_le_bytes());
        bad_split.extend_from_slice(&36u32.to_le_bytes());
        bad_split.extend_from_slice(&20u32.to_le_bytes());
        bad_split.extend_from_slice(&((-1i32) as u32).to_le_bytes());
        bad_split.extend_from_slice(&[1, 2, 3, 4]);
        bad_split.extend_from_slice(&4u32.to_le_bytes());
        bad_split.extend_from_slice(&[5, 6, 7, 8]);
        assert!(decompress(&bad_split, 8, &codecs).is_err());
        bad_split[20..24].copy_from_slice(&0u32.to_le_bytes());
        assert!(decompress(&bad_split, 8, &codecs).is_err());

        // Negative bstart and header-overlapping bstart.
        let mut bad_bstart = bad.clone();
        bad_bstart[16..20].copy_from_slice(&((-1i32) as u32).to_le_bytes());
        assert!(decompress(&bad_bstart, 4, &codecs).is_err());
        bad_bstart[16..20].copy_from_slice(&16u32.to_le_bytes());
        assert!(decompress(&bad_bstart, 4, &codecs).is_err());
    }
}
