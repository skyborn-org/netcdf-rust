//! Pure-Rust Bitshuffle (`H5Z-bitshuffle`, filter ID 32008) codec with `u64` SWAR
//! 8×8 bit-matrix transpose.
//!
//! Client data (`cd_values`) layout per `bshuf_h5filter.c`:
//! - `[major, minor, elem_size, block_size, compression]`
//!   (short legacy/python callers may pass `[elem_size]` or `[block_size, compression]`;
//!   we accept the canonical 5-element layout plus `[0, 0, elem_size, ...]` variants).
//! - `compression`: `0` = uncompressed, `2` = LZ4, `3` = Zstd.
//!
//! Compressed stream layout (`compression != 0`):
//! - `nbytes: u64 BE` (validated against `max_output_len` BEFORE allocating)
//! - `block_size_bytes: u32 BE`
//! - Repeated blocks:
//!   - `compressed_size: u32 BE` + payload (for LZ4 `2` and Zstd `3`).
//!
//! Uncompressed mode (`compression == 0`) stores raw bitshuffled bytes with no header.

use crate::codec::{try_zeroed_vec, CodecError, CodecResult};
use crate::zstd;

/// Default target block size in bytes used by `kiyo-masui/bitshuffle`.
pub const BITSHUFFLE_DEFAULT_BLOCK_BYTES: usize = 8192;
/// Minimum multiple of elements required for bitshuffle transposition.
pub const BITSHUFFLE_GROUP_ELEMS: usize = 8;

/// Bitshuffle internal compression mode (`cd_values[4]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BitshuffleCompression {
    None,
    Lz4,
    Zstd,
}

impl BitshuffleCompression {
    pub fn from_code(code: u32) -> CodecResult<Self> {
        match code {
            0 => Ok(Self::None),
            2 => Ok(Self::Lz4),
            3 => Ok(Self::Zstd),
            other => Err(CodecError::Unsupported(format!(
                "unsupported bitshuffle compression mode {other} (expected 0=none, 2=lz4, 3=zstd)"
            ))),
        }
    }

    pub fn code(self) -> u32 {
        match self {
            Self::None => 0,
            Self::Lz4 => 2,
            Self::Zstd => 3,
        }
    }
}

/// Callback pair supplying LZ4 block encode/decode without adding crates to `hdf5-core`.
pub struct Lz4BlockCodec<'a> {
    pub decompress: crate::codec::BlockDecompressFn<'a>,
    pub compress: crate::codec::BlockCompressFn<'a>,
}

/// Compute the default bitshuffle block size in elements for `elem_size`.
pub fn default_block_elems(elem_size: usize) -> usize {
    let es = elem_size.max(1);
    let raw = BITSHUFFLE_DEFAULT_BLOCK_BYTES / es;
    let aligned = (raw / BITSHUFFLE_GROUP_ELEMS) * BITSHUFFLE_GROUP_ELEMS;
    aligned.max(BITSHUFFLE_GROUP_ELEMS)
}

/// Transpose an 8×8 bit matrix packed in a little-endian `u64` (self-inverse).
///
/// Input bit `(e * 8 + bit)` moves to output bit `(bit * 8 + e)`.
#[inline]
fn transpose_8x8_bits(mut x: u64) -> u64 {
    let t = (x ^ (x >> 7)) & 0x00aa_00aa_00aa_00aa;
    x ^= t ^ (t << 7);
    let t = (x ^ (x >> 14)) & 0x0000_cccc_0000_cccc;
    x ^= t ^ (t << 14);
    let t = (x ^ (x >> 28)) & 0x0000_0000_f0f0_f0f0;
    x ^= t ^ (t << 28);
    x
}

const BITSHUFFLE_TILE_GROUPS: usize = 256;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn bit_shuffle_tile_avx2(
    col_tile: &[u8],
    planes: &mut [[u8; BITSHUFFLE_TILE_GROUPS]; 8],
    tile_len: usize,
) -> usize {
    use std::arch::x86_64::{__m256i, _mm256_add_epi8, _mm256_loadu_si256, _mm256_movemask_epi8};

    let quads = tile_len / 4;
    let done = quads * 4;
    if col_tile.len() < done * BITSHUFFLE_GROUP_ELEMS || done > BITSHUFFLE_TILE_GROUPS {
        return 0;
    }
    for q in 0..quads {
        let k = q * 4;
        // SAFETY: `done <= tile_len` and `col_tile.len() >= done * 8`, so `k * 8 + 32 <= col_tile.len()`.
        let mut v = unsafe { _mm256_loadu_si256(col_tile.as_ptr().add(k * 8).cast::<__m256i>()) };
        for step in 0..8usize {
            let mask = _mm256_movemask_epi8(v) as u32;
            let bytes = mask.to_le_bytes();
            planes[7 - step][k..k + 4].copy_from_slice(&bytes);
            v = _mm256_add_epi8(v, v);
        }
    }
    done
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn bit_unshuffle_tile_avx2(
    planes: &[[u8; BITSHUFFLE_TILE_GROUPS]; 8],
    col_tile: &mut [u8],
    tile_len: usize,
) -> usize {
    use std::arch::x86_64::{
        _mm256_add_epi8, _mm256_movemask_epi8, _mm256_set_m128i, _mm_cvtsi32_si128,
        _mm_unpackhi_epi32, _mm_unpacklo_epi16, _mm_unpacklo_epi32, _mm_unpacklo_epi8,
    };

    let quads = tile_len / 4;
    let done = quads * 4;
    if col_tile.len() < done * BITSHUFFLE_GROUP_ELEMS || done > BITSHUFFLE_TILE_GROUPS {
        return 0;
    }
    for q in 0..quads {
        let k = q * 4;
        let w = [
            i32::from_le_bytes([
                planes[0][k],
                planes[0][k + 1],
                planes[0][k + 2],
                planes[0][k + 3],
            ]),
            i32::from_le_bytes([
                planes[1][k],
                planes[1][k + 1],
                planes[1][k + 2],
                planes[1][k + 3],
            ]),
            i32::from_le_bytes([
                planes[2][k],
                planes[2][k + 1],
                planes[2][k + 2],
                planes[2][k + 3],
            ]),
            i32::from_le_bytes([
                planes[3][k],
                planes[3][k + 1],
                planes[3][k + 2],
                planes[3][k + 3],
            ]),
            i32::from_le_bytes([
                planes[4][k],
                planes[4][k + 1],
                planes[4][k + 2],
                planes[4][k + 3],
            ]),
            i32::from_le_bytes([
                planes[5][k],
                planes[5][k + 1],
                planes[5][k + 2],
                planes[5][k + 3],
            ]),
            i32::from_le_bytes([
                planes[6][k],
                planes[6][k + 1],
                planes[6][k + 2],
                planes[6][k + 3],
            ]),
            i32::from_le_bytes([
                planes[7][k],
                planes[7][k + 1],
                planes[7][k + 2],
                planes[7][k + 3],
            ]),
        ];
        let a0 = _mm_unpacklo_epi8(_mm_cvtsi32_si128(w[0]), _mm_cvtsi32_si128(w[1]));
        let a1 = _mm_unpacklo_epi8(_mm_cvtsi32_si128(w[2]), _mm_cvtsi32_si128(w[3]));
        let a2 = _mm_unpacklo_epi8(_mm_cvtsi32_si128(w[4]), _mm_cvtsi32_si128(w[5]));
        let a3 = _mm_unpacklo_epi8(_mm_cvtsi32_si128(w[6]), _mm_cvtsi32_si128(w[7]));
        let b0 = _mm_unpacklo_epi16(a0, a1);
        let b1 = _mm_unpacklo_epi16(a2, a3);
        let lo = _mm_unpacklo_epi32(b0, b1);
        let hi = _mm_unpackhi_epi32(b0, b1);
        let mut v = _mm256_set_m128i(hi, lo);
        let o0 = k * BITSHUFFLE_GROUP_ELEMS;
        let o1 = (k + 1) * BITSHUFFLE_GROUP_ELEMS;
        let o2 = (k + 2) * BITSHUFFLE_GROUP_ELEMS;
        let o3 = (k + 3) * BITSHUFFLE_GROUP_ELEMS;
        for step in 0..8usize {
            let mask = _mm256_movemask_epi8(v) as u32;
            let idx = 7 - step;
            col_tile[o0 + idx] = mask as u8;
            col_tile[o1 + idx] = (mask >> 8) as u8;
            col_tile[o2 + idx] = (mask >> 16) as u8;
            col_tile[o3 + idx] = (mask >> 24) as u8;
            v = _mm256_add_epi8(v, v);
        }
    }
    done
}

#[cfg(target_arch = "aarch64")]
fn bit_shuffle_tile_neon(
    col_tile: &[u8],
    planes: &mut [[u8; BITSHUFFLE_TILE_GROUPS]; 8],
    tile_len: usize,
) -> usize {
    use std::arch::aarch64::{
        vaddq_u8, vaddv_u8, vandq_u8, vget_high_u8, vget_low_u8, vld1q_u8, vreinterpretq_s8_u8,
        vreinterpretq_u8_s8, vshrq_n_s8,
    };

    const BIT_WEIGHTS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    let pairs = tile_len / 2;
    let done = pairs * 2;
    if col_tile.len() < done * BITSHUFFLE_GROUP_ELEMS || done > BITSHUFFLE_TILE_GROUPS {
        return 0;
    }
    // SAFETY: NEON is mandatory on aarch64 and `BIT_WEIGHTS` has 16 initialized bytes.
    let weights = unsafe { vld1q_u8(BIT_WEIGHTS.as_ptr()) };
    for p in 0..pairs {
        let k = p * 2;
        // SAFETY: NEON is mandatory on aarch64; `done <= tile_len` and `col_tile.len() >= done * 8`,
        // so `k * 8 + 16 <= col_tile.len()`. Grouping load and register ops supports both MSRV 1.95
        // and newer toolchains without `E0133` or `unused_unsafe`.
        unsafe {
            let mut v = vld1q_u8(col_tile.as_ptr().add(k * 8));
            for step in 0..8usize {
                let msb = vreinterpretq_u8_s8(vshrq_n_s8::<7>(vreinterpretq_s8_u8(v)));
                let weighted = vandq_u8(msb, weights);
                let lo = vaddv_u8(vget_low_u8(weighted));
                let hi = vaddv_u8(vget_high_u8(weighted));
                let plane = &mut planes[7 - step];
                plane[k] = lo;
                plane[k + 1] = hi;
                v = vaddq_u8(v, v);
            }
        }
    }
    done
}

#[cfg(target_arch = "aarch64")]
fn bit_unshuffle_tile_neon(
    planes: &[[u8; BITSHUFFLE_TILE_GROUPS]; 8],
    col_tile: &mut [u8],
    tile_len: usize,
) -> usize {
    use std::arch::aarch64::{
        vaddq_u8, vaddv_u8, vandq_u8, vget_high_u8, vget_low_u8, vld1q_u8, vreinterpretq_s8_u8,
        vreinterpretq_u8_s8, vshrq_n_s8,
    };

    const BIT_WEIGHTS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    let pairs = tile_len / 2;
    let done = pairs * 2;
    if col_tile.len() < done * BITSHUFFLE_GROUP_ELEMS || done > BITSHUFFLE_TILE_GROUPS {
        return 0;
    }
    // SAFETY: NEON is mandatory on aarch64 and `BIT_WEIGHTS` has 16 initialized bytes.
    let weights = unsafe { vld1q_u8(BIT_WEIGHTS.as_ptr()) };
    for p in 0..pairs {
        let k = p * 2;
        let k1 = k + 1;
        let packed = [
            planes[0][k],
            planes[1][k],
            planes[2][k],
            planes[3][k],
            planes[4][k],
            planes[5][k],
            planes[6][k],
            planes[7][k],
            planes[0][k1],
            planes[1][k1],
            planes[2][k1],
            planes[3][k1],
            planes[4][k1],
            planes[5][k1],
            planes[6][k1],
            planes[7][k1],
        ];
        let o0 = k * BITSHUFFLE_GROUP_ELEMS;
        let o1 = k1 * BITSHUFFLE_GROUP_ELEMS;
        // SAFETY: NEON is mandatory on aarch64 and `packed` has 16 initialized bytes.
        // Grouping load and register ops supports both MSRV 1.95 and newer toolchains.
        unsafe {
            let mut v = vld1q_u8(packed.as_ptr());
            for step in 0..8usize {
                let msb = vreinterpretq_u8_s8(vshrq_n_s8::<7>(vreinterpretq_s8_u8(v)));
                let weighted = vandq_u8(msb, weights);
                let lo = vaddv_u8(vget_low_u8(weighted));
                let hi = vaddv_u8(vget_high_u8(weighted));
                let idx = 7 - step;
                col_tile[o0 + idx] = lo;
                col_tile[o1 + idx] = hi;
                v = vaddq_u8(v, v);
            }
        }
    }
    done
}

#[inline(never)]
fn bit_shuffle_tile(
    col_tile: &[u8],
    out: &mut [u8],
    bit_base: usize,
    groups: usize,
    g0: usize,
    tile_len: usize,
) {
    let mut planes = [[0u8; BITSHUFFLE_TILE_GROUPS]; 8];
    #[cfg(target_arch = "x86_64")]
    let done = {
        use std::arch::x86_64::{_mm_add_epi8, _mm_loadu_si128, _mm_movemask_epi8};
        let mut d = 0usize;
        if tile_len >= 4 && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability verified at runtime.
            d = unsafe { bit_shuffle_tile_avx2(col_tile, &mut planes, tile_len) };
        }
        let rem_pairs = (tile_len - d) / 2;
        for p in 0..rem_pairs {
            let k = d + p * 2;
            // SAFETY: x86_64 guarantees SSE2 support; `col_tile` holds at least
            // `(k + 2) * 8 == k * 8 + 16` bytes because `k + 2 <= tile_len`.
            let mut v = unsafe { _mm_loadu_si128(col_tile.as_ptr().add(k * 8).cast()) };
            for step in 0..8usize {
                // SAFETY: SSE2 is guaranteed on x86_64; register operations are pure.
                let mask = unsafe { _mm_movemask_epi8(v) as u16 };
                let bytes = mask.to_le_bytes();
                let plane = &mut planes[7 - step];
                plane[k] = bytes[0];
                plane[k + 1] = bytes[1];
                // SAFETY: SSE2 is guaranteed on x86_64; shifts each byte left by 1 bit.
                v = unsafe { _mm_add_epi8(v, v) };
            }
        }
        d + rem_pairs * 2
    };
    #[cfg(target_arch = "aarch64")]
    let done = bit_shuffle_tile_neon(col_tile, &mut planes, tile_len);
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let done = 0usize;
    for (k, chunk) in col_tile
        .chunks_exact(BITSHUFFLE_GROUP_ELEMS)
        .enumerate()
        .take(tile_len)
        .skip(done)
    {
        let w = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        let t = transpose_8x8_bits(w).to_le_bytes();
        for (bit, &byte) in t.iter().enumerate() {
            planes[bit][k] = byte;
        }
    }
    for (bit, plane) in planes.iter().enumerate() {
        let dst_off = (bit_base + bit) * groups + g0;
        out[dst_off..dst_off + tile_len].copy_from_slice(&plane[..tile_len]);
    }
}

#[inline(never)]
fn bit_unshuffle_tile(
    inp: &[u8],
    col_tile: &mut [u8],
    bit_base: usize,
    groups: usize,
    g0: usize,
    tile_len: usize,
) {
    let mut planes = [[0u8; BITSHUFFLE_TILE_GROUPS]; 8];
    for (bit, plane) in planes.iter_mut().enumerate() {
        let src_off = (bit_base + bit) * groups + g0;
        plane[..tile_len].copy_from_slice(&inp[src_off..src_off + tile_len]);
    }
    #[cfg(target_arch = "x86_64")]
    let done = {
        use std::arch::x86_64::{_mm_add_epi8, _mm_movemask_epi8, _mm_set_epi8};
        let mut d = 0usize;
        if tile_len >= 4 && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability verified at runtime.
            d = unsafe { bit_unshuffle_tile_avx2(&planes, col_tile, tile_len) };
        }
        let rem_pairs = (tile_len - d) / 2;
        for p in 0..rem_pairs {
            let k = d + p * 2;
            let k1 = k + 1;
            // SAFETY: SSE2 is guaranteed on x86_64; all indices `k`, `k1` are `< tile_len <= 256`.
            let mut v = unsafe {
                _mm_set_epi8(
                    planes[7][k1] as i8,
                    planes[6][k1] as i8,
                    planes[5][k1] as i8,
                    planes[4][k1] as i8,
                    planes[3][k1] as i8,
                    planes[2][k1] as i8,
                    planes[1][k1] as i8,
                    planes[0][k1] as i8,
                    planes[7][k] as i8,
                    planes[6][k] as i8,
                    planes[5][k] as i8,
                    planes[4][k] as i8,
                    planes[3][k] as i8,
                    planes[2][k] as i8,
                    planes[1][k] as i8,
                    planes[0][k] as i8,
                )
            };
            let o0 = k * BITSHUFFLE_GROUP_ELEMS;
            let o1 = k1 * BITSHUFFLE_GROUP_ELEMS;
            for step in 0..8usize {
                // SAFETY: SSE2 is guaranteed on x86_64; register operations are pure.
                let mask = unsafe { _mm_movemask_epi8(v) as u16 };
                let idx = 7 - step;
                col_tile[o0 + idx] = mask as u8;
                col_tile[o1 + idx] = (mask >> 8) as u8;
                // SAFETY: SSE2 is guaranteed on x86_64; shifts each byte left by 1 bit.
                v = unsafe { _mm_add_epi8(v, v) };
            }
        }
        d + rem_pairs * 2
    };
    #[cfg(target_arch = "aarch64")]
    let done = bit_unshuffle_tile_neon(&planes, col_tile, tile_len);
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let done = 0usize;
    for k in done..tile_len {
        let off = k * BITSHUFFLE_GROUP_ELEMS;
        let w = u64::from_le_bytes([
            planes[0][k],
            planes[1][k],
            planes[2][k],
            planes[3][k],
            planes[4][k],
            planes[5][k],
            planes[6][k],
            planes[7][k],
        ]);
        col_tile[off..off + BITSHUFFLE_GROUP_ELEMS]
            .copy_from_slice(&transpose_8x8_bits(w).to_le_bytes());
    }
}

/// Forward bitshuffle on a single contiguous buffer.
///
/// Processes L1-resident strips of up to 256 8-element groups using SIMD byte
/// shuffling and SSE2 `_mm_movemask_epi8` (portable SWAR fallback elsewhere).
/// Trailing elements past the last 8-element group are copied verbatim (when
/// `byte_shuffle_tail` is `false`, matching `H5Z-bitshuffle`) or byte-shuffled
/// (when `byte_shuffle_tail` is `true`, matching `c-blosc`).
pub fn bit_shuffle(input: &[u8], elem_size: usize, byte_shuffle_tail: bool) -> Vec<u8> {
    let Some(group_bytes) = elem_size.checked_mul(BITSHUFFLE_GROUP_ELEMS) else {
        return input.to_vec();
    };
    if elem_size == 0 || input.len() < group_bytes {
        return input.to_vec();
    }
    let groups = input.len() / group_bytes;
    let aligned_bytes = groups * group_bytes;
    let mut out = vec![0u8; input.len()];

    if elem_size == 1 {
        for g0 in (0..groups).step_by(BITSHUFFLE_TILE_GROUPS) {
            let tile_len = (groups - g0).min(BITSHUFFLE_TILE_GROUPS);
            let off = g0 * BITSHUFFLE_GROUP_ELEMS;
            let len = tile_len * BITSHUFFLE_GROUP_ELEMS;
            bit_shuffle_tile(&input[off..off + len], &mut out, 0, groups, g0, tile_len);
        }
    } else {
        let mut strip = Vec::with_capacity(
            groups
                .min(BITSHUFFLE_TILE_GROUPS)
                .saturating_mul(group_bytes),
        );
        for g0 in (0..groups).step_by(BITSHUFFLE_TILE_GROUPS) {
            let tile_len = (groups - g0).min(BITSHUFFLE_TILE_GROUPS);
            let off = g0 * group_bytes;
            let len = tile_len * group_bytes;
            let col_len = tile_len * BITSHUFFLE_GROUP_ELEMS;
            crate::shuffle::shuffle_into(&input[off..off + len], elem_size, &mut strip);
            for b in 0..elem_size {
                let col_tile = &strip[b * col_len..(b + 1) * col_len];
                bit_shuffle_tile(col_tile, &mut out, b * 8, groups, g0, tile_len);
            }
        }
    }

    if aligned_bytes < input.len() {
        if byte_shuffle_tail {
            let mut tail = Vec::new();
            crate::shuffle::shuffle_into(&input[aligned_bytes..], elem_size, &mut tail);
            out[aligned_bytes..].copy_from_slice(&tail);
        } else {
            out[aligned_bytes..].copy_from_slice(&input[aligned_bytes..]);
        }
    }
    out
}

/// Inverse bitshuffle matching [`bit_shuffle`].
pub fn bit_unshuffle(input: &[u8], elem_size: usize, byte_shuffle_tail: bool) -> Vec<u8> {
    let Some(group_bytes) = elem_size.checked_mul(BITSHUFFLE_GROUP_ELEMS) else {
        return input.to_vec();
    };
    if elem_size == 0 || input.len() < group_bytes {
        return input.to_vec();
    }
    let groups = input.len() / group_bytes;
    let aligned_bytes = groups * group_bytes;
    let mut out = vec![0u8; input.len()];

    if elem_size == 1 {
        for g0 in (0..groups).step_by(BITSHUFFLE_TILE_GROUPS) {
            let tile_len = (groups - g0).min(BITSHUFFLE_TILE_GROUPS);
            let off = g0 * BITSHUFFLE_GROUP_ELEMS;
            let len = tile_len * BITSHUFFLE_GROUP_ELEMS;
            bit_unshuffle_tile(input, &mut out[off..off + len], 0, groups, g0, tile_len);
        }
    } else {
        let strip_cap = groups
            .min(BITSHUFFLE_TILE_GROUPS)
            .saturating_mul(group_bytes);
        let mut strip = vec![0u8; strip_cap];
        let mut restored = Vec::with_capacity(strip_cap);
        for g0 in (0..groups).step_by(BITSHUFFLE_TILE_GROUPS) {
            let tile_len = (groups - g0).min(BITSHUFFLE_TILE_GROUPS);
            let off = g0 * group_bytes;
            let len = tile_len * group_bytes;
            let col_len = tile_len * BITSHUFFLE_GROUP_ELEMS;
            for b in 0..elem_size {
                let col_tile = &mut strip[b * col_len..(b + 1) * col_len];
                bit_unshuffle_tile(input, col_tile, b * 8, groups, g0, tile_len);
            }
            crate::shuffle::unshuffle_into(&strip[..len], elem_size, &mut restored);
            out[off..off + len].copy_from_slice(&restored);
        }
    }

    if aligned_bytes < input.len() {
        if byte_shuffle_tail {
            let mut tail = Vec::new();
            crate::shuffle::unshuffle_into(&input[aligned_bytes..], elem_size, &mut tail);
            out[aligned_bytes..].copy_from_slice(&tail);
        } else {
            out[aligned_bytes..].copy_from_slice(&input[aligned_bytes..]);
        }
    }
    out
}

/// Parse `cd_values` for HDF5 filter 32008 (`[major, minor, elem_size, block_elems, compression]`).
pub fn parse_client_data(
    client_data: &[u32],
    fallback_elem_size: usize,
) -> CodecResult<(usize, usize, BitshuffleCompression)> {
    let elem_size = match client_data.get(2).copied() {
        Some(es) if es > 0 => usize::try_from(es)
            .map_err(|_| CodecError::Invalid("bitshuffle elem_size exceeds usize".into()))?,
        _ => fallback_elem_size.max(1),
    };
    let block_elems = match client_data.get(3).copied() {
        Some(bs) if bs > 0 => usize::try_from(bs)
            .map_err(|_| CodecError::Invalid("bitshuffle block_size exceeds usize".into()))?,
        _ => default_block_elems(elem_size),
    };
    if block_elems % BITSHUFFLE_GROUP_ELEMS != 0 {
        return Err(CodecError::Invalid(format!(
            "bitshuffle block_size ({block_elems}) must be a multiple of {BITSHUFFLE_GROUP_ELEMS}"
        )));
    }
    let compression = BitshuffleCompression::from_code(client_data.get(4).copied().unwrap_or(0))?;
    Ok((elem_size, block_elems, compression))
}

/// Decompress an HDF5 Bitshuffle (32008) chunk with pre-allocation size bounds.
pub fn decompress_filter(
    data: &[u8],
    client_data: &[u32],
    fallback_elem_size: usize,
    max_output_len: usize,
    lz4: Option<&Lz4BlockCodec<'_>>,
) -> CodecResult<Vec<u8>> {
    let (elem_size, _block_elems, compression) =
        parse_client_data(client_data, fallback_elem_size)?;
    if compression == BitshuffleCompression::None {
        if data.len() > max_output_len {
            return Err(CodecError::Invalid(format!(
                "bitshuffle: payload length {} exceeds limit {max_output_len}",
                data.len()
            )));
        }
        return Ok(bit_unshuffle(data, elem_size, false));
    }

    let hdr = data
        .get(..12)
        .ok_or_else(|| CodecError::Invalid("bitshuffle: input too short for header".into()))?;
    let declared_u64 = u64::from_be_bytes([
        hdr[0], hdr[1], hdr[2], hdr[3], hdr[4], hdr[5], hdr[6], hdr[7],
    ]);
    let nbytes = usize::try_from(declared_u64).map_err(|_| {
        CodecError::Invalid(format!(
            "bitshuffle: declared output size {declared_u64} exceeds usize"
        ))
    })?;
    if nbytes > max_output_len {
        return Err(CodecError::Invalid(format!(
            "bitshuffle: declared output size {nbytes} exceeds limit {max_output_len}"
        )));
    }
    let block_bytes_raw =
        usize::try_from(u32::from_be_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]))
            .map_err(|_| CodecError::Invalid("bitshuffle: block size exceeds usize".into()))?;
    if nbytes == 0 {
        return Ok(Vec::new());
    }
    let block_bytes = if block_bytes_raw == 0 {
        default_block_elems(elem_size)
            .checked_mul(elem_size)
            .ok_or_else(|| CodecError::Invalid("bitshuffle: block byte size overflow".into()))?
    } else {
        block_bytes_raw
    };
    if block_bytes % elem_size != 0 {
        return Err(CodecError::Invalid(format!(
            "bitshuffle: block byte size {block_bytes} is not divisible by elem_size {elem_size}"
        )));
    }

    let mut out = try_zeroed_vec(nbytes, "bitshuffle")?;
    let mut cursor = 12usize;
    let mut written = 0usize;
    let group_bytes = BITSHUFFLE_GROUP_ELEMS
        .checked_mul(elem_size)
        .ok_or_else(|| CodecError::Invalid("bitshuffle: group byte size overflow".into()))?;
    while written < nbytes {
        let out_len = (nbytes - written).min(block_bytes);
        let shuffled = if out_len < group_bytes {
            let end = cursor
                .checked_add(out_len)
                .ok_or_else(|| CodecError::Invalid("bitshuffle: cursor overflow".into()))?;
            let raw = data
                .get(cursor..end)
                .ok_or_else(|| CodecError::Invalid("bitshuffle: truncated tail block".into()))?;
            cursor = end;
            raw.to_vec()
        } else {
            let len_end = cursor
                .checked_add(4)
                .ok_or_else(|| CodecError::Invalid("bitshuffle: cursor overflow".into()))?;
            let len_bytes = data.get(cursor..len_end).ok_or_else(|| {
                CodecError::Invalid("bitshuffle: truncated block length header".into())
            })?;
            let comp_len = usize::try_from(u32::from_be_bytes([
                len_bytes[0],
                len_bytes[1],
                len_bytes[2],
                len_bytes[3],
            ]))
            .map_err(|_| {
                CodecError::Invalid("bitshuffle: compressed block length overflow".into())
            })?;
            cursor = len_end;
            let payload_end = cursor
                .checked_add(comp_len)
                .ok_or_else(|| CodecError::Invalid("bitshuffle: cursor overflow".into()))?;
            let payload = data
                .get(cursor..payload_end)
                .ok_or_else(|| CodecError::Invalid("bitshuffle: truncated block payload".into()))?;
            cursor = payload_end;

            let decoded = match compression {
                BitshuffleCompression::Lz4 => {
                    let codec = lz4.ok_or_else(|| {
                        CodecError::Unsupported(
                            "bitshuffle LZ4 codec is disabled (enable `lz4` feature)".into(),
                        )
                    })?;
                    (codec.decompress)(payload, out_len)?
                }
                BitshuffleCompression::Zstd => zstd::decompress(payload, out_len)?,
                BitshuffleCompression::None => {
                    return Err(CodecError::Invalid(
                        "bitshuffle: unexpected uncompressed mode in block decoder".into(),
                    ));
                }
            };
            if decoded.len() != out_len {
                return Err(CodecError::Invalid(format!(
                    "bitshuffle: block decoded {} bytes, expected {out_len}",
                    decoded.len()
                )));
            }
            decoded
        };
        let restored = bit_unshuffle(&shuffled, elem_size, false);
        out[written..written + out_len].copy_from_slice(&restored);
        written += out_len;
    }
    Ok(out)
}

/// Compress an HDF5 Bitshuffle (32008) chunk.
pub fn compress_filter(
    input: &[u8],
    client_data: &[u32],
    fallback_elem_size: usize,
    lz4: Option<&Lz4BlockCodec<'_>>,
) -> CodecResult<Vec<u8>> {
    let (elem_size, block_elems, compression) = parse_client_data(client_data, fallback_elem_size)?;
    if compression == BitshuffleCompression::None {
        return Ok(bit_shuffle(input, elem_size, false));
    }

    let block_bytes = block_elems
        .checked_mul(elem_size)
        .ok_or_else(|| CodecError::Invalid("bitshuffle: block byte size overflow".into()))?;
    let block_bytes_u32 = u32::try_from(block_bytes)
        .map_err(|_| CodecError::Invalid("bitshuffle: block byte size exceeds u32".into()))?;

    let mut out = Vec::with_capacity(input.len().saturating_add(16));
    out.extend_from_slice(&(input.len() as u64).to_be_bytes());
    out.extend_from_slice(&block_bytes_u32.to_be_bytes());

    let group_bytes = BITSHUFFLE_GROUP_ELEMS
        .checked_mul(elem_size)
        .ok_or_else(|| CodecError::Invalid("bitshuffle: group byte size overflow".into()))?;
    let zstd_level = client_data.get(5).copied().filter(|&lvl| lvl > 0);
    for block in input.chunks(block_bytes) {
        if block.len() < group_bytes {
            out.extend_from_slice(block);
            continue;
        }
        let shuffled = bit_shuffle(block, elem_size, false);
        let compressed = match compression {
            BitshuffleCompression::Lz4 => {
                let codec = lz4.ok_or_else(|| {
                    CodecError::Unsupported(
                        "bitshuffle LZ4 codec is disabled (enable `lz4` feature)".into(),
                    )
                })?;
                (codec.compress)(&shuffled)
            }
            BitshuffleCompression::Zstd => match zstd_level {
                Some(lvl) => zstd::compress_with_level(
                    &shuffled,
                    i32::try_from(lvl).unwrap_or(i32::MAX),
                    false,
                )?,
                None => zstd::compress(&shuffled, false)?,
            },
            BitshuffleCompression::None => {
                return Err(CodecError::Invalid(
                    "bitshuffle: unexpected uncompressed mode in block encoder".into(),
                ));
            }
        };
        let comp_u32 = u32::try_from(compressed.len()).map_err(|_| {
            CodecError::Invalid("bitshuffle: compressed block length exceeds u32".into())
        })?;
        out.extend_from_slice(&comp_u32.to_be_bytes());
        out.extend_from_slice(&compressed);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swar_bitshuffle_round_trips_all_element_widths() {
        for elem_size in [1usize, 2, 4, 8, 12] {
            let len = elem_size * 29; // includes non-multiple-of-8 tail
            let data: Vec<u8> = (0..len).map(|i| (i * 37 + 13) as u8).collect();
            let shuffled = bit_shuffle(&data, elem_size, false);
            assert_eq!(bit_unshuffle(&shuffled, elem_size, false), data);
            let shuffled_blosc = bit_shuffle(&data, elem_size, true);
            assert_eq!(bit_unshuffle(&shuffled_blosc, elem_size, true), data);
        }
    }

    #[test]
    fn bitshuffle_filter_rejects_oversized_header_before_allocating() {
        let mut payload = Vec::new();
        payload.extend_from_slice(&(u64::MAX / 2).to_be_bytes());
        payload.extend_from_slice(&8192u32.to_be_bytes());
        let err = decompress_filter(&payload, &[0, 0, 4, 0, 3], 4, 1024, None).unwrap_err();
        assert!(err.to_string().contains("exceeds limit"), "{err}");
    }

    #[test]
    fn bitshuffle_zstd_round_trip_with_tail() {
        let data: Vec<u8> = (0..260u32).flat_map(|v| (v / 4).to_le_bytes()).collect();
        let cd = [0, 0, 4, 16, 3];
        let encoded = compress_filter(&data, &cd, 4, None).unwrap();
        let decoded = decompress_filter(&encoded, &cd, 4, data.len(), None).unwrap();
        assert_eq!(decoded, data);
    }

    #[test]
    fn bitshuffle_zstd_honors_optional_level_in_client_data() {
        let data: Vec<u8> = (0..2048u32)
            .flat_map(|v| ((v * 17) ^ (v >> 3)).to_le_bytes())
            .collect();
        let cd_lvl1 = [0, 0, 4, 0, 3, 1];
        let cd_lvl12 = [0, 0, 4, 0, 3, 12];
        let enc1 = compress_filter(&data, &cd_lvl1, 4, None).unwrap();
        let enc12 = compress_filter(&data, &cd_lvl12, 4, None).unwrap();
        assert_ne!(enc1, enc12);
        assert_eq!(
            decompress_filter(&enc1, &cd_lvl1, 4, data.len(), None).unwrap(),
            data
        );
        assert_eq!(
            decompress_filter(&enc12, &cd_lvl12, 4, data.len(), None).unwrap(),
            data
        );
    }

    fn bit_shuffle_scalar_ref(input: &[u8], elem_size: usize, byte_shuffle_tail: bool) -> Vec<u8> {
        let Some(group_bytes) = elem_size.checked_mul(BITSHUFFLE_GROUP_ELEMS) else {
            return input.to_vec();
        };
        if elem_size == 0 || input.len() < group_bytes {
            return input.to_vec();
        }
        let groups = input.len() / group_bytes;
        let aligned = groups * group_bytes;
        let mut out = vec![0u8; input.len()];
        for g in 0..groups {
            for b in 0..elem_size {
                let mut block = [0u8; 8];
                for (e, slot) in block.iter_mut().enumerate() {
                    *slot = input[(g * 8 + e) * elem_size + b];
                }
                let t = transpose_8x8_bits(u64::from_le_bytes(block)).to_le_bytes();
                for (bit, &byte) in t.iter().enumerate() {
                    out[(b * 8 + bit) * groups + g] = byte;
                }
            }
        }
        if aligned < input.len() {
            if byte_shuffle_tail {
                let mut tail = Vec::new();
                crate::shuffle::shuffle_into(&input[aligned..], elem_size, &mut tail);
                out[aligned..].copy_from_slice(&tail);
            } else {
                out[aligned..].copy_from_slice(&input[aligned..]);
            }
        }
        out
    }

    #[test]
    fn bitshuffle_simd_matches_scalar_across_edge_lengths_and_widths() {
        let edge_elems = [
            0usize, 1, 7, 8, 15, 16, 24, 31, 32, 33, 63, 64, 65, 255, 256, 257, 1025,
        ];
        for elem_size in [1usize, 2, 3, 4, 5, 7, 8, 12] {
            for &n_elems in &edge_elems {
                let len = n_elems * elem_size;
                let backing: Vec<u8> = (0..len + 5)
                    .map(|i| (i.wrapping_mul(73).wrapping_add(19)) as u8)
                    .collect();
                let src = &backing[3..3 + len];
                for tail_mode in [false, true] {
                    let expected = bit_shuffle_scalar_ref(src, elem_size, tail_mode);
                    let got = bit_shuffle(src, elem_size, tail_mode);
                    assert_eq!(
                        got, expected,
                        "bit_shuffle mismatch elem_size={elem_size} n_elems={n_elems} tail={tail_mode}"
                    );
                    let restored = bit_unshuffle(&got, elem_size, tail_mode);
                    assert_eq!(
                        restored, src,
                        "bit_unshuffle mismatch elem_size={elem_size} n_elems={n_elems} tail={tail_mode}"
                    );
                }
            }
        }
    }
}
