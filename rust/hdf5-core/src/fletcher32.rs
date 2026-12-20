//! Portable, runtime-dispatched SIMD Fletcher-32 checksum matching HDF5's
//! `H5_checksum_fletcher32` bit-for-bit.
//!
//! Reads 16-bit big-endian words, handles trailing odd bytes as the high half
//! of a final word, and uses exact deferred modulo-65535 lane accumulation on
//! `x86_64` (AVX2 / SSE2) and `aarch64` (NEON) with a scalar batch-360 tail.

#![cfg_attr(
    not(test),
    deny(
        clippy::arithmetic_side_effects,
        clippy::indexing_slicing,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap
    )
)]

/// Minimum byte length before entering SIMD accumulation (keeps `< 64 B` fast).
const SIMD_MIN_BYTES: usize = 64;
/// Number of `P`-lane vectors accumulated before reducing modulo 65535.
/// With `B = 256`, max lane `acc_tw = 256 * 257 / 2 * 65535 < 2^31 < u32::MAX`.
const VEC_BATCH: usize = 256;

/// Fletcher-32 checksum used by the HDF5 filter pipeline.
///
/// Matches HDF5's `H5_checksum_fletcher32`: reads 16-bit big-endian words,
/// accumulates in batches of 360 (or mathematically equivalent deferred SIMD
/// batches), and reduces with `(x & 0xffff) + (x >> 16)`.
pub fn fletcher32(data: &[u8]) -> u32 {
    if data.len() < SIMD_MIN_BYTES {
        return fletcher32_scalar_from(data, 0, 0);
    }

    #[cfg(target_arch = "x86_64")]
    let (sum1, sum2, consumed_bytes) = {
        if data.len() >= 128 && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability verified at runtime.
            unsafe { fletcher32_avx2(data) }
        } else {
            fletcher32_sse2(data)
        }
    };
    #[cfg(target_arch = "aarch64")]
    let (sum1, sum2, consumed_bytes) = fletcher32_neon(data);
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let (sum1, sum2, consumed_bytes) = (0u32, 0u32, 0usize);

    let tail = data.get(consumed_bytes..).unwrap_or(&[]);
    fletcher32_scalar_from(tail, sum1, sum2)
}

#[inline]
fn fold_mod_65535_u64(x: u64) -> u32 {
    let mut s = (x & 0xFFFF_FFFF).saturating_add(x >> 32);
    s = (s & 0xFFFF).saturating_add(s >> 16);
    s = (s & 0xFFFF).saturating_add(s >> 16);
    s = (s & 0xFFFF).saturating_add(s >> 16);
    // Safe: after three folds `s` is strictly in `0..=0xFFFF`.
    u32::try_from(s).unwrap_or(0)
}

/// Fold `P`-lane prefix sums `(acc_w, acc_tw)` from `num_vectors` vectors into
/// running `(sum1, sum2)` modulo 65535 without losing zero-vs-0xFFFF identity.
#[inline]
fn combine_lanes<const P: usize>(
    sum1: &mut u32,
    sum2: &mut u32,
    acc_w: [u32; P],
    acc_tw: [u32; P],
    num_vectors: usize,
) {
    let mut total_w = 0u64;
    let mut total_tw = 0u64;
    let mut total_jw = 0u64;
    for (j, (&w, &tw)) in acc_w.iter().zip(acc_tw.iter()).enumerate() {
        let wu = u64::from(w);
        total_w = total_w.saturating_add(wu);
        total_tw = total_tw.saturating_add(u64::from(tw));
        total_jw = total_jw.saturating_add((j as u64).saturating_mul(wu));
    }
    let words = (num_vectors as u64).saturating_mul(P as u64);
    let old_s1 = u64::from(*sum1);
    let s1_next = old_s1.saturating_add(total_w);
    // Mathematically `P * total_tw >= total_jw` because every term satisfies
    // `acc_tw[j] >= acc_w[j]` and `j < P`.
    let weighted = (P as u64).saturating_mul(total_tw).saturating_sub(total_jw);
    let s2_next = u64::from(*sum2)
        .saturating_add(words.saturating_mul(old_s1))
        .saturating_add(weighted);
    *sum1 = fold_mod_65535_u64(s1_next);
    *sum2 = fold_mod_65535_u64(s2_next);
}

/// Scalar `H5_checksum_fletcher32` reference starting from reduced `(sum1, sum2)`.
#[inline]
fn fletcher32_scalar_from(data: &[u8], mut sum1: u32, mut sum2: u32) -> u32 {
    let mut iter = data.chunks_exact(2);
    let mut remaining = iter.len();

    while remaining > 0 {
        let batch = remaining.min(360);
        remaining = remaining.saturating_sub(batch);

        for chunk in iter.by_ref().take(batch) {
            if let [hi, lo] = *chunk {
                let word = (u32::from(hi) << 8) | u32::from(lo);
                sum1 = sum1.wrapping_add(word);
                sum2 = sum2.wrapping_add(sum1);
            }
        }

        sum1 = (sum1 & 0xFFFF).wrapping_add(sum1 >> 16);
        sum2 = (sum2 & 0xFFFF).wrapping_add(sum2 >> 16);
    }

    // A trailing odd byte contributes as the high half of a final word.
    if let [last] = *iter.remainder() {
        sum1 = sum1.wrapping_add(u32::from(last) << 8);
        sum2 = sum2.wrapping_add(sum1);
        sum1 = (sum1 & 0xFFFF).wrapping_add(sum1 >> 16);
        sum2 = (sum2 & 0xFFFF).wrapping_add(sum2 >> 16);
    }

    sum1 = (sum1 & 0xFFFF).wrapping_add(sum1 >> 16);
    sum2 = (sum2 & 0xFFFF).wrapping_add(sum2 >> 16);

    (sum2 << 16) | sum1
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fletcher32_avx2(data: &[u8]) -> (u32, u32, usize) {
    use std::arch::x86_64::{
        __m128i, __m256i, _mm256_add_epi32, _mm256_broadcastsi128_si256, _mm256_castsi256_si128,
        _mm256_cvtepu16_epi32, _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_setzero_si256,
        _mm256_shuffle_epi8, _mm256_storeu_si256, _mm_loadu_si128,
    };

    const SWAP16: [u8; 16] = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14];
    // SAFETY: `SWAP16` is 16 initialized bytes.
    let swap_mask =
        unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(SWAP16.as_ptr().cast::<__m128i>())) };

    let total_pairs = data.len() / 32; // 16 u16 words = 2x8 u32 vectors per iter
    let mut done_pairs = 0usize;
    let mut sum1 = 0u32;
    let mut sum2 = 0u32;
    let max_pairs_per_batch = VEC_BATCH / 2;

    while done_pairs < total_pairs {
        let pairs = total_pairs
            .saturating_sub(done_pairs)
            .min(max_pairs_per_batch);
        let mut w_arr = [0u32; 8];
        let mut tw_arr = [0u32; 8];
        // SAFETY: `off + 32 <= total_pairs * 32 <= data.len()`, and stack arrays
        // hold 8 `u32` (32 bytes) each. Grouping `setzero` with memory ops stays
        // compatible with Rust 1.85 without `unused_unsafe` on newer compilers.
        unsafe {
            let mut acc_w = _mm256_setzero_si256();
            let mut acc_tw = _mm256_setzero_si256();
            for i in 0..pairs {
                let off = done_pairs.saturating_add(i).saturating_mul(32);
                let raw = _mm256_loadu_si256(data.as_ptr().add(off).cast::<__m256i>());
                let le16 = _mm256_shuffle_epi8(raw, swap_mask);
                let v_lo = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(le16));
                let v_hi = _mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(le16));
                acc_w = _mm256_add_epi32(acc_w, v_lo);
                acc_tw = _mm256_add_epi32(acc_tw, acc_w);
                acc_w = _mm256_add_epi32(acc_w, v_hi);
                acc_tw = _mm256_add_epi32(acc_tw, acc_w);
            }
            _mm256_storeu_si256(w_arr.as_mut_ptr().cast::<__m256i>(), acc_w);
            _mm256_storeu_si256(tw_arr.as_mut_ptr().cast::<__m256i>(), acc_tw);
        }
        combine_lanes(&mut sum1, &mut sum2, w_arr, tw_arr, pairs.saturating_mul(2));
        done_pairs = done_pairs.saturating_add(pairs);
    }

    (sum1, sum2, done_pairs.saturating_mul(32))
}

#[cfg(target_arch = "x86_64")]
fn fletcher32_sse2(data: &[u8]) -> (u32, u32, usize) {
    use std::arch::x86_64::{
        __m128i, _mm_add_epi32, _mm_loadu_si128, _mm_or_si128, _mm_setzero_si128, _mm_slli_epi16,
        _mm_srli_epi16, _mm_storeu_si128, _mm_unpackhi_epi16, _mm_unpacklo_epi16,
    };

    let total_pairs = data.len() / 16; // 8 u16 words = 2x4 u32 vectors per iter
    let mut done_pairs = 0usize;
    let mut sum1 = 0u32;
    let mut sum2 = 0u32;
    let max_pairs_per_batch = VEC_BATCH / 2;
    // SAFETY: SSE2 is baseline on all x86_64 targets.
    let zero = unsafe { _mm_setzero_si128() };

    while done_pairs < total_pairs {
        let pairs = total_pairs
            .saturating_sub(done_pairs)
            .min(max_pairs_per_batch);
        let mut w_arr = [0u32; 4];
        let mut tw_arr = [0u32; 4];
        // SAFETY: `off + 16 <= total_pairs * 16 <= data.len()`, stack arrays hold
        // 4 `u32` (16 bytes) each, and SSE2 is baseline on all x86_64 targets.
        unsafe {
            let mut acc_w = zero;
            let mut acc_tw = zero;
            for i in 0..pairs {
                let off = done_pairs.saturating_add(i).saturating_mul(16);
                let raw = _mm_loadu_si128(data.as_ptr().add(off).cast::<__m128i>());
                let le16 = _mm_or_si128(_mm_srli_epi16::<8>(raw), _mm_slli_epi16::<8>(raw));
                let v_lo = _mm_unpacklo_epi16(le16, zero);
                let v_hi = _mm_unpackhi_epi16(le16, zero);
                acc_w = _mm_add_epi32(acc_w, v_lo);
                acc_tw = _mm_add_epi32(acc_tw, acc_w);
                acc_w = _mm_add_epi32(acc_w, v_hi);
                acc_tw = _mm_add_epi32(acc_tw, acc_w);
            }
            _mm_storeu_si128(w_arr.as_mut_ptr().cast::<__m128i>(), acc_w);
            _mm_storeu_si128(tw_arr.as_mut_ptr().cast::<__m128i>(), acc_tw);
        }
        combine_lanes(&mut sum1, &mut sum2, w_arr, tw_arr, pairs.saturating_mul(2));
        done_pairs = done_pairs.saturating_add(pairs);
    }

    (sum1, sum2, done_pairs.saturating_mul(16))
}

#[cfg(target_arch = "aarch64")]
fn fletcher32_neon(data: &[u8]) -> (u32, u32, usize) {
    use std::arch::aarch64::{
        vaddq_u32, vdupq_n_u32, vget_high_u16, vget_low_u16, vld1q_u8, vmovl_u16,
        vreinterpretq_u16_u8, vrev16q_u8, vst1q_u32,
    };

    let total_pairs = data.len() / 16; // 8 u16 words = 2x4 u32 vectors per iter
    let mut done_pairs = 0usize;
    let mut sum1 = 0u32;
    let mut sum2 = 0u32;
    let max_pairs_per_batch = VEC_BATCH / 2;

    while done_pairs < total_pairs {
        let pairs = total_pairs
            .saturating_sub(done_pairs)
            .min(max_pairs_per_batch);
        let mut w_arr = [0u32; 4];
        let mut tw_arr = [0u32; 4];
        // SAFETY: `off + 16 <= total_pairs * 16 <= data.len()`, stack arrays hold
        // 4 `u32` (16 bytes) each, and NEON is mandatory on aarch64.
        unsafe {
            let mut acc_w = vdupq_n_u32(0);
            let mut acc_tw = vdupq_n_u32(0);
            for i in 0..pairs {
                let off = done_pairs.saturating_add(i).saturating_mul(16);
                let raw = vld1q_u8(data.as_ptr().add(off));
                let le16 = vreinterpretq_u16_u8(vrev16q_u8(raw));
                let v_lo = vmovl_u16(vget_low_u16(le16));
                let v_hi = vmovl_u16(vget_high_u16(le16));
                acc_w = vaddq_u32(acc_w, v_lo);
                acc_tw = vaddq_u32(acc_tw, acc_w);
                acc_w = vaddq_u32(acc_w, v_hi);
                acc_tw = vaddq_u32(acc_tw, acc_w);
            }
            vst1q_u32(w_arr.as_mut_ptr(), acc_w);
            vst1q_u32(tw_arr.as_mut_ptr(), acc_tw);
        }
        combine_lanes(&mut sum1, &mut sum2, w_arr, tw_arr, pairs.saturating_mul(2));
        done_pairs = done_pairs.saturating_add(pairs);
    }

    (sum1, sum2, done_pairs.saturating_mul(16))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_matches_scalar(data: &[u8], label: &str) {
        let expected = fletcher32_scalar_from(data, 0, 0);
        assert_eq!(fletcher32(data), expected, "dispatch mismatch on {label}");
        #[cfg(target_arch = "x86_64")]
        {
            let (s1, s2, off) = fletcher32_sse2(data);
            assert_eq!(
                fletcher32_scalar_from(&data[off..], s1, s2),
                expected,
                "sse2 mismatch on {label}"
            );
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 checked above.
                let (s1, s2, off) = unsafe { fletcher32_avx2(data) };
                assert_eq!(
                    fletcher32_scalar_from(&data[off..], s1, s2),
                    expected,
                    "avx2 mismatch on {label}"
                );
            }
        }
    }

    #[test]
    fn exhaustive_lengths_and_unaligned() {
        for len in 0..=2048 {
            let backing: Vec<u8> = (0..len + 5)
                .map(|i: usize| (i.wrapping_mul(131).wrapping_add(17)) as u8)
                .collect();
            assert_matches_scalar(&backing[3..3 + len], &format!("len={len}"));
        }
    }

    #[test]
    fn overflow_and_boundary_inputs() {
        for len in [
            0usize,
            1,
            2,
            3,
            359 * 2,
            360 * 2,
            361 * 2,
            720 * 2 + 1,
            4096,
            4097,
            8192,
            65536,
            1024 * 1024,
        ] {
            let all_ff = vec![0xFFu8; len];
            assert_matches_scalar(&all_ff, &format!("all_ff len={len}"));
            let all_zero = vec![0x00u8; len];
            assert_matches_scalar(&all_zero, &format!("all_zero len={len}"));
        }
        assert_eq!(fletcher32(&[0x00, 0x01, 0x00, 0x02]), 0x0004_0003);
        assert_eq!(fletcher32(&[0x01, 0x02, 0x03]), 0x0504_0402);
    }
}
