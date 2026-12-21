//! Portable, runtime-dispatched endian byte-swap kernels for bulk numeric arrays.
//!
//! Uses `x86_64` AVX2 (`vpshufb`, 32 B/iter) and SSSE3 (`pshufb`, 16 B/iter) via
//! runtime feature detection, `aarch64` NEON (`vrev16/32/64q_u8`, 16 B/iter),
//! and a portable SWAR `u64` fallback for tails and all other targets. All
//! kernels handle unaligned slices and remain baseline-compatible without
//! `-C target-cpu=native`.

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

use std::mem::MaybeUninit;

#[cfg(target_arch = "x86_64")]
const MASK_2: [u8; 16] = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14];
#[cfg(target_arch = "x86_64")]
const MASK_4: [u8; 16] = [3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12];
#[cfg(target_arch = "x86_64")]
const MASK_8: [u8; 16] = [7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8];

/// Reverse byte order inside every complete `elem_size`-byte element of `buf`.
pub fn swap_endian_in_place(buf: &mut [u8], elem_size: usize) {
    if elem_size <= 1 || buf.len() < elem_size {
        return;
    }
    let complete = buf
        .len()
        .checked_div(elem_size)
        .unwrap_or(0)
        .saturating_mul(elem_size);
    if !matches!(elem_size, 2 | 4 | 8) {
        if let Some(head) = buf.get_mut(..complete) {
            for chunk in head.chunks_exact_mut(elem_size) {
                chunk.reverse();
            }
        }
        return;
    }
    let ptr = buf.as_mut_ptr();
    // SAFETY: `ptr` comes from `&mut [u8]` with provenance for `complete` bytes
    // for both read and write; `swap_raw_dispatched` reads each chunk into a
    // register/value before storing back to the same offset.
    unsafe {
        swap_raw_dispatched(ptr.cast_const(), ptr, complete, elem_size);
    }
}

/// Copy `src` into `dst` while reversing byte order inside every complete
/// `elem_size`-byte element. Trailing incomplete bytes are copied unchanged.
///
/// Copies `n = src.len().min(dst.len())` bytes.
pub fn copy_swap_endian(src: &[u8], dst: &mut [u8], elem_size: usize) -> usize {
    let n = src.len().min(dst.len());
    if n == 0 {
        return 0;
    }
    let (Some(src_slice), Some(dst_slice)) = (src.get(..n), dst.get_mut(..n)) else {
        return 0;
    };
    if elem_size <= 1 || n < elem_size {
        dst_slice.copy_from_slice(src_slice);
        return n;
    }
    let complete = n
        .checked_div(elem_size)
        .unwrap_or(0)
        .saturating_mul(elem_size);
    if !matches!(elem_size, 2 | 4 | 8) {
        copy_swap_generic_uninit(src_slice, dst_slice.as_mut_ptr(), n, complete, elem_size);
        return n;
    }
    // SAFETY: `src_slice` is valid for reading `n` bytes and `dst_slice` is
    // non-overlapping and valid for writing `n` bytes.
    unsafe {
        swap_raw_dispatched(
            src_slice.as_ptr(),
            dst_slice.as_mut_ptr(),
            complete,
            elem_size,
        );
        if complete < n {
            std::ptr::copy_nonoverlapping(
                src_slice.as_ptr().add(complete),
                dst_slice.as_mut_ptr().add(complete),
                n.saturating_sub(complete),
            );
        }
    }
    n
}

/// Copy `src` into uninitialized `dst` while reversing byte order inside every
/// complete `elem_size`-byte element. Trailing incomplete bytes are copied unchanged.
///
/// Returns the number of initialized bytes written (`src.len().min(dst.len())`).
pub fn copy_swap_endian_uninit(src: &[u8], dst: &mut [MaybeUninit<u8>], elem_size: usize) -> usize {
    let n = src.len().min(dst.len());
    if n == 0 {
        return 0;
    }
    let Some(src_slice) = src.get(..n) else {
        return 0;
    };
    let dst_ptr = dst.as_mut_ptr().cast::<u8>();
    if elem_size <= 1 || n < elem_size {
        // SAFETY: `src_slice` has `n` readable bytes and `dst` has `n` writable
        // non-overlapping bytes; `MaybeUninit<u8>` has identical layout to `u8`.
        unsafe {
            std::ptr::copy_nonoverlapping(src_slice.as_ptr(), dst_ptr, n);
        }
        return n;
    }
    let complete = n
        .checked_div(elem_size)
        .unwrap_or(0)
        .saturating_mul(elem_size);
    if !matches!(elem_size, 2 | 4 | 8) {
        copy_swap_generic_uninit(src_slice, dst_ptr, n, complete, elem_size);
        return n;
    }
    // SAFETY: `src_slice` is valid for reading `n` bytes, `dst_ptr` is
    // non-overlapping and valid for writing `n` bytes, and every byte in `..n`
    // is written before returning.
    unsafe {
        swap_raw_dispatched(src_slice.as_ptr(), dst_ptr, complete, elem_size);
        if complete < n {
            std::ptr::copy_nonoverlapping(
                src_slice.as_ptr().add(complete),
                dst_ptr.add(complete),
                n.saturating_sub(complete),
            );
        }
    }
    n
}

/// Convert big-endian elements in `buf` to native endianness in place.
#[inline]
pub fn be_to_native_in_place(buf: &mut [u8], elem_size: usize) {
    #[cfg(target_endian = "little")]
    swap_endian_in_place(buf, elem_size);
    #[cfg(target_endian = "big")]
    let _ = (buf, elem_size);
}

/// Copy big-endian elements from `src` into `dst`, converting to native endianness.
#[inline]
pub fn copy_be_to_native(src: &[u8], dst: &mut [u8], elem_size: usize) -> usize {
    #[cfg(target_endian = "little")]
    {
        copy_swap_endian(src, dst, elem_size)
    }
    #[cfg(target_endian = "big")]
    {
        let _ = elem_size;
        let n = src.len().min(dst.len());
        if let (Some(s), Some(d)) = (src.get(..n), dst.get_mut(..n)) {
            d.copy_from_slice(s);
        }
        n
    }
}

/// Marker trait for fixed-width primitive numeric scalars that can be
/// decoded directly from packed big- or little-endian bytes.
pub trait EndianScalar: Copy + sealed::Sealed {}

mod sealed {
    pub trait Sealed {}
    impl Sealed for i8 {}
    impl Sealed for i16 {}
    impl Sealed for u16 {}
    impl Sealed for i32 {}
    impl Sealed for u32 {}
    impl Sealed for i64 {}
    impl Sealed for u64 {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

impl EndianScalar for i8 {}
impl EndianScalar for i16 {}
impl EndianScalar for u16 {}
impl EndianScalar for i32 {}
impl EndianScalar for u32 {}
impl EndianScalar for i64 {}
impl EndianScalar for u64 {}
impl EndianScalar for f32 {}
impl EndianScalar for f64 {}

fn copy_ordered_to_native_uninit(
    src: &[u8],
    dst: &mut [MaybeUninit<u8>],
    elem_size: usize,
    big_endian: bool,
) {
    let n = src.len().min(dst.len());
    if n == 0 {
        return;
    }
    let needs_swap = if big_endian {
        cfg!(target_endian = "little")
    } else {
        cfg!(target_endian = "big")
    };
    if needs_swap && elem_size > 1 {
        copy_swap_endian_uninit(src, dst, elem_size);
    } else {
        // SAFETY: `src` has at least `n` readable bytes and `dst` has at least
        // `n` non-overlapping writable bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().cast::<u8>(), n);
        }
    }
}

/// Decode `count` packed elements of `T` from `src` in `big_endian` byte order
/// into native-endian `Vec<T>`, bypassing redundant zero-initialization.
pub fn decode_packed_scalar_vec<T: EndianScalar>(
    src: &[u8],
    count: usize,
    big_endian: bool,
) -> Vec<T> {
    let elem_size = std::mem::size_of::<T>();
    let Some(byte_len) = count.checked_mul(elem_size) else {
        return Vec::new();
    };
    if byte_len == 0 || src.len() < byte_len {
        return Vec::new();
    }
    let mut out = Vec::<T>::with_capacity(count);
    // SAFETY: `out.spare_capacity_mut()` has capacity for at least `count`
    // values of `T` (`byte_len` bytes), and `MaybeUninit<u8>` has align 1.
    let dst = unsafe {
        std::slice::from_raw_parts_mut(
            out.spare_capacity_mut()
                .as_mut_ptr()
                .cast::<MaybeUninit<u8>>(),
            byte_len,
        )
    };
    if let Some(raw) = src.get(..byte_len) {
        copy_ordered_to_native_uninit(raw, dst, elem_size, big_endian);
        // SAFETY: `copy_ordered_to_native_uninit` initialized all `byte_len`
        // bytes (`count` valid `T` values for `EndianScalar` primitives).
        unsafe {
            out.set_len(count);
        }
    }
    out
}

/// Copy big-endian elements from `src` into uninitialized `dst`, converting to
/// native endianness. Returns the number of initialized bytes written.
#[inline]
pub fn copy_be_to_native_uninit(
    src: &[u8],
    dst: &mut [MaybeUninit<u8>],
    elem_size: usize,
) -> usize {
    #[cfg(target_endian = "little")]
    {
        copy_swap_endian_uninit(src, dst, elem_size)
    }
    #[cfg(target_endian = "big")]
    {
        let _ = elem_size;
        let n = src.len().min(dst.len());
        if n > 0 {
            // SAFETY: `src` has `n` readable bytes and `dst` has `n` writable
            // non-overlapping bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().cast::<u8>(), n);
            }
        }
        n
    }
}

fn copy_swap_generic_uninit(
    src: &[u8],
    dst_ptr: *mut u8,
    n: usize,
    complete: usize,
    elem_size: usize,
) {
    let Some(head) = src.get(..complete) else {
        return;
    };
    let mut off = 0usize;
    for chunk in head.chunks_exact(elem_size) {
        for (j, &b) in chunk.iter().rev().enumerate() {
            // SAFETY: `off + j < complete <= n <= dst.len()`.
            unsafe {
                dst_ptr.add(off.saturating_add(j)).write(b);
            }
        }
        off = off.saturating_add(elem_size);
    }
    if complete < n {
        if let Some(tail) = src.get(complete..n) {
            // SAFETY: `complete + tail.len() == n <= dst.len()`.
            unsafe {
                std::ptr::copy_nonoverlapping(tail.as_ptr(), dst_ptr.add(complete), tail.len());
            }
        }
    }
}

/// Dispatch element byte-swap for `elem_size` in `{2, 4, 8}`.
///
/// # Safety
///
/// `src` must be valid for reads of `len` bytes, `dst` must be valid for writes
/// of `len` bytes, `len` must be a multiple of `elem_size`, and either `src == dst`
/// (in-place) or the two ranges must not overlap.
#[inline]
unsafe fn swap_raw_dispatched(src: *const u8, dst: *mut u8, len: usize, elem_size: usize) {
    #[cfg(target_arch = "x86_64")]
    let offset = {
        let mut off = 0usize;
        if len >= 16 {
            let mask = match elem_size {
                2 => &MASK_2,
                4 => &MASK_4,
                _ => &MASK_8,
            };
            if len >= 32 && std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: caller guarantees valid `len` bytes and AVX2 was verified.
                off = unsafe { swap_raw_avx2(src, dst, len, mask) };
            }
            let rem = len.saturating_sub(off);
            if rem >= 16 && std::arch::is_x86_feature_detected!("ssse3") {
                // SAFETY: caller guarantees valid remaining bytes and SSSE3 was verified.
                let done = unsafe { swap_raw_ssse3(src.add(off), dst.add(off), rem, mask) };
                off = off.saturating_add(done);
            }
        }
        off
    };
    #[cfg(target_arch = "aarch64")]
    let offset = if len >= 16 {
        // SAFETY: NEON is mandatory on aarch64 and caller guarantees valid `len` bytes.
        unsafe { swap_raw_neon(src, dst, len, elem_size) }
    } else {
        0usize
    };
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let offset = 0usize;

    // SAFETY: `offset <= len`, both `offset` and `len` are multiples of `elem_size`,
    // and caller guarantees valid read/write ranges with identical or disjoint pointers.
    unsafe {
        swap_raw_swar(
            src.add(offset),
            dst.add(offset),
            len.saturating_sub(offset),
            elem_size,
        );
    }
}

/// AVX2 byte-shuffle kernel (`vpshufb`) processing 32 bytes per iteration.
///
/// # Safety
///
/// Requires `avx2` CPU feature and valid `src`/`dst` for `len` bytes (either
/// identical or non-overlapping).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn swap_raw_avx2(src: *const u8, dst: *mut u8, len: usize, mask: &[u8; 16]) -> usize {
    use std::arch::x86_64::{
        __m128i, __m256i, _mm256_broadcastsi128_si256, _mm256_loadu_si256, _mm256_shuffle_epi8,
        _mm256_storeu_si256, _mm_loadu_si128,
    };

    let vecs = len / 32;
    let total = vecs.saturating_mul(32);
    // SAFETY: `mask` is 16 initialized bytes; unaligned load is safe.
    let mask_vec =
        unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(mask.as_ptr().cast::<__m128i>())) };
    let mut off = 0usize;
    while off < total {
        // SAFETY: `off + 32 <= total <= len`; unaligned loads and stores are valid
        // and each 32-byte vector is loaded before writing back (safe when `src == dst`).
        unsafe {
            let v = _mm256_loadu_si256(src.add(off).cast::<__m256i>());
            let s = _mm256_shuffle_epi8(v, mask_vec);
            _mm256_storeu_si256(dst.add(off).cast::<__m256i>(), s);
        }
        off = off.saturating_add(32);
    }
    total
}

/// SSSE3 byte-shuffle kernel (`pshufb`) processing 16 bytes per iteration.
///
/// # Safety
///
/// Requires `ssse3` CPU feature and valid `src`/`dst` for `len` bytes (either
/// identical or non-overlapping).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn swap_raw_ssse3(src: *const u8, dst: *mut u8, len: usize, mask: &[u8; 16]) -> usize {
    use std::arch::x86_64::{__m128i, _mm_loadu_si128, _mm_shuffle_epi8, _mm_storeu_si128};

    let vecs = len / 16;
    let total = vecs.saturating_mul(16);
    // SAFETY: `mask` is 16 initialized bytes; unaligned load is safe.
    let mask_vec = unsafe { _mm_loadu_si128(mask.as_ptr().cast::<__m128i>()) };
    let mut off = 0usize;
    while off < total {
        // SAFETY: `off + 16 <= total <= len`; unaligned loads and stores are valid.
        unsafe {
            let v = _mm_loadu_si128(src.add(off).cast::<__m128i>());
            let s = _mm_shuffle_epi8(v, mask_vec);
            _mm_storeu_si128(dst.add(off).cast::<__m128i>(), s);
        }
        off = off.saturating_add(16);
    }
    total
}

/// NEON byte-reversal kernel processing 16 bytes per iteration.
///
/// # Safety
///
/// Caller guarantees valid `src`/`dst` for `len` bytes (identical or non-overlapping)
/// and `elem_size` in `{2, 4, 8}`.
#[cfg(target_arch = "aarch64")]
unsafe fn swap_raw_neon(src: *const u8, dst: *mut u8, len: usize, elem_size: usize) -> usize {
    use std::arch::aarch64::{uint8x16_t, vld1q_u8, vrev16q_u8, vrev32q_u8, vrev64q_u8, vst1q_u8};

    let vecs = len / 16;
    let total = vecs.saturating_mul(16);
    let mut off = 0usize;
    while off < total {
        // SAFETY: `off + 16 <= total <= len`; NEON is baseline on aarch64.
        unsafe {
            let v: uint8x16_t = vld1q_u8(src.add(off));
            let s = match elem_size {
                2 => vrev16q_u8(v),
                4 => vrev32q_u8(v),
                _ => vrev64q_u8(v),
            };
            vst1q_u8(dst.add(off), s);
        }
        off = off.saturating_add(16);
    }
    total
}

/// Portable SWAR fallback processing 8 bytes at a time via `u64` bit ops.
///
/// # Safety
///
/// Caller guarantees valid `src`/`dst` for `len` bytes (identical or non-overlapping),
/// `len` is a multiple of `elem_size`, and `elem_size` is in `{2, 4, 8}`.
#[inline]
unsafe fn swap_raw_swar(src: *const u8, dst: *mut u8, len: usize, elem_size: usize) {
    let mut off = 0usize;
    while len.saturating_sub(off) >= 8 {
        // SAFETY: `off + 8 <= len`; `read_unaligned` / `write_unaligned` handle
        // any alignment and `src == dst`.
        unsafe {
            let x = src.add(off).cast::<u64>().read_unaligned();
            let y = match elem_size {
                2 => ((x & 0x00FF_00FF_00FF_00FF) << 8) | ((x >> 8) & 0x00FF_00FF_00FF_00FF),
                4 => x.swap_bytes().rotate_left(32),
                _ => x.swap_bytes(),
            };
            dst.add(off).cast::<u64>().write_unaligned(y);
        }
        off = off.saturating_add(8);
    }
    while off < len {
        // SAFETY: `off + elem_size <= len` because `len` and `off` are multiples
        // of `elem_size`.
        unsafe {
            match elem_size {
                2 => {
                    let x = src.add(off).cast::<u16>().read_unaligned();
                    dst.add(off).cast::<u16>().write_unaligned(x.swap_bytes());
                }
                4 => {
                    let x = src.add(off).cast::<u32>().read_unaligned();
                    dst.add(off).cast::<u32>().write_unaligned(x.swap_bytes());
                }
                _ => {
                    let x = src.add(off).cast::<u64>().read_unaligned();
                    dst.add(off).cast::<u64>().write_unaligned(x.swap_bytes());
                }
            }
        }
        off = off.saturating_add(elem_size);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_swap(src: &[u8], width: usize) -> Vec<u8> {
        let mut out = src.to_vec();
        if width <= 1 {
            return out;
        }
        let complete = (out.len() / width) * width;
        for chunk in out[..complete].chunks_exact_mut(width) {
            chunk.reverse();
        }
        out
    }

    #[test]
    fn exhaustive_lengths_and_unaligned_offsets() {
        for width in [1usize, 2, 3, 4, 8] {
            for len in 0..=1024 {
                let mut raw: Vec<u8> = (0..len + 7)
                    .map(|i: usize| (i.wrapping_mul(73).wrapping_add(19)) as u8)
                    .collect();
                for align_off in [0usize, 1, 3, 5] {
                    let src = &raw[align_off..align_off + len];
                    let expected = reference_swap(src, width);

                    let mut in_place = src.to_vec();
                    swap_endian_in_place(&mut in_place, width);
                    assert_eq!(
                        in_place, expected,
                        "in_place w={width} len={len} off={align_off}"
                    );

                    let mut dst = vec![0xAAu8; len];
                    let copied = copy_swap_endian(src, &mut dst, width);
                    assert_eq!(copied, len);
                    assert_eq!(dst, expected, "copy w={width} len={len} off={align_off}");

                    let mut uninit = vec![MaybeUninit::<u8>::uninit(); len];
                    let written = copy_swap_endian_uninit(src, &mut uninit, width);
                    assert_eq!(written, len);
                    let init: Vec<u8> = uninit
                        .iter()
                        // SAFETY: `copy_swap_endian_uninit` initialized all `len` bytes.
                        .map(|b| unsafe { b.assume_init() })
                        .collect();
                    assert_eq!(init, expected, "uninit w={width} len={len} off={align_off}");

                    // Direct SWAR parity check.
                    let complete = (len / width) * width;
                    if matches!(width, 2 | 4 | 8) && complete > 0 {
                        let mut swar = src[..complete].to_vec();
                        // SAFETY: valid slice of length `complete`, multiple of `width`.
                        unsafe {
                            swap_raw_swar(swar.as_ptr(), swar.as_mut_ptr(), complete, width);
                        }
                        assert_eq!(swar, expected[..complete], "swar w={width} len={len}");
                    }
                }
                raw[0] = raw[0].wrapping_add(1);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_simd_kernels_match_scalar_reference() {
        for (width, mask) in [(2usize, &MASK_2), (4, &MASK_4), (8, &MASK_8)] {
            let len = 1024;
            let src: Vec<u8> = (0..len)
                .map(|i: usize| (i.wrapping_mul(41).wrapping_add(7)) as u8)
                .collect();
            let expected = reference_swap(&src, width);
            if std::arch::is_x86_feature_detected!("avx2") {
                let mut dst = vec![0u8; len];
                // SAFETY: AVX2 checked above and `dst.len() == src.len() == len`.
                let done = unsafe { swap_raw_avx2(src.as_ptr(), dst.as_mut_ptr(), len, mask) };
                assert_eq!(done, len);
                assert_eq!(dst, expected);
            }
            if std::arch::is_x86_feature_detected!("ssse3") {
                let mut dst = vec![0u8; len];
                // SAFETY: SSSE3 checked above and `dst.len() == src.len() == len`.
                let done = unsafe { swap_raw_ssse3(src.as_ptr(), dst.as_mut_ptr(), len, mask) };
                assert_eq!(done, len);
                assert_eq!(dst, expected);
            }
        }
    }
}
