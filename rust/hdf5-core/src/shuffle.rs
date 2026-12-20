//! Shared, runtime-dispatched SIMD forward shuffle and inverse unshuffle kernels
//! used by both `hdf5-reader` and `hdf5-writer`.
//!
//! Dispatches `x86_64` AVX2 (32 elems/iter for widths 2/4, 16 elems/iter for
//! width 8) -> SSSE3/SSE2 (16/8 elems/iter), `aarch64` NEON (16 elems/iter),
//! and portable scalar/tiled tails. Writes directly into `Vec::spare_capacity_mut`
//! (`&mut [MaybeUninit<u8>]`) to avoid redundant full-buffer zero-fill without UB.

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

/// Block size (in elements) for the generic-width forward shuffle fallback.
const GENERIC_SHUFFLE_BLOCK_ELEMS: usize = 64;

/// Forward byte-shuffle `src` into `dst` without allocating once `dst` has
/// sufficient capacity.
pub fn shuffle_into(src: &[u8], element_size: usize, dst: &mut Vec<u8>) {
    dst.clear();
    dst.reserve(src.len());
    if element_size <= 1 || src.len() < element_size {
        dst.extend_from_slice(src);
        return;
    }

    let n_elements = src.len().checked_div(element_size).unwrap_or(0);
    if n_elements == 0 {
        dst.extend_from_slice(src);
        return;
    }
    let complete = n_elements.saturating_mul(element_size);
    let Some(out_slice) = dst.spare_capacity_mut().get_mut(..src.len()) else {
        dst.extend_from_slice(src);
        return;
    };
    match (
        element_size,
        src.get(..complete),
        out_slice.get_mut(..complete),
    ) {
        (2, Some(s), Some(d)) => shuffle_2(s, d, n_elements),
        (4, Some(s), Some(d)) => shuffle_4(s, d, n_elements),
        (8, Some(s), Some(d)) => shuffle_8(s, d, n_elements),
        _ => shuffle_generic(src, out_slice, element_size, n_elements),
    }
    copy_tail_uninit(src, out_slice, complete);
    // SAFETY: every byte in `0..complete` was written by the shuffle kernel and
    // every byte in `complete..src.len()` was copied by `copy_tail_uninit`.
    unsafe { dst.set_len(src.len()) };
}

/// Inverse byte-shuffle `data` into a freshly allocated `Vec<u8>`.
pub fn unshuffle(data: &[u8], element_size: usize) -> Vec<u8> {
    let mut output = Vec::new();
    unshuffle_into(data, element_size, &mut output);
    output
}

/// Inverse byte-shuffle `data` into a caller-provided reusable buffer without
/// allocating once `output` has sufficient capacity.
pub fn unshuffle_into(data: &[u8], element_size: usize, output: &mut Vec<u8>) {
    unshuffle_planes_into(data, element_size, false, output);
}

/// Inverse byte-shuffle `data` and reverse byte order within each element in
/// one pass.
pub fn unshuffle_and_swap_into(data: &[u8], element_size: usize, output: &mut Vec<u8>) {
    unshuffle_planes_into(data, element_size, true, output);
}

fn unshuffle_planes_into(data: &[u8], element_size: usize, swap: bool, output: &mut Vec<u8>) {
    output.clear();
    output.reserve(data.len());
    if element_size <= 1 || data.is_empty() {
        output.extend_from_slice(data);
        return;
    }

    let n_elements = data.len().checked_div(element_size).unwrap_or(0);
    if n_elements == 0 {
        output.extend_from_slice(data);
        return;
    }

    let complete = n_elements.saturating_mul(element_size);
    let Some(out_slice) = output.spare_capacity_mut().get_mut(..data.len()) else {
        output.extend_from_slice(data);
        return;
    };
    match (
        element_size,
        out_slice.get_mut(..complete),
        data.get(..complete),
    ) {
        (2, Some(dst), Some(src)) => unshuffle_2(src, dst, n_elements, swap),
        (4, Some(dst), Some(src)) => unshuffle_4(src, dst, n_elements, swap),
        (8, Some(dst), Some(src)) => unshuffle_8(src, dst, n_elements, swap),
        _ => unshuffle_generic(data, out_slice, n_elements, element_size, swap),
    }
    copy_tail_uninit(data, out_slice, complete);
    // SAFETY: every byte in `0..complete` was written by the unshuffle kernel
    // and every byte in `complete..data.len()` was copied by `copy_tail_uninit`.
    unsafe { output.set_len(data.len()) };
}

#[inline]
fn copy_tail_uninit(src: &[u8], dst: &mut [MaybeUninit<u8>], complete: usize) {
    if complete < src.len() {
        if let (Some(tail_src), Some(tail_dst)) = (src.get(complete..), dst.get_mut(complete..)) {
            let n = tail_src.len().min(tail_dst.len());
            if n > 0 {
                // SAFETY: `tail_src` has `n` readable bytes and `tail_dst` has `n`
                // writable non-overlapping bytes.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        tail_src.as_ptr(),
                        tail_dst.as_mut_ptr().cast::<u8>(),
                        n,
                    );
                }
            }
        }
    }
}

/// Split `src` into `W` equal byte planes of length `n`, optionally reversed for byte-swap.
#[inline]
fn split_planes<const W: usize>(src: &[u8], n: usize, swap: bool) -> Option<[&[u8]; W]> {
    let mut planes = [&[][..]; W];
    let mut rest = src;
    for (idx, slot) in planes.iter_mut().enumerate() {
        let (head, tail) = rest.split_at_checked(n)?;
        let _ = idx;
        *slot = head;
        rest = tail;
    }
    if swap {
        planes.reverse();
    }
    Some(planes)
}

/// Split `dst` into `W` mutable byte planes of length `n`.
#[inline]
fn split_planes_mut<const W: usize>(
    dst: &mut [MaybeUninit<u8>],
    n: usize,
) -> Option<[&mut [MaybeUninit<u8>]; W]> {
    let mut rest = dst;
    let mut planes: [MaybeUninit<&mut [MaybeUninit<u8>]>; W] =
        std::array::from_fn(|_| MaybeUninit::uninit());
    for slot in &mut planes {
        let (head, tail) = rest.split_at_mut_checked(n)?;
        slot.write(head);
        rest = tail;
    }
    // SAFETY: every slot in `planes` was written above before returning.
    Some(planes.map(|p| unsafe { p.assume_init() }))
}

fn unshuffle_2(src: &[u8], dst: &mut [MaybeUninit<u8>], n: usize, swap: bool) {
    let Some([p0, p1]) = split_planes::<2>(src, n, swap) else {
        return;
    };
    #[cfg(target_arch = "x86_64")]
    let done = {
        let mut d = 0usize;
        if n >= 32 && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability verified at runtime.
            d = unsafe { unshuffle_2_avx2(p0, p1, dst, n) };
        }
        let rem = n.saturating_sub(d);
        if rem >= 16 {
            let td = dst.get_mut(d.saturating_mul(2)..).unwrap_or(&mut []);
            d = d.saturating_add(unshuffle_2_sse2(
                p0.get(d..).unwrap_or(&[]),
                p1.get(d..).unwrap_or(&[]),
                td,
                rem,
            ));
        }
        d
    };
    #[cfg(target_arch = "aarch64")]
    let done = unshuffle_2_neon(p0, p1, dst, n);
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let done = 0usize;

    let tail_dst = dst.get_mut(done.saturating_mul(2)..).unwrap_or(&mut []);
    let t0 = p0.get(done..).unwrap_or(&[]);
    let t1 = p1.get(done..).unwrap_or(&[]);
    for ((out, &b0), &b1) in tail_dst.chunks_exact_mut(2).zip(t0).zip(t1) {
        if let [o0, o1] = out {
            o0.write(b0);
            o1.write(b1);
        }
    }
}

fn unshuffle_4(src: &[u8], dst: &mut [MaybeUninit<u8>], n: usize, swap: bool) {
    let Some([p0, p1, p2, p3]) = split_planes::<4>(src, n, swap) else {
        return;
    };
    #[cfg(target_arch = "x86_64")]
    let done = {
        let mut d = 0usize;
        if n >= 32 && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability verified at runtime.
            d = unsafe { unshuffle_4_avx2([p0, p1, p2, p3], dst, n) };
        }
        let rem = n.saturating_sub(d);
        if rem >= 16 {
            let tail_p = [
                p0.get(d..).unwrap_or(&[]),
                p1.get(d..).unwrap_or(&[]),
                p2.get(d..).unwrap_or(&[]),
                p3.get(d..).unwrap_or(&[]),
            ];
            let td = dst.get_mut(d.saturating_mul(4)..).unwrap_or(&mut []);
            d = d.saturating_add(unshuffle_4_sse2(tail_p, td, rem));
        }
        d
    };
    #[cfg(target_arch = "aarch64")]
    let done = unshuffle_4_neon([p0, p1, p2, p3], dst, n);
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let done = 0usize;

    let tail_dst = dst.get_mut(done.saturating_mul(4)..).unwrap_or(&mut []);
    for ((((out, &b0), &b1), &b2), &b3) in tail_dst
        .chunks_exact_mut(4)
        .zip(p0.get(done..).unwrap_or(&[]))
        .zip(p1.get(done..).unwrap_or(&[]))
        .zip(p2.get(done..).unwrap_or(&[]))
        .zip(p3.get(done..).unwrap_or(&[]))
    {
        if let [o0, o1, o2, o3] = out {
            o0.write(b0);
            o1.write(b1);
            o2.write(b2);
            o3.write(b3);
        }
    }
}

fn unshuffle_8(src: &[u8], dst: &mut [MaybeUninit<u8>], n: usize, swap: bool) {
    let Some(planes) = split_planes::<8>(src, n, swap) else {
        return;
    };
    #[cfg(target_arch = "x86_64")]
    let done = {
        let mut d = 0usize;
        if n >= 32 && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability verified at runtime.
            d = unsafe { unshuffle_8_avx2(planes, dst, n) };
        }
        let rem = n.saturating_sub(d);
        if rem >= 16 {
            let tail_p = planes.map(|p| p.get(d..).unwrap_or(&[]));
            let td = dst.get_mut(d.saturating_mul(8)..).unwrap_or(&mut []);
            d = d.saturating_add(unshuffle_8_sse2(tail_p, td, rem));
        }
        d
    };
    #[cfg(target_arch = "aarch64")]
    let done = unshuffle_8_neon(planes, dst, n);
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let done = 0usize;

    let tail_dst = dst.get_mut(done.saturating_mul(8)..).unwrap_or(&mut []);
    for (elem_idx, out) in tail_dst.chunks_exact_mut(8).enumerate() {
        let i = done.saturating_add(elem_idx);
        for (slot, plane) in out.iter_mut().zip(planes.iter()) {
            if let Some(&val) = plane.get(i) {
                slot.write(val);
            }
        }
    }
}

fn unshuffle_generic(
    data: &[u8],
    output: &mut [MaybeUninit<u8>],
    n_elements: usize,
    element_size: usize,
    swap: bool,
) {
    for (byte_idx, plane) in data.chunks_exact(n_elements).enumerate().take(element_size) {
        let dst_idx = if swap {
            element_size.saturating_sub(1).saturating_sub(byte_idx)
        } else {
            byte_idx
        };
        for (element, &value) in output.chunks_exact_mut(element_size).zip(plane) {
            if let Some(slot) = element.get_mut(dst_idx) {
                slot.write(value);
            }
        }
    }
}

fn shuffle_2(src: &[u8], dst: &mut [MaybeUninit<u8>], n: usize) {
    let Some([p0, p1]) = split_planes_mut::<2>(dst, n) else {
        return;
    };
    #[cfg(target_arch = "x86_64")]
    let done = {
        let mut d = 0usize;
        if n >= 32 && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability verified at runtime.
            d = unsafe { shuffle_2_avx2(src, p0, p1, n) };
        }
        let rem = n.saturating_sub(d);
        if rem >= 16 {
            d = d.saturating_add(shuffle_2_sse2(
                src.get(d.saturating_mul(2)..).unwrap_or(&[]),
                p0.get_mut(d..).unwrap_or(&mut []),
                p1.get_mut(d..).unwrap_or(&mut []),
                rem,
            ));
        }
        d
    };
    #[cfg(target_arch = "aarch64")]
    let done = shuffle_2_neon(src, p0, p1, n);
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let done = 0usize;

    let tail_src = src.get(done.saturating_mul(2)..).unwrap_or(&[]);
    for ((elem, o0), o1) in tail_src
        .chunks_exact(2)
        .zip(p0.get_mut(done..).unwrap_or(&mut []))
        .zip(p1.get_mut(done..).unwrap_or(&mut []))
    {
        if let [b0, b1] = elem {
            o0.write(*b0);
            o1.write(*b1);
        }
    }
}

fn shuffle_4(src: &[u8], dst: &mut [MaybeUninit<u8>], n: usize) {
    let Some([p0, p1, p2, p3]) = split_planes_mut::<4>(dst, n) else {
        return;
    };
    #[cfg(target_arch = "x86_64")]
    let done = {
        let mut d = 0usize;
        if n >= 32 && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability verified at runtime.
            d = unsafe { shuffle_4_avx2(src, [p0, p1, p2, p3], n) };
        }
        let rem = n.saturating_sub(d);
        if rem >= 16 && std::arch::is_x86_feature_detected!("ssse3") {
            let tp = [
                p0.get_mut(d..).unwrap_or(&mut []),
                p1.get_mut(d..).unwrap_or(&mut []),
                p2.get_mut(d..).unwrap_or(&mut []),
                p3.get_mut(d..).unwrap_or(&mut []),
            ];
            // SAFETY: SSSE3 availability verified at runtime.
            d = d.saturating_add(unsafe {
                shuffle_4_ssse3(src.get(d.saturating_mul(4)..).unwrap_or(&[]), tp, rem)
            });
        }
        d
    };
    #[cfg(target_arch = "aarch64")]
    let done = shuffle_4_neon(src, [p0, p1, p2, p3], n);
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let done = 0usize;

    let tail_src = src.get(done.saturating_mul(4)..).unwrap_or(&[]);
    for ((((elem, o0), o1), o2), o3) in tail_src
        .chunks_exact(4)
        .zip(p0.get_mut(done..).unwrap_or(&mut []))
        .zip(p1.get_mut(done..).unwrap_or(&mut []))
        .zip(p2.get_mut(done..).unwrap_or(&mut []))
        .zip(p3.get_mut(done..).unwrap_or(&mut []))
    {
        if let [b0, b1, b2, b3] = elem {
            o0.write(*b0);
            o1.write(*b1);
            o2.write(*b2);
            o3.write(*b3);
        }
    }
}

fn shuffle_8(src: &[u8], dst: &mut [MaybeUninit<u8>], n: usize) {
    let Some(mut planes) = split_planes_mut::<8>(dst, n) else {
        return;
    };
    #[cfg(target_arch = "x86_64")]
    let done = {
        let mut d = 0usize;
        if n >= 16 && std::arch::is_x86_feature_detected!("avx2") {
            let view = planes.each_mut().map(|p| &mut **p);
            // SAFETY: AVX2 availability verified at runtime.
            d = unsafe { shuffle_8_avx2(src, view, n) };
        }
        let rem = n.saturating_sub(d);
        if rem >= 8 && std::arch::is_x86_feature_detected!("ssse3") {
            let tp = planes.each_mut().map(|p| p.get_mut(d..).unwrap_or(&mut []));
            // SAFETY: SSSE3 availability verified at runtime.
            d = d.saturating_add(unsafe {
                shuffle_8_ssse3(src.get(d.saturating_mul(8)..).unwrap_or(&[]), tp, rem)
            });
        }
        d
    };
    #[cfg(target_arch = "aarch64")]
    let done = {
        let view = planes.each_mut().map(|p| &mut **p);
        shuffle_8_neon(src, view, n)
    };
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let done = 0usize;

    let tail_src = src.get(done.saturating_mul(8)..).unwrap_or(&[]);
    let [p0, p1, p2, p3, p4, p5, p6, p7] = planes;
    for ((((((((elem, o0), o1), o2), o3), o4), o5), o6), o7) in tail_src
        .chunks_exact(8)
        .zip(p0.get_mut(done..).unwrap_or(&mut []))
        .zip(p1.get_mut(done..).unwrap_or(&mut []))
        .zip(p2.get_mut(done..).unwrap_or(&mut []))
        .zip(p3.get_mut(done..).unwrap_or(&mut []))
        .zip(p4.get_mut(done..).unwrap_or(&mut []))
        .zip(p5.get_mut(done..).unwrap_or(&mut []))
        .zip(p6.get_mut(done..).unwrap_or(&mut []))
        .zip(p7.get_mut(done..).unwrap_or(&mut []))
    {
        if let [b0, b1, b2, b3, b4, b5, b6, b7] = *elem {
            o0.write(b0);
            o1.write(b1);
            o2.write(b2);
            o3.write(b3);
            o4.write(b4);
            o5.write(b5);
            o6.write(b6);
            o7.write(b7);
        }
    }
}

fn shuffle_generic(src: &[u8], dst: &mut [MaybeUninit<u8>], width: usize, n: usize) {
    let mut start = 0usize;
    while start < n {
        let end = start.saturating_add(GENERIC_SHUFFLE_BLOCK_ELEMS).min(n);
        for byte_idx in 0..width {
            let dst_base = byte_idx.saturating_mul(n);
            for elem in start..end {
                if let (Some(&val), Some(slot)) = (
                    src.get(elem.saturating_mul(width).saturating_add(byte_idx)),
                    dst.get_mut(dst_base.saturating_add(elem)),
                ) {
                    slot.write(val);
                }
            }
        }
        start = end;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn unshuffle_2_avx2(p0: &[u8], p1: &[u8], dst: &mut [MaybeUninit<u8>], n: usize) -> usize {
    use std::arch::x86_64::{
        __m256i, _mm256_loadu_si256, _mm256_permute2x128_si256, _mm256_storeu_si256,
        _mm256_unpackhi_epi8, _mm256_unpacklo_epi8,
    };

    let vecs = n / 32;
    let src_need = vecs.saturating_mul(32);
    if p0.len() < src_need || p1.len() < src_need || dst.len() < vecs.saturating_mul(64) {
        return 0;
    }
    let dst_base = dst.as_mut_ptr().cast::<u8>();
    for v in 0..vecs {
        let src_off = v.saturating_mul(32);
        let dst_off = v.saturating_mul(64);
        // SAFETY: `vecs` guarantees 32 readable bytes per plane and 64 writable bytes in `dst`.
        unsafe {
            let a = _mm256_loadu_si256(p0.as_ptr().add(src_off).cast::<__m256i>());
            let b = _mm256_loadu_si256(p1.as_ptr().add(src_off).cast::<__m256i>());
            let lo = _mm256_unpacklo_epi8(a, b);
            let hi = _mm256_unpackhi_epi8(a, b);
            let out_ptr = dst_base.add(dst_off);
            _mm256_storeu_si256(
                out_ptr.cast::<__m256i>(),
                _mm256_permute2x128_si256::<0x20>(lo, hi),
            );
            _mm256_storeu_si256(
                out_ptr.add(32).cast::<__m256i>(),
                _mm256_permute2x128_si256::<0x31>(lo, hi),
            );
        }
    }
    src_need
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn unshuffle_4_avx2(planes: [&[u8]; 4], dst: &mut [MaybeUninit<u8>], n: usize) -> usize {
    use std::arch::x86_64::{
        __m256i, _mm256_loadu_si256, _mm256_permute2x128_si256, _mm256_storeu_si256,
        _mm256_unpackhi_epi16, _mm256_unpackhi_epi8, _mm256_unpacklo_epi16, _mm256_unpacklo_epi8,
    };

    let vecs = n / 32;
    let src_need = vecs.saturating_mul(32);
    if planes.iter().any(|p| p.len() < src_need) || dst.len() < vecs.saturating_mul(128) {
        return 0;
    }
    let [p0, p1, p2, p3] = planes;
    let dst_base = dst.as_mut_ptr().cast::<u8>();
    for v in 0..vecs {
        let src_off = v.saturating_mul(32);
        let dst_off = v.saturating_mul(128);
        // SAFETY: `vecs` guarantees 32 readable bytes per plane and 128 writable bytes in `dst`.
        unsafe {
            let a = _mm256_loadu_si256(p0.as_ptr().add(src_off).cast::<__m256i>());
            let b = _mm256_loadu_si256(p1.as_ptr().add(src_off).cast::<__m256i>());
            let c = _mm256_loadu_si256(p2.as_ptr().add(src_off).cast::<__m256i>());
            let d = _mm256_loadu_si256(p3.as_ptr().add(src_off).cast::<__m256i>());
            let ab_lo = _mm256_unpacklo_epi8(a, b);
            let ab_hi = _mm256_unpackhi_epi8(a, b);
            let cd_lo = _mm256_unpacklo_epi8(c, d);
            let cd_hi = _mm256_unpackhi_epi8(c, d);
            let r0 = _mm256_unpacklo_epi16(ab_lo, cd_lo);
            let r1 = _mm256_unpackhi_epi16(ab_lo, cd_lo);
            let r2 = _mm256_unpacklo_epi16(ab_hi, cd_hi);
            let r3 = _mm256_unpackhi_epi16(ab_hi, cd_hi);
            let out_ptr = dst_base.add(dst_off);
            _mm256_storeu_si256(
                out_ptr.cast::<__m256i>(),
                _mm256_permute2x128_si256::<0x20>(r0, r1),
            );
            _mm256_storeu_si256(
                out_ptr.add(32).cast::<__m256i>(),
                _mm256_permute2x128_si256::<0x20>(r2, r3),
            );
            _mm256_storeu_si256(
                out_ptr.add(64).cast::<__m256i>(),
                _mm256_permute2x128_si256::<0x31>(r0, r1),
            );
            _mm256_storeu_si256(
                out_ptr.add(96).cast::<__m256i>(),
                _mm256_permute2x128_si256::<0x31>(r2, r3),
            );
        }
    }
    src_need
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn unshuffle_8_avx2(planes: [&[u8]; 8], dst: &mut [MaybeUninit<u8>], n: usize) -> usize {
    use std::arch::x86_64::{
        __m256i, _mm256_loadu_si256, _mm256_permute2x128_si256, _mm256_storeu_si256,
        _mm256_unpackhi_epi16, _mm256_unpackhi_epi32, _mm256_unpackhi_epi8, _mm256_unpacklo_epi16,
        _mm256_unpacklo_epi32, _mm256_unpacklo_epi8,
    };

    let vecs = n / 32;
    let src_need = vecs.saturating_mul(32);
    if planes.iter().any(|p| p.len() < src_need) || dst.len() < vecs.saturating_mul(256) {
        return 0;
    }
    let [p0, p1, p2, p3, p4, p5, p6, p7] = planes;
    let dst_base = dst.as_mut_ptr().cast::<u8>();
    for v in 0..vecs {
        let src_off = v.saturating_mul(32);
        let dst_off = v.saturating_mul(256);
        // SAFETY: `vecs` guarantees 32 readable bytes per plane and 256 writable bytes in `dst`.
        unsafe {
            let b0 = _mm256_loadu_si256(p0.as_ptr().add(src_off).cast::<__m256i>());
            let b1 = _mm256_loadu_si256(p1.as_ptr().add(src_off).cast::<__m256i>());
            let b2 = _mm256_loadu_si256(p2.as_ptr().add(src_off).cast::<__m256i>());
            let b3 = _mm256_loadu_si256(p3.as_ptr().add(src_off).cast::<__m256i>());
            let b4 = _mm256_loadu_si256(p4.as_ptr().add(src_off).cast::<__m256i>());
            let b5 = _mm256_loadu_si256(p5.as_ptr().add(src_off).cast::<__m256i>());
            let b6 = _mm256_loadu_si256(p6.as_ptr().add(src_off).cast::<__m256i>());
            let b7 = _mm256_loadu_si256(p7.as_ptr().add(src_off).cast::<__m256i>());

            let t0 = _mm256_unpacklo_epi8(b0, b1);
            let t1 = _mm256_unpackhi_epi8(b0, b1);
            let t2 = _mm256_unpacklo_epi8(b2, b3);
            let t3 = _mm256_unpackhi_epi8(b2, b3);
            let t4 = _mm256_unpacklo_epi8(b4, b5);
            let t5 = _mm256_unpackhi_epi8(b4, b5);
            let t6 = _mm256_unpacklo_epi8(b6, b7);
            let t7 = _mm256_unpackhi_epi8(b6, b7);

            let q0 = _mm256_unpacklo_epi16(t0, t2);
            let q1 = _mm256_unpackhi_epi16(t0, t2);
            let q2 = _mm256_unpacklo_epi16(t1, t3);
            let q3 = _mm256_unpackhi_epi16(t1, t3);
            let q4 = _mm256_unpacklo_epi16(t4, t6);
            let q5 = _mm256_unpackhi_epi16(t4, t6);
            let q6 = _mm256_unpacklo_epi16(t5, t7);
            let q7 = _mm256_unpackhi_epi16(t5, t7);

            let s0 = _mm256_unpacklo_epi32(q0, q4);
            let s1 = _mm256_unpackhi_epi32(q0, q4);
            let s2 = _mm256_unpacklo_epi32(q1, q5);
            let s3 = _mm256_unpackhi_epi32(q1, q5);
            let s4 = _mm256_unpacklo_epi32(q2, q6);
            let s5 = _mm256_unpackhi_epi32(q2, q6);
            let s6 = _mm256_unpacklo_epi32(q3, q7);
            let s7 = _mm256_unpackhi_epi32(q3, q7);

            let out_ptr = dst_base.add(dst_off);
            let pairs = [(s0, s1), (s2, s3), (s4, s5), (s6, s7)];
            for (k, (lo, hi)) in pairs.into_iter().enumerate() {
                let lo_off = k.saturating_mul(32);
                _mm256_storeu_si256(
                    out_ptr.add(lo_off).cast::<__m256i>(),
                    _mm256_permute2x128_si256::<0x20>(lo, hi),
                );
                _mm256_storeu_si256(
                    out_ptr.add(lo_off.saturating_add(128)).cast::<__m256i>(),
                    _mm256_permute2x128_si256::<0x31>(lo, hi),
                );
            }
        }
    }
    src_need
}

#[cfg(target_arch = "x86_64")]
fn unshuffle_2_sse2(p0: &[u8], p1: &[u8], dst: &mut [MaybeUninit<u8>], n: usize) -> usize {
    use std::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm_storeu_si128, _mm_unpackhi_epi8, _mm_unpacklo_epi8,
    };

    let vecs = n / 16;
    let src_need = vecs.saturating_mul(16);
    if p0.len() < src_need || p1.len() < src_need || dst.len() < vecs.saturating_mul(32) {
        return 0;
    }
    let dst_base = dst.as_mut_ptr().cast::<u8>();
    for v in 0..vecs {
        let src_off = v.saturating_mul(16);
        let dst_off = v.saturating_mul(32);
        // SAFETY: `vecs` guarantees 16 readable bytes per plane and 32 writable bytes.
        unsafe {
            let a = _mm_loadu_si128(p0.as_ptr().add(src_off).cast::<__m128i>());
            let b = _mm_loadu_si128(p1.as_ptr().add(src_off).cast::<__m128i>());
            let out_ptr = dst_base.add(dst_off);
            _mm_storeu_si128(out_ptr.cast::<__m128i>(), _mm_unpacklo_epi8(a, b));
            _mm_storeu_si128(out_ptr.add(16).cast::<__m128i>(), _mm_unpackhi_epi8(a, b));
        }
    }
    src_need
}

#[cfg(target_arch = "x86_64")]
fn unshuffle_4_sse2(planes: [&[u8]; 4], dst: &mut [MaybeUninit<u8>], n: usize) -> usize {
    use std::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm_storeu_si128, _mm_unpackhi_epi16, _mm_unpackhi_epi8,
        _mm_unpacklo_epi16, _mm_unpacklo_epi8,
    };

    let vecs = n / 16;
    let src_need = vecs.saturating_mul(16);
    if planes.iter().any(|p| p.len() < src_need) || dst.len() < vecs.saturating_mul(64) {
        return 0;
    }
    let [p0, p1, p2, p3] = planes;
    let dst_base = dst.as_mut_ptr().cast::<u8>();
    for v in 0..vecs {
        let src_off = v.saturating_mul(16);
        let dst_off = v.saturating_mul(64);
        // SAFETY: `vecs` guarantees 16 readable bytes per plane and 64 writable bytes.
        unsafe {
            let a = _mm_loadu_si128(p0.as_ptr().add(src_off).cast::<__m128i>());
            let b = _mm_loadu_si128(p1.as_ptr().add(src_off).cast::<__m128i>());
            let c = _mm_loadu_si128(p2.as_ptr().add(src_off).cast::<__m128i>());
            let d = _mm_loadu_si128(p3.as_ptr().add(src_off).cast::<__m128i>());
            let ab_lo = _mm_unpacklo_epi8(a, b);
            let ab_hi = _mm_unpackhi_epi8(a, b);
            let cd_lo = _mm_unpacklo_epi8(c, d);
            let cd_hi = _mm_unpackhi_epi8(c, d);
            let out_ptr = dst_base.add(dst_off);
            _mm_storeu_si128(out_ptr.cast::<__m128i>(), _mm_unpacklo_epi16(ab_lo, cd_lo));
            _mm_storeu_si128(
                out_ptr.add(16).cast::<__m128i>(),
                _mm_unpackhi_epi16(ab_lo, cd_lo),
            );
            _mm_storeu_si128(
                out_ptr.add(32).cast::<__m128i>(),
                _mm_unpacklo_epi16(ab_hi, cd_hi),
            );
            _mm_storeu_si128(
                out_ptr.add(48).cast::<__m128i>(),
                _mm_unpackhi_epi16(ab_hi, cd_hi),
            );
        }
    }
    src_need
}

#[cfg(target_arch = "x86_64")]
fn unshuffle_8_sse2(planes: [&[u8]; 8], dst: &mut [MaybeUninit<u8>], n: usize) -> usize {
    use std::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm_storeu_si128, _mm_unpackhi_epi16, _mm_unpackhi_epi32,
        _mm_unpackhi_epi8, _mm_unpacklo_epi16, _mm_unpacklo_epi32, _mm_unpacklo_epi8,
    };

    let vecs = n / 16;
    let src_need = vecs.saturating_mul(16);
    if planes.iter().any(|p| p.len() < src_need) || dst.len() < vecs.saturating_mul(128) {
        return 0;
    }
    let [p0, p1, p2, p3, p4, p5, p6, p7] = planes;
    let dst_base = dst.as_mut_ptr().cast::<u8>();
    for v in 0..vecs {
        let src_off = v.saturating_mul(16);
        let dst_off = v.saturating_mul(128);
        // SAFETY: `vecs` guarantees 16 readable bytes per plane and 128 writable bytes.
        unsafe {
            let b0 = _mm_loadu_si128(p0.as_ptr().add(src_off).cast::<__m128i>());
            let b1 = _mm_loadu_si128(p1.as_ptr().add(src_off).cast::<__m128i>());
            let b2 = _mm_loadu_si128(p2.as_ptr().add(src_off).cast::<__m128i>());
            let b3 = _mm_loadu_si128(p3.as_ptr().add(src_off).cast::<__m128i>());
            let b4 = _mm_loadu_si128(p4.as_ptr().add(src_off).cast::<__m128i>());
            let b5 = _mm_loadu_si128(p5.as_ptr().add(src_off).cast::<__m128i>());
            let b6 = _mm_loadu_si128(p6.as_ptr().add(src_off).cast::<__m128i>());
            let b7 = _mm_loadu_si128(p7.as_ptr().add(src_off).cast::<__m128i>());

            let t0 = _mm_unpacklo_epi8(b0, b1);
            let t1 = _mm_unpackhi_epi8(b0, b1);
            let t2 = _mm_unpacklo_epi8(b2, b3);
            let t3 = _mm_unpackhi_epi8(b2, b3);
            let t4 = _mm_unpacklo_epi8(b4, b5);
            let t5 = _mm_unpackhi_epi8(b4, b5);
            let t6 = _mm_unpacklo_epi8(b6, b7);
            let t7 = _mm_unpackhi_epi8(b6, b7);

            let q0 = _mm_unpacklo_epi16(t0, t2);
            let q1 = _mm_unpackhi_epi16(t0, t2);
            let q2 = _mm_unpacklo_epi16(t1, t3);
            let q3 = _mm_unpackhi_epi16(t1, t3);
            let q4 = _mm_unpacklo_epi16(t4, t6);
            let q5 = _mm_unpackhi_epi16(t4, t6);
            let q6 = _mm_unpacklo_epi16(t5, t7);
            let q7 = _mm_unpackhi_epi16(t5, t7);

            let out_ptr = dst_base.add(dst_off);
            for (k, (lo, hi)) in [(q0, q4), (q1, q5), (q2, q6), (q3, q7)]
                .into_iter()
                .enumerate()
            {
                let off = k.saturating_mul(32);
                _mm_storeu_si128(
                    out_ptr.add(off).cast::<__m128i>(),
                    _mm_unpacklo_epi32(lo, hi),
                );
                _mm_storeu_si128(
                    out_ptr.add(off.saturating_add(16)).cast::<__m128i>(),
                    _mm_unpackhi_epi32(lo, hi),
                );
            }
        }
    }
    src_need
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn shuffle_2_avx2(
    src: &[u8],
    p0: &mut [MaybeUninit<u8>],
    p1: &mut [MaybeUninit<u8>],
    n: usize,
) -> usize {
    use std::arch::x86_64::{
        __m128i, __m256i, _mm256_broadcastsi128_si256, _mm256_loadu_si256,
        _mm256_permute2x128_si256, _mm256_permute4x64_epi64, _mm256_shuffle_epi8,
        _mm256_storeu_si256, _mm_loadu_si128,
    };

    const MASK: [u8; 16] = [0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15];
    let vecs = n / 32;
    let dst_need = vecs.saturating_mul(32);
    if src.len() < vecs.saturating_mul(64) || p0.len() < dst_need || p1.len() < dst_need {
        return 0;
    }
    // SAFETY: `MASK` is 16 initialized bytes.
    let mask =
        unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(MASK.as_ptr().cast::<__m128i>())) };
    let (p0_ptr, p1_ptr) = (p0.as_mut_ptr().cast::<u8>(), p1.as_mut_ptr().cast::<u8>());
    for v in 0..vecs {
        let src_off = v.saturating_mul(64);
        let dst_off = v.saturating_mul(32);
        // SAFETY: `vecs` guarantees 64 readable bytes in `src` and 32 writable bytes per plane.
        unsafe {
            let v0 = _mm256_loadu_si256(src.as_ptr().add(src_off).cast::<__m256i>());
            let v1 = _mm256_loadu_si256(
                src.as_ptr()
                    .add(src_off.saturating_add(32))
                    .cast::<__m256i>(),
            );
            let t0 = _mm256_permute4x64_epi64::<0xD8>(_mm256_shuffle_epi8(v0, mask));
            let t1 = _mm256_permute4x64_epi64::<0xD8>(_mm256_shuffle_epi8(v1, mask));
            _mm256_storeu_si256(
                p0_ptr.add(dst_off).cast::<__m256i>(),
                _mm256_permute2x128_si256::<0x20>(t0, t1),
            );
            _mm256_storeu_si256(
                p1_ptr.add(dst_off).cast::<__m256i>(),
                _mm256_permute2x128_si256::<0x31>(t0, t1),
            );
        }
    }
    dst_need
}

#[cfg(target_arch = "x86_64")]
fn shuffle_2_sse2(
    src: &[u8],
    p0: &mut [MaybeUninit<u8>],
    p1: &mut [MaybeUninit<u8>],
    n: usize,
) -> usize {
    use std::arch::x86_64::{
        __m128i, _mm_and_si128, _mm_loadu_si128, _mm_packus_epi16, _mm_set1_epi16, _mm_srli_epi16,
        _mm_storeu_si128,
    };

    let vecs = n / 16;
    let dst_need = vecs.saturating_mul(16);
    if src.len() < vecs.saturating_mul(32) || p0.len() < dst_need || p1.len() < dst_need {
        return 0;
    }
    let (p0_ptr, p1_ptr) = (p0.as_mut_ptr().cast::<u8>(), p1.as_mut_ptr().cast::<u8>());
    for v in 0..vecs {
        let src_off = v.saturating_mul(32);
        let dst_off = v.saturating_mul(16);
        // SAFETY: `vecs` guarantees 32 readable bytes and 16 writable bytes per plane;
        // SSE2 is baseline on all x86_64 targets.
        unsafe {
            let lo_mask = _mm_set1_epi16(0x00FF);
            let v0 = _mm_loadu_si128(src.as_ptr().add(src_off).cast::<__m128i>());
            let v1 = _mm_loadu_si128(
                src.as_ptr()
                    .add(src_off.saturating_add(16))
                    .cast::<__m128i>(),
            );
            let even = _mm_packus_epi16(_mm_and_si128(v0, lo_mask), _mm_and_si128(v1, lo_mask));
            let odd = _mm_packus_epi16(_mm_srli_epi16::<8>(v0), _mm_srli_epi16::<8>(v1));
            _mm_storeu_si128(p0_ptr.add(dst_off).cast::<__m128i>(), even);
            _mm_storeu_si128(p1_ptr.add(dst_off).cast::<__m128i>(), odd);
        }
    }
    dst_need
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn shuffle_4_avx2(src: &[u8], planes: [&mut [MaybeUninit<u8>]; 4], n: usize) -> usize {
    use std::arch::x86_64::{
        __m128i, __m256i, _mm256_broadcastsi128_si256, _mm256_loadu_si256,
        _mm256_permute2x128_si256, _mm256_permutevar8x32_epi32, _mm256_shuffle_epi8,
        _mm256_storeu_si256, _mm256_unpackhi_epi64, _mm256_unpacklo_epi64, _mm_loadu_si128,
    };

    const MASK: [u8; 16] = [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15];
    const IDX: [i32; 8] = [0, 4, 1, 5, 2, 6, 3, 7];
    let vecs = n / 32;
    let dst_need = vecs.saturating_mul(32);
    if src.len() < vecs.saturating_mul(128) || planes.iter().any(|p| p.len() < dst_need) {
        return 0;
    }
    // SAFETY: `MASK` is 16 bytes and `IDX` is 32 bytes.
    let (mask, idx) = unsafe {
        (
            _mm256_broadcastsi128_si256(_mm_loadu_si128(MASK.as_ptr().cast::<__m128i>())),
            _mm256_loadu_si256(IDX.as_ptr().cast::<__m256i>()),
        )
    };
    let [p0, p1, p2, p3] = planes.map(|p| p.as_mut_ptr().cast::<u8>());
    for v in 0..vecs {
        let src_off = v.saturating_mul(128);
        let dst_off = v.saturating_mul(32);
        // SAFETY: `vecs` guarantees 128 readable bytes and 32 writable bytes per plane.
        unsafe {
            let sp = src.as_ptr().add(src_off);
            let r0 = _mm256_permutevar8x32_epi32(
                _mm256_shuffle_epi8(_mm256_loadu_si256(sp.cast::<__m256i>()), mask),
                idx,
            );
            let r1 = _mm256_permutevar8x32_epi32(
                _mm256_shuffle_epi8(_mm256_loadu_si256(sp.add(32).cast::<__m256i>()), mask),
                idx,
            );
            let r2 = _mm256_permutevar8x32_epi32(
                _mm256_shuffle_epi8(_mm256_loadu_si256(sp.add(64).cast::<__m256i>()), mask),
                idx,
            );
            let r3 = _mm256_permutevar8x32_epi32(
                _mm256_shuffle_epi8(_mm256_loadu_si256(sp.add(96).cast::<__m256i>()), mask),
                idx,
            );
            let ac01 = _mm256_unpacklo_epi64(r0, r1);
            let bd01 = _mm256_unpackhi_epi64(r0, r1);
            let ac23 = _mm256_unpacklo_epi64(r2, r3);
            let bd23 = _mm256_unpackhi_epi64(r2, r3);
            _mm256_storeu_si256(
                p0.add(dst_off).cast::<__m256i>(),
                _mm256_permute2x128_si256::<0x20>(ac01, ac23),
            );
            _mm256_storeu_si256(
                p1.add(dst_off).cast::<__m256i>(),
                _mm256_permute2x128_si256::<0x20>(bd01, bd23),
            );
            _mm256_storeu_si256(
                p2.add(dst_off).cast::<__m256i>(),
                _mm256_permute2x128_si256::<0x31>(ac01, ac23),
            );
            _mm256_storeu_si256(
                p3.add(dst_off).cast::<__m256i>(),
                _mm256_permute2x128_si256::<0x31>(bd01, bd23),
            );
        }
    }
    dst_need
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn shuffle_4_ssse3(src: &[u8], planes: [&mut [MaybeUninit<u8>]; 4], n: usize) -> usize {
    use std::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm_shuffle_epi8, _mm_storeu_si128, _mm_unpackhi_epi32,
        _mm_unpackhi_epi64, _mm_unpacklo_epi32, _mm_unpacklo_epi64,
    };

    const MASK: [u8; 16] = [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15];
    let vecs = n / 16;
    let dst_need = vecs.saturating_mul(16);
    if src.len() < vecs.saturating_mul(64) || planes.iter().any(|p| p.len() < dst_need) {
        return 0;
    }
    // SAFETY: `MASK` is 16 initialized bytes.
    let mask = unsafe { _mm_loadu_si128(MASK.as_ptr().cast::<__m128i>()) };
    let [p0, p1, p2, p3] = planes.map(|p| p.as_mut_ptr().cast::<u8>());
    for v in 0..vecs {
        let src_off = v.saturating_mul(64);
        let dst_off = v.saturating_mul(16);
        // SAFETY: `vecs` guarantees 64 readable bytes and 16 writable bytes per plane.
        unsafe {
            let sp = src.as_ptr().add(src_off);
            let s0 = _mm_shuffle_epi8(_mm_loadu_si128(sp.cast::<__m128i>()), mask);
            let s1 = _mm_shuffle_epi8(_mm_loadu_si128(sp.add(16).cast::<__m128i>()), mask);
            let s2 = _mm_shuffle_epi8(_mm_loadu_si128(sp.add(32).cast::<__m128i>()), mask);
            let s3 = _mm_shuffle_epi8(_mm_loadu_si128(sp.add(48).cast::<__m128i>()), mask);
            let ab01 = _mm_unpacklo_epi32(s0, s1);
            let cd01 = _mm_unpackhi_epi32(s0, s1);
            let ab23 = _mm_unpacklo_epi32(s2, s3);
            let cd23 = _mm_unpackhi_epi32(s2, s3);
            _mm_storeu_si128(
                p0.add(dst_off).cast::<__m128i>(),
                _mm_unpacklo_epi64(ab01, ab23),
            );
            _mm_storeu_si128(
                p1.add(dst_off).cast::<__m128i>(),
                _mm_unpackhi_epi64(ab01, ab23),
            );
            _mm_storeu_si128(
                p2.add(dst_off).cast::<__m128i>(),
                _mm_unpacklo_epi64(cd01, cd23),
            );
            _mm_storeu_si128(
                p3.add(dst_off).cast::<__m128i>(),
                _mm_unpackhi_epi64(cd01, cd23),
            );
        }
    }
    dst_need
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn shuffle_8_avx2(src: &[u8], planes: [&mut [MaybeUninit<u8>]; 8], n: usize) -> usize {
    use std::arch::x86_64::{
        __m128i, __m256i, _mm256_broadcastsi128_si256, _mm256_castsi256_si128,
        _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_shuffle_epi8, _mm256_unpackhi_epi16,
        _mm256_unpackhi_epi32, _mm256_unpacklo_epi16, _mm256_unpacklo_epi32, _mm_loadu_si128,
        _mm_shuffle_epi8, _mm_storeu_si128, _mm_unpackhi_epi64, _mm_unpacklo_epi64,
    };

    const MASK8: [u8; 16] = [0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15];
    const FIX8: [u8; 16] = [0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15];
    let vecs = n / 16;
    let dst_need = vecs.saturating_mul(16);
    if src.len() < vecs.saturating_mul(128) || planes.iter().any(|p| p.len() < dst_need) {
        return 0;
    }
    // SAFETY: `MASK8` and `FIX8` are 16 initialized bytes each.
    let (mask8, fix8) = unsafe {
        (
            _mm256_broadcastsi128_si256(_mm_loadu_si128(MASK8.as_ptr().cast::<__m128i>())),
            _mm_loadu_si128(FIX8.as_ptr().cast::<__m128i>()),
        )
    };
    let [p0, p1, p2, p3, p4, p5, p6, p7] = planes.map(|p| p.as_mut_ptr().cast::<u8>());
    for v in 0..vecs {
        let src_off = v.saturating_mul(128);
        let dst_off = v.saturating_mul(16);
        // SAFETY: `vecs` guarantees 128 readable bytes and 16 writable bytes per plane.
        unsafe {
            let sp = src.as_ptr().add(src_off);
            let s0 = _mm256_shuffle_epi8(_mm256_loadu_si256(sp.cast::<__m256i>()), mask8);
            let s1 = _mm256_shuffle_epi8(_mm256_loadu_si256(sp.add(32).cast::<__m256i>()), mask8);
            let s2 = _mm256_shuffle_epi8(_mm256_loadu_si256(sp.add(64).cast::<__m256i>()), mask8);
            let s3 = _mm256_shuffle_epi8(_mm256_loadu_si256(sp.add(96).cast::<__m256i>()), mask8);
            let u0 = _mm256_unpacklo_epi16(s0, s1);
            let u1 = _mm256_unpackhi_epi16(s0, s1);
            let u2 = _mm256_unpacklo_epi16(s2, s3);
            let u3 = _mm256_unpackhi_epi16(s2, s3);
            let pairs = [
                (_mm256_unpacklo_epi32(u0, u2), p0, p1),
                (_mm256_unpackhi_epi32(u0, u2), p2, p3),
                (_mm256_unpacklo_epi32(u1, u3), p4, p5),
                (_mm256_unpackhi_epi32(u1, u3), p6, p7),
            ];
            for (w, out_a, out_b) in pairs {
                let lo = _mm256_castsi256_si128(w);
                let hi = _mm256_extracti128_si256::<1>(w);
                _mm_storeu_si128(
                    out_a.add(dst_off).cast::<__m128i>(),
                    _mm_shuffle_epi8(_mm_unpacklo_epi64(lo, hi), fix8),
                );
                _mm_storeu_si128(
                    out_b.add(dst_off).cast::<__m128i>(),
                    _mm_shuffle_epi8(_mm_unpackhi_epi64(lo, hi), fix8),
                );
            }
        }
    }
    dst_need
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn shuffle_8_ssse3(src: &[u8], planes: [&mut [MaybeUninit<u8>]; 8], n: usize) -> usize {
    use std::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm_shuffle_epi8, _mm_storel_epi64, _mm_unpackhi_epi16,
        _mm_unpackhi_epi32, _mm_unpackhi_epi64, _mm_unpacklo_epi16, _mm_unpacklo_epi32,
    };

    const MASK8: [u8; 16] = [0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15];
    let vecs = n / 8;
    let dst_need = vecs.saturating_mul(8);
    if src.len() < vecs.saturating_mul(64) || planes.iter().any(|p| p.len() < dst_need) {
        return 0;
    }
    // SAFETY: `MASK8` is 16 initialized bytes.
    let mask8 = unsafe { _mm_loadu_si128(MASK8.as_ptr().cast::<__m128i>()) };
    let [p0, p1, p2, p3, p4, p5, p6, p7] = planes.map(|p| p.as_mut_ptr().cast::<u8>());
    for v in 0..vecs {
        let src_off = v.saturating_mul(64);
        let dst_off = v.saturating_mul(8);
        // SAFETY: `vecs` guarantees 64 readable bytes and 8 writable bytes per plane.
        unsafe {
            let sp = src.as_ptr().add(src_off);
            let s0 = _mm_shuffle_epi8(_mm_loadu_si128(sp.cast::<__m128i>()), mask8);
            let s1 = _mm_shuffle_epi8(_mm_loadu_si128(sp.add(16).cast::<__m128i>()), mask8);
            let s2 = _mm_shuffle_epi8(_mm_loadu_si128(sp.add(32).cast::<__m128i>()), mask8);
            let s3 = _mm_shuffle_epi8(_mm_loadu_si128(sp.add(48).cast::<__m128i>()), mask8);
            let u0 = _mm_unpacklo_epi16(s0, s1);
            let u1 = _mm_unpackhi_epi16(s0, s1);
            let u2 = _mm_unpacklo_epi16(s2, s3);
            let u3 = _mm_unpackhi_epi16(s2, s3);
            let pairs = [
                (_mm_unpacklo_epi32(u0, u2), p0, p1),
                (_mm_unpackhi_epi32(u0, u2), p2, p3),
                (_mm_unpacklo_epi32(u1, u3), p4, p5),
                (_mm_unpackhi_epi32(u1, u3), p6, p7),
            ];
            for (w, out_a, out_b) in pairs {
                _mm_storel_epi64(out_a.add(dst_off).cast::<__m128i>(), w);
                _mm_storel_epi64(
                    out_b.add(dst_off).cast::<__m128i>(),
                    _mm_unpackhi_epi64(w, w),
                );
            }
        }
    }
    dst_need
}

#[cfg(target_arch = "aarch64")]
fn unshuffle_2_neon(p0: &[u8], p1: &[u8], dst: &mut [MaybeUninit<u8>], n: usize) -> usize {
    use std::arch::aarch64::{vld1q_u8, vst1q_u8, vzip1q_u8, vzip2q_u8};

    let vecs = n / 16;
    let src_need = vecs.saturating_mul(16);
    if p0.len() < src_need || p1.len() < src_need || dst.len() < vecs.saturating_mul(32) {
        return 0;
    }
    let dst_base = dst.as_mut_ptr().cast::<u8>();
    for v in 0..vecs {
        let src_off = v.saturating_mul(16);
        let dst_off = v.saturating_mul(32);
        // SAFETY: `vecs` guarantees 16 readable bytes per plane and 32 writable bytes.
        unsafe {
            let a = vld1q_u8(p0.as_ptr().add(src_off));
            let b = vld1q_u8(p1.as_ptr().add(src_off));
            let out_ptr = dst_base.add(dst_off);
            vst1q_u8(out_ptr, vzip1q_u8(a, b));
            vst1q_u8(out_ptr.add(16), vzip2q_u8(a, b));
        }
    }
    src_need
}

#[cfg(target_arch = "aarch64")]
fn unshuffle_4_neon(planes: [&[u8]; 4], dst: &mut [MaybeUninit<u8>], n: usize) -> usize {
    use std::arch::aarch64::{
        vld1q_u8, vreinterpretq_u16_u8, vreinterpretq_u8_u16, vst1q_u8, vzip1q_u16, vzip1q_u8,
        vzip2q_u16, vzip2q_u8,
    };

    let vecs = n / 16;
    let src_need = vecs.saturating_mul(16);
    if planes.iter().any(|p| p.len() < src_need) || dst.len() < vecs.saturating_mul(64) {
        return 0;
    }
    let [p0, p1, p2, p3] = planes;
    let dst_base = dst.as_mut_ptr().cast::<u8>();
    for v in 0..vecs {
        let src_off = v.saturating_mul(16);
        let dst_off = v.saturating_mul(64);
        // SAFETY: `vecs` guarantees 16 readable bytes per plane and 64 writable bytes.
        unsafe {
            let a = vld1q_u8(p0.as_ptr().add(src_off));
            let b = vld1q_u8(p1.as_ptr().add(src_off));
            let c = vld1q_u8(p2.as_ptr().add(src_off));
            let d = vld1q_u8(p3.as_ptr().add(src_off));
            let ab_lo = vreinterpretq_u16_u8(vzip1q_u8(a, b));
            let ab_hi = vreinterpretq_u16_u8(vzip2q_u8(a, b));
            let cd_lo = vreinterpretq_u16_u8(vzip1q_u8(c, d));
            let cd_hi = vreinterpretq_u16_u8(vzip2q_u8(c, d));
            let out_ptr = dst_base.add(dst_off);
            vst1q_u8(out_ptr, vreinterpretq_u8_u16(vzip1q_u16(ab_lo, cd_lo)));
            vst1q_u8(
                out_ptr.add(16),
                vreinterpretq_u8_u16(vzip2q_u16(ab_lo, cd_lo)),
            );
            vst1q_u8(
                out_ptr.add(32),
                vreinterpretq_u8_u16(vzip1q_u16(ab_hi, cd_hi)),
            );
            vst1q_u8(
                out_ptr.add(48),
                vreinterpretq_u8_u16(vzip2q_u16(ab_hi, cd_hi)),
            );
        }
    }
    src_need
}

#[cfg(target_arch = "aarch64")]
fn unshuffle_8_neon(planes: [&[u8]; 8], dst: &mut [MaybeUninit<u8>], n: usize) -> usize {
    use std::arch::aarch64::{
        vld1q_u8, vreinterpretq_u16_u8, vreinterpretq_u32_u16, vreinterpretq_u8_u32, vst1q_u8,
        vzip1q_u16, vzip1q_u32, vzip1q_u8, vzip2q_u16, vzip2q_u32, vzip2q_u8,
    };

    let vecs = n / 16;
    let src_need = vecs.saturating_mul(16);
    if planes.iter().any(|p| p.len() < src_need) || dst.len() < vecs.saturating_mul(128) {
        return 0;
    }
    let [p0, p1, p2, p3, p4, p5, p6, p7] = planes;
    let dst_base = dst.as_mut_ptr().cast::<u8>();
    for v in 0..vecs {
        let src_off = v.saturating_mul(16);
        let dst_off = v.saturating_mul(128);
        // SAFETY: `vecs` guarantees 16 readable bytes per plane and 128 writable bytes.
        unsafe {
            let b0 = vld1q_u8(p0.as_ptr().add(src_off));
            let b1 = vld1q_u8(p1.as_ptr().add(src_off));
            let b2 = vld1q_u8(p2.as_ptr().add(src_off));
            let b3 = vld1q_u8(p3.as_ptr().add(src_off));
            let b4 = vld1q_u8(p4.as_ptr().add(src_off));
            let b5 = vld1q_u8(p5.as_ptr().add(src_off));
            let b6 = vld1q_u8(p6.as_ptr().add(src_off));
            let b7 = vld1q_u8(p7.as_ptr().add(src_off));

            let t0 = vreinterpretq_u16_u8(vzip1q_u8(b0, b1));
            let t1 = vreinterpretq_u16_u8(vzip2q_u8(b0, b1));
            let t2 = vreinterpretq_u16_u8(vzip1q_u8(b2, b3));
            let t3 = vreinterpretq_u16_u8(vzip2q_u8(b2, b3));
            let t4 = vreinterpretq_u16_u8(vzip1q_u8(b4, b5));
            let t5 = vreinterpretq_u16_u8(vzip2q_u8(b4, b5));
            let t6 = vreinterpretq_u16_u8(vzip1q_u8(b6, b7));
            let t7 = vreinterpretq_u16_u8(vzip2q_u8(b6, b7));

            let q0 = vreinterpretq_u32_u16(vzip1q_u16(t0, t2));
            let q1 = vreinterpretq_u32_u16(vzip2q_u16(t0, t2));
            let q2 = vreinterpretq_u32_u16(vzip1q_u16(t1, t3));
            let q3 = vreinterpretq_u32_u16(vzip2q_u16(t1, t3));
            let q4 = vreinterpretq_u32_u16(vzip1q_u16(t4, t6));
            let q5 = vreinterpretq_u32_u16(vzip2q_u16(t4, t6));
            let q6 = vreinterpretq_u32_u16(vzip1q_u16(t5, t7));
            let q7 = vreinterpretq_u32_u16(vzip2q_u16(t5, t7));

            let out_ptr = dst_base.add(dst_off);
            for (k, (lo, hi)) in [(q0, q4), (q1, q5), (q2, q6), (q3, q7)]
                .into_iter()
                .enumerate()
            {
                let off = k.saturating_mul(32);
                vst1q_u8(out_ptr.add(off), vreinterpretq_u8_u32(vzip1q_u32(lo, hi)));
                vst1q_u8(
                    out_ptr.add(off.saturating_add(16)),
                    vreinterpretq_u8_u32(vzip2q_u32(lo, hi)),
                );
            }
        }
    }
    src_need
}

#[cfg(target_arch = "aarch64")]
fn shuffle_2_neon(
    src: &[u8],
    p0: &mut [MaybeUninit<u8>],
    p1: &mut [MaybeUninit<u8>],
    n: usize,
) -> usize {
    use std::arch::aarch64::{vld2q_u8, vst1q_u8};

    let vecs = n / 16;
    let dst_need = vecs.saturating_mul(16);
    if src.len() < vecs.saturating_mul(32) || p0.len() < dst_need || p1.len() < dst_need {
        return 0;
    }
    let (p0_ptr, p1_ptr) = (p0.as_mut_ptr().cast::<u8>(), p1.as_mut_ptr().cast::<u8>());
    for v in 0..vecs {
        let src_off = v.saturating_mul(32);
        let dst_off = v.saturating_mul(16);
        // SAFETY: `vecs` guarantees 32 readable bytes and 16 writable bytes per plane.
        unsafe {
            let pair = vld2q_u8(src.as_ptr().add(src_off));
            vst1q_u8(p0_ptr.add(dst_off), pair.0);
            vst1q_u8(p1_ptr.add(dst_off), pair.1);
        }
    }
    dst_need
}

#[cfg(target_arch = "aarch64")]
fn shuffle_4_neon(src: &[u8], planes: [&mut [MaybeUninit<u8>]; 4], n: usize) -> usize {
    use std::arch::aarch64::{vld4q_u8, vst1q_u8};

    let vecs = n / 16;
    let dst_need = vecs.saturating_mul(16);
    if src.len() < vecs.saturating_mul(64) || planes.iter().any(|p| p.len() < dst_need) {
        return 0;
    }
    let [p0, p1, p2, p3] = planes.map(|p| p.as_mut_ptr().cast::<u8>());
    for v in 0..vecs {
        let src_off = v.saturating_mul(64);
        let dst_off = v.saturating_mul(16);
        // SAFETY: `vecs` guarantees 64 readable bytes and 16 writable bytes per plane.
        unsafe {
            let quad = vld4q_u8(src.as_ptr().add(src_off));
            vst1q_u8(p0.add(dst_off), quad.0);
            vst1q_u8(p1.add(dst_off), quad.1);
            vst1q_u8(p2.add(dst_off), quad.2);
            vst1q_u8(p3.add(dst_off), quad.3);
        }
    }
    dst_need
}

#[cfg(target_arch = "aarch64")]
fn shuffle_8_neon(src: &[u8], planes: [&mut [MaybeUninit<u8>]; 8], n: usize) -> usize {
    use std::arch::aarch64::{vld4q_u8, vst1q_u8, vuzp1q_u8, vuzp2q_u8};

    let vecs = n / 16;
    let dst_need = vecs.saturating_mul(16);
    if src.len() < vecs.saturating_mul(128) || planes.iter().any(|p| p.len() < dst_need) {
        return 0;
    }
    let [p0, p1, p2, p3, p4, p5, p6, p7] = planes.map(|p| p.as_mut_ptr().cast::<u8>());
    for v in 0..vecs {
        let src_off = v.saturating_mul(128);
        let dst_off = v.saturating_mul(16);
        // SAFETY: `vecs` guarantees 128 readable bytes and 16 writable bytes per plane.
        unsafe {
            let q0 = vld4q_u8(src.as_ptr().add(src_off));
            let q1 = vld4q_u8(src.as_ptr().add(src_off.saturating_add(64)));
            vst1q_u8(p0.add(dst_off), vuzp1q_u8(q0.0, q1.0));
            vst1q_u8(p4.add(dst_off), vuzp2q_u8(q0.0, q1.0));
            vst1q_u8(p1.add(dst_off), vuzp1q_u8(q0.1, q1.1));
            vst1q_u8(p5.add(dst_off), vuzp2q_u8(q0.1, q1.1));
            vst1q_u8(p2.add(dst_off), vuzp1q_u8(q0.2, q1.2));
            vst1q_u8(p6.add(dst_off), vuzp2q_u8(q0.2, q1.2));
            vst1q_u8(p3.add(dst_off), vuzp1q_u8(q0.3, q1.3));
            vst1q_u8(p7.add(dst_off), vuzp2q_u8(q0.3, q1.3));
        }
    }
    dst_need
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ref_shuffle(data: &[u8], width: usize) -> Vec<u8> {
        if width <= 1 || data.is_empty() {
            return data.to_vec();
        }
        let n = data.len() / width;
        let mut out = data.to_vec();
        for b in 0..width {
            for e in 0..n {
                out[b * n + e] = data[e * width + b];
            }
        }
        out
    }

    #[cfg(target_arch = "x86_64")]
    fn collect_uninit(buf: &[MaybeUninit<u8>]) -> Vec<u8> {
        // SAFETY: callers only invoke this after SIMD kernels wrote all slots.
        buf.iter().map(|b| unsafe { b.assume_init() }).collect()
    }

    #[test]
    fn exhaustive_shuffle_unshuffle_swap_and_unaligned() {
        let mut shuffled = Vec::new();
        let mut restored = Vec::new();
        let mut swapped = Vec::new();
        for width in [1usize, 2, 3, 4, 5, 8, 12] {
            for len in 0..=1024 {
                let backing: Vec<u8> = (0..len + 5)
                    .map(|i: usize| (i.wrapping_mul(37).wrapping_add(13)) as u8)
                    .collect();
                let src = &backing[3..3 + len];
                let expected_shuffled = ref_shuffle(src, width);
                shuffle_into(src, width, &mut shuffled);
                assert_eq!(shuffled, expected_shuffled, "shuffle w={width} len={len}");

                unshuffle_into(&shuffled, width, &mut restored);
                assert_eq!(restored, src, "unshuffle w={width} len={len}");

                unshuffle_and_swap_into(&shuffled, width, &mut swapped);
                let mut expected_swapped = src.to_vec();
                if width > 1 {
                    let complete = (len / width) * width;
                    for chunk in expected_swapped[..complete].chunks_exact_mut(width) {
                        chunk.reverse();
                    }
                }
                assert_eq!(swapped, expected_swapped, "swap w={width} len={len}");
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_shuffle_kernels_match_reference() {
        let n = 64usize;
        let src: Vec<u8> = (0..n * 8)
            .map(|i: usize| (i.wrapping_mul(29) + 3) as u8)
            .collect();
        for width in [2usize, 4, 8] {
            let s = &src[..n * width];
            let expected = ref_shuffle(s, width);
            let mut buf = vec![MaybeUninit::new(0u8); s.len()];
            match width {
                2 => {
                    let [p0, p1] = split_planes_mut::<2>(&mut buf, n).unwrap();
                    assert_eq!(shuffle_2_sse2(s, p0, p1, n), n);
                    assert_eq!(collect_uninit(&buf), expected);
                    if std::arch::is_x86_feature_detected!("avx2") {
                        buf.fill(MaybeUninit::new(0));
                        let [p0, p1] = split_planes_mut::<2>(&mut buf, n).unwrap();
                        // SAFETY: AVX2 checked above.
                        assert_eq!(unsafe { shuffle_2_avx2(s, p0, p1, n) }, n);
                        assert_eq!(collect_uninit(&buf), expected);
                    }
                }
                4 => {
                    if std::arch::is_x86_feature_detected!("ssse3") {
                        let tp = split_planes_mut::<4>(&mut buf, n).unwrap();
                        // SAFETY: SSSE3 checked above.
                        assert_eq!(unsafe { shuffle_4_ssse3(s, tp, n) }, n);
                        assert_eq!(collect_uninit(&buf), expected);
                    }
                    if std::arch::is_x86_feature_detected!("avx2") {
                        buf.fill(MaybeUninit::new(0));
                        let tp = split_planes_mut::<4>(&mut buf, n).unwrap();
                        // SAFETY: AVX2 checked above.
                        assert_eq!(unsafe { shuffle_4_avx2(s, tp, n) }, n);
                        assert_eq!(collect_uninit(&buf), expected);
                    }
                }
                _ => {
                    if std::arch::is_x86_feature_detected!("ssse3") {
                        let tp = split_planes_mut::<8>(&mut buf, n).unwrap();
                        // SAFETY: SSSE3 checked above.
                        assert_eq!(unsafe { shuffle_8_ssse3(s, tp, n) }, n);
                        assert_eq!(collect_uninit(&buf), expected);
                    }
                    if std::arch::is_x86_feature_detected!("avx2") {
                        buf.fill(MaybeUninit::new(0));
                        let tp = split_planes_mut::<8>(&mut buf, n).unwrap();
                        // SAFETY: AVX2 checked above.
                        assert_eq!(unsafe { shuffle_8_avx2(s, tp, n) }, n);
                        assert_eq!(collect_uninit(&buf), expected);
                    }
                }
            }
            // Verify unshuffle SIMD kernels directly as well.
            let mut out = vec![MaybeUninit::new(0u8); s.len()];
            match width {
                2 => {
                    let [p0, p1] = split_planes::<2>(&expected, n, false).unwrap();
                    assert_eq!(unshuffle_2_sse2(p0, p1, &mut out, n), n);
                    assert_eq!(collect_uninit(&out), s);
                    if std::arch::is_x86_feature_detected!("avx2") {
                        out.fill(MaybeUninit::new(0));
                        // SAFETY: AVX2 checked above.
                        assert_eq!(unsafe { unshuffle_2_avx2(p0, p1, &mut out, n) }, n);
                        assert_eq!(collect_uninit(&out), s);
                    }
                }
                4 => {
                    let planes = split_planes::<4>(&expected, n, false).unwrap();
                    assert_eq!(unshuffle_4_sse2(planes, &mut out, n), n);
                    assert_eq!(collect_uninit(&out), s);
                    if std::arch::is_x86_feature_detected!("avx2") {
                        out.fill(MaybeUninit::new(0));
                        // SAFETY: AVX2 checked above.
                        assert_eq!(unsafe { unshuffle_4_avx2(planes, &mut out, n) }, n);
                        assert_eq!(collect_uninit(&out), s);
                    }
                }
                _ => {
                    let planes = split_planes::<8>(&expected, n, false).unwrap();
                    assert_eq!(unshuffle_8_sse2(planes, &mut out, n), n);
                    assert_eq!(collect_uninit(&out), s);
                    if std::arch::is_x86_feature_detected!("avx2") {
                        out.fill(MaybeUninit::new(0));
                        // SAFETY: AVX2 checked above.
                        assert_eq!(unsafe { unshuffle_8_avx2(planes, &mut out, n) }, n);
                        assert_eq!(collect_uninit(&out), s);
                    }
                }
            }
        }
    }
}
