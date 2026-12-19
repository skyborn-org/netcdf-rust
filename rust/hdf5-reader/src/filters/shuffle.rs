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
/// Unshuffle bytes — reverses the HDF5 shuffle filter.
///
/// The shuffle filter rearranges bytes so that byte 0 of all elements comes first,
/// then byte 1 of all elements, etc. This improves compression of numeric arrays
/// where adjacent elements often have similar high bytes.
///
/// On read, we need to unshuffle: given the shuffled bytes, reconstruct the
/// original element order.
pub fn unshuffle(data: &[u8], element_size: usize) -> Vec<u8> {
    let mut output = Vec::new();
    unshuffle_into(data, element_size, &mut output);
    output
}

/// Unshuffle bytes into a caller-provided reusable buffer without allocating
/// once `output` has sufficient capacity.
pub fn unshuffle_into(data: &[u8], element_size: usize, output: &mut Vec<u8>) {
    unshuffle_planes_into(data, element_size, false, output);
}

/// Unshuffle bytes and reverse byte order within each element in one pass.
///
/// Reversing plane order turns a big-endian-to-little-endian (or vice versa)
/// swap into zero extra instructions for 2-, 4-, and 8-byte elements.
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

    output.resize(data.len(), 0);
    let complete = n_elements.saturating_mul(element_size);

    match (
        element_size,
        output.get_mut(..complete),
        data.get(..complete),
    ) {
        (2, Some(dst), Some(src)) => unshuffle_2(src, dst, n_elements, swap),
        (4, Some(dst), Some(src)) => unshuffle_4(src, dst, n_elements, swap),
        (8, Some(dst), Some(src)) => unshuffle_8(src, dst, n_elements, swap),
        _ => unshuffle_generic(data, output, n_elements, element_size, swap),
    }

    // Copy any trailing bytes that don't form a complete element.
    if let (Some(dst), Some(src)) = (output.get_mut(complete..), data.get(complete..)) {
        dst.copy_from_slice(src);
    }
}

/// Split `src` into exactly 2 byte planes, optionally reversed for byte-swap.
fn planes_2(src: &[u8], n: usize, swap: bool) -> Option<(&[u8], &[u8])> {
    let (p0, p1) = src.split_at_checked(n)?;
    let p1 = p1.get(..n)?;
    Some(if swap { (p1, p0) } else { (p0, p1) })
}

/// Split `src` into exactly 4 byte planes, optionally reversed for byte-swap.
fn planes_4(src: &[u8], n: usize, swap: bool) -> Option<(&[u8], &[u8], &[u8], &[u8])> {
    let (p0, rest) = src.split_at_checked(n)?;
    let (p1, rest) = rest.split_at_checked(n)?;
    let (p2, rest) = rest.split_at_checked(n)?;
    let p3 = rest.get(..n)?;
    Some(if swap {
        (p3, p2, p1, p0)
    } else {
        (p0, p1, p2, p3)
    })
}

/// Split `src` into exactly 8 byte planes, optionally reversed for byte-swap.
fn planes_8(src: &[u8], n: usize, swap: bool) -> Option<[&[u8]; 8]> {
    let (p0, rest) = src.split_at_checked(n)?;
    let (p1, rest) = rest.split_at_checked(n)?;
    let (p2, rest) = rest.split_at_checked(n)?;
    let (p3, rest) = rest.split_at_checked(n)?;
    let (p4, rest) = rest.split_at_checked(n)?;
    let (p5, rest) = rest.split_at_checked(n)?;
    let (p6, rest) = rest.split_at_checked(n)?;
    let p7 = rest.get(..n)?;
    Some(if swap {
        [p7, p6, p5, p4, p3, p2, p1, p0]
    } else {
        [p0, p1, p2, p3, p4, p5, p6, p7]
    })
}

fn unshuffle_2(src: &[u8], dst: &mut [u8], n: usize, swap: bool) {
    let Some((p0, p1)) = planes_2(src, n, swap) else {
        return;
    };
    #[cfg(target_arch = "x86_64")]
    let done = unshuffle_2_sse2(p0, p1, dst, n);
    #[cfg(target_arch = "aarch64")]
    let done = unshuffle_2_neon(p0, p1, dst, n);
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let done = 0usize;

    let tail_dst = dst.get_mut(done.saturating_mul(2)..).unwrap_or(&mut []);
    let t0 = p0.get(done..).unwrap_or(&[]);
    let t1 = p1.get(done..).unwrap_or(&[]);
    for ((out, &b0), &b1) in tail_dst.chunks_exact_mut(2).zip(t0).zip(t1) {
        if let [o0, o1] = out {
            *o0 = b0;
            *o1 = b1;
        }
    }
}

fn unshuffle_4(src: &[u8], dst: &mut [u8], n: usize, swap: bool) {
    let Some((p0, p1, p2, p3)) = planes_4(src, n, swap) else {
        return;
    };
    #[cfg(target_arch = "x86_64")]
    let done = unshuffle_4_sse2(p0, p1, p2, p3, dst, n);
    #[cfg(target_arch = "aarch64")]
    let done = unshuffle_4_neon(p0, p1, p2, p3, dst, n);
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let done = 0usize;

    let tail_dst = dst.get_mut(done.saturating_mul(4)..).unwrap_or(&mut []);
    let t0 = p0.get(done..).unwrap_or(&[]);
    let t1 = p1.get(done..).unwrap_or(&[]);
    let t2 = p2.get(done..).unwrap_or(&[]);
    let t3 = p3.get(done..).unwrap_or(&[]);
    for ((((out, &b0), &b1), &b2), &b3) in
        tail_dst.chunks_exact_mut(4).zip(t0).zip(t1).zip(t2).zip(t3)
    {
        if let [o0, o1, o2, o3] = out {
            *o0 = b0;
            *o1 = b1;
            *o2 = b2;
            *o3 = b3;
        }
    }
}

fn unshuffle_8(src: &[u8], dst: &mut [u8], n: usize, swap: bool) {
    let Some(planes) = planes_8(src, n, swap) else {
        return;
    };
    #[cfg(target_arch = "x86_64")]
    let done = unshuffle_8_sse2(planes, dst, n);
    #[cfg(target_arch = "aarch64")]
    let done = unshuffle_8_neon(planes, dst, n);
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let done = 0usize;

    let [p0, p1, p2, p3, p4, p5, p6, p7] = planes;
    let tail_dst = dst.get_mut(done.saturating_mul(8)..).unwrap_or(&mut []);
    for (elem_idx, out) in tail_dst.chunks_exact_mut(8).enumerate() {
        let i = done.saturating_add(elem_idx);
        if let [o0, o1, o2, o3, o4, o5, o6, o7] = out {
            if let (
                Some(&b0),
                Some(&b1),
                Some(&b2),
                Some(&b3),
                Some(&b4),
                Some(&b5),
                Some(&b6),
                Some(&b7),
            ) = (
                p0.get(i),
                p1.get(i),
                p2.get(i),
                p3.get(i),
                p4.get(i),
                p5.get(i),
                p6.get(i),
                p7.get(i),
            ) {
                *o0 = b0;
                *o1 = b1;
                *o2 = b2;
                *o3 = b3;
                *o4 = b4;
                *o5 = b5;
                *o6 = b6;
                *o7 = b7;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn unshuffle_2_sse2(p0: &[u8], p1: &[u8], dst: &mut [u8], n: usize) -> usize {
    use std::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm_storeu_si128, _mm_unpackhi_epi8, _mm_unpacklo_epi8,
    };

    let vecs = n / 16;
    let dst_len = dst.len();
    if p0.len() < vecs.saturating_mul(16)
        || p1.len() < vecs.saturating_mul(16)
        || dst_len < vecs.saturating_mul(32)
    {
        return 0;
    }

    for v in 0..vecs {
        let src_off = v.saturating_mul(16);
        let dst_off = v.saturating_mul(32);
        // SAFETY: `vecs` bounds guarantee `src_off + 16 <= p0.len(), p1.len()`
        // and `dst_off + 32 <= dst.len()`. SSE2 is baseline on all x86_64 targets.
        unsafe {
            let a = _mm_loadu_si128(p0.as_ptr().add(src_off).cast::<__m128i>());
            let b = _mm_loadu_si128(p1.as_ptr().add(src_off).cast::<__m128i>());
            let lo = _mm_unpacklo_epi8(a, b);
            let hi = _mm_unpackhi_epi8(a, b);
            _mm_storeu_si128(dst.as_mut_ptr().add(dst_off).cast::<__m128i>(), lo);
            _mm_storeu_si128(
                dst.as_mut_ptr()
                    .add(dst_off.saturating_add(16))
                    .cast::<__m128i>(),
                hi,
            );
        }
    }
    vecs.saturating_mul(16)
}

#[cfg(target_arch = "x86_64")]
fn unshuffle_4_sse2(p0: &[u8], p1: &[u8], p2: &[u8], p3: &[u8], dst: &mut [u8], n: usize) -> usize {
    use std::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm_storeu_si128, _mm_unpackhi_epi16, _mm_unpackhi_epi8,
        _mm_unpacklo_epi16, _mm_unpacklo_epi8,
    };

    let vecs = n / 16;
    let src_need = vecs.saturating_mul(16);
    if p0.len() < src_need
        || p1.len() < src_need
        || p2.len() < src_need
        || p3.len() < src_need
        || dst.len() < vecs.saturating_mul(64)
    {
        return 0;
    }

    for v in 0..vecs {
        let src_off = v.saturating_mul(16);
        let dst_off = v.saturating_mul(64);
        // SAFETY: `vecs` bounds guarantee 16 readable bytes per plane and 64
        // writable bytes in `dst`. SSE2 is baseline on all x86_64 targets.
        unsafe {
            let a = _mm_loadu_si128(p0.as_ptr().add(src_off).cast::<__m128i>());
            let b = _mm_loadu_si128(p1.as_ptr().add(src_off).cast::<__m128i>());
            let c = _mm_loadu_si128(p2.as_ptr().add(src_off).cast::<__m128i>());
            let d = _mm_loadu_si128(p3.as_ptr().add(src_off).cast::<__m128i>());
            let ab_lo = _mm_unpacklo_epi8(a, b);
            let ab_hi = _mm_unpackhi_epi8(a, b);
            let cd_lo = _mm_unpacklo_epi8(c, d);
            let cd_hi = _mm_unpackhi_epi8(c, d);
            let out_ptr = dst.as_mut_ptr().add(dst_off);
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
fn unshuffle_8_sse2(planes: [&[u8]; 8], dst: &mut [u8], n: usize) -> usize {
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

    for v in 0..vecs {
        let src_off = v.saturating_mul(16);
        let dst_off = v.saturating_mul(128);
        // SAFETY: `vecs` bounds guarantee 16 readable bytes per plane and 128
        // writable bytes in `dst`. SSE2 is baseline on all x86_64 targets.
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

            let out_ptr = dst.as_mut_ptr().add(dst_off);
            _mm_storeu_si128(out_ptr.cast::<__m128i>(), _mm_unpacklo_epi32(q0, q4));
            _mm_storeu_si128(
                out_ptr.add(16).cast::<__m128i>(),
                _mm_unpackhi_epi32(q0, q4),
            );
            _mm_storeu_si128(
                out_ptr.add(32).cast::<__m128i>(),
                _mm_unpacklo_epi32(q1, q5),
            );
            _mm_storeu_si128(
                out_ptr.add(48).cast::<__m128i>(),
                _mm_unpackhi_epi32(q1, q5),
            );
            _mm_storeu_si128(
                out_ptr.add(64).cast::<__m128i>(),
                _mm_unpacklo_epi32(q2, q6),
            );
            _mm_storeu_si128(
                out_ptr.add(80).cast::<__m128i>(),
                _mm_unpackhi_epi32(q2, q6),
            );
            _mm_storeu_si128(
                out_ptr.add(96).cast::<__m128i>(),
                _mm_unpacklo_epi32(q3, q7),
            );
            _mm_storeu_si128(
                out_ptr.add(112).cast::<__m128i>(),
                _mm_unpackhi_epi32(q3, q7),
            );
        }
    }
    src_need
}

#[cfg(target_arch = "aarch64")]
fn unshuffle_2_neon(p0: &[u8], p1: &[u8], dst: &mut [u8], n: usize) -> usize {
    use std::arch::aarch64::{vld1q_u8, vst1q_u8, vzip1q_u8, vzip2q_u8};

    let vecs = n / 16;
    let src_need = vecs.saturating_mul(16);
    if p0.len() < src_need || p1.len() < src_need || dst.len() < vecs.saturating_mul(32) {
        return 0;
    }

    for v in 0..vecs {
        let src_off = v.saturating_mul(16);
        let dst_off = v.saturating_mul(32);
        // SAFETY: `vecs` bounds guarantee 16 readable bytes per plane and 32
        // writable bytes in `dst`. NEON is mandatory on aarch64.
        unsafe {
            let a = vld1q_u8(p0.as_ptr().add(src_off));
            let b = vld1q_u8(p1.as_ptr().add(src_off));
            vst1q_u8(dst.as_mut_ptr().add(dst_off), vzip1q_u8(a, b));
            vst1q_u8(
                dst.as_mut_ptr().add(dst_off.saturating_add(16)),
                vzip2q_u8(a, b),
            );
        }
    }
    src_need
}

#[cfg(target_arch = "aarch64")]
fn unshuffle_4_neon(p0: &[u8], p1: &[u8], p2: &[u8], p3: &[u8], dst: &mut [u8], n: usize) -> usize {
    use std::arch::aarch64::{
        vld1q_u8, vreinterpretq_u16_u8, vreinterpretq_u8_u16, vst1q_u8, vzip1q_u16, vzip1q_u8,
        vzip2q_u16, vzip2q_u8,
    };

    let vecs = n / 16;
    let src_need = vecs.saturating_mul(16);
    if p0.len() < src_need
        || p1.len() < src_need
        || p2.len() < src_need
        || p3.len() < src_need
        || dst.len() < vecs.saturating_mul(64)
    {
        return 0;
    }

    for v in 0..vecs {
        let src_off = v.saturating_mul(16);
        let dst_off = v.saturating_mul(64);
        // SAFETY: `vecs` bounds guarantee 16 readable bytes per plane and 64
        // writable bytes in `dst`. NEON is mandatory on aarch64.
        unsafe {
            let a = vld1q_u8(p0.as_ptr().add(src_off));
            let b = vld1q_u8(p1.as_ptr().add(src_off));
            let c = vld1q_u8(p2.as_ptr().add(src_off));
            let d = vld1q_u8(p3.as_ptr().add(src_off));
            let ab_lo = vreinterpretq_u16_u8(vzip1q_u8(a, b));
            let ab_hi = vreinterpretq_u16_u8(vzip2q_u8(a, b));
            let cd_lo = vreinterpretq_u16_u8(vzip1q_u8(c, d));
            let cd_hi = vreinterpretq_u16_u8(vzip2q_u8(c, d));
            let out_ptr = dst.as_mut_ptr().add(dst_off);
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
fn unshuffle_8_neon(planes: [&[u8]; 8], dst: &mut [u8], n: usize) -> usize {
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

    for v in 0..vecs {
        let src_off = v.saturating_mul(16);
        let dst_off = v.saturating_mul(128);
        // SAFETY: `vecs` bounds guarantee 16 readable bytes per plane and 128
        // writable bytes in `dst`. NEON is mandatory on aarch64.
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

            let out_ptr = dst.as_mut_ptr().add(dst_off);
            vst1q_u8(out_ptr, vreinterpretq_u8_u32(vzip1q_u32(q0, q4)));
            vst1q_u8(out_ptr.add(16), vreinterpretq_u8_u32(vzip2q_u32(q0, q4)));
            vst1q_u8(out_ptr.add(32), vreinterpretq_u8_u32(vzip1q_u32(q1, q5)));
            vst1q_u8(out_ptr.add(48), vreinterpretq_u8_u32(vzip2q_u32(q1, q5)));
            vst1q_u8(out_ptr.add(64), vreinterpretq_u8_u32(vzip1q_u32(q2, q6)));
            vst1q_u8(out_ptr.add(80), vreinterpretq_u8_u32(vzip2q_u32(q2, q6)));
            vst1q_u8(out_ptr.add(96), vreinterpretq_u8_u32(vzip1q_u32(q3, q7)));
            vst1q_u8(out_ptr.add(112), vreinterpretq_u8_u32(vzip2q_u32(q3, q7)));
        }
    }
    src_need
}

fn unshuffle_generic(
    data: &[u8],
    output: &mut [u8],
    n_elements: usize,
    element_size: usize,
    swap: bool,
) {
    // Each plane holds one byte position of every element; `n_elements > 0`, so the planes
    // are exactly the first `element_size` chunks.
    for (byte_idx, plane) in data.chunks_exact(n_elements).enumerate().take(element_size) {
        let dst_idx = if swap {
            element_size.saturating_sub(1).saturating_sub(byte_idx)
        } else {
            byte_idx
        };
        for (element, &value) in output.chunks_exact_mut(element_size).zip(plane) {
            if let Some(slot) = element.get_mut(dst_idx) {
                *slot = value;
            }
        }
    }
}

/// Shuffle bytes — for testing purposes.
#[cfg(test)]
fn shuffle(data: &[u8], element_size: usize) -> Vec<u8> {
    if element_size <= 1 || data.is_empty() {
        return data.to_vec();
    }

    let n_elements = data.len() / element_size;
    let mut output = vec![0u8; data.len()];

    for byte_idx in 0..element_size {
        let dst_start = byte_idx * n_elements;
        for elem in 0..n_elements {
            output[dst_start + elem] = data[elem * element_size + byte_idx];
        }
    }

    let complete = n_elements * element_size;
    if complete < data.len() {
        output[complete..].copy_from_slice(&data[complete..]);
    }

    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_4byte() {
        let original: Vec<u8> = vec![
            0x01, 0x02, 0x03, 0x04, // element 0
            0x05, 0x06, 0x07, 0x08, // element 1
            0x09, 0x0A, 0x0B, 0x0C, // element 2
        ];
        let shuffled = shuffle(&original, 4);
        assert_eq!(
            shuffled,
            vec![0x01, 0x05, 0x09, 0x02, 0x06, 0x0A, 0x03, 0x07, 0x0B, 0x04, 0x08, 0x0C]
        );

        let unshuffled = unshuffle(&shuffled, 4);
        assert_eq!(unshuffled, original);
    }

    #[test]
    fn simd_and_tail_roundtrip_for_2_4_8_and_odd_sizes() {
        let mut scratch = Vec::new();
        for elem_size in [2usize, 3, 4, 8] {
            for count in [0usize, 1, 15, 16, 17, 37] {
                let mut original: Vec<u8> = (0..(count * elem_size))
                    .map(|i| (i.wrapping_mul(37).wrapping_add(13)) as u8)
                    .collect();
                // Add trailing bytes that do not form a complete element.
                if elem_size > 1 && count > 0 {
                    original.extend_from_slice(&[0xEE, 0xDD][..1.min(elem_size - 1)]);
                }
                let shuffled = shuffle(&original, elem_size);
                unshuffle_into(&shuffled, elem_size, &mut scratch);
                assert_eq!(scratch, original, "elem_size={elem_size}, count={count}");

                unshuffle_and_swap_into(&shuffled, elem_size, &mut scratch);
                let mut expected_swapped = original.clone();
                for chunk in expected_swapped.chunks_exact_mut(elem_size) {
                    chunk.reverse();
                }
                assert_eq!(
                    scratch, expected_swapped,
                    "swap elem_size={elem_size}, count={count}"
                );
            }
        }
    }

    #[test]
    fn single_element() {
        let data = vec![0x01, 0x02, 0x03, 0x04];
        let result = unshuffle(&data, 4);
        assert_eq!(result, data);
    }

    #[test]
    fn element_size_1() {
        let data = vec![0x01, 0x02, 0x03];
        let result = unshuffle(&data, 1);
        assert_eq!(result, data);
    }
}
