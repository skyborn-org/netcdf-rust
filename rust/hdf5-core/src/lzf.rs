#![forbid(unsafe_code)]

//! Pure-Rust HDF5 LZF filter (`FILTER_LZF`, ID 32000) decoder and encoder.
//!
//! Compatible with `h5py`'s `H5Z-lzf` filter (`liblzf` stream format without
//! framing headers, with optional `cd_values = [filter_ver, lzf_ver, chunk_bytes]`).

use crate::codec::{CodecError, CodecResult};

/// Filter revision stored in `cd_values[0]` by `h5py`'s `lzf_set_local`.
pub const H5PY_FILTER_LZF_VERSION: u32 = 4;
/// Underlying `liblzf` API version stored in `cd_values[1]` by `h5py`.
pub const LZF_VERSION: u32 = 0x0105;

const MAX_LITERAL_RUN: usize = 32;
const MAX_MATCH_OFFSET: usize = 8192;
const MAX_MATCH_LEN: usize = 264;
const HASH_LOG: usize = 14;
const HASH_SIZE: usize = 1 << HASH_LOG;
/// Maximum expansion of a 3-byte LZF back-reference is 264 / 3 = 88x; cap hints at 128x.
const LZF_MAX_EXPANSION: usize = 128;

/// Normalize and validate `FILTER_LZF` `cd_values` for HDF5 chunk writing.
///
/// Mirrors `h5py`'s `lzf_set_local`: ensures at least 3 slots, populates
/// default version fields `[4, 0x0105]` when zero/absent, sets `cd_values[2]`
/// to the 32-bit uncompressed chunk byte size when absent/zero (or `0` if the
/// chunk exceeds `u32::MAX`), and preserves any trailing slots beyond index 2.
pub fn normalize_cd_values(client_data: &[u32], chunk_bytes: u64) -> CodecResult<Vec<u32>> {
    let mut cd = if client_data.len() < 3 {
        let mut padded = Vec::with_capacity(3);
        padded.extend_from_slice(client_data);
        padded.resize(3, 0);
        padded
    } else {
        client_data.to_vec()
    };

    if cd[0] == 0 {
        cd[0] = H5PY_FILTER_LZF_VERSION;
    }
    if cd[1] == 0 {
        cd[1] = LZF_VERSION;
    }

    let chunk_u32 = u32::try_from(chunk_bytes).unwrap_or(0);
    if cd[2] == 0 {
        cd[2] = chunk_u32;
    } else if chunk_bytes != 0 && u64::from(cd[2]) != chunk_bytes {
        return Err(CodecError::Invalid(format!(
            "LZF cd_values[2] ({}) does not match chunk byte size ({chunk_bytes})",
            cd[2]
        )));
    }
    Ok(cd)
}

/// Decompress a raw `liblzf` stream enforcing `max_output_len`.
pub fn decompress(data: &[u8], max_output_len: usize) -> CodecResult<Vec<u8>> {
    let mut out = Vec::new();
    decompress_into(data, 0, max_output_len, &mut out)?;
    Ok(out)
}

/// Decompress an HDF5 `FILTER_LZF` chunk using optional `cd_values[2]` as a
/// bounded capacity hint while strictly enforcing `max_output_len`.
pub fn decompress_filter(
    data: &[u8],
    client_data: &[u32],
    max_output_len: usize,
) -> CodecResult<Vec<u8>> {
    let hint = client_data
        .get(2)
        .copied()
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(0);
    let mut out = Vec::new();
    decompress_into(data, hint, max_output_len, &mut out)?;
    Ok(out)
}

/// Decompress a raw `liblzf` stream into `output`, clearing any prior contents.
pub fn decompress_into(
    data: &[u8],
    hint_len: usize,
    max_output_len: usize,
    output: &mut Vec<u8>,
) -> CodecResult<()> {
    if data.is_empty() {
        return Err(CodecError::Invalid("LZF: empty compressed stream".into()));
    }

    output.clear();
    let cap_bound = data.len().saturating_mul(LZF_MAX_EXPANSION);
    let initial_cap = if hint_len > 0 {
        hint_len.min(max_output_len).min(cap_bound)
    } else {
        data.len().min(max_output_len)
    };
    if initial_cap > output.capacity() {
        output
            .try_reserve_exact(initial_cap - output.len())
            .map_err(|_| {
                CodecError::Invalid(format!("LZF: cannot reserve {initial_cap} output bytes"))
            })?;
    }

    let mut ip = 0usize;
    while ip < data.len() {
        let ctrl = data[ip];
        ip += 1;

        if ctrl < 32 {
            let lit_len = usize::from(ctrl) + 1;
            let in_end = ip
                .checked_add(lit_len)
                .ok_or_else(|| CodecError::Invalid("LZF: literal offset overflow".into()))?;
            let literals = data
                .get(ip..in_end)
                .ok_or_else(|| CodecError::Invalid("LZF: truncated literal run".into()))?;
            let out_end = output
                .len()
                .checked_add(lit_len)
                .ok_or_else(|| CodecError::Invalid("LZF: output size overflow".into()))?;
            if out_end > max_output_len {
                return Err(CodecError::Invalid(format!(
                    "LZF: decoded output exceeds limit {max_output_len}"
                )));
            }
            output.extend_from_slice(literals);
            ip = in_end;
        } else {
            let mut len_code = usize::from(ctrl >> 5);
            let dist_hi = usize::from(ctrl & 0x1f) << 8;
            if len_code == 7 {
                let extra = *data.get(ip).ok_or_else(|| {
                    CodecError::Invalid("LZF: truncated extended match length".into())
                })?;
                ip += 1;
                len_code += usize::from(extra);
            }
            let dist_lo = *data
                .get(ip)
                .ok_or_else(|| CodecError::Invalid("LZF: truncated match offset".into()))?;
            ip += 1;

            let dist = dist_hi + usize::from(dist_lo) + 1;
            let match_len = len_code + 2;

            if dist > output.len() {
                return Err(CodecError::Invalid(format!(
                    "LZF: back-reference distance {dist} exceeds output length {}",
                    output.len()
                )));
            }
            let out_end = output
                .len()
                .checked_add(match_len)
                .ok_or_else(|| CodecError::Invalid("LZF: output size overflow".into()))?;
            if out_end > max_output_len {
                return Err(CodecError::Invalid(format!(
                    "LZF: decoded output exceeds limit {max_output_len}"
                )));
            }

            let start = output.len() - dist;
            if dist >= match_len {
                output.extend_from_within(start..start + match_len);
            } else {
                for idx in 0..match_len {
                    let byte = output[start + idx];
                    output.push(byte);
                }
            }
        }
    }
    Ok(())
}

#[inline]
fn hash_idx(hval: u32) -> usize {
    let folded = (hval ^ (hval << 5)) >> (24 - HASH_LOG);
    (folded.wrapping_sub(hval.wrapping_mul(5)) as usize) & (HASH_SIZE - 1)
}

fn flush_literals(src: &[u8], out: &mut Vec<u8>) {
    for chunk in src.chunks(MAX_LITERAL_RUN) {
        out.push((chunk.len() - 1) as u8);
        out.extend_from_slice(chunk);
    }
}

/// Compress `input` into a `liblzf`-compatible byte stream.
pub fn compress(input: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    compress_into(input, &mut out);
    out
}

/// Compress `input` into `out` as a `liblzf`-compatible byte stream, reusing `out`'s buffer.
pub fn compress_into(input: &[u8], out: &mut Vec<u8>) {
    out.clear();
    if input.is_empty() {
        return;
    }
    out.reserve(input.len() + input.len() / MAX_LITERAL_RUN + 4);

    if input.len() < 4 {
        flush_literals(input, out);
        return;
    }

    // Store (position + 1) so 0 acts as an empty-slot sentinel without Option overhead.
    let mut htab = vec![0usize; HASH_SIZE];
    let mut ip = 0usize;
    let mut lit_start = 0usize;
    let in_end = input.len();
    let mut hval = (u32::from(input[0]) << 8) | u32::from(input[1]);

    while ip + 2 < in_end {
        hval = (hval << 8) | u32::from(input[ip + 2]);
        let idx = hash_idx(hval);
        let prev = htab[idx];
        htab[idx] = ip + 1;

        if let Some(ref_pos) = prev.checked_sub(1) {
            let off = ip - ref_pos - 1;
            if off < MAX_MATCH_OFFSET
                && ip + 4 < in_end
                && input[ref_pos..ref_pos + 3] == input[ip..ip + 3]
            {
                if ip > lit_start {
                    flush_literals(&input[lit_start..ip], out);
                }

                let max_len = MAX_MATCH_LEN.min(in_end - ip);
                let mut match_len = 3usize;
                while match_len < max_len && input[ref_pos + match_len] == input[ip + match_len] {
                    match_len += 1;
                }

                let len_code = match_len - 2;
                let off_hi = (off >> 8) as u8;
                let off_lo = (off & 0xff) as u8;
                if len_code < 7 {
                    out.push(((len_code as u8) << 5) | off_hi);
                } else {
                    out.push((7 << 5) | off_hi);
                    out.push((len_code - 7) as u8);
                }
                out.push(off_lo);

                ip += match_len;
                lit_start = ip;
                if ip + 2 >= in_end {
                    break;
                }
                hval = (u32::from(input[ip - 2]) << 8) | u32::from(input[ip - 1]);
                hval = (hval << 8) | u32::from(input[ip]);
                htab[hash_idx(hval)] = ip - 1;
                hval = (hval << 8) | u32::from(input[ip + 1]);
                htab[hash_idx(hval)] = ip;
                continue;
            }
        }
        ip += 1;
    }

    if lit_start < in_end {
        flush_literals(&input[lit_start..in_end], out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_varied_patterns_and_lengths() {
        for len in [
            1usize, 2, 3, 4, 5, 31, 32, 33, 64, 255, 264, 265, 4096, 20_000,
        ] {
            let repeated = vec![0x5Au8; len];
            let comp = compress(&repeated);
            let dec = decompress(&comp, len).unwrap();
            assert_eq!(dec, repeated, "repeated len={len}");

            let ramp: Vec<u8> = (0..len).map(|i| ((i * 7) ^ (i >> 3)) as u8).collect();
            let comp_r = compress(&ramp);
            let dec_r = decompress(&comp_r, len).unwrap();
            assert_eq!(dec_r, ramp, "ramp len={len}");
        }
    }

    #[test]
    fn decompress_enforces_output_limit_and_rejects_corrupt_streams() {
        let payload = vec![42u8; 512];
        let comp = compress(&payload);
        assert!(decompress(&comp, 511).is_err());
        assert_eq!(decompress(&comp, 512).unwrap(), payload);

        // Empty stream
        assert!(decompress(&[], 64).is_err());
        // Truncated literal run (declares 8 literals, 2 bytes remain)
        assert!(decompress(&[0x07, 1, 2], 64).is_err());
        // Out-of-bounds back-reference distance
        assert!(decompress(&[0x20, 0x00], 64).is_err());
        // Truncated extended match length
        assert!(decompress(&[0x00, 0xAA, 0xE0], 64).is_err());
        // Malicious cd_values[2] hint must not cause OOM when max_output_len is small
        assert!(decompress_filter(&comp, &[4, 261, u32::MAX], 511).is_err());
        assert_eq!(
            decompress_filter(&comp, &[4, 261, u32::MAX], 512).unwrap(),
            payload
        );
    }

    #[test]
    fn normalize_cd_values_mirrors_h5py_set_local() {
        assert_eq!(normalize_cd_values(&[], 1024).unwrap(), vec![4, 261, 1024]);
        assert_eq!(
            normalize_cd_values(&[0, 0, 0, 99], 256).unwrap(),
            vec![4, 261, 256, 99]
        );
        assert!(normalize_cd_values(&[4, 261, 128], 256).is_err());
    }
}
