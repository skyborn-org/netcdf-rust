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
use std::cell::RefCell;

use crate::error::{Error, Result};
use flate2::{Decompress, FlushDecompress, Status};

thread_local! {
    static INFLATE_STATE: RefCell<Decompress> = RefCell::new(Decompress::new(true));
}

/// Decompress DEFLATE/zlib-compressed data.
pub fn decompress(data: &[u8]) -> Result<Vec<u8>> {
    decompress_with_limit(data, crate::HDF5_MAX_CHUNK_BYTES.saturating_add(1))
}

/// Decompress DEFLATE/zlib-compressed data, reading at most `max_output_len`
/// bytes from the decoded stream.
pub fn decompress_with_limit(data: &[u8], max_output_len: usize) -> Result<Vec<u8>> {
    let mut output = Vec::new();
    decompress_into(data, max_output_len, &mut output)?;
    Ok(output)
}

/// Decompress DEFLATE/zlib-compressed data into a reusable buffer, reading at
/// most `max_output_len` bytes while reusing both the thread-local inflate state
/// and `output`'s allocation once warmed up.
pub fn decompress_into(data: &[u8], max_output_len: usize, output: &mut Vec<u8>) -> Result<()> {
    output.clear();
    if max_output_len == 0 {
        return Ok(());
    }

    // DEFLATE expands at most ~1032:1, so no valid stream needs more room than this; a corrupted
    // chunk shape can no longer ask for a multi-gigabyte buffer before a byte is decoded.
    let cap = max_output_len.min(data.len().saturating_mul(1032).saturating_add(64));
    if output.capacity() > max_output_len {
        // Strict bound: `decompress_vec` writes up to `output.capacity()`, so inflate
        // directly into a slice capped at `cap <= max_output_len` without reallocating.
        return decompress_into_bounded_slice(data, max_output_len, cap, output);
    }
    decompress_into_bounded(data, max_output_len, cap, output)
}

fn decompress_into_bounded_slice(
    data: &[u8],
    max_output_len: usize,
    cap: usize,
    output: &mut Vec<u8>,
) -> Result<()> {
    // `output.clear()` ran in `decompress_into`, and `output.capacity() > max_output_len >= cap`.
    INFLATE_STATE.with(|state| {
        let mut decoder = state.borrow_mut();
        decoder.reset(true);
        let mut remaining = data;
        let mut written = 0usize;
        loop {
            let Some(dst) = output.spare_capacity_mut().get_mut(written..cap) else {
                output.clear();
                return Err(Error::DecompressionError(
                    "DEFLATE decompression failed: output cursor out of bounds".into(),
                ));
            };
            let dst_len = dst.len();
            let before_in = decoder.total_in();
            let before_out = decoder.total_out();
            let status = match decoder.decompress_uninit(remaining, dst, FlushDecompress::Finish) {
                Ok(status) => status,
                Err(e) => {
                    output.clear();
                    return Err(Error::DecompressionError(format!(
                        "DEFLATE decompression failed: {e}"
                    )));
                }
            };
            let consumed = usize::try_from(decoder.total_in().saturating_sub(before_in))
                .unwrap_or(remaining.len());
            let produced =
                usize::try_from(decoder.total_out().saturating_sub(before_out)).unwrap_or(dst_len);
            written = written.saturating_add(produced).min(cap);
            if matches!(status, Status::StreamEnd) || written == max_output_len {
                // SAFETY: `decompress_uninit` initialized every byte in `0..written`
                // and `written <= cap <= output.capacity()`.
                unsafe { output.set_len(written) };
                return Ok(());
            }
            remaining = remaining.get(consumed..).unwrap_or(&[]);
            if consumed == 0 && produced == 0 {
                output.clear();
                return Err(Error::DecompressionError(
                    "DEFLATE decompression failed: stream did not finish".into(),
                ));
            }
        }
    })
}

fn decompress_into_bounded(
    data: &[u8],
    max_output_len: usize,
    cap: usize,
    output: &mut Vec<u8>,
) -> Result<()> {
    if output.capacity() < cap {
        // `try_reserve_exact` is relative to `output.len()` (which is 0 after `clear()`).
        output.try_reserve_exact(cap).map_err(|_| {
            Error::DecompressionError(format!("DEFLATE: cannot allocate {cap} output bytes"))
        })?;
    }

    INFLATE_STATE.with(|state| {
        let mut decoder = state.borrow_mut();
        decoder.reset(true);
        let mut remaining = data;
        loop {
            let before_in = decoder.total_in();
            let before_out = decoder.total_out();
            let status = decoder
                .decompress_vec(remaining, output, FlushDecompress::Finish)
                .map_err(|e| {
                    Error::DecompressionError(format!("DEFLATE decompression failed: {e}"))
                })?;
            if matches!(status, Status::StreamEnd) || output.len() == max_output_len {
                return Ok(());
            }
            let consumed = usize::try_from(decoder.total_in().saturating_sub(before_in))
                .unwrap_or(remaining.len());
            let produced = decoder.total_out().saturating_sub(before_out);
            remaining = remaining.get(consumed..).unwrap_or(&[]);
            if output.len() == output.capacity() && output.len() < cap {
                let target = output
                    .capacity()
                    .saturating_mul(2)
                    .min(cap)
                    .max(output.len().saturating_add(1));
                let extra = target.saturating_sub(output.len());
                output.try_reserve_exact(extra).map_err(|_| {
                    Error::DecompressionError(format!(
                        "DEFLATE: cannot allocate {target} output bytes"
                    ))
                })?;
                continue;
            }
            if consumed == 0 && produced == 0 {
                return Err(Error::DecompressionError(
                    "DEFLATE decompression failed: stream did not finish".into(),
                ));
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::write::ZlibEncoder;
    use flate2::Compression;
    use std::io::Write;

    /// A corrupted chunk shape gives an absurd output limit: the stream still decodes,
    /// without reserving the limit up front (it used to abort on allocation failure).
    #[test]
    fn absurd_output_limit_does_not_preallocate() {
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(&[7u8; 300]).unwrap();
        let compressed = encoder.finish().unwrap();
        let out = decompress_with_limit(&compressed, usize::MAX / 2).unwrap();
        assert_eq!(out, vec![7u8; 300]);
        assert!(out.capacity() <= compressed.len() * 1032 + 64);
    }

    #[test]
    fn roundtrip() {
        let original = b"hello world, this is a test of zlib compression!";
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(original).unwrap();
        let compressed = encoder.finish().unwrap();

        let decompressed = decompress(&compressed).unwrap();
        assert_eq!(decompressed, original);
    }

    #[test]
    fn decompress_with_limit_stops_at_limit() {
        let original = vec![0x5a; 4096];
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(&original).unwrap();
        let compressed = encoder.finish().unwrap();

        let decompressed = decompress_with_limit(&compressed, 17).unwrap();
        assert_eq!(decompressed.len(), 17);
        assert_eq!(decompressed, original[..17]);
    }

    #[test]
    fn decompress_into_reuses_buffer_and_respects_tighter_limit() {
        let original = vec![0x3cu8; 4096];
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(&original).unwrap();
        let compressed = encoder.finish().unwrap();

        let mut buf = Vec::new();
        decompress_into(&compressed, 4097, &mut buf).unwrap();
        let cap = buf.capacity();
        assert_eq!(buf, original);
        decompress_into(&compressed, 4097, &mut buf).unwrap();
        assert_eq!(buf.capacity(), cap);
        assert_eq!(buf, original);

        decompress_into(&compressed, 19, &mut buf).unwrap();
        assert_eq!(buf, original[..19]);

        // Growing from a smaller warmed capacity to a larger stream must reserve
        // the full target capacity relative to `len() == 0`, not `capacity()`.
        let small = vec![0x11u8; 140];
        let mut s_enc = ZlibEncoder::new(Vec::new(), Compression::default());
        s_enc.write_all(&small).unwrap();
        let small_z = s_enc.finish().unwrap();
        let large: Vec<u8> = (0u16..280).map(|x| x.wrapping_mul(7) as u8).collect();
        let mut l_enc = ZlibEncoder::new(Vec::new(), Compression::default());
        l_enc.write_all(&large).unwrap();
        let large_z = l_enc.finish().unwrap();
        let mut grow_buf = Vec::new();
        decompress_into(&small_z, 141, &mut grow_buf).unwrap();
        assert_eq!(grow_buf, small);
        decompress_into(&large_z, 281, &mut grow_buf).unwrap();
        assert_eq!(grow_buf, large);

        // Decoding a smaller chunk into a larger-capacity buffer must reuse
        // the exact same allocation and stop strictly at `max_output_len`.
        let large_ptr = grow_buf.as_ptr();
        let large_cap = grow_buf.capacity();
        assert!(large_cap > 141);
        decompress_into(&small_z, 141, &mut grow_buf).unwrap();
        assert_eq!(grow_buf, small);
        assert_eq!(grow_buf.as_ptr(), large_ptr);
        assert_eq!(grow_buf.capacity(), large_cap);

        decompress_into(&large_z, 17, &mut grow_buf).unwrap();
        assert_eq!(grow_buf, large[..17]);
        assert_eq!(grow_buf.as_ptr(), large_ptr);
        assert_eq!(grow_buf.capacity(), large_cap);
    }
}
