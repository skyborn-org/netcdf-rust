//! HDF5 LZ4 filter (filter ID 32004).
//!
//! On-disk format per the [HDF5 LZ4 plugin](https://github.com/HDFGroup/hdf5_plugins):
//! - `orig_size: u64 BE` — total uncompressed size of the chunk
//! - Repeated blocks:
//!   - `orig_block_size: u32 BE` — uncompressed size of this block
//!   - `compressed_size: u32 BE` — compressed size of this block
//!   - `compressed_data: [u8; compressed_size]`
//!
//! When `compressed_size == orig_block_size` the block is stored uncompressed.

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

use crate::error::{Error, Result};

/// Decompress HDF5 LZ4-filtered data.
/// LZ4 cannot expand data by more than ~255x; bound the unlimited path's
/// declared output size by this multiple of the input so a crafted header
/// cannot force a huge up-front allocation.
const LZ4_MAX_EXPANSION: usize = 256;

pub fn decompress(data: &[u8]) -> Result<Vec<u8>> {
    // Even without a caller-supplied limit, cap the declared output size by
    // what the input could plausibly expand to.
    let implicit_limit = data.len().saturating_mul(LZ4_MAX_EXPANSION);
    decompress_inner(data, Some(implicit_limit))
}

/// Decompress HDF5 LZ4-filtered data, rejecting declared output sizes above
/// `max_output_len` before allocating the output buffer.
pub fn decompress_with_limit(data: &[u8], max_output_len: usize) -> Result<Vec<u8>> {
    decompress_inner(data, Some(max_output_len))
}

fn decompress_inner(data: &[u8], max_output_len: Option<usize>) -> Result<Vec<u8>> {
    hdf5_core::lz4_frame::decompress_framed(data, max_output_len, |block, orig_block_size| {
        let decompressed = lz4_flex::decompress(block, orig_block_size)
            .map_err(|e| hdf5_core::codec::CodecError::Invalid(format!("LZ4: {e}")))?;
        if decompressed.is_empty() {
            return Err(hdf5_core::codec::CodecError::Invalid(
                "LZ4: block decoded to no output".into(),
            ));
        }
        Ok(decompressed)
    })
    .map_err(|e| Error::DecompressionError(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lz4_round_trip() {
        let original = b"hello world hello world hello world!";
        let raw_compressed = lz4_flex::compress(original);

        let mut hdf5_data = Vec::new();
        hdf5_data.extend_from_slice(&(original.len() as u64).to_be_bytes());
        // Block header: orig_block_size + compressed_size
        hdf5_data.extend_from_slice(&(original.len() as u32).to_be_bytes());
        hdf5_data.extend_from_slice(&(raw_compressed.len() as u32).to_be_bytes());
        hdf5_data.extend_from_slice(&raw_compressed);

        let result = decompress(&hdf5_data).unwrap();
        assert_eq!(result, original);
    }

    #[test]
    fn lz4_uncompressed_block() {
        let original = b"short";
        let mut hdf5_data = Vec::new();
        hdf5_data.extend_from_slice(&(original.len() as u64).to_be_bytes());
        // compressed_size == orig_block_size => uncompressed
        hdf5_data.extend_from_slice(&(original.len() as u32).to_be_bytes());
        hdf5_data.extend_from_slice(&(original.len() as u32).to_be_bytes());
        hdf5_data.extend_from_slice(original);

        let result = decompress(&hdf5_data).unwrap();
        assert_eq!(result, original);
    }

    #[test]
    fn lz4_too_short() {
        let data = &[0; 7];
        assert!(decompress(data).is_err());
    }

    #[test]
    fn lz4_truncated_block() {
        let mut data = vec![0, 0, 0, 0, 0, 0, 0, 10]; // orig_size = 10
        data.extend_from_slice(&10u32.to_be_bytes()); // orig_block_size = 10
        data.extend_from_slice(&100u32.to_be_bytes()); // compressed_size = 100
        data.extend_from_slice(&[0; 5]); // only 5 bytes of "100"
        assert!(decompress(&data).is_err());
    }

    #[test]
    fn lz4_declared_size_above_limit_errors_before_allocation() {
        let data = (4096u64).to_be_bytes();
        let err = decompress_with_limit(&data, 32).unwrap_err();
        assert!(err.to_string().contains("exceeds limit"));
    }

    #[test]
    fn lz4_block_cannot_exceed_declared_size() {
        let mut data = Vec::new();
        data.extend_from_slice(&4u64.to_be_bytes());
        data.extend_from_slice(&8u32.to_be_bytes());
        data.extend_from_slice(&8u32.to_be_bytes());
        data.extend_from_slice(&[0; 8]);

        let err = decompress(&data).unwrap_err();
        assert!(err.to_string().contains("exceeds declared output size"));
    }

    #[test]
    fn lz4_zero_progress_block_is_rejected() {
        let mut data = Vec::new();
        data.extend_from_slice(&4u64.to_be_bytes());
        for _ in 0..4 {
            data.extend_from_slice(&0u32.to_be_bytes());
            data.extend_from_slice(&0u32.to_be_bytes());
        }
        assert!(decompress(&data).is_err());
    }

    #[test]
    fn lz4_short_output_is_rejected() {
        let mut data = Vec::new();
        data.extend_from_slice(&8u64.to_be_bytes());
        data.extend_from_slice(&4u32.to_be_bytes());
        data.extend_from_slice(&4u32.to_be_bytes());
        data.extend_from_slice(&[1; 4]);
        let err = decompress(&data).unwrap_err();
        assert!(err.to_string().contains("declares"));
    }
}
