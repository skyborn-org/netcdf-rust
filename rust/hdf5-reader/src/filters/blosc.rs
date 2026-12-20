//! HDF5 Blosc1 (ID 32001) and Blosc2 (ID 32026) filter adapter backed by `hdf5-core::blosc`.

use super::zstd::map_codec_error;
use crate::error::Result;
use flate2::read::ZlibDecoder;
use hdf5_core::blosc::BloscCodecs;
use hdf5_core::codec::{CodecError, CodecResult};
use std::io::Read;

#[cfg(feature = "lz4")]
pub(super) fn lz4_decompress_block(payload: &[u8], expected_len: usize) -> CodecResult<Vec<u8>> {
    lz4_flex::block::decompress(payload, expected_len)
        .map_err(|e| CodecError::Invalid(format!("LZ4 block decode error: {e}")))
}

fn zlib_decompress_block(payload: &[u8], expected_len: usize) -> CodecResult<Vec<u8>> {
    let mut dec = ZlibDecoder::new(payload);
    let mut out = Vec::new();
    out.try_reserve_exact(expected_len.min(payload.len().saturating_mul(1024)))
        .map_err(|_| CodecError::Invalid("Blosc zlib output reservation failed".into()))?;
    dec.by_ref()
        .take((expected_len as u64).saturating_add(1))
        .read_to_end(&mut out)
        .map_err(|e| CodecError::Invalid(format!("Blosc zlib decode error: {e}")))?;
    Ok(out)
}

/// Decompress a Blosc1 or Blosc2 chunk with pre-allocation bounds enforcement.
pub fn decompress_with_limit(data: &[u8], max_output_len: usize) -> Result<Vec<u8>> {
    #[cfg(feature = "lz4")]
    let codecs = BloscCodecs {
        lz4_decompress: Some(&lz4_decompress_block),
        lz4_compress: None,
        zlib_decompress: Some(&zlib_decompress_block),
        zlib_compress: None,
    };
    #[cfg(not(feature = "lz4"))]
    let codecs = BloscCodecs {
        lz4_decompress: None,
        lz4_compress: None,
        zlib_decompress: Some(&zlib_decompress_block),
        zlib_compress: None,
    };
    hdf5_core::blosc::decompress(data, max_output_len, &codecs)
        .map_err(|e| map_codec_error("Blosc", e))
}
