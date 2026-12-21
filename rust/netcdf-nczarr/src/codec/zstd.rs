//! Thin adapter re-exporting shared pure-Rust Zstd primitives from `hdf5-core`.

use crate::error::{Error, Result};
use hdf5_core::codec::CodecError;

fn map_err(err: CodecError) -> Error {
    match err {
        CodecError::Invalid(msg) => Error::Codec(msg),
        CodecError::Unsupported(msg) => Error::UnsupportedCodec(msg),
        CodecError::ChecksumMismatch { expected, actual } => {
            Error::ChecksumMismatch { expected, actual }
        }
    }
}

/// Decompress one or more concatenated RFC 8878 Zstandard frames.
pub fn decompress(input: &[u8], max_output_bytes: usize) -> Result<Vec<u8>> {
    hdf5_core::zstd::decompress(input, max_output_bytes).map_err(map_err)
}

/// Encode bytes into a valid RFC 8878 Zstandard frame at the default compression level (3).
pub fn compress(input: &[u8], checksum: bool) -> Result<Vec<u8>> {
    hdf5_core::zstd::compress(input, checksum).map_err(map_err)
}

/// Encode bytes into a valid RFC 8878 Zstandard frame with the requested compression level.
pub fn compress_with_level(input: &[u8], level: i32, checksum: bool) -> Result<Vec<u8>> {
    hdf5_core::zstd::compress_with_level(input, level, checksum).map_err(map_err)
}
