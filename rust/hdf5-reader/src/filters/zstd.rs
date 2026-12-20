//! HDF5 Zstandard filter (ID 32015, NetCDF-C 4.9+) backed by `hdf5-core::zstd`.

use crate::error::{Error, Result};
use hdf5_core::codec::CodecError;

pub(crate) fn map_codec_error(prefix: &str, err: CodecError) -> Error {
    match err {
        CodecError::Unsupported(msg) => Error::UnsupportedFilter(format!("{prefix}: {msg}")),
        CodecError::Invalid(msg) => Error::DecompressionError(format!("{prefix}: {msg}")),
        CodecError::ChecksumMismatch { expected, actual } => Error::DecompressionError(format!(
            "{prefix}: checksum mismatch (expected {expected:#010x}, got {actual:#010x})"
        )),
    }
}

/// Decompress a Zstd-filtered chunk, validating frame content size against
/// `max_output_len` before allocating.
pub fn decompress_with_limit(data: &[u8], max_output_len: usize) -> Result<Vec<u8>> {
    hdf5_core::zstd::decompress(data, max_output_len).map_err(|e| map_codec_error("Zstd", e))
}
