//! HDF5 BZip2 filter (ID 307) backed by `hdf5-core::bzip2`.

use super::zstd::map_codec_error;
use crate::error::Result;

/// Decompress a BZip2-filtered chunk while enforcing `max_output_len`.
pub fn decompress_with_limit(data: &[u8], max_output_len: usize) -> Result<Vec<u8>> {
    hdf5_core::bzip2::decompress(data, max_output_len).map_err(|e| map_codec_error("BZip2", e))
}
