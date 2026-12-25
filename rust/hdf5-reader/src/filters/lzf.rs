//! HDF5 LZF filter (ID 32000) adapter backed by `hdf5-core::lzf`.

use super::zstd::map_codec_error;
use crate::error::Result;

/// Decompress an LZF-filtered chunk while enforcing `max_output_len`.
pub fn decompress_with_limit(
    data: &[u8],
    client_data: &[u32],
    max_output_len: usize,
) -> Result<Vec<u8>> {
    hdf5_core::lzf::decompress_filter(data, client_data, max_output_len)
        .map_err(|e| map_codec_error("LZF", e))
}
