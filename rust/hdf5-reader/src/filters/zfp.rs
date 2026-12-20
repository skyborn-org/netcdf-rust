//! HDF5 ZFP filter (ID 32013) adapter backed by `hdf5-core::zfp`.

use super::zstd::map_codec_error;
use crate::error::Result;

/// Decompress a ZFP-filtered chunk with pre-allocation bounds enforcement.
pub fn decompress_with_limit(
    data: &[u8],
    client_data: &[u32],
    element_size: usize,
    max_output_len: usize,
) -> Result<Vec<u8>> {
    hdf5_core::zfp::decompress_filter(data, client_data, element_size, max_output_len)
        .map_err(|e| map_codec_error("ZFP", e))
}
