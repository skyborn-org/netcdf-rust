//! HDF5 FCIDECOMP / JPEG-LS filter (ID 32011 / 32018) adapter backed by `hdf5-core::jpegls`.

use super::zstd::map_codec_error;
use crate::error::Result;

/// Decompress an FCIDECOMP (JPEG-LS) filtered chunk with pre-allocation bounds enforcement.
pub fn decompress_with_limit(
    data: &[u8],
    client_data: &[u32],
    element_size: usize,
    max_output_len: usize,
) -> Result<Vec<u8>> {
    hdf5_core::jpegls::decompress_fcidecomp(data, client_data, element_size, max_output_len)
        .map_err(|e| map_codec_error("FCIDECOMP", e))
}
