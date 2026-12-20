//! HDF5 Bitshuffle filter (ID 32008) adapter backed by `hdf5-core::bitshuffle`.

use super::zstd::map_codec_error;
use crate::error::Result;
#[cfg(feature = "lz4")]
use hdf5_core::bitshuffle::Lz4BlockCodec;

/// Decompress a Bitshuffle (32008) chunk with pre-allocation bounds enforcement.
pub fn decompress_with_limit(
    data: &[u8],
    client_data: &[u32],
    element_size: usize,
    max_output_len: usize,
) -> Result<Vec<u8>> {
    #[cfg(feature = "lz4")]
    let dummy_compress = |_: &[u8]| Vec::new();
    #[cfg(feature = "lz4")]
    let lz4 = Lz4BlockCodec {
        decompress: &super::blosc::lz4_decompress_block,
        compress: &dummy_compress,
    };
    #[cfg(feature = "lz4")]
    let lz4_opt = Some(&lz4);
    #[cfg(not(feature = "lz4"))]
    let lz4_opt = None;
    hdf5_core::bitshuffle::decompress_filter(
        data,
        client_data,
        element_size,
        max_output_len,
        lz4_opt,
    )
    .map_err(|e| map_codec_error("Bitshuffle", e))
}
