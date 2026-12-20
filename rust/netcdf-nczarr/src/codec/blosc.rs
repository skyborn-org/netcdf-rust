//! Thin adapter over `hdf5-core::blosc` wiring `lz4_flex` and `flate2` callbacks.

use crate::error::{Error, Result};
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use flate2::Compression;
use hdf5_core::blosc::{self as core_blosc, BloscCodecs};
use hdf5_core::codec::{CodecError, CodecResult};
use std::io::{Read, Write};

pub use hdf5_core::blosc::{byte_shuffle, byte_unshuffle, BloscCname, BloscShuffle};

fn map_err(err: CodecError) -> Error {
    match err {
        CodecError::Invalid(msg) => Error::Codec(msg),
        CodecError::Unsupported(msg) => Error::UnsupportedCodec(msg),
        CodecError::ChecksumMismatch { expected, actual } => {
            Error::ChecksumMismatch { expected, actual }
        }
    }
}

fn lz4_decompress(payload: &[u8], expected_len: usize) -> CodecResult<Vec<u8>> {
    lz4_flex::block::decompress(payload, expected_len)
        .map_err(|e| CodecError::Invalid(format!("Blosc LZ4 decode error: {e}")))
}

fn lz4_compress(payload: &[u8]) -> Vec<u8> {
    lz4_flex::block::compress(payload)
}

fn zlib_decompress(payload: &[u8], expected_len: usize) -> CodecResult<Vec<u8>> {
    let mut dec = ZlibDecoder::new(payload);
    let mut out = Vec::with_capacity(expected_len);
    dec.by_ref()
        .take((expected_len as u64).saturating_add(1))
        .read_to_end(&mut out)
        .map_err(|e| CodecError::Invalid(format!("Blosc zlib decode error: {e}")))?;
    Ok(out)
}

fn zlib_compress(payload: &[u8], clevel: u32) -> CodecResult<Vec<u8>> {
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::new(clevel.min(9)));
    enc.write_all(payload)
        .map_err(|e| CodecError::Invalid(format!("Blosc zlib encode error: {e}")))?;
    enc.finish()
        .map_err(|e| CodecError::Invalid(format!("Blosc zlib finish error: {e}")))
}

fn default_codecs<'a>() -> BloscCodecs<'a> {
    BloscCodecs {
        lz4_decompress: Some(&lz4_decompress),
        lz4_compress: Some(&lz4_compress),
        zlib_decompress: Some(&zlib_decompress),
        zlib_compress: Some(&zlib_compress),
    }
}

/// Blosc-compatible bitshuffle matching `c-blosc`.
pub fn bit_shuffle(input: &[u8], elem_size: usize) -> Vec<u8> {
    hdf5_core::bitshuffle::bit_shuffle(input, elem_size, true)
}

/// Inverse Blosc-compatible bitshuffle.
pub fn bit_unshuffle(input: &[u8], elem_size: usize) -> Vec<u8> {
    hdf5_core::bitshuffle::bit_unshuffle(input, elem_size, true)
}

/// Decompress a Blosc1 or Blosc2 buffer with strict bounds enforcement.
pub fn decompress(input: &[u8], max_output_bytes: usize) -> Result<Vec<u8>> {
    core_blosc::decompress(input, max_output_bytes, &default_codecs()).map_err(map_err)
}

/// Compress bytes into a Blosc1 container.
pub fn compress(
    input: &[u8],
    cname: BloscCname,
    clevel: u32,
    shuffle: BloscShuffle,
    typesize: usize,
    blocksize_override: usize,
) -> Result<Vec<u8>> {
    core_blosc::compress(
        input,
        cname,
        clevel,
        shuffle,
        typesize,
        blocksize_override,
        &default_codecs(),
    )
    .map_err(map_err)
}
