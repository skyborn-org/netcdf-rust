//! Shared HDF5 LZ4 filter (ID 32004) framing helpers.
//!
//! Wire format per the HDF Group `H5Z-lz4` plugin:
//! - `orig_size: u64 BE`
//! - Repeated blocks:
//!   - `orig_block_size: u32 BE`
//!   - `compressed_size: u32 BE`
//!   - `payload: [u8; compressed_size]` (uncompressed when `compressed_size == orig_block_size`)

use crate::codec::{CodecError, CodecResult};

/// Default LZ4 block size used by `H5Z-lz4` (`1 << 30`).
pub const DEFAULT_LZ4_BLOCK_SIZE: usize = 1 << 30;

/// LZ4 cannot expand input beyond roughly 255:1; cap pre-allocation accordingly.
const LZ4_MAX_EXPANSION: usize = 256;

/// Decompress an HDF5 LZ4 filter stream with pre-allocation size validation.
pub fn decompress_framed<F>(
    data: &[u8],
    max_output_len: Option<usize>,
    mut decompress_block: F,
) -> CodecResult<Vec<u8>>
where
    F: FnMut(&[u8], usize) -> CodecResult<Vec<u8>>,
{
    let header = data
        .get(..8)
        .ok_or_else(|| CodecError::Invalid("LZ4: input too short for header".into()))?;
    let declared_orig_size = u64::from_be_bytes([
        header[0], header[1], header[2], header[3], header[4], header[5], header[6], header[7],
    ]);
    let orig_size = usize::try_from(declared_orig_size).map_err(|_| {
        CodecError::Invalid(format!(
            "LZ4: declared output size {declared_orig_size} exceeds platform usize capacity"
        ))
    })?;
    if let Some(limit) = max_output_len {
        if orig_size > limit {
            return Err(CodecError::Invalid(format!(
                "LZ4: declared output size {orig_size} exceeds limit {limit}"
            )));
        }
    }

    let mut output = Vec::new();
    let capacity = orig_size.min(data.len().saturating_mul(LZ4_MAX_EXPANSION));
    output.try_reserve_exact(capacity).map_err(|_| {
        CodecError::Invalid(format!("LZ4: cannot allocate {capacity} output bytes"))
    })?;

    let mut rest = data.get(8..).unwrap_or_default();
    while !rest.is_empty() && output.len() < orig_size {
        if rest.len() < 8 {
            return Err(CodecError::Invalid("LZ4: truncated block header".into()));
        }
        let orig_block_size =
            usize::try_from(u32::from_be_bytes([rest[0], rest[1], rest[2], rest[3]]))
                .map_err(|_| CodecError::Invalid("LZ4: block size exceeds usize".into()))?;
        let compressed_size =
            usize::try_from(u32::from_be_bytes([rest[4], rest[5], rest[6], rest[7]]))
                .map_err(|_| CodecError::Invalid("LZ4: compressed size exceeds usize".into()))?;
        let body = &rest[8..];

        let block_end = output
            .len()
            .checked_add(orig_block_size)
            .ok_or_else(|| CodecError::Invalid("LZ4: block output size overflowed".into()))?;
        if block_end > orig_size {
            return Err(CodecError::Invalid(
                "LZ4: block output exceeds declared output size".into(),
            ));
        }
        if orig_block_size == 0 && compressed_size == 0 {
            return Err(CodecError::Invalid(
                "LZ4: empty block makes no progress".into(),
            ));
        }

        let block = body
            .get(..compressed_size)
            .ok_or_else(|| CodecError::Invalid("LZ4: truncated block data".into()))?;
        if compressed_size == orig_block_size {
            output.extend_from_slice(block);
        } else {
            let decoded = decompress_block(block, orig_block_size)?;
            if decoded.len() != orig_block_size {
                return Err(CodecError::Invalid(format!(
                    "LZ4: block decoded {} bytes, expected {orig_block_size}",
                    decoded.len()
                )));
            }
            output.extend_from_slice(&decoded);
        }
        rest = body.get(compressed_size..).unwrap_or_default();
    }

    if output.len() != orig_size {
        return Err(CodecError::Invalid(format!(
            "LZ4: decoded {} bytes, header declares {orig_size}",
            output.len()
        )));
    }
    Ok(output)
}

/// Compress bytes into an HDF5 LZ4 filter stream (`H5Z-lz4`).
pub fn compress_framed<F>(
    input: &[u8],
    block_size: usize,
    mut compress_block: F,
) -> CodecResult<Vec<u8>>
where
    F: FnMut(&[u8]) -> Vec<u8>,
{
    let effective_block = if block_size == 0 {
        DEFAULT_LZ4_BLOCK_SIZE
    } else {
        block_size
    };
    let mut out = Vec::with_capacity(input.len().saturating_add(16));
    out.extend_from_slice(&(input.len() as u64).to_be_bytes());
    for chunk in input.chunks(effective_block) {
        let orig_u32 = u32::try_from(chunk.len())
            .map_err(|_| CodecError::Invalid("LZ4: block exceeds u32 capacity".into()))?;
        let compressed = compress_block(chunk);
        out.extend_from_slice(&orig_u32.to_be_bytes());
        if compressed.len() < chunk.len() {
            let comp_u32 = u32::try_from(compressed.len()).map_err(|_| {
                CodecError::Invalid("LZ4: compressed block exceeds u32 capacity".into())
            })?;
            out.extend_from_slice(&comp_u32.to_be_bytes());
            out.extend_from_slice(&compressed);
        } else {
            out.extend_from_slice(&orig_u32.to_be_bytes());
            out.extend_from_slice(chunk);
        }
    }
    Ok(out)
}
