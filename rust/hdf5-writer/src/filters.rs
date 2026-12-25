//! HDF5 write filter pipeline with fast word-chunked shuffle, reusable
//! per-thread compression scratch buffers, and optional Rayon chunk parallelism.

use std::io::{Read, Write};

use flate2::{write::ZlibEncoder, Compression};
use hdf5_core::blosc::{self as core_blosc, BloscCname, BloscCodecs, BloscShuffle};
use hdf5_core::codec::{format_filter_id, CodecError, CodecResult, FilterCapability};
#[cfg(feature = "lz4")]
use hdf5_core::FILTER_LZ4;
use hdf5_core::{
    fletcher32, FilterDescription, FILTER_BITSHUFFLE, FILTER_BLOSC, FILTER_BLOSC2, FILTER_BZIP2,
    FILTER_DEFLATE, FILTER_FLETCHER32, FILTER_LZF, FILTER_NBIT, FILTER_SCALEOFFSET, FILTER_SHUFFLE,
    FILTER_SZ3, FILTER_SZIP, FILTER_ZFP, FILTER_ZSTD,
};

use crate::{Error, Result};

/// Default minimum total uncompressed chunk workload (in bytes) before
/// dispatching chunk encoding across the Rayon thread pool.
pub const DEFAULT_PARALLEL_WORKLOAD_THRESHOLD_BYTES: u64 = 64 * 1024;

/// Default number of chunks per active worker thread in each bounded
/// compression window.
pub const DEFAULT_BATCH_CHUNKS_PER_THREAD: usize = 2;

/// Configuration governing bounded-window parallel chunk compression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompressionBatchConfig {
    /// Explicit upper bound on chunks encoded per batch window. When `None`,
    /// the window defaults to `(chunks_per_thread * active_threads).max(1)`.
    pub max_batch_chunks: Option<usize>,
    /// Optional upper bound on uncompressed payload bytes per batch window.
    /// Always encodes at least one chunk per window.
    pub max_batch_bytes: Option<usize>,
    /// Multiplier applied to the active thread count when `max_batch_chunks`
    /// is `None`.
    pub chunks_per_thread: usize,
    /// Minimum estimated uncompressed bytes in a batch window before using
    /// Rayon parallelism.
    pub parallel_workload_threshold_bytes: u64,
}

impl Default for CompressionBatchConfig {
    fn default() -> Self {
        Self {
            max_batch_chunks: None,
            max_batch_bytes: None,
            chunks_per_thread: DEFAULT_BATCH_CHUNKS_PER_THREAD,
            parallel_workload_threshold_bytes: DEFAULT_PARALLEL_WORKLOAD_THRESHOLD_BYTES,
        }
    }
}

impl CompressionBatchConfig {
    /// Validate batch window parameters.
    pub fn validate(&self) -> Result<()> {
        if self.chunks_per_thread == 0 {
            return Err(Error::InvalidDefinition(
                "compression batch chunks_per_thread must be >= 1".into(),
            ));
        }
        if matches!(self.max_batch_chunks, Some(0)) {
            return Err(Error::InvalidDefinition(
                "compression batch max_batch_chunks must be >= 1".into(),
            ));
        }
        if matches!(self.max_batch_bytes, Some(0)) {
            return Err(Error::InvalidDefinition(
                "compression batch max_batch_bytes must be >= 1".into(),
            ));
        }
        Ok(())
    }

    /// Resolve the effective number of chunks encoded in one window for a
    /// dataset whose uncompressed chunk size is `chunk_bytes`.
    pub fn resolve_batch_size(&self, chunk_bytes: usize) -> Result<usize> {
        self.validate()?;
        let mut limit = match self.max_batch_chunks {
            Some(explicit) => explicit,
            None => {
                #[cfg(feature = "rayon")]
                let threads = rayon::current_num_threads().max(1);
                #[cfg(not(feature = "rayon"))]
                let threads = 1usize;
                threads.saturating_mul(self.chunks_per_thread).max(1)
            }
        };
        if let Some(byte_budget) = self.max_batch_bytes {
            let by_bytes = byte_budget.checked_div(chunk_bytes).unwrap_or(1).max(1);
            limit = limit.min(by_bytes);
        }
        Ok(limit.max(1))
    }
}

/// Reusable per-worker buffers and zlib compressor states so hot-path chunk
/// encoding avoids per-chunk heap allocation and deflate window resets.
pub(crate) struct FilterScratch {
    pub(crate) raw_chunk: Vec<u8>,
    ping: Vec<u8>,
    pong: Vec<u8>,
    encoders: [Option<ZlibEncoder<Vec<u8>>>; 10],
}

impl Default for FilterScratch {
    fn default() -> Self {
        Self {
            raw_chunk: Vec::new(),
            ping: Vec::new(),
            pong: Vec::new(),
            encoders: std::array::from_fn(|_| None),
        }
    }
}

impl FilterScratch {
    /// Apply `filters` in order to `self.raw_chunk`, leaving the encoded bytes
    /// in `out`.
    pub(crate) fn apply_raw_chunk_into(
        &mut self,
        filters: &[FilterDescription],
        element_size: usize,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        apply_filters_with_scratch(
            &self.raw_chunk,
            filters,
            element_size,
            &mut self.ping,
            &mut self.pong,
            &mut self.encoders,
            out,
        )
    }

    /// Apply `filters` in order to `input`, leaving the encoded bytes in `out`.
    ///
    /// `input` is never mutated. When `filters` is empty, `input` is copied
    /// directly into `out`.
    pub(crate) fn apply_filters_into(
        &mut self,
        input: &[u8],
        filters: &[FilterDescription],
        element_size: usize,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        apply_filters_with_scratch(
            input,
            filters,
            element_size,
            &mut self.ping,
            &mut self.pong,
            &mut self.encoders,
            out,
        )
    }
}

fn apply_filters_with_scratch(
    input: &[u8],
    filters: &[FilterDescription],
    element_size: usize,
    ping: &mut Vec<u8>,
    pong: &mut Vec<u8>,
    encoders: &mut [Option<ZlibEncoder<Vec<u8>>>; 10],
    out: &mut Vec<u8>,
) -> Result<()> {
    if filters.is_empty() {
        out.clear();
        out.extend_from_slice(input);
        return Ok(());
    }

    let last_idx = filters.len() - 1;
    let mut src_is_ping = false;
    let mut use_input = true;

    for (idx, filter) in filters.iter().enumerate() {
        let is_last = idx == last_idx;
        if is_last {
            let src_slice: &[u8] = if use_input {
                input
            } else if src_is_ping {
                ping.as_slice()
            } else {
                pong.as_slice()
            };
            apply_one_filter(filter, src_slice, element_size, out, encoders)?;
        } else if use_input {
            apply_one_filter(filter, input, element_size, ping, encoders)?;
            src_is_ping = true;
            use_input = false;
        } else if src_is_ping {
            apply_one_filter(filter, ping.as_slice(), element_size, pong, encoders)?;
            src_is_ping = false;
        } else {
            apply_one_filter(filter, pong.as_slice(), element_size, ping, encoders)?;
            src_is_ping = true;
        }
    }
    Ok(())
}

/// Resolve the effective byte width for HDF5 shuffle (`H5Z_filter_shuffle`).
///
/// Per the HDF5 specification, `client_data[0]` carries the shuffle element
/// width when present; otherwise the dataset's element size is used.
fn shuffle_width(filter: &FilterDescription, element_size: usize) -> Result<usize> {
    match filter.client_data.first().copied() {
        None => Ok(element_size),
        Some(0) => Err(Error::InvalidDefinition(
            "shuffle filter byte width must be non-zero".into(),
        )),
        Some(v) => usize::try_from(v).map_err(|_| {
            Error::InvalidDefinition("shuffle filter byte width exceeds platform usize".into())
        }),
    }
}

fn apply_one_filter(
    filter: &FilterDescription,
    src: &[u8],
    element_size: usize,
    dst: &mut Vec<u8>,
    encoders: &mut [Option<ZlibEncoder<Vec<u8>>>; 10],
) -> Result<()> {
    match filter.id {
        FILTER_SHUFFLE => {
            let width = shuffle_width(filter, element_size)?;
            shuffle_into(src, dst, width);
            Ok(())
        }
        FILTER_DEFLATE => {
            let level = *filter.client_data.first().ok_or_else(|| {
                Error::InvalidDefinition("deflate filter missing compression level".into())
            })?;
            deflate_into(src, dst, level, encoders)
        }
        FILTER_FLETCHER32 => {
            fletcher32_into(src, dst);
            Ok(())
        }
        FILTER_ZSTD => {
            let level = filter.client_data.first().copied().unwrap_or(3);
            let encoded = hdf5_core::zstd::compress_with_level(
                src,
                i32::try_from(level).unwrap_or(i32::MAX),
                false,
            )
            .map_err(|e| Error::InvalidDefinition(format!("Zstd encode failed: {e}")))?;
            *dst = encoded;
            Ok(())
        }
        FILTER_LZF => {
            hdf5_core::lzf::compress_into(src, dst);
            Ok(())
        }
        FILTER_BZIP2 => {
            let level = filter.client_data.first().copied().unwrap_or(9);
            let encoded = hdf5_core::bzip2::compress(src, level)
                .map_err(|e| Error::InvalidDefinition(format!("BZip2 encode failed: {e}")))?;
            *dst = encoded;
            Ok(())
        }
        #[cfg(feature = "lz4")]
        FILTER_LZ4 => {
            let block_size = filter.client_data.first().copied().unwrap_or(0) as usize;
            let encoded = hdf5_core::lz4_frame::compress_framed(src, block_size, |blk| {
                lz4_flex::compress(blk)
            })
            .map_err(|e| Error::InvalidDefinition(format!("LZ4 encode failed: {e}")))?;
            *dst = encoded;
            Ok(())
        }
        FILTER_BLOSC | FILTER_BLOSC2 => {
            let (cname, clevel, shuffle, typesize, blocksize) =
                parse_blosc_cd_values(&filter.client_data, element_size)?;
            let codecs = writer_blosc_codecs();
            let encoded = if filter.id == FILTER_BLOSC2 {
                core_blosc::compress_blosc2(
                    src, cname, clevel, shuffle, typesize, blocksize, &codecs,
                )
            } else {
                core_blosc::compress(src, cname, clevel, shuffle, typesize, blocksize, &codecs)
            }
            .map_err(map_codec_err)?;
            *dst = encoded;
            Ok(())
        }
        FILTER_BITSHUFFLE => {
            #[cfg(feature = "lz4")]
            let lz4_cb = hdf5_core::bitshuffle::Lz4BlockCodec {
                decompress: &lz4_decompress_block,
                compress: &lz4_compress_block,
            };
            #[cfg(feature = "lz4")]
            let lz4_opt = Some(&lz4_cb);
            #[cfg(not(feature = "lz4"))]
            let lz4_opt = None;
            let encoded = hdf5_core::bitshuffle::compress_filter(
                src,
                &filter.client_data,
                element_size,
                lz4_opt,
            )
            .map_err(map_codec_err)?;
            *dst = encoded;
            Ok(())
        }
        FILTER_SZIP => {
            let encoded = crate::filters_ccsds::compress(src, &filter.client_data)?;
            *dst = encoded;
            Ok(())
        }
        FILTER_NBIT => {
            let encoded = crate::filters_packed::compress_nbit(src, &filter.client_data)?;
            *dst = encoded;
            Ok(())
        }
        FILTER_SCALEOFFSET => {
            let encoded = crate::filters_packed::compress_scaleoffset(src, &filter.client_data)?;
            *dst = encoded;
            Ok(())
        }
        FILTER_ZFP => {
            let encoded = hdf5_core::zfp::compress_filter(src, &filter.client_data, element_size)
                .map_err(map_codec_err)?;
            *dst = encoded;
            Ok(())
        }
        FILTER_SZ3 => {
            let encoded = hdf5_core::sz3::compress_filter(src, &filter.client_data, element_size)
                .map_err(map_codec_err)?;
            *dst = encoded;
            Ok(())
        }
        other => Err(Error::UnsupportedFeature(format!(
            "{} is not implemented for writing",
            format_filter_id(other)
        ))),
    }
}

/// Reverse `filters` on a single stored chunk (used by partial-chunk region
/// updates in the incremental appender), skipping any filter whose bit is set
/// in `filter_mask`.
pub(crate) fn reverse_write_filters(
    stored: &[u8],
    filters: &[FilterDescription],
    filter_mask: u32,
    element_size: usize,
    expected_len: usize,
) -> Result<Vec<u8>> {
    if filters.is_empty() {
        return Ok(stored.to_vec());
    }
    let Some(last_active_idx) = filters
        .iter()
        .enumerate()
        .rev()
        .find(|&(j, _)| j >= 32 || ((filter_mask >> j) & 1) == 0)
        .map(|(j, _)| j)
    else {
        return Ok(stored.to_vec());
    };
    const STACK_STAGE_CAP: usize = 16;
    let mut stack_bounds = [0usize; STACK_STAGE_CAP];
    let mut heap_bounds = Vec::new();
    let stage_bounds: &mut [usize] = if filters.len() <= STACK_STAGE_CAP {
        &mut stack_bounds[..filters.len()]
    } else {
        heap_bounds.resize(filters.len(), 0);
        &mut heap_bounds
    };
    let mut bound = expected_len;
    for (idx, filter) in filters.iter().enumerate() {
        stage_bounds[idx] = bound;
        if idx < 32 && ((filter_mask >> idx) & 1) != 0 {
            continue;
        }
        let has_next_active = idx < last_active_idx;
        bound = match filter.id {
            FILTER_FLETCHER32 => bound
                .checked_add(4)
                .ok_or_else(|| Error::InvalidDefinition("filter stage bound overflow".into()))?,
            FILTER_SHUFFLE => bound,
            FILTER_DEFLATE if has_next_active => zlib_compress_bound(bound)?,
            FILTER_DEFLATE => bound,
            FILTER_ZSTD | FILTER_BZIP2 | FILTER_BLOSC | FILTER_BLOSC2 | FILTER_BITSHUFFLE
            | FILTER_LZF
                if has_next_active =>
            {
                conservative_nested_bound(bound)?
            }
            #[cfg(feature = "lz4")]
            FILTER_LZ4 if has_next_active => conservative_nested_bound(bound)?,
            _ => bound,
        };
    }
    let mut current = stored.to_vec();
    for (idx, filter) in filters.iter().enumerate().rev() {
        if idx < 32 && ((filter_mask >> idx) & 1) != 0 {
            continue;
        }
        let stage_bound = stage_bounds[idx];
        current = match filter.id {
            FILTER_FLETCHER32 => {
                if current.len() < 4 {
                    return Err(Error::InvalidDefinition(
                        "fletcher32 chunk is shorter than 4-byte checksum".into(),
                    ));
                }
                let payload_len = current.len() - 4;
                let expected_sum = u32::from_le_bytes([
                    current[payload_len],
                    current[payload_len + 1],
                    current[payload_len + 2],
                    current[payload_len + 3],
                ]);
                let actual_sum = fletcher32(&current[..payload_len]);
                if actual_sum != expected_sum {
                    return Err(Error::InvalidDefinition(format!(
                        "fletcher32 checksum mismatch: expected {expected_sum:#010x}, got {actual_sum:#010x}"
                    )));
                }
                current.truncate(payload_len);
                current
            }
            FILTER_DEFLATE => inflate_chunk(&current, stage_bound)?,
            FILTER_SHUFFLE => {
                let width = shuffle_width(filter, element_size)?;
                let mut out = Vec::new();
                unshuffle_into(&current, &mut out, width);
                out
            }
            FILTER_ZSTD => {
                hdf5_core::zstd::decompress(&current, stage_bound).map_err(map_codec_err)?
            }
            FILTER_LZF => {
                hdf5_core::lzf::decompress_filter(&current, &filter.client_data, stage_bound)
                    .map_err(map_codec_err)?
            }
            FILTER_BZIP2 => {
                hdf5_core::bzip2::decompress(&current, stage_bound).map_err(map_codec_err)?
            }
            #[cfg(feature = "lz4")]
            FILTER_LZ4 => {
                hdf5_core::lz4_frame::decompress_framed(&current, Some(stage_bound), |blk, sz| {
                    lz4_flex::decompress(blk, sz)
                        .map_err(|e| CodecError::Invalid(format!("LZ4: {e}")))
                })
                .map_err(map_codec_err)?
            }
            FILTER_BLOSC | FILTER_BLOSC2 => {
                core_blosc::decompress(&current, stage_bound, &writer_blosc_codecs())
                    .map_err(map_codec_err)?
            }
            FILTER_BITSHUFFLE => {
                #[cfg(feature = "lz4")]
                let lz4_cb = hdf5_core::bitshuffle::Lz4BlockCodec {
                    decompress: &lz4_decompress_block,
                    compress: &lz4_compress_block,
                };
                #[cfg(feature = "lz4")]
                let lz4_opt = Some(&lz4_cb);
                #[cfg(not(feature = "lz4"))]
                let lz4_opt = None;
                hdf5_core::bitshuffle::decompress_filter(
                    &current,
                    &filter.client_data,
                    element_size,
                    stage_bound,
                    lz4_opt,
                )
                .map_err(map_codec_err)?
            }
            other => {
                return Err(Error::UnsupportedFeature(format!(
                    "{} is not implemented for region updates",
                    format_filter_id(other)
                )));
            }
        };
    }
    Ok(current)
}

fn zlib_compress_bound(n: usize) -> Result<usize> {
    n.checked_add(n >> 12)
        .and_then(|v| v.checked_add(n >> 14))
        .and_then(|v| v.checked_add(n >> 25))
        .and_then(|v| v.checked_add(13))
        .ok_or_else(|| Error::InvalidDefinition("filter stage bound overflow".into()))
}

fn conservative_nested_bound(n: usize) -> Result<usize> {
    n.checked_add(n >> 3)
        .and_then(|v| v.checked_add(1024))
        .ok_or_else(|| Error::InvalidDefinition("filter stage bound overflow".into()))
}

fn inflate_chunk(input: &[u8], expected_len: usize) -> Result<Vec<u8>> {
    let mut decoder = flate2::read::ZlibDecoder::new(input);
    // Bound initial allocation while avoiding repeated tiny reallocs.
    let reserve = expected_len.min(64 * 1024 * 1024);
    let mut out = Vec::with_capacity(reserve);
    let mut limited = (&mut decoder).take(
        u64::try_from(expected_len)
            .ok()
            .and_then(|v| v.checked_add(1))
            .unwrap_or(u64::MAX),
    );
    limited.read_to_end(&mut out)?;
    if out.len() > expected_len {
        return Err(Error::InvalidDefinition(
            "inflated chunk exceeds expected uncompressed chunk size".into(),
        ));
    }
    Ok(out)
}

/// Alternate fast deflate using a bounded `Decompress` sanity helper kept out
/// unless needed; reuse `ZlibEncoder` via `reset` to eliminate per-chunk window
/// allocation.
fn deflate_into(
    src: &[u8],
    dst: &mut Vec<u8>,
    level: u32,
    encoders: &mut [Option<ZlibEncoder<Vec<u8>>>; 10],
) -> Result<()> {
    let level_idx = usize::try_from(level)
        .ok()
        .filter(|&v| v <= 9)
        .ok_or_else(|| {
            Error::InvalidDefinition("deflate filter requires compression level in 0..=9".into())
        })?;
    let slot = &mut encoders[level_idx];
    let mut buf = std::mem::take(dst);
    buf.clear();
    if buf.capacity() == 0 && !src.is_empty() {
        buf.reserve((src.len() / 2).clamp(256, 64 * 1024));
    }
    let encoder = match slot.as_mut() {
        Some(existing) => {
            let _ = existing.reset(buf);
            existing
        }
        None => slot.insert(ZlibEncoder::new(buf, Compression::new(level))),
    };
    let write_res = encoder.write_all(src).and_then(|()| encoder.try_finish());
    let finish_buf = encoder.reset(Vec::new());
    write_res?;
    *dst = finish_buf?;
    Ok(())
}

/// Append a 4-byte little-endian Fletcher-32 checksum to `src` inside `dst`.
fn fletcher32_into(src: &[u8], dst: &mut Vec<u8>) {
    dst.clear();
    dst.reserve(src.len().saturating_add(4));
    dst.extend_from_slice(src);
    dst.extend_from_slice(&fletcher32(src).to_le_bytes());
}

/// Byte-shuffle `src` into `dst` via the shared runtime-dispatched SIMD kernel.
pub(crate) fn shuffle_into(src: &[u8], dst: &mut Vec<u8>, element_size: usize) {
    hdf5_core::shuffle::shuffle_into(src, element_size, dst);
}

/// Inverse byte-shuffle into `dst` (for single-chunk read-modify-write during
/// partial-chunk region updates).
pub(crate) fn unshuffle_into(src: &[u8], dst: &mut Vec<u8>, element_size: usize) {
    hdf5_core::shuffle::unshuffle_into(src, element_size, dst);
}

fn encode_chunk_window<F>(
    start: usize,
    end: usize,
    chunk_bytes: usize,
    parallel_threshold_bytes: u64,
    producer: &F,
) -> Result<Vec<Vec<u8>>>
where
    F: Fn(&mut FilterScratch, usize) -> Result<Vec<u8>> + Sync,
{
    let count = end.saturating_sub(start);
    let count_u64 = u64::try_from(count).unwrap_or(u64::MAX);
    let chunk_bytes_u64 = u64::try_from(chunk_bytes).unwrap_or(u64::MAX);
    let total_work = count_u64.saturating_mul(chunk_bytes_u64);
    #[cfg(feature = "rayon")]
    if count > 1 && total_work >= parallel_threshold_bytes {
        use rayon::prelude::*;
        return (start..end)
            .into_par_iter()
            .map_init(FilterScratch::default, |scratch, idx| {
                producer(scratch, idx)
            })
            .collect::<Result<Vec<_>>>();
    }

    let _ = (total_work, parallel_threshold_bytes);
    let mut scratch = FilterScratch::default();
    let mut results = Vec::with_capacity(count);
    for idx in start..end {
        results.push(producer(&mut scratch, idx)?);
    }
    Ok(results)
}

/// Encode `count` independent chunks produced by `producer(scratch, index)` in
/// bounded windows governed by `config`, delivering each completed window to
/// `sink(batch_start_index, encoded_chunks)` and dropping it before encoding
/// the next window.
///
/// Preserves exact input order deterministically across both sequential and
/// Rayon execution. Returns the number of flushed windows.
pub(crate) fn encode_chunks_batched<F, S>(
    count: usize,
    chunk_bytes: usize,
    config: &CompressionBatchConfig,
    producer: F,
    mut sink: S,
) -> Result<usize>
where
    F: Fn(&mut FilterScratch, usize) -> Result<Vec<u8>> + Sync,
    S: FnMut(usize, Vec<Vec<u8>>) -> Result<()>,
{
    config.validate()?;
    if count == 0 {
        return Ok(0);
    }
    let batch_size = config.resolve_batch_size(chunk_bytes)?;
    let mut start = 0usize;
    let mut batches = 0usize;
    while start < count {
        let end = start.saturating_add(batch_size).min(count);
        let encoded = encode_chunk_window(
            start,
            end,
            chunk_bytes,
            config.parallel_workload_threshold_bytes,
            &producer,
        )?;
        sink(start, encoded)?;
        start = end;
        batches = batches.saturating_add(1);
    }
    Ok(batches)
}

/// Encode `count` independent chunks produced by `producer(scratch, index)`.
///
/// Runs across Rayon worker threads (each with its own reusable
/// [`FilterScratch`]) when `rayon` is enabled, `count > 1`, and the total
/// estimated byte workload exceeds [`DEFAULT_PARALLEL_WORKLOAD_THRESHOLD_BYTES`].
/// Preserves exact input order deterministically.
#[cfg(feature = "planner")]
pub(crate) fn encode_chunks_indexed<F>(
    count: usize,
    chunk_bytes: usize,
    producer: F,
) -> Result<Vec<Vec<u8>>>
where
    F: Fn(&mut FilterScratch, usize) -> Result<Vec<u8>> + Sync,
{
    encode_chunk_window(
        0,
        count,
        chunk_bytes,
        DEFAULT_PARALLEL_WORKLOAD_THRESHOLD_BYTES,
        &producer,
    )
}

fn map_codec_err(err: CodecError) -> Error {
    match err {
        CodecError::Unsupported(msg) => Error::UnsupportedFeature(msg),
        CodecError::Invalid(msg) => Error::InvalidDefinition(msg),
        CodecError::ChecksumMismatch { expected, actual } => Error::InvalidDefinition(format!(
            "checksum mismatch: expected {expected:#010x}, got {actual:#010x}"
        )),
    }
}

#[cfg(feature = "lz4")]
fn lz4_decompress_block(payload: &[u8], expected_len: usize) -> CodecResult<Vec<u8>> {
    lz4_flex::block::decompress(payload, expected_len)
        .map_err(|e| CodecError::Invalid(format!("LZ4 block decode error: {e}")))
}

#[cfg(feature = "lz4")]
fn lz4_compress_block(payload: &[u8]) -> Vec<u8> {
    lz4_flex::block::compress(payload)
}

fn zlib_decompress_block(payload: &[u8], expected_len: usize) -> CodecResult<Vec<u8>> {
    let mut dec = flate2::read::ZlibDecoder::new(payload);
    let mut out = Vec::new();
    out.try_reserve_exact(expected_len.min(payload.len().saturating_mul(1024)))
        .map_err(|_| CodecError::Invalid("Blosc zlib output reservation failed".into()))?;
    dec.by_ref()
        .take((expected_len as u64).saturating_add(1))
        .read_to_end(&mut out)
        .map_err(|e| CodecError::Invalid(format!("Blosc zlib decode error: {e}")))?;
    Ok(out)
}

fn zlib_compress_block(payload: &[u8], clevel: u32) -> CodecResult<Vec<u8>> {
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::new(clevel.min(9)));
    enc.write_all(payload)
        .map_err(|e| CodecError::Invalid(format!("Blosc zlib encode error: {e}")))?;
    enc.finish()
        .map_err(|e| CodecError::Invalid(format!("Blosc zlib finish error: {e}")))
}

fn writer_blosc_codecs<'a>() -> BloscCodecs<'a> {
    #[cfg(feature = "lz4")]
    {
        BloscCodecs {
            lz4_decompress: Some(&lz4_decompress_block),
            lz4_compress: Some(&lz4_compress_block),
            zlib_decompress: Some(&zlib_decompress_block),
            zlib_compress: Some(&zlib_compress_block),
        }
    }
    #[cfg(not(feature = "lz4"))]
    {
        BloscCodecs {
            lz4_decompress: None,
            lz4_compress: None,
            zlib_decompress: Some(&zlib_decompress_block),
            zlib_compress: Some(&zlib_compress_block),
        }
    }
}

/// Parse HDF5 Blosc/Blosc2 `cd_values = [ver, ver_lz, typesize, nbytes, clevel, shuffle, compcode]`.
pub(crate) fn parse_blosc_cd_values(
    cd: &[u32],
    fallback_element_size: usize,
) -> Result<(BloscCname, u32, BloscShuffle, usize, usize)> {
    let typesize = match cd.get(2).copied() {
        Some(ts) if ts > 0 => ts as usize,
        _ => fallback_element_size.max(1),
    };
    let clevel = cd.get(4).copied().unwrap_or(5).min(9);
    let shuffle_raw = cd.get(5).copied().unwrap_or(1);
    let shuffle =
        BloscShuffle::from_v2_int(i64::from(i32::from_ne_bytes(shuffle_raw.to_ne_bytes())))
            .map_err(map_codec_err)?;
    let compcode = cd.get(6).copied().unwrap_or(5); // default zstd when unspecified
    let cname = BloscCname::from_hdf5_compcode(compcode).map_err(map_codec_err)?;
    Ok((cname, clevel, shuffle, typesize, 0))
}

/// Built-in writer filter capabilities exposed for preflight validation and diagnostics.
pub fn supported_filters() -> Vec<FilterCapability> {
    hdf5_core::codec::builtin_filter_capabilities(cfg!(feature = "lz4"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_blosc_cd_values_sign_extends_blosc_auto() {
        let cd_auto = [2u32, 1, 4, 0, 5, (-1i32) as u32, 5];
        let (_c, _l, shuffle, ts, _bs) = parse_blosc_cd_values(&cd_auto, 4).unwrap();
        assert_eq!(shuffle, BloscShuffle::Auto);
        assert_eq!(ts, 4);

        for (raw, expected) in [
            (0u32, BloscShuffle::NoShuffle),
            (1u32, BloscShuffle::Shuffle),
            (2u32, BloscShuffle::BitShuffle),
        ] {
            let cd = [2u32, 1, 4, 0, 5, raw, 5];
            let (_c, _l, got, _ts, _bs) = parse_blosc_cd_values(&cd, 4).unwrap();
            assert_eq!(got, expected);
        }

        assert!(parse_blosc_cd_values(&[2u32, 1, 4, 0, 5, 3, 5], 4).is_err());
        assert!(parse_blosc_cd_values(&[2u32, 1, 4, 0, 5, (-2i32) as u32, 5], 4).is_err());
    }

    #[test]
    fn zstd_filter_honors_complevel_and_achieves_real_compression() {
        let mut raw = Vec::with_capacity(64 * 64 * 4);
        for y in 0..64 {
            for x in 0..64 {
                let val = ((x * 4 + y) % 256) as f32 * 0.25 + 273.15;
                raw.extend_from_slice(&val.to_le_bytes());
            }
        }
        let pipeline_l1 = [
            FilterDescription {
                id: FILTER_SHUFFLE,
                name: Some("shuffle".into()),
                client_data: vec![4],
            },
            FilterDescription {
                id: FILTER_ZSTD,
                name: Some("zstd".into()),
                client_data: vec![1],
            },
        ];
        let pipeline_l9 = [
            FilterDescription {
                id: FILTER_SHUFFLE,
                name: Some("shuffle".into()),
                client_data: vec![4],
            },
            FilterDescription {
                id: FILTER_ZSTD,
                name: Some("zstd".into()),
                client_data: vec![9],
            },
        ];
        let mut scratch = FilterScratch::default();
        let mut enc1 = Vec::new();
        let mut enc9 = Vec::new();
        scratch
            .apply_filters_into(&raw, &pipeline_l1, 4, &mut enc1)
            .unwrap();
        scratch
            .apply_filters_into(&raw, &pipeline_l9, 4, &mut enc9)
            .unwrap();
        assert!(enc1.len() * 2 < raw.len());
        assert!(enc9.len() <= enc1.len());
        assert_eq!(
            reverse_write_filters(&enc1, &pipeline_l1, 0, 4, raw.len()).unwrap(),
            raw
        );
        assert_eq!(
            reverse_write_filters(&enc9, &pipeline_l9, 0, 4, raw.len()).unwrap(),
            raw
        );
    }
}
