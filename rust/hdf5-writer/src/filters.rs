//! HDF5 write filter pipeline with fast word-chunked shuffle, reusable
//! per-thread compression scratch buffers, and optional Rayon chunk parallelism.

use std::io::{Read, Write};
use std::mem::MaybeUninit;

use flate2::{write::ZlibEncoder, Compression};
use hdf5_core::{fletcher32, FilterDescription, FILTER_DEFLATE, FILTER_FLETCHER32, FILTER_SHUFFLE};

use crate::{Error, Result};

/// Minimum total uncompressed chunk workload (in bytes) before dispatching
/// chunk encoding across the Rayon thread pool.
#[cfg(feature = "rayon")]
pub(crate) const PARALLEL_WORKLOAD_THRESHOLD_BYTES: u64 = 64 * 1024;

/// Block size (in elements) for the generic-width shuffle/unshuffle fallback,
/// chosen to keep source and destination stripes resident in L1 cache.
const GENERIC_SHUFFLE_BLOCK_ELEMS: usize = 64;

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

    /// Encode `input` through `filters` into a freshly sized `Vec<u8>`.
    ///
    /// Intermediate stages reuse `self`'s scratch buffers and zlib state.
    pub(crate) fn apply_filters(
        &mut self,
        input: &[u8],
        filters: &[FilterDescription],
        element_size: usize,
    ) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        self.apply_filters_into(input, filters, element_size, &mut out)?;
        Ok(out)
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
        other => Err(Error::UnsupportedFeature(format!(
            "HDF5 filter id {other} is not implemented for writing"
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
    let mut current = stored.to_vec();
    for (idx, filter) in filters.iter().enumerate().rev() {
        if idx < 32 && ((filter_mask >> idx) & 1) != 0 {
            continue;
        }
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
            FILTER_DEFLATE => inflate_chunk(&current, expected_len)?,
            FILTER_SHUFFLE => {
                let width = shuffle_width(filter, element_size)?;
                let mut out = Vec::new();
                unshuffle_into(&current, &mut out, width);
                out
            }
            other => {
                return Err(Error::UnsupportedFeature(format!(
                    "HDF5 filter id {other} is not implemented for region updates"
                )));
            }
        };
    }
    Ok(current)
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
    let encoder = match slot.as_mut() {
        Some(existing) => {
            let mut buf = std::mem::take(dst);
            buf.clear();
            let _ = existing.reset(buf);
            existing
        }
        None => {
            let mut buf = std::mem::take(dst);
            buf.clear();
            slot.insert(ZlibEncoder::new(buf, Compression::new(level)))
        }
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

/// Byte-shuffle `src` into `dst` using cache-friendly fast paths for 2-, 4-,
/// and 8-byte elements and a tiled fallback for arbitrary widths.
pub(crate) fn shuffle_into(src: &[u8], dst: &mut Vec<u8>, element_size: usize) {
    dst.clear();
    dst.reserve(src.len());
    if element_size <= 1 || src.len() < element_size {
        dst.extend_from_slice(src);
        return;
    }

    let n_elements = src.len() / element_size;
    let complete = n_elements * element_size;
    let out = &mut dst.spare_capacity_mut()[..src.len()];

    match element_size {
        2 => shuffle_2(&src[..complete], &mut out[..complete], n_elements),
        4 => shuffle_4(&src[..complete], &mut out[..complete], n_elements),
        8 => shuffle_8(&src[..complete], &mut out[..complete], n_elements),
        _ => shuffle_generic(
            &src[..complete],
            &mut out[..complete],
            element_size,
            n_elements,
        ),
    }

    if complete < src.len() {
        copy_tail_uninit(&src[complete..], &mut out[complete..]);
    }
    // SAFETY: `0..complete` was written by the matching shuffle kernel and
    // `complete..src.len()` was initialized by `copy_tail_uninit`.
    unsafe { dst.set_len(src.len()) };
}

fn copy_tail_uninit(src: &[u8], dst: &mut [MaybeUninit<u8>]) {
    if !src.is_empty() {
        // SAFETY: `src.len() == dst.len()` and borrows are disjoint.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().cast::<u8>(), src.len());
        }
    }
}

fn shuffle_2(src: &[u8], dst: &mut [MaybeUninit<u8>], n: usize) {
    let (p0, p1) = dst.split_at_mut(n);
    for (i, elem) in src.chunks_exact(2).enumerate() {
        p0[i].write(elem[0]);
        p1[i].write(elem[1]);
    }
}

fn shuffle_4(src: &[u8], dst: &mut [MaybeUninit<u8>], n: usize) {
    let (p0, rest) = dst.split_at_mut(n);
    let (p1, rest) = rest.split_at_mut(n);
    let (p2, p3) = rest.split_at_mut(n);
    let mut i = 0usize;
    for block in src.chunks_exact(32) {
        for k in 0..8 {
            let base = k * 4;
            p0[i + k].write(block[base]);
            p1[i + k].write(block[base + 1]);
            p2[i + k].write(block[base + 2]);
            p3[i + k].write(block[base + 3]);
        }
        i += 8;
    }
    for elem in src[i * 4..].chunks_exact(4) {
        p0[i].write(elem[0]);
        p1[i].write(elem[1]);
        p2[i].write(elem[2]);
        p3[i].write(elem[3]);
        i += 1;
    }
}

fn shuffle_8(src: &[u8], dst: &mut [MaybeUninit<u8>], n: usize) {
    let (p0, rest) = dst.split_at_mut(n);
    let (p1, rest) = rest.split_at_mut(n);
    let (p2, rest) = rest.split_at_mut(n);
    let (p3, rest) = rest.split_at_mut(n);
    let (p4, rest) = rest.split_at_mut(n);
    let (p5, rest) = rest.split_at_mut(n);
    let (p6, p7) = rest.split_at_mut(n);
    let mut i = 0usize;
    for block in src.chunks_exact(64) {
        for k in 0..8 {
            let base = k * 8;
            p0[i + k].write(block[base]);
            p1[i + k].write(block[base + 1]);
            p2[i + k].write(block[base + 2]);
            p3[i + k].write(block[base + 3]);
            p4[i + k].write(block[base + 4]);
            p5[i + k].write(block[base + 5]);
            p6[i + k].write(block[base + 6]);
            p7[i + k].write(block[base + 7]);
        }
        i += 8;
    }
    for elem in src[i * 8..].chunks_exact(8) {
        p0[i].write(elem[0]);
        p1[i].write(elem[1]);
        p2[i].write(elem[2]);
        p3[i].write(elem[3]);
        p4[i].write(elem[4]);
        p5[i].write(elem[5]);
        p6[i].write(elem[6]);
        p7[i].write(elem[7]);
        i += 1;
    }
}

fn shuffle_generic(src: &[u8], dst: &mut [MaybeUninit<u8>], width: usize, n: usize) {
    let mut start = 0usize;
    while start < n {
        let end = (start + GENERIC_SHUFFLE_BLOCK_ELEMS).min(n);
        for byte_idx in 0..width {
            let dst_base = byte_idx * n;
            for elem in start..end {
                dst[dst_base + elem].write(src[elem * width + byte_idx]);
            }
        }
        start = end;
    }
}

/// Inverse byte-shuffle into `dst` (for single-chunk read-modify-write during
/// partial-chunk region updates).
pub(crate) fn unshuffle_into(src: &[u8], dst: &mut Vec<u8>, element_size: usize) {
    dst.clear();
    dst.reserve(src.len());
    if element_size <= 1 || src.len() < element_size {
        dst.extend_from_slice(src);
        return;
    }
    let n = src.len() / element_size;
    let complete = n * element_size;
    let dst_uninit = &mut dst.spare_capacity_mut()[..src.len()];
    match element_size {
        2 => {
            let (p0, p1) = src[..complete].split_at(n);
            for (i, out) in dst_uninit[..complete].chunks_exact_mut(2).enumerate() {
                out[0].write(p0[i]);
                out[1].write(p1[i]);
            }
        }
        4 => {
            let (p0, rest) = src[..complete].split_at(n);
            let (p1, rest) = rest.split_at(n);
            let (p2, p3) = rest.split_at(n);
            for (i, out) in dst_uninit[..complete].chunks_exact_mut(4).enumerate() {
                out[0].write(p0[i]);
                out[1].write(p1[i]);
                out[2].write(p2[i]);
                out[3].write(p3[i]);
            }
        }
        8 => {
            let (p0, rest) = src[..complete].split_at(n);
            let (p1, rest) = rest.split_at(n);
            let (p2, rest) = rest.split_at(n);
            let (p3, rest) = rest.split_at(n);
            let (p4, rest) = rest.split_at(n);
            let (p5, rest) = rest.split_at(n);
            let (p6, p7) = rest.split_at(n);
            for (i, out) in dst_uninit[..complete].chunks_exact_mut(8).enumerate() {
                out[0].write(p0[i]);
                out[1].write(p1[i]);
                out[2].write(p2[i]);
                out[3].write(p3[i]);
                out[4].write(p4[i]);
                out[5].write(p5[i]);
                out[6].write(p6[i]);
                out[7].write(p7[i]);
            }
        }
        _ => {
            for (elem, out) in dst_uninit[..complete]
                .chunks_exact_mut(element_size)
                .enumerate()
            {
                for (byte_idx, slot) in out.iter_mut().enumerate() {
                    slot.write(src[byte_idx * n + elem]);
                }
            }
        }
    }
    if complete < src.len() {
        copy_tail_uninit(&src[complete..], &mut dst_uninit[complete..]);
    }
    // SAFETY: `0..complete` was initialized element-by-element and
    // `complete..src.len()` was initialized by `copy_tail_uninit`.
    unsafe { dst.set_len(src.len()) };
}

/// Encode `count` independent chunks produced by `producer(scratch, index)`.
///
/// Runs across Rayon worker threads (each with its own reusable
/// [`FilterScratch`]) when `rayon` is enabled, `count > 1`, and the total
/// estimated byte workload exceeds [`PARALLEL_WORKLOAD_THRESHOLD_BYTES`].
/// Preserves exact input order deterministically.
pub(crate) fn encode_chunks_indexed<F>(
    count: usize,
    chunk_bytes: usize,
    producer: F,
) -> Result<Vec<Vec<u8>>>
where
    F: Fn(&mut FilterScratch, usize) -> Result<Vec<u8>> + Sync,
{
    let count_u64 = u64::try_from(count).unwrap_or(u64::MAX);
    let chunk_bytes_u64 = u64::try_from(chunk_bytes).unwrap_or(u64::MAX);
    let total_work = count_u64.saturating_mul(chunk_bytes_u64);
    #[cfg(feature = "rayon")]
    if count > 1 && total_work >= PARALLEL_WORKLOAD_THRESHOLD_BYTES {
        use rayon::prelude::*;
        return (0..count)
            .into_par_iter()
            .map_init(FilterScratch::default, |scratch, idx| {
                producer(scratch, idx)
            })
            .collect::<Result<Vec<_>>>();
    }

    let _ = total_work;
    let mut scratch = FilterScratch::default();
    let mut results = Vec::with_capacity(count);
    for idx in 0..count {
        results.push(producer(&mut scratch, idx)?);
    }
    Ok(results)
}

/// Encode a slice of raw chunk byte slices in parallel (preserving order).
pub(crate) fn encode_chunk_slice(
    raw_chunks: &[&[u8]],
    filters: &[FilterDescription],
    element_size: usize,
    chunk_bytes: usize,
) -> Result<Vec<Vec<u8>>> {
    encode_chunks_indexed(raw_chunks.len(), chunk_bytes, |scratch, idx| {
        let raw = raw_chunks[idx];
        if raw.len() != chunk_bytes {
            return Err(Error::InvalidDefinition(format!(
                "chunk byte length mismatch: expected {chunk_bytes}, got {}",
                raw.len()
            )));
        }
        scratch.apply_filters(raw, filters, element_size)
    })
}
