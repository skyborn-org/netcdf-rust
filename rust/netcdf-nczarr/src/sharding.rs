//! Zarr v3 `sharding_indexed` codec with minimal range-fetch reading and shard encoding.

use crate::codec::{decode_pipeline, encode_pipeline, CodecLimits, CodecRegistry, CodecSpec};
use crate::dtype::Endian;
use crate::error::{Error, Result};
use crate::io_util::{
    checked_div_ceil_u64, checked_product_usize, ensure_decoded_len, ravel_with_strides,
    read_u64_le, row_major_strides, slice_range,
};
use crate::store::{ByteRange, ZarrStore};
use serde_json::{json, Value};
#[cfg(feature = "rayon")]
use std::sync::Mutex;

const EMPTY_ENTRY: u64 = u64::MAX;
const INDEX_PAIR_BYTES: usize = 16;

/// Minimum inner chunk count before parallelizing inner chunk compression inside a shard.
pub(crate) const MIN_PARALLEL_INNER_ENCODES: usize = 4;

/// Decoded shard index mapping flat inner-chunk slots to `(offset, nbytes)`.
pub type ShardIndex = Vec<Option<(u64, u64)>>;

/// Placement of the shard index inside a shard object.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IndexLocation {
    Start,
    #[default]
    End,
}

impl IndexLocation {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "start" => Ok(Self::Start),
            "end" => Ok(Self::End),
            other => Err(Error::InvalidMetadata(format!(
                "unsupported sharding index_location '{other}'"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Start => "start",
            Self::End => "end",
        }
    }
}

/// Configuration for the Zarr v3 `sharding_indexed` codec.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardingConfig {
    /// Inner chunk shape dividing the outer shard shape evenly.
    pub chunk_shape: Vec<u64>,
    /// Ordered inner-chunk codec pipeline (array->bytes->bytes).
    pub codecs: Vec<CodecSpec>,
    /// Ordered shard index codec pipeline (typically `[bytes(little), crc32c]`).
    pub index_codecs: Vec<CodecSpec>,
    /// Whether the encoded index sits at the `"start"` or `"end"` of each shard.
    pub index_location: IndexLocation,
}

impl ShardingConfig {
    /// Parse a `sharding_indexed` codec configuration JSON object.
    pub fn from_v3_json(cfg: &Value, registry: &CodecRegistry) -> Result<Self> {
        let chunk_arr = cfg
            .get("chunk_shape")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                Error::InvalidMetadata("sharding_indexed missing 'chunk_shape' array".into())
            })?;
        let mut chunk_shape = Vec::with_capacity(chunk_arr.len());
        for v in chunk_arr {
            let d = v.as_u64().filter(|&n| n > 0).ok_or_else(|| {
                Error::InvalidMetadata("sharding chunk_shape entries must be positive ints".into())
            })?;
            chunk_shape.push(d);
        }

        let codecs_arr = cfg.get("codecs").and_then(Value::as_array).ok_or_else(|| {
            Error::InvalidMetadata("sharding_indexed missing 'codecs' array".into())
        })?;
        let mut codecs = Vec::with_capacity(codecs_arr.len());
        for item in codecs_arr {
            codecs.push(CodecSpec::from_v3_json_with_ndim(
                item,
                Some(chunk_shape.len()),
                registry,
            )?);
        }

        let index_codecs = if let Some(arr) = cfg.get("index_codecs").and_then(Value::as_array) {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                out.push(CodecSpec::from_v3_json(item, registry)?);
            }
            out
        } else {
            vec![
                CodecSpec::Bytes {
                    endian: Endian::Little,
                },
                CodecSpec::Crc32c,
            ]
        };

        let index_location = match cfg.get("index_location").and_then(Value::as_str) {
            Some(s) => IndexLocation::parse(s)?,
            None => IndexLocation::End,
        };

        Ok(Self {
            chunk_shape,
            codecs,
            index_codecs,
            index_location,
        })
    }

    /// Serialize as a Zarr v3 `sharding_indexed` codec object.
    pub fn to_v3_json(&self) -> Result<Value> {
        let codecs: Result<Vec<Value>> = self.codecs.iter().map(CodecSpec::to_v3_json).collect();
        let index_codecs: Result<Vec<Value>> = self
            .index_codecs
            .iter()
            .map(CodecSpec::to_v3_json)
            .collect();
        Ok(json!({
            "name": "sharding_indexed",
            "configuration": {
                "chunk_shape": self.chunk_shape,
                "codecs": codecs?,
                "index_codecs": index_codecs?,
                "index_location": self.index_location.as_str(),
            }
        }))
    }

    /// Compute inner chunk grid shape `(chunks_per_shard)` and verify exact divisibility.
    pub fn chunks_per_shard(&self, shard_shape: &[u64]) -> Result<Vec<usize>> {
        if self.chunk_shape.len() != shard_shape.len() {
            return Err(Error::InvalidShape(format!(
                "sharding chunk_shape rank {} != shard shape rank {}",
                self.chunk_shape.len(),
                shard_shape.len()
            )));
        }
        let mut grid = Vec::with_capacity(shard_shape.len());
        for (&s, &c) in shard_shape.iter().zip(self.chunk_shape.iter()) {
            let count = checked_div_ceil_u64(s, c, "sharding grid")?;
            if s % c != 0 {
                return Err(Error::InvalidShape(format!(
                    "shard extent {s} is not evenly divisible by inner chunk extent {c}"
                )));
            }
            let count_usize = usize::try_from(count)
                .map_err(|_| Error::InvalidShape("inner chunk grid exceeds usize".into()))?;
            grid.push(count_usize);
        }
        Ok(grid)
    }

    /// Compute encoded byte size of the fixed-length shard index.
    pub fn encoded_index_len(&self, shard_shape: &[u64]) -> Result<u64> {
        let grid = self.chunks_per_shard(shard_shape)?;
        let n_chunks = grid
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| Error::InvalidShape("shard index entry count overflow".into()))?;
        let mut bytes = n_chunks
            .checked_mul(INDEX_PAIR_BYTES)
            .ok_or_else(|| Error::InvalidShape("shard index byte size overflow".into()))?;
        for codec in &self.index_codecs {
            match codec {
                CodecSpec::Bytes { .. } => {}
                CodecSpec::Crc32c => {
                    bytes = bytes
                        .checked_add(4)
                        .ok_or_else(|| Error::InvalidShape("shard index CRC overflow".into()))?;
                }
                other => {
                    return Err(Error::UnsupportedCodec(format!(
                        "unsupported shard index codec {other:?} (expected bytes / crc32c)"
                    )));
                }
            }
        }
        Ok(bytes as u64)
    }

    /// Decode a raw shard index payload into `(offset, nbytes)` pairs (`None` marks empty chunks).
    pub fn decode_index(
        &self,
        raw_index: &[u8],
        shard_shape: &[u64],
        limits: &CodecLimits,
        registry: &CodecRegistry,
    ) -> Result<ShardIndex> {
        let grid = self.chunks_per_shard(shard_shape)?;
        let n_chunks = grid
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| Error::InvalidShape("shard index entry count overflow".into()))?;
        let expected_bytes = n_chunks
            .checked_mul(INDEX_PAIR_BYTES)
            .ok_or_else(|| Error::InvalidShape("shard index size overflow".into()))?;
        let decoded = decode_pipeline(
            raw_index.to_vec(),
            &self.index_codecs,
            &[n_chunks, 2],
            8,
            Some(expected_bytes),
            limits,
            registry,
        )?;
        if decoded.len() != expected_bytes {
            return Err(Error::InvalidMetadata(format!(
                "shard index decoded to {} bytes, expected {expected_bytes}",
                decoded.len()
            )));
        }
        let mut entries = Vec::with_capacity(n_chunks);
        for i in 0..n_chunks {
            let off = read_u64_le(&decoded, i * 16, "shard index offset")?;
            let nbytes = read_u64_le(&decoded, i * 16 + 8, "shard index nbytes")?;
            if off == EMPTY_ENTRY && nbytes == EMPTY_ENTRY {
                entries.push(None);
            } else {
                off.checked_add(nbytes)
                    .ok_or_else(|| Error::InvalidMetadata("shard entry offset overflow".into()))?;
                entries.push(Some((off, nbytes)));
            }
        }
        Ok(entries)
    }

    /// Build the [`ByteRange`] covering the encoded shard index for `shard_shape`.
    pub fn index_byte_range(&self, shard_shape: &[u64]) -> Result<ByteRange> {
        let idx_len = self.encoded_index_len(shard_shape)?;
        Ok(match self.index_location {
            IndexLocation::Start => ByteRange::new(0, idx_len),
            IndexLocation::End => ByteRange::Suffix(idx_len),
        })
    }

    /// Load and decode the shard index once for a shard object.
    ///
    /// Returns `Ok(None)` when the shard object does not exist.
    pub fn fetch_index(
        &self,
        store: &dyn ZarrStore,
        shard_key: &str,
        shard_shape: &[u64],
        limits: &CodecLimits,
        registry: &CodecRegistry,
    ) -> Result<Option<ShardIndex>> {
        let idx_len = self.encoded_index_len(shard_shape)?;
        let idx_range = self.index_byte_range(shard_shape)?;
        let Some(raw_index) = store.get_range(shard_key, idx_range)? else {
            return Ok(None);
        };
        if u64::try_from(raw_index.len()).ok() != Some(idx_len) {
            return Err(Error::InvalidMetadata(format!(
                "truncated shard index for '{shard_key}': got {} bytes, expected {idx_len}",
                raw_index.len()
            )));
        }
        self.decode_index(&raw_index, shard_shape, limits, registry)
            .map(Some)
    }

    fn resolve_inner_entry(
        &self,
        shard_shape: &[u64],
        index: &[Option<(u64, u64)>],
        inner_coords: &[usize],
        limits: &CodecLimits,
    ) -> Result<Option<(u64, u64)>> {
        let grid = self.chunks_per_shard(shard_shape)?;
        if inner_coords.len() != grid.len() {
            return Err(Error::InvalidShape(format!(
                "inner chunk coords rank {} != grid rank {}",
                inner_coords.len(),
                grid.len()
            )));
        }
        for (&c, &dim) in inner_coords.iter().zip(grid.iter()) {
            if c >= dim {
                return Err(Error::InvalidShape(format!(
                    "inner chunk index {c} out of bounds for grid extent {dim}"
                )));
            }
        }
        let strides = row_major_strides(&grid)?;
        let flat = ravel_with_strides(inner_coords, &strides)?;
        let Some(&(off, nbytes)) = index.get(flat).and_then(Option::as_ref) else {
            return Ok(None);
        };
        if nbytes > limits.max_chunk_bytes as u64 {
            return Err(Error::Codec(format!(
                "inner chunk encoded size {nbytes} exceeds max_chunk_bytes {}",
                limits.max_chunk_bytes
            )));
        }
        let end = off
            .checked_add(nbytes)
            .ok_or_else(|| Error::InvalidShape("inner chunk range overflow".into()))?;
        Ok(Some((off, end)))
    }

    fn decode_inner_payload(
        &self,
        raw_chunk: Vec<u8>,
        elem_size: usize,
        limits: &CodecLimits,
        registry: &CodecRegistry,
    ) -> Result<Vec<u8>> {
        let inner_shape_usize: Vec<usize> = self
            .chunk_shape
            .iter()
            .map(|&d| {
                usize::try_from(d)
                    .map_err(|_| Error::InvalidShape("inner chunk dim exceeds usize".into()))
            })
            .collect::<Result<_>>()?;
        let expected_bytes = checked_product_usize(&self.chunk_shape, "inner chunk elements")?
            .checked_mul(elem_size)
            .ok_or_else(|| Error::InvalidShape("inner chunk byte size overflow".into()))?;
        let decoded = decode_pipeline(
            raw_chunk,
            &self.codecs,
            &inner_shape_usize,
            elem_size,
            Some(expected_bytes),
            limits,
            registry,
        )?;
        ensure_decoded_len("inner chunk", decoded.len(), expected_bytes)?;
        Ok(decoded)
    }

    /// Decode the shard index from an already-fetched, outer-codec-decoded shard buffer.
    pub(crate) fn decode_index_from_shard_bytes(
        &self,
        shard_bytes: &[u8],
        shard_shape: &[u64],
        limits: &CodecLimits,
        registry: &CodecRegistry,
    ) -> Result<ShardIndex> {
        let idx_len = usize::try_from(self.encoded_index_len(shard_shape)?)
            .map_err(|_| Error::InvalidShape("shard index length exceeds usize".into()))?;
        if shard_bytes.len() < idx_len {
            return Err(Error::InvalidMetadata(format!(
                "truncated shard buffer: got {} bytes, need index of {idx_len}",
                shard_bytes.len()
            )));
        }
        let raw_index = match self.index_location {
            IndexLocation::Start => &shard_bytes[..idx_len],
            IndexLocation::End => &shard_bytes[shard_bytes.len() - idx_len..],
        };
        self.decode_index(raw_index, shard_shape, limits, registry)
    }

    /// Decode one inner chunk from an already-fetched, outer-codec-decoded shard buffer.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal shard buffer inner-chunk decoder"
    )]
    pub(crate) fn decode_inner_chunk_from_shard_bytes(
        &self,
        shard_bytes: &[u8],
        shard_shape: &[u64],
        index: &[Option<(u64, u64)>],
        inner_coords: &[usize],
        elem_size: usize,
        limits: &CodecLimits,
        registry: &CodecRegistry,
    ) -> Result<Option<Vec<u8>>> {
        let Some((off, end)) =
            self.resolve_inner_entry(shard_shape, index, inner_coords, limits)?
        else {
            return Ok(None);
        };
        let start = usize::try_from(off)
            .map_err(|_| Error::InvalidShape("inner chunk offset exceeds usize".into()))?;
        let span = usize::try_from(end - off)
            .map_err(|_| Error::InvalidShape("inner chunk length exceeds usize".into()))?;
        let raw = slice_range(shard_bytes, start, span, "shard inner chunk")?.to_vec();
        self.decode_inner_payload(raw, elem_size, limits, registry)
            .map(Some)
    }

    /// Resolve the [`ByteRange`] of an inner chunk from a decoded [`ShardIndex`].
    ///
    /// Returns `Ok(None)` when the inner chunk slot is empty.
    pub fn inner_chunk_byte_range(
        &self,
        shard_shape: &[u64],
        index: &[Option<(u64, u64)>],
        inner_coords: &[usize],
        limits: &CodecLimits,
    ) -> Result<Option<ByteRange>> {
        let Some((off, end)) =
            self.resolve_inner_entry(shard_shape, index, inner_coords, limits)?
        else {
            return Ok(None);
        };
        Ok(Some(ByteRange::new(off, end)))
    }

    /// Decode raw encoded inner-chunk bytes into native-endian C-order bytes.
    pub fn decode_inner_chunk_bytes(
        &self,
        raw_chunk: Vec<u8>,
        elem_size: usize,
        limits: &CodecLimits,
        registry: &CodecRegistry,
    ) -> Result<Vec<u8>> {
        self.decode_inner_payload(raw_chunk, elem_size, limits, registry)
    }

    /// Fetch a single inner chunk using a pre-decoded shard index (1 byte-range fetch).
    #[expect(
        clippy::too_many_arguments,
        reason = "public shard inner-chunk fetch API"
    )]
    pub fn fetch_inner_chunk_with_index(
        &self,
        store: &dyn ZarrStore,
        shard_key: &str,
        shard_shape: &[u64],
        index: &[Option<(u64, u64)>],
        inner_coords: &[usize],
        elem_size: usize,
        limits: &CodecLimits,
        registry: &CodecRegistry,
    ) -> Result<Option<Vec<u8>>> {
        let Some(range) = self.inner_chunk_byte_range(shard_shape, index, inner_coords, limits)?
        else {
            return Ok(None);
        };
        let Some(raw_chunk) = store.get_range(shard_key, range)? else {
            return Ok(None);
        };
        self.decode_inner_chunk_bytes(raw_chunk, elem_size, limits, registry)
            .map(Some)
    }

    /// Fetch only the shard index and the single requested inner chunk byte range.
    ///
    /// Returns `Ok(None)` if either the shard object or the requested inner chunk is empty.
    #[expect(
        clippy::too_many_arguments,
        reason = "public shard inner-chunk fetch API"
    )]
    pub fn fetch_inner_chunk(
        &self,
        store: &dyn ZarrStore,
        shard_key: &str,
        shard_shape: &[u64],
        inner_coords: &[usize],
        elem_size: usize,
        limits: &CodecLimits,
        registry: &CodecRegistry,
    ) -> Result<Option<Vec<u8>>> {
        let Some(index) = self.fetch_index(store, shard_key, shard_shape, limits, registry)? else {
            return Ok(None);
        };
        self.fetch_inner_chunk_with_index(
            store,
            shard_key,
            shard_shape,
            &index,
            inner_coords,
            elem_size,
            limits,
            registry,
        )
    }

    /// Encode a map of inner chunks (`flat_idx -> raw native-endian bytes`) into a complete shard.
    pub fn encode_shard(
        &self,
        shard_shape: &[u64],
        inner_chunks: &[Option<Vec<u8>>],
        elem_size: usize,
        registry: &CodecRegistry,
    ) -> Result<Vec<u8>> {
        self.encode_shard_owned(shard_shape, inner_chunks.to_vec(), elem_size, registry)
    }

    /// Encode owned inner chunk buffers into a complete shard without cloning inner payloads.
    pub fn encode_shard_owned(
        &self,
        shard_shape: &[u64],
        inner_chunks: Vec<Option<Vec<u8>>>,
        elem_size: usize,
        registry: &CodecRegistry,
    ) -> Result<Vec<u8>> {
        self.encode_shard_owned_with_parallelism(
            shard_shape,
            inner_chunks,
            elem_size,
            registry,
            true,
        )
    }

    /// Encode owned inner chunk buffers into a complete shard, optionally parallelizing
    /// inner-chunk compression when `allow_parallel` is true and inner chunk count meets
    /// [`MIN_PARALLEL_INNER_ENCODES`].
    pub(crate) fn encode_shard_owned_with_parallelism(
        &self,
        shard_shape: &[u64],
        inner_chunks: Vec<Option<Vec<u8>>>,
        elem_size: usize,
        registry: &CodecRegistry,
        allow_parallel: bool,
    ) -> Result<Vec<u8>> {
        let grid = self.chunks_per_shard(shard_shape)?;
        let n_chunks = grid
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| Error::InvalidShape("shard chunk count overflow".into()))?;
        if inner_chunks.len() != n_chunks {
            return Err(Error::InvalidShape(format!(
                "expected {n_chunks} inner chunk slots, got {}",
                inner_chunks.len()
            )));
        }
        let inner_shape_usize: Vec<usize> = self
            .chunk_shape
            .iter()
            .map(|&d| {
                usize::try_from(d)
                    .map_err(|_| Error::InvalidShape("inner chunk dim exceeds usize".into()))
            })
            .collect::<Result<_>>()?;
        let idx_len = usize::try_from(self.encoded_index_len(shard_shape)?)
            .map_err(|_| Error::InvalidShape("shard index length exceeds usize".into()))?;
        let base_offset = match self.index_location {
            IndexLocation::Start => u64::try_from(idx_len)
                .map_err(|_| Error::InvalidShape("shard index length exceeds u64".into()))?,
            IndexLocation::End => 0u64,
        };

        let index_bytes = n_chunks
            .checked_mul(INDEX_PAIR_BYTES)
            .ok_or_else(|| Error::InvalidShape("shard index size overflow".into()))?;
        let mut payload = Vec::new();
        let mut raw_index = vec![0u8; index_bytes];

        let parallelize_inner = {
            #[cfg(feature = "rayon")]
            {
                allow_parallel
                    && n_chunks >= MIN_PARALLEL_INNER_ENCODES
                    && netcdf_planner::should_parallelize(n_chunks, MIN_PARALLEL_INNER_ENCODES)
            }
            #[cfg(not(feature = "rayon"))]
            {
                let _ = allow_parallel;
                false
            }
        };

        if parallelize_inner {
            #[cfg(feature = "rayon")]
            {
                let slots: Vec<Mutex<Option<Vec<u8>>>> =
                    inner_chunks.into_iter().map(Mutex::new).collect();
                let encoded_slots: Vec<Option<Vec<u8>>> =
                    netcdf_parallel::par_try_map_indexed_safe(n_chunks, &|i| {
                        let chunk_opt = slots
                            .get(i)
                            .and_then(|m| m.lock().unwrap_or_else(|e| e.into_inner()).take());
                        match chunk_opt {
                            Some(chunk_bytes) => encode_pipeline(
                                chunk_bytes,
                                &self.codecs,
                                &inner_shape_usize,
                                elem_size,
                                registry,
                            )
                            .map(Some),
                            None => Ok(None),
                        }
                    })?;
                for (i, encoded_opt) in encoded_slots.into_iter().enumerate() {
                    append_encoded_shard_entry(
                        i,
                        encoded_opt.as_deref(),
                        base_offset,
                        &mut payload,
                        &mut raw_index,
                    )?;
                }
            }
        } else {
            for (i, slot) in inner_chunks.into_iter().enumerate() {
                let encoded_opt = match slot {
                    Some(chunk_bytes) => Some(encode_pipeline(
                        chunk_bytes,
                        &self.codecs,
                        &inner_shape_usize,
                        elem_size,
                        registry,
                    )?),
                    None => None,
                };
                append_encoded_shard_entry(
                    i,
                    encoded_opt.as_deref(),
                    base_offset,
                    &mut payload,
                    &mut raw_index,
                )?;
            }
        }

        let encoded_index =
            encode_pipeline(raw_index, &self.index_codecs, &[n_chunks, 2], 8, registry)?;
        if encoded_index.len() != idx_len {
            return Err(Error::InvalidMetadata(format!(
                "encoded shard index length {} != expected {idx_len}",
                encoded_index.len()
            )));
        }

        let total_shard_len = idx_len
            .checked_add(payload.len())
            .ok_or_else(|| Error::InvalidShape("shard total byte size overflow".into()))?;
        let mut shard = Vec::with_capacity(total_shard_len);
        match self.index_location {
            IndexLocation::Start => {
                shard.extend_from_slice(&encoded_index);
                shard.extend_from_slice(&payload);
            }
            IndexLocation::End => {
                shard.extend_from_slice(&payload);
                shard.extend_from_slice(&encoded_index);
            }
        }
        Ok(shard)
    }
}

fn append_encoded_shard_entry(
    flat_idx: usize,
    encoded_opt: Option<&[u8]>,
    base_offset: u64,
    payload: &mut Vec<u8>,
    raw_index: &mut [u8],
) -> Result<()> {
    let entry_off = flat_idx
        .checked_mul(INDEX_PAIR_BYTES)
        .ok_or_else(|| Error::InvalidShape("shard index entry offset overflow".into()))?;
    if let Some(encoded) = encoded_opt {
        let payload_len_u64 = u64::try_from(payload.len())
            .map_err(|_| Error::InvalidShape("shard payload length exceeds u64".into()))?;
        let offset = base_offset
            .checked_add(payload_len_u64)
            .ok_or_else(|| Error::InvalidShape("shard payload offset overflow".into()))?;
        let nbytes = u64::try_from(encoded.len())
            .map_err(|_| Error::InvalidShape("encoded inner chunk length exceeds u64".into()))?;
        raw_index[entry_off..entry_off + 8].copy_from_slice(&offset.to_le_bytes());
        raw_index[entry_off + 8..entry_off + 16].copy_from_slice(&nbytes.to_le_bytes());
        payload.extend_from_slice(encoded);
    } else {
        raw_index[entry_off..entry_off + 8].copy_from_slice(&EMPTY_ENTRY.to_le_bytes());
        raw_index[entry_off + 8..entry_off + 16].copy_from_slice(&EMPTY_ENTRY.to_le_bytes());
    }
    Ok(())
}
