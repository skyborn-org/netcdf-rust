//! Unified codec specifications, limits, pluggable registry, and Zarr v2/v3 encode/decode pipelines.

pub mod blosc;
pub mod zstd;

use crate::checksum::{crc32c, fletcher32};
use crate::dtype::Endian;
use crate::error::{Error, Result};
use crate::io_util::{row_major_strides, swap_endian_in_place};
use blosc::{BloscCname, BloscShuffle};
use flate2::read::{GzDecoder, ZlibDecoder};
use flate2::write::{GzEncoder, ZlibEncoder};
use flate2::Compression;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::sync::Arc;

/// Configurable resource guards enforced against untrusted metadata, chunks, and archives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CodecLimits {
    /// Maximum allowed decompressed chunk size in bytes.
    pub max_chunk_bytes: usize,
    /// Maximum allowed metadata JSON object size in bytes.
    pub max_metadata_bytes: usize,
    /// Maximum allowed single ZIP entry uncompressed size in bytes.
    pub max_zip_entry_bytes: usize,
    /// Maximum allowed entry count inside a ZIP central directory.
    pub max_zip_entries: usize,
}

impl Default for CodecLimits {
    fn default() -> Self {
        Self {
            max_chunk_bytes: 256 * 1024 * 1024,
            max_metadata_bytes: 64 * 1024 * 1024,
            max_zip_entry_bytes: 256 * 1024 * 1024,
            max_zip_entries: 1_000_000,
        }
    }
}

/// Pluggable custom codec trait registered inside [`CodecRegistry`].
pub trait CustomCodec: Send + Sync {
    /// Codec identifier matching the JSON `"id"` (v2) or `"name"` (v3) field.
    fn id(&self) -> &str;
    /// Encode raw chunk bytes using the JSON configuration.
    fn encode(&self, input: &[u8], config: &Value) -> Result<Vec<u8>>;
    /// Decode chunk bytes using the JSON configuration and resource limits.
    fn decode(
        &self,
        input: &[u8],
        config: &Value,
        expected_len: Option<usize>,
        limits: &CodecLimits,
    ) -> Result<Vec<u8>>;
}

/// Registry mapping custom filter/compressor names to user-provided implementations.
#[derive(Default, Clone)]
pub struct CodecRegistry {
    custom: HashMap<String, Arc<dyn CustomCodec>>,
}

impl CodecRegistry {
    /// Create an empty registry (built-in codecs are always available).
    pub fn new() -> Self {
        Self::default()
    }

    /// Register or replace a custom codec implementation.
    pub fn register(&mut self, codec: Arc<dyn CustomCodec>) {
        self.custom.insert(codec.id().to_string(), codec);
    }

    /// Look up a custom codec by id.
    pub fn get(&self, id: &str) -> Option<&Arc<dyn CustomCodec>> {
        self.custom.get(id)
    }
}

/// Normalized codec specification used across Zarr v2 (`filters`/`compressor`) and Zarr v3 (`codecs`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CodecSpec {
    Zlib {
        level: u32,
    },
    Gzip {
        level: u32,
    },
    Zstd {
        level: i32,
        checksum: bool,
    },
    Lz4 {
        acceleration: i32,
    },
    Blosc {
        cname: BloscCname,
        clevel: u32,
        shuffle: BloscShuffle,
        blocksize: usize,
        typesize: Option<usize>,
    },
    Shuffle {
        elementsize: usize,
    },
    Fletcher32,
    Bytes {
        endian: Endian,
    },
    VLenUtf8,
    Transpose {
        order: Vec<usize>,
    },
    Crc32c,
    Custom {
        id: String,
        config: Value,
    },
}

impl CodecSpec {
    /// Parse a Zarr v2 / numcodecs JSON object (`{"id": "...", ...}`).
    pub fn from_v2_json(val: &Value, registry: &CodecRegistry) -> Result<Self> {
        let obj = val
            .as_object()
            .ok_or_else(|| Error::InvalidMetadata("Zarr v2 codec must be a JSON object".into()))?;
        let id = obj
            .get("id")
            .and_then(Value::as_str)
            .ok_or_else(|| Error::InvalidMetadata("Zarr v2 codec missing string 'id'".into()))?;
        match id {
            "zlib" => Ok(Self::Zlib {
                level: obj.get("level").and_then(Value::as_u64).unwrap_or(1) as u32,
            }),
            "gzip" => Ok(Self::Gzip {
                level: obj.get("level").and_then(Value::as_u64).unwrap_or(1) as u32,
            }),
            "zstd" => Ok(Self::Zstd {
                level: obj.get("level").and_then(Value::as_i64).unwrap_or(3) as i32,
                checksum: false,
            }),
            "lz4" => Ok(Self::Lz4 {
                acceleration: obj.get("acceleration").and_then(Value::as_i64).unwrap_or(1) as i32,
            }),
            "blosc" => {
                let cname =
                    BloscCname::parse(obj.get("cname").and_then(Value::as_str).unwrap_or("lz4"))?;
                let clevel = obj.get("clevel").and_then(Value::as_u64).unwrap_or(5) as u32;
                let shuffle = BloscShuffle::from_v2_int(
                    obj.get("shuffle").and_then(Value::as_i64).unwrap_or(1),
                )?;
                let blocksize = obj.get("blocksize").and_then(Value::as_u64).unwrap_or(0) as usize;
                Ok(Self::Blosc {
                    cname,
                    clevel,
                    shuffle,
                    blocksize,
                    typesize: None,
                })
            }
            "shuffle" => {
                let elementsize =
                    obj.get("elementsize")
                        .and_then(Value::as_u64)
                        .ok_or_else(|| {
                            Error::InvalidMetadata("shuffle filter missing 'elementsize'".into())
                        })? as usize;
                if elementsize == 0 {
                    return Err(Error::InvalidMetadata(
                        "shuffle elementsize must be positive".into(),
                    ));
                }
                Ok(Self::Shuffle { elementsize })
            }
            "fletcher32" => Ok(Self::Fletcher32),
            "vlen-utf8" => Ok(Self::VLenUtf8),
            other if registry.get(other).is_some() => Ok(Self::Custom {
                id: other.to_string(),
                config: val.clone(),
            }),
            other => Err(Error::UnsupportedCodec(format!(
                "unsupported Zarr v2 codec '{other}'"
            ))),
        }
    }

    /// Serialize as a Zarr v2 / numcodecs JSON object.
    pub fn to_v2_json(&self) -> Result<Value> {
        match self {
            Self::Zlib { level } => Ok(json!({ "id": "zlib", "level": level })),
            Self::Gzip { level } => Ok(json!({ "id": "gzip", "level": level })),
            Self::Zstd { level, .. } => Ok(json!({ "id": "zstd", "level": level })),
            Self::Lz4 { acceleration } => Ok(json!({ "id": "lz4", "acceleration": acceleration })),
            Self::Blosc {
                cname,
                clevel,
                shuffle,
                blocksize,
                ..
            } => Ok(json!({
                "id": "blosc",
                "cname": cname.as_str(),
                "clevel": clevel,
                "shuffle": shuffle.to_v2_int(),
                "blocksize": blocksize,
            })),
            Self::Shuffle { elementsize } => {
                Ok(json!({ "id": "shuffle", "elementsize": elementsize }))
            }
            Self::Fletcher32 => Ok(json!({ "id": "fletcher32" })),
            Self::VLenUtf8 => Ok(json!({ "id": "vlen-utf8" })),
            Self::Custom { config, .. } => Ok(config.clone()),
            other => Err(Error::UnsupportedCodec(format!(
                "codec {other:?} has no Zarr v2 representation"
            ))),
        }
    }

    /// Parse a Zarr v3 codec JSON object (`{"name": "...", "configuration": {...}}`).
    pub fn from_v3_json(val: &Value, registry: &CodecRegistry) -> Result<Self> {
        Self::from_v3_json_with_ndim(val, None, registry)
    }

    /// Parse a Zarr v3 codec JSON object with optional array rank (`ndim`) so
    /// `"transpose"` string shortcuts (`"F"` / `"C"`) can be expanded cleanly.
    pub(crate) fn from_v3_json_with_ndim(
        val: &Value,
        ndim: Option<usize>,
        registry: &CodecRegistry,
    ) -> Result<Self> {
        let obj = val
            .as_object()
            .ok_or_else(|| Error::InvalidMetadata("Zarr v3 codec must be a JSON object".into()))?;
        let name = obj
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| Error::InvalidMetadata("Zarr v3 codec missing string 'name'".into()))?;
        let cfg = obj.get("configuration").unwrap_or(&Value::Null);
        match name {
            "bytes" => {
                let endian = match cfg.get("endian").and_then(Value::as_str) {
                    Some(e) => Endian::from_v3_str(e)?,
                    None => Endian::Little,
                };
                Ok(Self::Bytes { endian })
            }
            "transpose" => {
                let raw_order = cfg.get("order").ok_or_else(|| {
                    Error::InvalidMetadata("transpose codec missing 'order'".into())
                })?;
                let order = if let Some(order_str) = raw_order.as_str() {
                    let rank = ndim.ok_or_else(|| {
                        Error::InvalidMetadata(format!(
                            "transpose string order '{order_str}' requires array rank"
                        ))
                    })?;
                    match order_str {
                        "F" => (0..rank).rev().collect(),
                        "C" => (0..rank).collect(),
                        other => {
                            return Err(Error::InvalidMetadata(format!(
                                "unsupported transpose order '{other}'"
                            )));
                        }
                    }
                } else if let Some(order_val) = raw_order.as_array() {
                    let mut order = Vec::with_capacity(order_val.len());
                    for item in order_val {
                        let axis = item.as_u64().ok_or_else(|| {
                            Error::InvalidMetadata("transpose order entry must be integer".into())
                        })? as usize;
                        order.push(axis);
                    }
                    order
                } else {
                    return Err(Error::InvalidMetadata(
                        "transpose codec 'order' must be an axis array or 'C'/'F'".into(),
                    ));
                };
                if let Some(rank) = ndim {
                    validate_permutation(&order, rank)?;
                }
                Ok(Self::Transpose { order })
            }
            "gzip" => Ok(Self::Gzip {
                level: cfg.get("level").and_then(Value::as_u64).unwrap_or(5) as u32,
            }),
            "zstd" => Ok(Self::Zstd {
                level: cfg.get("level").and_then(Value::as_i64).unwrap_or(3) as i32,
                checksum: cfg
                    .get("checksum")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
            }),
            "blosc" => {
                let cname =
                    BloscCname::parse(cfg.get("cname").and_then(Value::as_str).unwrap_or("lz4"))?;
                let clevel = cfg.get("clevel").and_then(Value::as_u64).unwrap_or(5) as u32;
                let shuffle = BloscShuffle::from_v3_str(
                    cfg.get("shuffle")
                        .and_then(Value::as_str)
                        .unwrap_or("shuffle"),
                )?;
                let typesize = cfg
                    .get("typesize")
                    .and_then(Value::as_u64)
                    .map(|v| v as usize);
                let blocksize = cfg.get("blocksize").and_then(Value::as_u64).unwrap_or(0) as usize;
                Ok(Self::Blosc {
                    cname,
                    clevel,
                    shuffle,
                    blocksize,
                    typesize,
                })
            }
            "crc32c" => Ok(Self::Crc32c),
            "vlen-utf8" => Ok(Self::VLenUtf8),
            other if registry.get(other).is_some() => Ok(Self::Custom {
                id: other.to_string(),
                config: cfg.clone(),
            }),
            other => Err(Error::UnsupportedCodec(format!(
                "unsupported Zarr v3 codec '{other}'"
            ))),
        }
    }

    /// Serialize as a Zarr v3 codec JSON object.
    pub fn to_v3_json(&self) -> Result<Value> {
        match self {
            Self::Bytes { endian } => Ok(json!({
                "name": "bytes",
                "configuration": { "endian": endian.as_v3_str() }
            })),
            Self::VLenUtf8 => Ok(json!({
                "name": "vlen-utf8",
                "configuration": {}
            })),
            Self::Transpose { order } => Ok(json!({
                "name": "transpose",
                "configuration": { "order": order }
            })),
            Self::Gzip { level } => Ok(json!({
                "name": "gzip",
                "configuration": { "level": level }
            })),
            Self::Zstd { level, checksum } => Ok(json!({
                "name": "zstd",
                "configuration": { "level": level, "checksum": checksum }
            })),
            Self::Blosc {
                cname,
                clevel,
                shuffle,
                blocksize,
                typesize,
            } => Ok(json!({
                "name": "blosc",
                "configuration": {
                    "typesize": typesize.unwrap_or(1),
                    "cname": cname.as_str(),
                    "clevel": clevel,
                    "shuffle": shuffle.to_v3_str(),
                    "blocksize": blocksize,
                }
            })),
            Self::Crc32c => Ok(json!({ "name": "crc32c" })),
            Self::Custom { id, config } => Ok(json!({
                "name": id,
                "configuration": config,
            })),
            other => Err(Error::UnsupportedCodec(format!(
                "codec {other:?} has no Zarr v3 representation"
            ))),
        }
    }
}

/// Apply a forward Zarr v3 codec chain (array->bytes->bytes) to native little-endian chunk bytes.
pub fn encode_pipeline(
    mut data: Vec<u8>,
    codecs: &[CodecSpec],
    chunk_shape: &[usize],
    elem_size: usize,
    registry: &CodecRegistry,
) -> Result<Vec<u8>> {
    let mut owned_shape: Option<Vec<usize>> = None;
    for codec in codecs {
        let cur_shape = owned_shape.as_deref().unwrap_or(chunk_shape);
        data = encode_single(data, codec, cur_shape, elem_size, registry)?;
        if let CodecSpec::Transpose { order } = codec {
            owned_shape = Some(order.iter().map(|&ax| cur_shape[ax]).collect());
        }
    }
    Ok(data)
}

/// Invert a Zarr v3 codec chain (reverse order) returning native little-endian chunk bytes.
pub fn decode_pipeline(
    mut data: Vec<u8>,
    codecs: &[CodecSpec],
    chunk_shape: &[usize],
    elem_size: usize,
    expected_len: Option<usize>,
    limits: &CodecLimits,
    registry: &CodecRegistry,
) -> Result<Vec<u8>> {
    if data.len() > limits.max_chunk_bytes {
        return Err(Error::Codec(format!(
            "chunk ({} bytes) exceeds max_chunk_bytes ({})",
            data.len(),
            limits.max_chunk_bytes
        )));
    }
    let step_shapes = if codecs
        .iter()
        .any(|c| matches!(c, CodecSpec::Transpose { .. }))
    {
        let mut shapes = Vec::with_capacity(codecs.len());
        let mut cur_shape = chunk_shape.to_vec();
        for codec in codecs {
            shapes.push(cur_shape.clone());
            if let CodecSpec::Transpose { order } = codec {
                validate_permutation(order, cur_shape.len())?;
                cur_shape = order.iter().map(|&ax| cur_shape[ax]).collect();
            }
        }
        Some(shapes)
    } else {
        None
    };
    for (idx, codec) in codecs.iter().rev().enumerate() {
        let step_shape = match &step_shapes {
            Some(shapes) => &shapes[codecs.len() - 1 - idx],
            None => chunk_shape,
        };
        data = decode_single(
            data,
            codec,
            step_shape,
            elem_size,
            expected_len,
            limits,
            registry,
        )?;
        if data.len() > limits.max_chunk_bytes {
            return Err(Error::Codec(format!(
                "decoded chunk ({} bytes) exceeds max_chunk_bytes ({})",
                data.len(),
                limits.max_chunk_bytes
            )));
        }
    }
    Ok(data)
}

fn read_bounded_deflate<R: Read>(mut reader: R, max_bytes: usize, label: &str) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let limit = (max_bytes as u64).saturating_add(1);
    reader.by_ref().take(limit).read_to_end(&mut out)?;
    if out.len() > max_bytes {
        return Err(Error::Codec(format!(
            "decompressed {label} chunk exceeds max_chunk_bytes ({max_bytes})"
        )));
    }
    Ok(out)
}

fn encode_single(
    mut data: Vec<u8>,
    codec: &CodecSpec,
    chunk_shape: &[usize],
    elem_size: usize,
    registry: &CodecRegistry,
) -> Result<Vec<u8>> {
    match codec {
        CodecSpec::Zlib { level } => {
            let mut enc = ZlibEncoder::new(Vec::new(), Compression::new((*level).min(9)));
            enc.write_all(&data)?;
            Ok(enc.finish()?)
        }
        CodecSpec::Gzip { level } => {
            let mut enc = GzEncoder::new(Vec::new(), Compression::new((*level).min(9)));
            enc.write_all(&data)?;
            Ok(enc.finish()?)
        }
        CodecSpec::Zstd { level, checksum } => zstd::compress_with_level(&data, *level, *checksum),
        CodecSpec::Lz4 { .. } => {
            let size = u32::try_from(data.len())
                .map_err(|_| Error::Codec("LZ4 chunk exceeds 4 GiB".into()))?;
            let mut out = Vec::with_capacity(data.len() + 16);
            out.extend_from_slice(&size.to_le_bytes());
            out.extend_from_slice(&lz4_flex::block::compress(&data));
            Ok(out)
        }
        CodecSpec::Blosc {
            cname,
            clevel,
            shuffle,
            blocksize,
            typesize,
        } => blosc::compress(
            &data,
            *cname,
            *clevel,
            *shuffle,
            typesize.unwrap_or(elem_size).max(1),
            *blocksize,
        ),
        CodecSpec::Shuffle { elementsize } => Ok(blosc::byte_shuffle(&data, *elementsize)),
        CodecSpec::Fletcher32 => {
            let csum = fletcher32(&data);
            data.extend_from_slice(&csum.to_le_bytes());
            Ok(data)
        }
        CodecSpec::Bytes { endian } => {
            if *endian == Endian::Big {
                swap_endian_in_place(&mut data, elem_size)?;
            }
            Ok(data)
        }
        CodecSpec::VLenUtf8 => Ok(data),
        CodecSpec::Transpose { order } => transpose_bytes(&data, chunk_shape, elem_size, order),
        CodecSpec::Crc32c => {
            let csum = crc32c(&data);
            data.extend_from_slice(&csum.to_le_bytes());
            Ok(data)
        }
        CodecSpec::Custom { id, config } => {
            let c = registry
                .get(id)
                .ok_or_else(|| Error::UnsupportedCodec(format!("unregistered codec '{id}'")))?;
            c.encode(&data, config)
        }
    }
}

fn decode_single(
    mut data: Vec<u8>,
    codec: &CodecSpec,
    chunk_shape: &[usize],
    elem_size: usize,
    expected_len: Option<usize>,
    limits: &CodecLimits,
    registry: &CodecRegistry,
) -> Result<Vec<u8>> {
    match codec {
        CodecSpec::Zlib { .. } => read_bounded_deflate(
            ZlibDecoder::new(data.as_slice()),
            limits.max_chunk_bytes,
            "zlib",
        ),
        CodecSpec::Gzip { .. } => read_bounded_deflate(
            GzDecoder::new(data.as_slice()),
            limits.max_chunk_bytes,
            "gzip",
        ),
        CodecSpec::Zstd { .. } => zstd::decompress(&data, limits.max_chunk_bytes),
        CodecSpec::Lz4 { .. } => {
            if data.len() < 4 {
                return Err(Error::Codec("truncated numcodecs LZ4 header".into()));
            }
            let declared = u32::from_le_bytes([data[0], data[1], data[2], data[3]]) as usize;
            if declared > limits.max_chunk_bytes {
                return Err(Error::Codec(format!(
                    "decompressed LZ4 chunk ({declared} bytes) exceeds max_chunk_bytes ({})",
                    limits.max_chunk_bytes
                )));
            }
            lz4_flex::block::decompress(&data[4..], declared)
                .map_err(|e| Error::Codec(format!("LZ4 decode error: {e}")))
        }
        CodecSpec::Blosc { .. } => blosc::decompress(&data, limits.max_chunk_bytes),
        CodecSpec::Shuffle { elementsize } => Ok(blosc::byte_unshuffle(&data, *elementsize)),
        CodecSpec::Fletcher32 => verify_and_strip_trailer(&data, fletcher32, "Fletcher-32"),
        CodecSpec::Bytes { endian } => {
            if *endian == Endian::Big {
                swap_endian_in_place(&mut data, elem_size)?;
            }
            Ok(data)
        }
        CodecSpec::VLenUtf8 => Ok(data),
        CodecSpec::Transpose { order } => {
            let inv = invert_permutation(order, chunk_shape.len())?;
            let transposed_shape: Vec<usize> = order.iter().map(|&ax| chunk_shape[ax]).collect();
            transpose_bytes(&data, &transposed_shape, elem_size, &inv)
        }
        CodecSpec::Crc32c => verify_and_strip_trailer(&data, crc32c, "CRC32C"),
        CodecSpec::Custom { id, config } => {
            let c = registry
                .get(id)
                .ok_or_else(|| Error::UnsupportedCodec(format!("unregistered codec '{id}'")))?;
            c.decode(&data, config, expected_len, limits)
        }
    }
}

fn verify_and_strip_trailer(data: &[u8], hasher: fn(&[u8]) -> u32, label: &str) -> Result<Vec<u8>> {
    if data.len() < 4 {
        return Err(Error::Codec(format!("data too short for {label} checksum")));
    }
    let split = data.len() - 4;
    let payload = &data[..split];
    let expected = u32::from_le_bytes([
        data[split],
        data[split + 1],
        data[split + 2],
        data[split + 3],
    ]);
    let actual = hasher(payload);
    if actual != expected {
        return Err(Error::ChecksumMismatch { expected, actual });
    }
    Ok(payload.to_vec())
}

pub(crate) fn validate_permutation(order: &[usize], ndim: usize) -> Result<()> {
    if order.len() != ndim {
        return Err(Error::InvalidMetadata(format!(
            "transpose order length {} does not match ndim {ndim}",
            order.len()
        )));
    }
    let mut seen = vec![false; ndim];
    for &ax in order {
        if ax >= ndim || seen[ax] {
            return Err(Error::InvalidMetadata(format!(
                "invalid transpose permutation {order:?}"
            )));
        }
        seen[ax] = true;
    }
    Ok(())
}

pub(crate) fn invert_permutation(order: &[usize], ndim: usize) -> Result<Vec<usize>> {
    validate_permutation(order, ndim)?;
    let mut inv = vec![0usize; ndim];
    for (dst_ax, &src_ax) in order.iter().enumerate() {
        inv[src_ax] = dst_ax;
    }
    Ok(inv)
}

/// Permute array elements according to `order` (so `out_shape[i] = in_shape[order[i]]`).
pub fn transpose_bytes(
    input: &[u8],
    in_shape: &[usize],
    elem_size: usize,
    order: &[usize],
) -> Result<Vec<u8>> {
    let ndim = in_shape.len();
    validate_permutation(order, ndim)?;
    if order.iter().enumerate().all(|(i, &ax)| i == ax) || ndim <= 1 {
        return Ok(input.to_vec());
    }
    let total_elems: usize = in_shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| Error::InvalidShape("transpose element count overflow".into()))?;
    let expected_bytes = total_elems
        .checked_mul(elem_size)
        .ok_or_else(|| Error::InvalidShape("transpose byte count overflow".into()))?;
    if input.len() != expected_bytes {
        return Err(Error::InvalidShape(format!(
            "transpose input length {} != expected {expected_bytes}",
            input.len()
        )));
    }
    let out_shape: Vec<usize> = order.iter().map(|&ax| in_shape[ax]).collect();
    let in_strides = row_major_strides(in_shape)?;
    let mapped_in_strides: Vec<usize> = order.iter().map(|&ax| in_strides[ax]).collect();
    let mut out = vec![0u8; expected_bytes];
    let mut out_coords = [0usize; 32];
    let mut out_coords_heap;
    let coords: &mut [usize] = if ndim <= out_coords.len() {
        &mut out_coords[..ndim]
    } else {
        out_coords_heap = vec![0usize; ndim];
        &mut out_coords_heap
    };
    let mut in_flat = 0usize;
    for out_flat in 0..total_elems {
        let dst_off = out_flat * elem_size;
        let src_off = in_flat * elem_size;
        out[dst_off..dst_off + elem_size].copy_from_slice(&input[src_off..src_off + elem_size]);
        if out_flat + 1 < total_elems {
            for ax in (0..ndim).rev() {
                coords[ax] += 1;
                if coords[ax] < out_shape[ax] {
                    in_flat += mapped_in_strides[ax];
                    break;
                }
                in_flat -= (out_shape[ax] - 1) * mapped_in_strides[ax];
                coords[ax] = 0;
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zstd_codec_spec_wires_level_and_checksum() {
        let mut raw = Vec::with_capacity(64 * 64 * 4);
        for i in 0..(64 * 64) {
            let v = ((i % 64) as f32 * 0.25) + 100.0;
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let reg = CodecRegistry::new();
        let limits = CodecLimits::default();
        let c1 = encode_pipeline(
            raw.clone(),
            &[CodecSpec::Zstd {
                level: 1,
                checksum: false,
            }],
            &[64, 64],
            4,
            &reg,
        )
        .unwrap();
        let c9 = encode_pipeline(
            raw.clone(),
            &[CodecSpec::Zstd {
                level: 9,
                checksum: true,
            }],
            &[64, 64],
            4,
            &reg,
        )
        .unwrap();
        assert!(c1.len() * 2 < raw.len());
        assert!(c9.len() * 2 < raw.len());
        assert_eq!(
            decode_pipeline(
                c1,
                &[CodecSpec::Zstd {
                    level: 1,
                    checksum: false,
                }],
                &[64, 64],
                4,
                Some(raw.len()),
                &limits,
                &reg,
            )
            .unwrap(),
            raw
        );
        assert_eq!(
            decode_pipeline(
                c9,
                &[CodecSpec::Zstd {
                    level: 9,
                    checksum: true,
                }],
                &[64, 64],
                4,
                Some(raw.len()),
                &limits,
                &reg,
            )
            .unwrap(),
            raw
        );
    }
}
