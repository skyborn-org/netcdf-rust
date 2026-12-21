//! Unified NCZarr v2, Zarr v2, and Zarr v3 metadata model.

pub mod geozarr;
pub mod v2;
pub mod v3;

pub use geozarr::{
    GeoZarrDiagnostic, GeoZarrMetadata, MultiscaleLayoutEntry, MultiscaleTransform,
    MultiscalesMetadata, ProjMetadata, SpatialMetadata, ZarrConventionEntry,
    GEOZARR_MULTISCALES_UUID, GEOZARR_PROJ_UUID, GEOZARR_SPATIAL_UUID,
};

use crate::codec::CodecSpec;
use crate::dtype::{Endian, ZarrDType};
use crate::error::{Error, Result};
use crate::sharding::ShardingConfig;
use netcdf_core::{NcAttribute, NcDimension};
use serde_json::Value;
use std::collections::BTreeMap;

/// Return `true` when multi-byte values require an explicit big-endian `bytes` codec step.
pub(crate) fn needs_endian_codec(dtype: &ZarrDType, endian: Endian) -> bool {
    endian == Endian::Big
        && dtype.byte_size() > 1
        && !matches!(dtype, ZarrDType::FixedBytes(_) | ZarrDType::FixedString(_))
}

/// On-disk metadata format flavor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZarrFormat {
    /// Pure Zarr v2 (`.zgroup`, `.zarray`, `.zattrs`, optional `.zmetadata`).
    ZarrV2,
    /// NCZarr v2 (`libnetcdf` compatible `_nczarr_*` / `_NCZARR_*` metadata inside Zarr v2).
    NczarrV2,
    /// Zarr v3 (`zarr.json`, optional `sharding_indexed`).
    ZarrV3,
}

/// Chunk memory layout order (Zarr v2 `order` field).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ArrayOrder {
    #[default]
    C,
    F,
}

/// Chunk key encoding strategy unifying Zarr v2 `dimension_separator` and Zarr v3 `chunk_key_encoding`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChunkKeyEncoding {
    /// Zarr v2 chunk key (`"0.1"` or `"0/1"`, `"0"` for scalar).
    V2 { separator: char },
    /// Zarr v3 default chunk key (`"c/0/1"`, `"c"` for scalar).
    V3Default { separator: char },
}

impl ChunkKeyEncoding {
    /// Format the store key for `chunk_coords` relative to `array_prefix` (`""` or `"g/var"`).
    pub fn chunk_key(&self, array_prefix: &str, chunk_coords: &[u64]) -> String {
        let base = match self {
            Self::V2 { separator } => {
                if chunk_coords.is_empty() {
                    "0".to_string()
                } else {
                    let sep = separator.to_string();
                    chunk_coords
                        .iter()
                        .map(u64::to_string)
                        .collect::<Vec<_>>()
                        .join(&sep)
                }
            }
            Self::V3Default { separator } => {
                if chunk_coords.is_empty() {
                    "c".to_string()
                } else {
                    let sep = separator.to_string();
                    let joined = chunk_coords
                        .iter()
                        .map(u64::to_string)
                        .collect::<Vec<_>>()
                        .join(&sep);
                    format!("c{sep}{joined}")
                }
            }
        };
        if array_prefix.is_empty() {
            base
        } else {
            format!("{array_prefix}/{base}")
        }
    }
}

/// Parsed array metadata unified across Zarr v2, NCZarr v2, and Zarr v3.
#[derive(Debug, Clone)]
pub struct ArrayMetadata {
    pub path: String,
    pub format: ZarrFormat,
    pub shape: Vec<u64>,
    /// Outer chunk shape (or shard shape when `sharding` is `Some`).
    pub chunk_shape: Vec<u64>,
    pub dtype: ZarrDType,
    pub endian: Endian,
    pub order: ArrayOrder,
    pub fill_value: Vec<u8>,
    pub key_encoding: ChunkKeyEncoding,
    /// Codec pipeline for non-sharded chunks (Zarr v2: filters + compressor; Zarr v3: codecs).
    pub codecs: Vec<CodecSpec>,
    /// Present when a Zarr v3 array uses `sharding_indexed`.
    pub sharding: Option<ShardingConfig>,
    /// Named dimensions (from `_nczarr_array`, `_ARRAY_DIMENSIONS`, or v3 `dimension_names`).
    pub dim_names: Vec<String>,
    /// True when NCZarr marks this 1-element array as a NetCDF scalar variable.
    pub is_scalar: bool,
    /// NetCDF attributes (NCZarr internal `_nczarr_*` and `_ARRAY_DIMENSIONS` stripped).
    pub attributes: Vec<NcAttribute>,
    /// Raw JSON attributes preserved for inspection.
    pub raw_attributes: BTreeMap<String, Value>,
}

/// Parsed group metadata unified across Zarr v2, NCZarr v2, and Zarr v3.
#[derive(Debug, Clone)]
pub struct GroupMetadata {
    pub path: String,
    pub format: ZarrFormat,
    pub dimensions: Vec<NcDimension>,
    pub attributes: Vec<NcAttribute>,
    pub array_names: Vec<String>,
    pub child_group_names: Vec<String>,
    pub superblock_version: Option<String>,
}

/// Parse JSON bytes enforcing `max_bytes` before deserialization.
pub(crate) fn parse_bounded_json(bytes: &[u8], max_bytes: usize, label: &str) -> Result<Value> {
    if bytes.len() > max_bytes {
        return Err(Error::InvalidMetadata(format!(
            "{label} ({} bytes) exceeds max_metadata_bytes ({max_bytes})",
            bytes.len()
        )));
    }
    serde_json::from_slice(bytes)
        .map_err(|e| Error::InvalidMetadata(format!("malformed JSON in {label}: {e}")))
}

/// Join group prefix and child name into a normalized relative path.
pub(crate) fn child_path(parent: &str, name: &str) -> String {
    if parent.is_empty() {
        name.to_string()
    } else {
        format!("{parent}/{name}")
    }
}
