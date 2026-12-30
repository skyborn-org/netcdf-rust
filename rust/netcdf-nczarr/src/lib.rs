//! Pure-Rust NCZarr v2 and Zarr v2/v3 store, codec pipeline, sharding, and dataset reader/writer.
//!
//! Features:
//! - NCZarr v2 metadata (`_nczarr_*` and legacy `_NCZARR_*`) and consolidated `.zmetadata`
//!   single-request opens.
//! - Zarr v2 (`.zgroup`, `.zarray`, `.zattrs`, `dimension_separator`, `_ARRAY_DIMENSIONS`).
//! - Zarr v3 (`zarr.json`, `bytes`, `transpose`, `gzip`, `zstd`, `blosc`, `crc32c`, and
//!   targeted range-fetch `sharding_indexed`).
//! - Built-in [`DirectoryStore`], read-only [`ZipStore`] (`STORE` / `DEFLATE`, ZIP32/ZIP64),
//!   [`ZipStoreWriter`], [`MemoryStore`], pluggable [`ObjectStoreAdapter`], and [`SpyStore`].
//! - Zero unsafe code and zero C library dependencies.

#![forbid(unsafe_code)]

pub mod checksum;
pub mod codec;
pub mod dataset;
pub mod dtype;
pub mod error;
pub(crate) mod io_util;
pub mod key;
pub mod metadata;
mod parallel;
pub mod sharding;
pub mod store;

pub use codec::blosc::{BloscCname, BloscShuffle};
pub use codec::{CodecLimits, CodecRegistry, CodecSpec, CustomCodec};
pub use dataset::{
    decode_vlen_utf8_chunk, encode_vlen_utf8_chunk, NczarrDataset, NczarrWriter, OpenOptions,
    VariableSpec, WriteOptions,
};
pub use dtype::{Endian, ZarrDType};
pub use error::{Error, Result};
pub use key::{join_key, parse_nczarr_uri, validate_store_key, NczarrUri, StoreKind};
pub use metadata::{ArrayMetadata, ArrayOrder, ChunkKeyEncoding, GroupMetadata, ZarrFormat};
pub use sharding::{IndexLocation, ShardingConfig};
pub use store::{
    ByteRange, DirectoryStore, MemoryStore, ObjectStore, ObjectStoreAdapter, SpyStore, StoreStats,
    ZarrStore, ZipCompression, ZipStore, ZipStoreWriter,
};
