//! Pure-Rust read-only NetCDF-3/Classic and NetCDF-4/HDF5 browser inspection engine.
//!
//! Designed for `wasm32-unknown-unknown` without filesystem, socket, thread, or
//! memory-map dependencies, enforcing `SecurityLimits` and explicit HTTP Range
//! chunk/fetch budgets via [`WasmRangeConfig`].

pub mod abi;
pub mod cdl;
pub mod config;
pub mod error;
pub mod inspect;
pub mod range;

pub use cdl::{format_cdl_summary, WasmCdlOptions};
pub use config::{
    WasmRangeConfig, WasmSecurityConfig, DEFAULT_WASM_BLOCK_SIZE, DEFAULT_WASM_MAX_CACHED_BLOCKS,
    DEFAULT_WASM_MAX_CHUNK_BYTES, DEFAULT_WASM_MAX_OBJECT_HEADER_BYTES,
    DEFAULT_WASM_MAX_RANGE_BYTES, DEFAULT_WASM_MAX_READ_BYTES, DEFAULT_WASM_MAX_TOTAL_FETCH_BYTES,
    DEFAULT_WASM_SPECULATIVE_PREFETCH_BYTES,
};
pub use error::{Result, WasmError};
pub use inspect::{
    AsyncRemoteNetcdfReader, RemoteNetcdfReader, RemoteNetcdfSession, SessionStep, WasmAttrValue,
    WasmAttribute, WasmChunkManifest, WasmChunkManifestReport, WasmChunkManifestRequest,
    WasmDimension, WasmGroup, WasmManifestChunk, WasmManifestFilter, WasmSliceData,
    WasmSliceElement, WasmSliceJson, WasmSliceMetaJson, WasmSliceRequest, WasmSliceValues,
    WasmSummary, WasmTypedSliceData, WasmTypedSliceRequest, WasmVariable,
};
pub use range::{
    AsyncByteRangeReader, BoxRangeFuture, BudgetedRangeStorage, ByteRangeReader,
    InMemoryByteRangeReader, RangeBudgetStats, SparseRangeStorage,
};
