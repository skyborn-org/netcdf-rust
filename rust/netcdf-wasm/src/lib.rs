//! Pure-Rust read-only NetCDF-3/Classic and NetCDF-4/HDF5 browser inspection engine.
//!
//! Designed for `wasm32-unknown-unknown` without filesystem, socket, thread, or
//! memory-map dependencies, enforcing `SecurityLimits` and explicit HTTP Range
//! chunk/fetch budgets via [`WasmRangeConfig`].

pub mod abi;
pub mod config;
pub mod error;
pub mod inspect;
pub mod range;

pub use config::{
    WasmRangeConfig, WasmSecurityConfig, DEFAULT_WASM_BLOCK_SIZE, DEFAULT_WASM_MAX_CACHED_BLOCKS,
    DEFAULT_WASM_MAX_CHUNK_BYTES, DEFAULT_WASM_MAX_OBJECT_HEADER_BYTES,
    DEFAULT_WASM_MAX_RANGE_BYTES, DEFAULT_WASM_MAX_READ_BYTES, DEFAULT_WASM_MAX_TOTAL_FETCH_BYTES,
    DEFAULT_WASM_SPECULATIVE_PREFETCH_BYTES,
};
pub use error::{Result, WasmError};
pub use inspect::{
    AsyncRemoteNetcdfReader, RemoteNetcdfReader, RemoteNetcdfSession, SessionStep, WasmAttrValue,
    WasmAttribute, WasmDimension, WasmGroup, WasmSliceData, WasmSliceElement, WasmSliceJson,
    WasmSliceMetaJson, WasmSliceRequest, WasmSummary, WasmVariable,
};
pub use range::{
    AsyncByteRangeReader, BoxRangeFuture, BudgetedRangeStorage, ByteRangeReader,
    InMemoryByteRangeReader, RangeBudgetStats, SparseRangeStorage,
};
