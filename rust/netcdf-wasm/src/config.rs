//! Typed HTTP Range chunk-budget and security configuration for `netcdf-wasm`.

use hdf5_reader::SecurityLimits;
use netcdf_reader::NcOpenOptions;
use serde::{Deserialize, Serialize};

use crate::error::{Result, WasmError};

/// Default maximum bytes allowed in a single HTTP Range request (4 MiB).
pub const DEFAULT_WASM_MAX_RANGE_BYTES: usize = 4 * 1024 * 1024;
/// Default cumulative HTTP Range byte budget per opened remote file (64 MiB).
pub const DEFAULT_WASM_MAX_TOTAL_FETCH_BYTES: u64 = 64 * 1024 * 1024;
/// Default speculative front-of-file / block-tail prefetch window (64 KiB).
pub const DEFAULT_WASM_SPECULATIVE_PREFETCH_BYTES: usize = 64 * 1024;
/// Default aligned block size for range caching (256 KiB).
pub const DEFAULT_WASM_BLOCK_SIZE: usize = 256 * 1024;
/// Default maximum number of cached blocks retained in memory (64 slots = 16 MiB).
pub const DEFAULT_WASM_MAX_CACHED_BLOCKS: usize = 64;
/// Default maximum decoded selection allocation per `read_slice` call (32 MiB).
pub const DEFAULT_WASM_MAX_READ_BYTES: usize = 32 * 1024 * 1024;
/// Default maximum single compressed/decoded HDF5 chunk allocation (16 MiB).
pub const DEFAULT_WASM_MAX_CHUNK_BYTES: usize = 16 * 1024 * 1024;
/// Default maximum HDF5 object header byte size (1 MiB).
pub const DEFAULT_WASM_MAX_OBJECT_HEADER_BYTES: usize = 1024 * 1024;

/// Serializable wrapper around [`SecurityLimits`], defaulting to [`SecurityLimits::untrusted`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct WasmSecurityConfig {
    /// Maximum groups opened or enumerated per file.
    pub max_groups: usize,
    /// Maximum nested group depth.
    pub max_group_depth: usize,
    /// Maximum total objects visited across group/link traversal.
    pub max_visited_objects: usize,
    /// Maximum attributes decoded per group or variable.
    pub max_attrs_per_object: usize,
    /// Maximum byte length decoded for one string attribute or value.
    pub max_string_bytes: usize,
    /// Maximum element count in one variable-length sequence.
    pub max_vlen_elements: usize,
    /// Maximum recursion depth across HDF5 external links.
    pub max_external_link_depth: usize,
    /// Maximum external files opened across a handle tree.
    pub max_external_file_opens: usize,
    /// Maximum decompressed-to-compressed filter expansion ratio.
    pub max_filter_expansion_ratio: u64,
    /// Cumulative allocation budget across metadata/vlen/string/filter decoding.
    pub max_total_alloc_bytes: usize,
    /// Maximum single-chunk byte ceiling (`u64::MAX` defers to `max_chunk_bytes`).
    pub max_chunk_bytes: u64,
}

impl Default for WasmSecurityConfig {
    fn default() -> Self {
        Self::from_security_limits(SecurityLimits::untrusted())
    }
}

impl WasmSecurityConfig {
    /// Construct from an existing [`SecurityLimits`] value.
    pub const fn from_security_limits(limits: SecurityLimits) -> Self {
        Self {
            max_groups: limits.max_groups,
            max_group_depth: limits.max_group_depth,
            max_visited_objects: limits.max_visited_objects,
            max_attrs_per_object: limits.max_attrs_per_object,
            max_string_bytes: limits.max_string_bytes,
            max_vlen_elements: limits.max_vlen_elements,
            max_external_link_depth: limits.max_external_link_depth,
            max_external_file_opens: limits.max_external_file_opens,
            max_filter_expansion_ratio: limits.max_filter_expansion_ratio,
            max_total_alloc_bytes: limits.max_total_alloc_bytes,
            max_chunk_bytes: limits.max_chunk_bytes,
        }
    }

    /// Convert to [`SecurityLimits`].
    pub const fn to_security_limits(&self) -> SecurityLimits {
        SecurityLimits {
            max_groups: self.max_groups,
            max_group_depth: self.max_group_depth,
            max_visited_objects: self.max_visited_objects,
            max_attrs_per_object: self.max_attrs_per_object,
            max_string_bytes: self.max_string_bytes,
            max_vlen_elements: self.max_vlen_elements,
            max_external_link_depth: self.max_external_link_depth,
            max_external_file_opens: self.max_external_file_opens,
            max_filter_expansion_ratio: self.max_filter_expansion_ratio,
            max_total_alloc_bytes: self.max_total_alloc_bytes,
            max_chunk_bytes: self.max_chunk_bytes,
        }
    }
}

/// Explicit HTTP Range chunk-budget and security configuration for browser reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct WasmRangeConfig {
    /// Maximum bytes allowed per individual HTTP Range request.
    pub max_range_bytes: usize,
    /// Cumulative byte budget across all HTTP Range fetches on a file handle.
    pub max_total_fetch_bytes: u64,
    /// Speculative prefetch window in bytes (`0` disables speculative prefetch).
    pub speculative_prefetch_bytes: usize,
    /// Cache block alignment size in bytes.
    pub block_size: usize,
    /// Maximum number of blocks held in the in-memory LRU cache.
    pub max_cached_blocks: usize,
    /// Maximum decoded selection allocation in bytes for `read_slice`.
    pub max_read_bytes: usize,
    /// Maximum single HDF5 chunk allocation in bytes.
    pub max_chunk_bytes: usize,
    /// Maximum HDF5 object header allocation in bytes.
    pub max_object_header_bytes: usize,
    /// Untrusted-input security ceilings enforced during metadata and chunk decoding.
    pub security: WasmSecurityConfig,
}

impl Default for WasmRangeConfig {
    fn default() -> Self {
        Self {
            max_range_bytes: DEFAULT_WASM_MAX_RANGE_BYTES,
            max_total_fetch_bytes: DEFAULT_WASM_MAX_TOTAL_FETCH_BYTES,
            speculative_prefetch_bytes: DEFAULT_WASM_SPECULATIVE_PREFETCH_BYTES,
            block_size: DEFAULT_WASM_BLOCK_SIZE,
            max_cached_blocks: DEFAULT_WASM_MAX_CACHED_BLOCKS,
            max_read_bytes: DEFAULT_WASM_MAX_READ_BYTES,
            max_chunk_bytes: DEFAULT_WASM_MAX_CHUNK_BYTES,
            max_object_header_bytes: DEFAULT_WASM_MAX_OBJECT_HEADER_BYTES,
            security: WasmSecurityConfig::default(),
        }
    }
}

impl WasmRangeConfig {
    /// Deserialize a [`WasmRangeConfig`] from JSON, inheriting defaults for omitted fields.
    pub fn from_json(raw: &str) -> Result<Self> {
        let cfg: Self = serde_json::from_str(raw)?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validate that all configured budgets and block parameters are coherent.
    pub fn validate(&self) -> Result<()> {
        if self.max_range_bytes == 0 {
            return Err(WasmError::InvalidConfig(
                "max_range_bytes must be > 0".to_string(),
            ));
        }
        if self.max_total_fetch_bytes == 0 {
            return Err(WasmError::InvalidConfig(
                "max_total_fetch_bytes must be > 0".to_string(),
            ));
        }
        if self.block_size == 0 {
            return Err(WasmError::InvalidConfig(
                "block_size must be > 0".to_string(),
            ));
        }
        if self.max_cached_blocks == 0 {
            return Err(WasmError::InvalidConfig(
                "max_cached_blocks must be > 0".to_string(),
            ));
        }
        if self.speculative_prefetch_bytes > self.max_range_bytes {
            return Err(WasmError::InvalidConfig(format!(
                "speculative_prefetch_bytes ({}) cannot exceed max_range_bytes ({})",
                self.speculative_prefetch_bytes, self.max_range_bytes
            )));
        }
        if self.block_size > self.max_range_bytes {
            return Err(WasmError::InvalidConfig(format!(
                "block_size ({}) cannot exceed max_range_bytes ({})",
                self.block_size, self.max_range_bytes
            )));
        }
        if self.max_read_bytes == 0 {
            return Err(WasmError::InvalidConfig(
                "max_read_bytes must be > 0".to_string(),
            ));
        }
        if self.max_chunk_bytes == 0 {
            return Err(WasmError::InvalidConfig(
                "max_chunk_bytes must be > 0".to_string(),
            ));
        }
        if self.max_object_header_bytes == 0 {
            return Err(WasmError::InvalidConfig(
                "max_object_header_bytes must be > 0".to_string(),
            ));
        }
        Ok(())
    }

    /// Build [`NcOpenOptions`] enforcing `self.security` and bounded memory caps.
    pub fn to_open_options(&self) -> NcOpenOptions {
        let mut options = NcOpenOptions::default().with_max_read_bytes(self.max_read_bytes);
        let cache_budget = self
            .block_size
            .saturating_mul(self.max_cached_blocks)
            .min(self.max_chunk_bytes);
        options.chunk_cache_bytes = cache_budget.max(1);
        options.apply_security_and_caps(
            self.security.to_security_limits(),
            Some(self.max_chunk_bytes),
            Some(self.max_object_header_bytes),
            Some(self.max_object_header_bytes),
        );
        options
    }
}
