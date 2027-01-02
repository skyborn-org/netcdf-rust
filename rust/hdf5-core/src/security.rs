//! Unified resource and traversal limits for untrusted HDF5 / NetCDF-4 inputs.

use std::sync::atomic::{AtomicUsize, Ordering};

/// Default upper bound on distinct groups visited/opened per file handle.
pub const DEFAULT_MAX_GROUPS: usize = 65_536;
/// Default upper bound on nested group traversal depth.
pub const DEFAULT_MAX_GROUP_DEPTH: usize = 64;
/// Default upper bound on total objects visited across group/link traversal.
pub const DEFAULT_MAX_VISITED_OBJECTS: usize = 262_144;
/// Default upper bound on attributes decoded from a single object header.
pub const DEFAULT_MAX_ATTRS_PER_OBJECT: usize = 65_536;
/// Default upper bound on bytes decoded for a single string value (64 MiB).
pub const DEFAULT_MAX_STRING_BYTES: usize = 64 * 1024 * 1024;
/// Default upper bound on elements in a single variable-length sequence.
pub const DEFAULT_MAX_VLEN_ELEMENTS: usize = 16_777_216;
/// Default upper bound on nested external link hops.
pub const DEFAULT_MAX_EXTERNAL_LINK_DEPTH: usize = 16;
/// Default upper bound on external files opened through links, virtual datasets, or VFD sets.
pub const DEFAULT_MAX_EXTERNAL_FILE_OPENS: usize = 65_536;
/// Default upper bound on decompressed/compressed byte expansion ratio across filter stages.
pub const DEFAULT_MAX_FILTER_EXPANSION_RATIO: u64 = 10_000;
/// Default cumulative allocation ceiling for metadata/vlen/string decoding (unlimited).
pub const DEFAULT_MAX_TOTAL_ALLOC_BYTES: usize = usize::MAX;
/// Default per-chunk byte ceiling inside [`SecurityLimits`] (defers to reader `OpenOptions::max_chunk_bytes`).
pub const DEFAULT_SECURITY_MAX_CHUNK_BYTES: u64 = u64::MAX;

/// Strict defaults for multi-tenant or web-facing ingestion of untrusted files.
pub const UNTRUSTED_MAX_GROUPS: usize = 1_024;
pub const UNTRUSTED_MAX_GROUP_DEPTH: usize = 16;
pub const UNTRUSTED_MAX_VISITED_OBJECTS: usize = 4_096;
pub const UNTRUSTED_MAX_ATTRS_PER_OBJECT: usize = 512;
pub const UNTRUSTED_MAX_STRING_BYTES: usize = 1024 * 1024;
pub const UNTRUSTED_MAX_VLEN_ELEMENTS: usize = 65_536;
pub const UNTRUSTED_MAX_EXTERNAL_LINK_DEPTH: usize = 2;
pub const UNTRUSTED_MAX_EXTERNAL_FILE_OPENS: usize = 8;
pub const UNTRUSTED_MAX_FILTER_EXPANSION_RATIO: u64 = 64;
pub const UNTRUSTED_MAX_TOTAL_ALLOC_BYTES: usize = 64 * 1024 * 1024;
/// Strict per-chunk byte ceiling for untrusted files (64 MiB).
pub const UNTRUSTED_MAX_CHUNK_BYTES: u64 = 64 * 1024 * 1024;

/// Unified parser and decoder limits protecting against adversarial files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SecurityLimits {
    /// Maximum number of groups that may be opened or enumerated.
    pub max_groups: usize,
    /// Maximum group nesting depth during traversal.
    pub max_group_depth: usize,
    /// Maximum total objects visited (mitigates hard/soft link DAG amplification).
    pub max_visited_objects: usize,
    /// Maximum attributes decoded on any single group or dataset.
    pub max_attrs_per_object: usize,
    /// Maximum decoded byte length of a single string value.
    pub max_string_bytes: usize,
    /// Maximum element count in a single variable-length sequence.
    pub max_vlen_elements: usize,
    /// Maximum recursion depth across HDF5 external links.
    pub max_external_link_depth: usize,
    /// Maximum external files opened across a handle tree (including linked files).
    pub max_external_file_opens: usize,
    /// Maximum decoded-to-encoded byte ratio permitted across filter stages.
    /// A value of `u64::MAX` disables the ratio check.
    pub max_filter_expansion_ratio: u64,
    /// Cumulative byte budget across metadata/vlen/string/filter allocations per handle tree.
    /// A value of `usize::MAX` disables the cumulative ceiling.
    pub max_total_alloc_bytes: usize,
    /// Maximum encoded or decoded single-chunk byte length permitted (64-bit for HDF5 2.0 `>4 GiB` chunks).
    /// A value of `u64::MAX` defers to the caller/reader `max_chunk_bytes` limit.
    pub max_chunk_bytes: u64,
}

impl Default for SecurityLimits {
    fn default() -> Self {
        Self {
            max_groups: DEFAULT_MAX_GROUPS,
            max_group_depth: DEFAULT_MAX_GROUP_DEPTH,
            max_visited_objects: DEFAULT_MAX_VISITED_OBJECTS,
            max_attrs_per_object: DEFAULT_MAX_ATTRS_PER_OBJECT,
            max_string_bytes: DEFAULT_MAX_STRING_BYTES,
            max_vlen_elements: DEFAULT_MAX_VLEN_ELEMENTS,
            max_external_link_depth: DEFAULT_MAX_EXTERNAL_LINK_DEPTH,
            max_external_file_opens: DEFAULT_MAX_EXTERNAL_FILE_OPENS,
            max_filter_expansion_ratio: DEFAULT_MAX_FILTER_EXPANSION_RATIO,
            max_total_alloc_bytes: DEFAULT_MAX_TOTAL_ALLOC_BYTES,
            max_chunk_bytes: DEFAULT_SECURITY_MAX_CHUNK_BYTES,
        }
    }
}

impl SecurityLimits {
    /// Strict preset suitable for parsing untrusted uploads or multi-tenant inputs.
    pub const fn untrusted() -> Self {
        Self {
            max_groups: UNTRUSTED_MAX_GROUPS,
            max_group_depth: UNTRUSTED_MAX_GROUP_DEPTH,
            max_visited_objects: UNTRUSTED_MAX_VISITED_OBJECTS,
            max_attrs_per_object: UNTRUSTED_MAX_ATTRS_PER_OBJECT,
            max_string_bytes: UNTRUSTED_MAX_STRING_BYTES,
            max_vlen_elements: UNTRUSTED_MAX_VLEN_ELEMENTS,
            max_external_link_depth: UNTRUSTED_MAX_EXTERNAL_LINK_DEPTH,
            max_external_file_opens: UNTRUSTED_MAX_EXTERNAL_FILE_OPENS,
            max_filter_expansion_ratio: UNTRUSTED_MAX_FILTER_EXPANSION_RATIO,
            max_total_alloc_bytes: UNTRUSTED_MAX_TOTAL_ALLOC_BYTES,
            max_chunk_bytes: UNTRUSTED_MAX_CHUNK_BYTES,
        }
    }

    /// Set [`SecurityLimits::max_groups`].
    pub const fn with_max_groups(mut self, limit: usize) -> Self {
        self.max_groups = limit;
        self
    }

    /// Set [`SecurityLimits::max_group_depth`].
    pub const fn with_max_group_depth(mut self, limit: usize) -> Self {
        self.max_group_depth = limit;
        self
    }

    /// Set [`SecurityLimits::max_visited_objects`].
    pub const fn with_max_visited_objects(mut self, limit: usize) -> Self {
        self.max_visited_objects = limit;
        self
    }

    /// Set [`SecurityLimits::max_attrs_per_object`].
    pub const fn with_max_attrs_per_object(mut self, limit: usize) -> Self {
        self.max_attrs_per_object = limit;
        self
    }

    /// Set [`SecurityLimits::max_string_bytes`].
    pub const fn with_max_string_bytes(mut self, limit: usize) -> Self {
        self.max_string_bytes = limit;
        self
    }

    /// Set [`SecurityLimits::max_vlen_elements`].
    pub const fn with_max_vlen_elements(mut self, limit: usize) -> Self {
        self.max_vlen_elements = limit;
        self
    }

    /// Set [`SecurityLimits::max_external_link_depth`].
    pub const fn with_max_external_link_depth(mut self, limit: usize) -> Self {
        self.max_external_link_depth = limit;
        self
    }

    /// Set [`SecurityLimits::max_external_file_opens`].
    pub const fn with_max_external_file_opens(mut self, limit: usize) -> Self {
        self.max_external_file_opens = limit;
        self
    }

    /// Set [`SecurityLimits::max_filter_expansion_ratio`].
    pub const fn with_max_filter_expansion_ratio(mut self, limit: u64) -> Self {
        self.max_filter_expansion_ratio = limit;
        self
    }

    /// Set [`SecurityLimits::max_total_alloc_bytes`].
    pub const fn with_max_total_alloc_bytes(mut self, limit: usize) -> Self {
        self.max_total_alloc_bytes = limit;
        self
    }

    /// Set [`SecurityLimits::max_chunk_bytes`].
    pub const fn with_max_chunk_bytes(mut self, limit: u64) -> Self {
        self.max_chunk_bytes = limit;
        self
    }

    /// Effective 64-bit single-chunk ceiling combining `max_chunk_bytes` and
    /// `max_total_alloc_bytes` without truncating values above `u32::MAX`.
    pub fn effective_max_chunk_bytes(&self) -> u64 {
        let total_cap = u64::try_from(self.max_total_alloc_bytes).unwrap_or(u64::MAX);
        self.max_chunk_bytes.min(total_cap)
    }

    /// Check whether a 64-bit chunk byte length satisfies [`SecurityLimits::max_chunk_bytes`]
    /// and [`SecurityLimits::max_total_alloc_bytes`] before any allocation occurs.
    pub fn check_chunk_bytes(&self, bytes: u64, context: &str) -> std::result::Result<(), String> {
        let cap = self.effective_max_chunk_bytes();
        if bytes > cap {
            return Err(format!(
                "{context}: chunk size {bytes} bytes exceeds security limit {cap} bytes"
            ));
        }
        Ok(())
    }

    /// Check whether a single filter stage expansion exceeds `max_filter_expansion_ratio`.
    pub fn check_filter_expansion(
        &self,
        compressed_bytes: usize,
        decoded_bytes: usize,
        context: &str,
    ) -> std::result::Result<(), String> {
        if self.max_filter_expansion_ratio == u64::MAX || decoded_bytes == 0 {
            return Ok(());
        }
        let denom = u64::try_from(compressed_bytes.max(1)).unwrap_or(u64::MAX);
        let decoded = u64::try_from(decoded_bytes).unwrap_or(u64::MAX);
        let allowed = denom.saturating_mul(self.max_filter_expansion_ratio);
        if decoded > allowed {
            return Err(format!(
                "{context}: decoded size {decoded_bytes} bytes exceeds {}x expansion limit over {compressed_bytes} input bytes (max {allowed} bytes)",
                self.max_filter_expansion_ratio
            ));
        }
        Ok(())
    }

    /// Upper bound on decoded output bytes allowed for one filter stage given `compressed_bytes`.
    pub fn filter_stage_byte_cap(&self, compressed_bytes: usize) -> Option<usize> {
        if self.max_filter_expansion_ratio == u64::MAX {
            return None;
        }
        let denom = u64::try_from(compressed_bytes.max(1)).unwrap_or(u64::MAX);
        let allowed = denom.saturating_mul(self.max_filter_expansion_ratio);
        usize::try_from(allowed).ok()
    }
}

/// Shared atomic counters enforcing [`SecurityLimits`] across a file and its linked children.
#[derive(Debug, Default)]
pub struct SecurityState {
    groups_opened: AtomicUsize,
    visited_objects: AtomicUsize,
    external_file_opens: AtomicUsize,
    total_alloc_bytes: AtomicUsize,
}

impl SecurityState {
    /// Allocate a fresh zeroed counter set.
    pub fn new() -> Self {
        Self::default()
    }

    /// Increment a monotonic counter if doing so keeps it within `limit`.
    fn try_increment(
        counter: &AtomicUsize,
        delta: usize,
        limit: usize,
        label: &str,
    ) -> Result<(), String> {
        let mut current = counter.load(Ordering::Relaxed);
        loop {
            let next = current
                .checked_add(delta)
                .ok_or_else(|| format!("{label} counter overflow (limit {limit})"))?;
            if next > limit {
                return Err(format!("{label} {next} exceeds limit {limit}"));
            }
            match counter.compare_exchange_weak(current, next, Ordering::Relaxed, Ordering::Relaxed)
            {
                Ok(_) => return Ok(()),
                Err(observed) => current = observed,
            }
        }
    }

    /// Record visiting/opening a group against `limits.max_groups`.
    pub fn try_record_group(&self, limits: &SecurityLimits) -> Result<(), String> {
        Self::try_increment(&self.groups_opened, 1, limits.max_groups, "group count")
    }

    /// Record visiting any HDF5 object against `limits.max_visited_objects`.
    pub fn try_record_visited_object(&self, limits: &SecurityLimits) -> Result<(), String> {
        Self::try_increment(
            &self.visited_objects,
            1,
            limits.max_visited_objects,
            "visited object count",
        )
    }

    /// Check whether one more external file open is permitted without incrementing the counter.
    pub fn check_external_file_open(&self, limits: &SecurityLimits) -> Result<(), String> {
        let current = self.external_file_opens.load(Ordering::Relaxed);
        let next = current.checked_add(1).ok_or_else(|| {
            format!(
                "external file open count counter overflow (limit {})",
                limits.max_external_file_opens
            )
        })?;
        if next > limits.max_external_file_opens {
            return Err(format!(
                "external file open count {next} exceeds limit {}",
                limits.max_external_file_opens
            ));
        }
        Ok(())
    }

    /// Record opening an external file against `limits.max_external_file_opens`.
    pub fn try_record_external_file_open(&self, limits: &SecurityLimits) -> Result<(), String> {
        Self::try_increment(
            &self.external_file_opens,
            1,
            limits.max_external_file_opens,
            "external file open count",
        )
    }

    /// Reserve `bytes` against `limits.max_total_alloc_bytes` (no-op when unlimited).
    pub fn try_reserve_alloc(&self, bytes: usize, limits: &SecurityLimits) -> Result<(), String> {
        if limits.max_total_alloc_bytes == usize::MAX || bytes == 0 {
            return Ok(());
        }
        Self::try_increment(
            &self.total_alloc_bytes,
            bytes,
            limits.max_total_alloc_bytes,
            "cumulative decoded allocation bytes",
        )
    }

    /// Release `bytes` previously reserved with [`Self::try_reserve_alloc`] when a
    /// temporary or speculative allocation is dropped or superseded.
    pub fn release_alloc(&self, bytes: usize, limits: &SecurityLimits) {
        if limits.max_total_alloc_bytes == usize::MAX || bytes == 0 {
            return;
        }
        let mut current = self.total_alloc_bytes.load(Ordering::Relaxed);
        loop {
            let next = current.saturating_sub(bytes);
            match self.total_alloc_bytes.compare_exchange_weak(
                current,
                next,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return,
                Err(observed) => current = observed,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn untrusted_preset_is_strictly_tighter_than_default() {
        let def = SecurityLimits::default();
        let strict = SecurityLimits::untrusted();
        assert!(strict.max_groups < def.max_groups);
        assert!(strict.max_group_depth < def.max_group_depth);
        assert!(strict.max_visited_objects < def.max_visited_objects);
        assert!(strict.max_attrs_per_object < def.max_attrs_per_object);
        assert!(strict.max_string_bytes < def.max_string_bytes);
        assert!(strict.max_vlen_elements < def.max_vlen_elements);
        assert!(strict.max_external_link_depth < def.max_external_link_depth);
        assert!(strict.max_external_file_opens < def.max_external_file_opens);
        assert!(strict.max_filter_expansion_ratio < def.max_filter_expansion_ratio);
        assert!(strict.max_total_alloc_bytes < def.max_total_alloc_bytes);
        assert!(strict.max_chunk_bytes < def.max_chunk_bytes);
        assert!(strict
            .check_chunk_bytes(u64::from(u32::MAX) + 1, "large chunk")
            .is_err());
        assert!(SecurityLimits::default()
            .with_max_chunk_bytes(8 * 1024 * 1024 * 1024)
            .check_chunk_bytes(u64::from(u32::MAX) + 1, "large chunk")
            .is_ok());
    }

    #[test]
    fn atomic_counters_reject_overflow_past_limit() {
        let limits = SecurityLimits::default()
            .with_max_groups(2)
            .with_max_visited_objects(2)
            .with_max_external_file_opens(1)
            .with_max_total_alloc_bytes(10);
        let state = SecurityState::new();
        assert!(state.try_record_group(&limits).is_ok());
        assert!(state.try_record_group(&limits).is_ok());
        assert!(state.try_record_group(&limits).is_err());
        assert!(state.check_external_file_open(&limits).is_ok());
        assert!(state.check_external_file_open(&limits).is_ok());
        assert!(state.try_record_external_file_open(&limits).is_ok());
        assert!(state.check_external_file_open(&limits).is_err());
        assert!(state.try_record_external_file_open(&limits).is_err());
        assert!(state.try_reserve_alloc(6, &limits).is_ok());
        assert!(state.try_reserve_alloc(5, &limits).is_err());
        assert!(state.try_reserve_alloc(4, &limits).is_ok());
        state.release_alloc(6, &limits);
        assert!(state.try_reserve_alloc(6, &limits).is_ok());
        assert!(state.try_reserve_alloc(1, &limits).is_err());
        // Saturating release never wraps below zero.
        state.release_alloc(usize::MAX, &limits);
        assert!(state.try_reserve_alloc(10, &limits).is_ok());
        assert!(state.try_reserve_alloc(1, &limits).is_err());
        // Unlimited mode ignores both reserve and release.
        let unlimited = SecurityLimits::default();
        let unlimited_state = SecurityState::new();
        assert!(unlimited_state.try_reserve_alloc(100, &unlimited).is_ok());
        unlimited_state.release_alloc(100, &unlimited);
    }

    #[test]
    fn filter_expansion_ratio_enforces_bound() {
        let limits = SecurityLimits::default().with_max_filter_expansion_ratio(10);
        assert!(limits.check_filter_expansion(10, 100, "deflate").is_ok());
        assert!(limits.check_filter_expansion(10, 101, "deflate").is_err());
        assert!(limits.check_filter_expansion(0, 11, "deflate").is_err());
        assert_eq!(limits.filter_stage_byte_cap(10), Some(100));
    }
}
