//! In-session coalescing free-space interval allocator for incremental HDF5
//! updates.
//!
//! Tracks byte ranges freed by superseded chunks, B-tree nodes, relocated
//! object headers, and replaced continuation blocks. Adjacent and overlapping
//! ranges are merged in `O(log M)` time and reused via best-fit allocation
//! before growing the file EOF cursor.

use std::collections::{BTreeMap, BTreeSet};

use crate::{align_u64, checked_add_u64, Error, Result, UNDEFINED_ADDRESS};

/// Default allocation alignment (in bytes) for free-space reuse.
pub const DEFAULT_FREE_SPACE_ALIGNMENT: u64 = 8;

/// Default minimum leftover fragment size (in bytes) retained after splitting
/// a larger free interval.
pub const DEFAULT_MIN_FRAGMENT_BYTES: u64 = 8;

/// Configuration for `FreeSpaceList`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FreeSpaceConfig {
    /// Enable reclaiming and reusing freed byte intervals.
    pub enabled: bool,
    /// Alignment granularity in bytes (must be a non-zero power of two).
    pub alignment: u64,
    /// Minimum split remainder (in bytes) kept on the free list.
    pub min_fragment_bytes: u64,
}

impl Default for FreeSpaceConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            alignment: DEFAULT_FREE_SPACE_ALIGNMENT,
            min_fragment_bytes: DEFAULT_MIN_FRAGMENT_BYTES,
        }
    }
}

impl FreeSpaceConfig {
    /// Validate allocator configuration parameters.
    pub fn validate(&self) -> Result<()> {
        if !self.alignment.is_power_of_two() {
            return Err(Error::InvalidDefinition(format!(
                "free-space alignment must be a non-zero power of two, got {}",
                self.alignment
            )));
        }
        Ok(())
    }
}

/// Coalescing interval free-space allocator backed by dual ordered indexes:
/// `by_start` (`offset -> length`) for coalescing and `by_size`
/// (`(length, offset)`) for best-fit lookup.
#[derive(Debug, Clone)]
pub(crate) struct FreeSpaceList {
    config: FreeSpaceConfig,
    by_start: BTreeMap<u64, u64>,
    by_size: BTreeSet<(u64, u64)>,
    total_bytes: u64,
}

impl FreeSpaceList {
    pub(crate) fn new(config: FreeSpaceConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            by_start: BTreeMap::new(),
            by_size: BTreeSet::new(),
            total_bytes: 0,
        })
    }

    pub(crate) fn is_enabled(&self) -> bool {
        self.config.enabled
    }

    /// Total bytes currently held across all free intervals.
    pub(crate) fn free_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// Number of disjoint coalesced free intervals.
    pub(crate) fn block_count(&self) -> usize {
        self.by_start.len()
    }

    /// Return `[offset, offset + len)` to the free list, coalescing with any
    /// adjacent or overlapping free intervals.
    pub(crate) fn free(&mut self, offset: u64, len: u64) {
        if !self.config.enabled || len == 0 || offset == UNDEFINED_ADDRESS {
            return;
        }
        let Some(mut end) = offset.checked_add(len) else {
            return;
        };
        let mut start = offset;

        // Collect all existing intervals overlapping or touching [start, end].
        let mut to_merge = Vec::new();
        if let Some((&prev_start, &prev_len)) = self.by_start.range(..=start).next_back() {
            let prev_end = prev_start.saturating_add(prev_len);
            if prev_end >= start {
                start = start.min(prev_start);
                end = end.max(prev_end);
                to_merge.push((prev_start, prev_len));
            }
        }
        let right_candidates: Vec<(u64, u64)> = self
            .by_start
            .range(offset..)
            .take_while(|(&s, _)| s <= end)
            .map(|(&s, &l)| (s, l))
            .collect();
        for (s, l) in right_candidates {
            if to_merge.first().is_some_and(|&(ps, _)| ps == s) {
                continue;
            }
            end = end.max(s.saturating_add(l));
            to_merge.push((s, l));
        }

        for (old_s, old_l) in to_merge {
            self.remove_entry(old_s, old_l);
        }
        self.insert_entry(start, end.saturating_sub(start));
    }

    /// Allocate an aligned block of `size` bytes, preferring the smallest
    /// fitting free interval and otherwise bumping `*eof`.
    ///
    /// Returns `(address, reserved_len)` where `reserved_len` is `size` rounded
    /// up to `config.alignment` (or slightly larger if a trailing sliver below
    /// `config.min_fragment_bytes` is absorbed).
    pub(crate) fn alloc(&mut self, size: u64, eof: &mut u64) -> Result<(u64, u64)> {
        if size == 0 {
            return Ok((align_u64(*eof, self.config.alignment), 0));
        }
        let align = self.config.alignment;
        let aligned_size = align_u64(size, align);

        if self.config.enabled {
            let candidate =
                self.by_size
                    .range((aligned_size, 0)..)
                    .find_map(|&(block_len, block_start)| {
                        let aligned_start = align_u64(block_start, align);
                        let prefix = aligned_start.checked_sub(block_start)?;
                        let usable = block_len.checked_sub(prefix)?;
                        (usable >= aligned_size).then_some((block_start, block_len, aligned_start))
                    });

            if let Some((block_start, block_len, aligned_start)) = candidate {
                self.remove_entry(block_start, block_len);
                let block_end = block_start.saturating_add(block_len);
                let prefix_len = aligned_start.saturating_sub(block_start);
                if prefix_len >= self.config.min_fragment_bytes {
                    self.insert_entry(block_start, prefix_len);
                }
                let alloc_end = aligned_start.saturating_add(aligned_size);
                let suffix_len = block_end.saturating_sub(alloc_end);
                let reserved = if suffix_len >= self.config.min_fragment_bytes {
                    self.insert_entry(alloc_end, suffix_len);
                    aligned_size
                } else {
                    aligned_size.saturating_add(suffix_len)
                };
                return Ok((aligned_start, reserved));
            }
        }

        let addr = align_u64(*eof, align);
        let next_eof = checked_add_u64(addr, aligned_size, "free-space allocation end")?;
        *eof = next_eof;
        Ok((addr, aligned_size))
    }

    fn insert_entry(&mut self, start: u64, len: u64) {
        if len == 0 {
            return;
        }
        self.by_start.insert(start, len);
        self.by_size.insert((len, start));
        self.total_bytes = self.total_bytes.saturating_add(len);
    }

    fn remove_entry(&mut self, start: u64, len: u64) {
        if self.by_start.remove(&start).is_some() {
            self.by_size.remove(&(len, start));
            self.total_bytes = self.total_bytes.saturating_sub(len);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coalesces_adjacent_and_overlapping_intervals() {
        let mut fs = FreeSpaceList::new(FreeSpaceConfig::default()).unwrap();
        fs.free(128, 32);
        fs.free(64, 64);
        assert_eq!(fs.block_count(), 1);
        assert_eq!(fs.free_bytes(), 96);

        fs.free(160, 40);
        assert_eq!(fs.block_count(), 1);
        assert_eq!(fs.free_bytes(), 136);

        // Overlapping insert must not double-count freed bytes.
        fs.free(80, 100);
        assert_eq!(fs.block_count(), 1);
        assert_eq!(fs.free_bytes(), 136);
    }

    #[test]
    fn best_fit_reuses_and_splits_aligned_blocks() {
        let mut fs = FreeSpaceList::new(FreeSpaceConfig::default()).unwrap();
        fs.free(1024, 128);
        fs.free(2048, 32);
        let mut eof = 4096;

        let (a1, r1) = fs.alloc(24, &mut eof).unwrap();
        assert_eq!(a1, 2048);
        assert_eq!(r1, 24);
        assert_eq!(fs.free_bytes(), 136);
        assert_eq!(eof, 4096);

        let (a2, r2) = fs.alloc(64, &mut eof).unwrap();
        assert_eq!(a2, 1024);
        assert_eq!(r2, 64);
        assert_eq!(fs.free_bytes(), 72);
        assert_eq!(eof, 4096);

        // Unaligned block keeps alignment without overlapping prior allocations.
        fs.free(501, 64);
        let (a3, _) = fs.alloc(32, &mut eof).unwrap();
        assert_eq!(a3 % 8, 0);
        assert!(a3 >= 501);
        assert_eq!(eof, 4096);
    }
}
