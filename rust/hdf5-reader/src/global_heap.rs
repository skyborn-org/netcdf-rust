//! HDF5 Global Heap Collection (GCOL).
//!
//! Global heaps store variable-length data such as variable-length strings
//! and VL arrays. Each collection is a contiguous block in the file that
//! contains multiple heap objects. Objects are referenced by a global heap
//! ID that encodes the collection address and the object index.
//!
//! An object with index 0 marks the free space sentinel and terminates
//! parsing of the collection.

#![cfg_attr(
    not(test),
    deny(
        clippy::arithmetic_side_effects,
        clippy::indexing_slicing,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap
    )
)]

use std::sync::Arc;

use hdf5_core::{SecurityLimits, SecurityState};
use lru::LruCache;

use crate::error::{Error, Result};
use crate::io::{u64_to_usize, Cursor};
use crate::storage::Storage;

/// Signature bytes for a Global Heap Collection: ASCII `GCOL`.
const GCOL_SIGNATURE: [u8; 4] = *b"GCOL";

/// Bytes of object data a [`GlobalHeapCache`] holds before it evicts.
const GLOBAL_HEAP_CACHE_MAX_BYTES: usize = 64 * 1024 * 1024;

/// Speculative initial read window for batched global heap prefetching (4 KiB,
/// matching HDF5's default minimum global heap collection size).
pub(crate) const SPECULATIVE_GCOL_WINDOW_BYTES: usize = 4096;

/// Configuration for batched speculative global heap prefetching.
pub(crate) struct GlobalHeapPrefetchConfig<'a> {
    pub(crate) offset_size: u8,
    pub(crate) length_size: u8,
    pub(crate) max_read_bytes: usize,
    pub(crate) max_cache_bytes: usize,
    pub(crate) security_limits: Option<&'a SecurityLimits>,
    pub(crate) security_state: Option<&'a SecurityState>,
}

/// Pending tail read for an oversized global heap collection (`collection_len > window_len`).
struct OversizedGcolTail {
    address: u64,
    window_start: usize,
    window_len: usize,
    tail_offset: u64,
    collection_len: usize,
}

/// A single object within a global heap collection.
#[derive(Debug, Clone)]
pub struct GlobalHeapObject {
    /// Heap object index (1-based; index 0 is the free-space sentinel).
    pub index: u16,
    /// Reference count.
    pub reference_count: u16,
    /// Raw object data.
    pub data: Vec<u8>,
}

/// A parsed global heap collection containing zero or more heap objects.
#[derive(Debug, Clone)]
pub struct GlobalHeapCollection {
    /// The heap objects in this collection.
    pub objects: Vec<GlobalHeapObject>,
}

impl GlobalHeapCollection {
    /// Parse a global heap collection at the current cursor position.
    ///
    /// Format:
    /// - Signature: `GCOL` (4 bytes)
    /// - Version: 1 (1 byte)
    /// - Reserved: 3 bytes
    /// - Collection size (`length_size` bytes) — total size including header
    /// - Then global heap objects until the collection is exhausted.
    ///
    /// Each global heap object:
    /// - Heap object index (u16 LE)
    /// - Reference count (u16 LE)
    /// - Reserved (4 bytes)
    /// - Object size (`length_size` bytes)
    /// - Object data (padded to 8-byte boundary)
    /// - An index of 0 signals free space / end of objects.
    pub fn parse(cursor: &mut Cursor, _offset_size: u8, length_size: u8) -> Result<Self> {
        let header_start = cursor.position();

        let sig = cursor.read_bytes(4)?;
        if sig != GCOL_SIGNATURE {
            return Err(Error::InvalidGlobalHeapSignature);
        }

        let version = cursor.read_u8()?;
        if version != 1 {
            return Err(Error::UnsupportedGlobalHeapVersion(version));
        }

        // Reserved 3 bytes
        cursor.skip(3)?;

        let collection_size = cursor.read_length(length_size)?;

        // The collection_size includes the header we just read. Calculate the
        // end boundary so we don't read past it.
        let collection_end = header_start
            .checked_add(collection_size)
            .ok_or_else(|| Error::InvalidData("global heap collection size overflows".into()))?;

        let mut objects = Vec::new();

        loop {
            // Check if we have enough room for at least an object header
            // (2 + 2 + 4 + length_size bytes minimum).
            let min_obj_header = 8u64.saturating_add(u64::from(length_size));
            if cursor.position().saturating_add(min_obj_header) > collection_end {
                break;
            }

            let index = cursor.read_u16_le()?;

            // Index 0 = free space sentinel — stop parsing.
            if index == 0 {
                break;
            }

            let reference_count = cursor.read_u16_le()?;
            // Reserved 4 bytes
            cursor.skip(4)?;
            let obj_size = cursor.read_length(length_size)?;

            // Guard against reading past the collection.
            if cursor.position().saturating_add(obj_size) > collection_end {
                return Err(Error::UnexpectedEof {
                    offset: cursor.position(),
                    needed: obj_size,
                    available: collection_end.saturating_sub(cursor.position()),
                });
            }

            let obj_len = usize::try_from(obj_size).map_err(|_| {
                Error::InvalidData("global heap object size exceeds platform usize capacity".into())
            })?;
            let raw_slice = cursor.read_bytes(obj_len)?;
            let mut data = Vec::new();
            data.try_reserve_exact(obj_len).map_err(|_| {
                Error::ResourceLimit(format!(
                    "failed to allocate {obj_len} bytes for global heap object"
                ))
            })?;
            data.extend_from_slice(raw_slice);

            // Object data is padded to an 8-byte boundary.
            let padding = obj_size.wrapping_neg() & 7;
            if padding > 0 && cursor.position().saturating_add(padding) <= collection_end {
                cursor.skip(u64_to_usize(padding)?)?;
            }

            objects.push(GlobalHeapObject {
                index,
                reference_count,
                data,
            });
        }

        Ok(GlobalHeapCollection { objects })
    }

    /// Parse a global heap collection from random-access storage.
    pub fn parse_at_storage(
        storage: &dyn Storage,
        address: u64,
        offset_size: u8,
        length_size: u8,
    ) -> Result<Self> {
        Self::parse_at_storage_with_security(
            storage,
            address,
            offset_size,
            length_size,
            usize::MAX,
            None,
            None,
        )
    }

    /// Byte length of the fixed GCOL header (`GCOL` + version + reserved + collection size).
    pub(crate) fn header_len(length_size: u8) -> usize {
        8usize.saturating_add(usize::from(length_size))
    }

    /// Parse and validate a GCOL header from `bytes`, returning the total
    /// `collection_len` in bytes.
    pub(crate) fn parse_header_collection_len(bytes: &[u8], length_size: u8) -> Result<usize> {
        let mut cursor = Cursor::new(bytes);
        let sig = cursor.read_bytes(4)?;
        if sig != GCOL_SIGNATURE {
            return Err(Error::InvalidGlobalHeapSignature);
        }

        let version = cursor.read_u8()?;
        if version != 1 {
            return Err(Error::UnsupportedGlobalHeapVersion(version));
        }

        cursor.skip(3)?;
        let collection_size = cursor.read_length(length_size)?;
        usize::try_from(collection_size).map_err(|_| {
            Error::InvalidData("global heap collection exceeds platform usize capacity".into())
        })
    }

    /// Parse a global heap collection from random-access storage while enforcing
    /// `max_read_bytes` and optional [`SecurityLimits`] / [`SecurityState`].
    pub(crate) fn parse_at_storage_with_security(
        storage: &dyn Storage,
        address: u64,
        offset_size: u8,
        length_size: u8,
        max_read_bytes: usize,
        security_limits: Option<&SecurityLimits>,
        security_state: Option<&SecurityState>,
    ) -> Result<Self> {
        let header_len = Self::header_len(length_size);
        if header_len > max_read_bytes {
            return Err(Error::ResourceLimit(format!(
                "global heap header ({header_len} bytes) exceeds max_read_bytes ({max_read_bytes})"
            )));
        }
        let header = storage.read_range(address, header_len)?;
        let collection_len = Self::parse_header_collection_len(header.as_ref(), length_size)?;
        if collection_len > max_read_bytes {
            return Err(Error::ResourceLimit(format!(
                "global heap collection ({collection_len} bytes) exceeds max_read_bytes ({max_read_bytes})"
            )));
        }
        if let (Some(limits), Some(state)) = (security_limits, security_state) {
            state
                .try_reserve_alloc(collection_len, limits)
                .map_err(Error::ResourceLimit)?;
        }
        let bytes = storage.read_range(address, collection_len)?;
        let mut full_cursor = Cursor::new(bytes.as_ref());
        Self::parse(&mut full_cursor, offset_size, length_size)
    }

    /// Speculatively prefetch a sorted, deduplicated slice of uncached global heap
    /// addresses using one 4 KiB initial `Storage::read_ranges_into` pass and at
    /// most one batched overflow `Storage::read_ranges_into` pass for collections
    /// larger than 4 KiB.
    ///
    /// Malformed, out-of-bounds, or limit-exceeding entries are skipped rather than
    /// returning an error so per-element resolution preserves exact error reporting
    /// in element order.
    pub(crate) fn prefetch_from_storage_with_security(
        storage: &dyn Storage,
        addresses: &[u64],
        config: &GlobalHeapPrefetchConfig<'_>,
    ) -> Vec<(u64, Arc<Self>)> {
        let offset_size = config.offset_size;
        let length_size = config.length_size;
        let max_read_bytes = config.max_read_bytes;
        let max_cache_bytes = config.max_cache_bytes;
        let security_limits = config.security_limits;
        let security_state = config.security_state;
        if storage.is_zero_copy() || addresses.len() < 2 || max_cache_bytes == 0 {
            return Vec::new();
        }
        let header_len = Self::header_len(length_size);
        if header_len > max_read_bytes {
            return Vec::new();
        }
        let file_len = storage.len();
        let max_window = SPECULATIVE_GCOL_WINDOW_BYTES.min(max_read_bytes);

        let mut planned: Vec<(u64, usize, usize)> = Vec::with_capacity(addresses.len());
        let mut total_window_bytes = 0usize;
        for &address in addresses {
            let available = file_len.saturating_sub(address);
            let available_usize = usize::try_from(available).unwrap_or(usize::MAX);
            let window_len = max_window.min(available_usize);
            if window_len < header_len {
                continue;
            }
            let Some(next_total) = total_window_bytes.checked_add(window_len) else {
                break;
            };
            if next_total > max_cache_bytes {
                break;
            }
            planned.push((address, total_window_bytes, window_len));
            total_window_bytes = next_total;
        }
        if planned.len() < 2 {
            return Vec::new();
        }

        if let (Some(limits), Some(state)) = (security_limits, security_state) {
            if state.try_reserve_alloc(total_window_bytes, limits).is_err() {
                return Vec::new();
            }
        }

        let mut initial_buf = Vec::new();
        if initial_buf.try_reserve_exact(total_window_bytes).is_err() {
            return Vec::new();
        }
        initial_buf.resize(total_window_bytes, 0);

        {
            let mut ops = Vec::with_capacity(planned.len());
            let mut rest = initial_buf.as_mut_slice();
            for &(address, _, window_len) in &planned {
                let Some((head, tail)) = rest.split_at_mut_checked(window_len) else {
                    return Vec::new();
                };
                ops.push((address, head));
                rest = tail;
            }
            if storage.read_ranges_into(&mut ops).is_err() {
                return Vec::new();
            }
        }

        let mut parsed: Vec<(u64, Arc<Self>)> = Vec::with_capacity(planned.len());
        let mut cached_bytes = 0usize;
        let mut oversized: Vec<OversizedGcolTail> = Vec::new();
        let mut pending_oversized_bytes = 0usize;

        for &(address, window_start, window_len) in &planned {
            let Some(window_end) = window_start.checked_add(window_len) else {
                continue;
            };
            let Some(window) = initial_buf.get(window_start..window_end) else {
                continue;
            };
            let Ok(collection_len) = Self::parse_header_collection_len(window, length_size) else {
                continue;
            };
            if collection_len < header_len || collection_len > max_read_bytes {
                continue;
            }
            let Ok(collection_len_u64) = u64::try_from(collection_len) else {
                continue;
            };
            let Some(collection_end) = address.checked_add(collection_len_u64) else {
                continue;
            };
            if collection_end > file_len {
                continue;
            }

            if collection_len <= window_len {
                let Some(col_bytes) = window.get(..collection_len) else {
                    continue;
                };
                let mut cursor = Cursor::new(col_bytes);
                let Ok(col) = Self::parse(&mut cursor, offset_size, length_size) else {
                    continue;
                };
                let obj_bytes = col.data_bytes();
                let Some(next_cached) = cached_bytes.checked_add(obj_bytes) else {
                    continue;
                };
                if next_cached <= max_cache_bytes {
                    cached_bytes = next_cached;
                    parsed.push((address, Arc::new(col)));
                }
            } else {
                let remaining_budget = max_cache_bytes
                    .saturating_sub(cached_bytes)
                    .saturating_sub(pending_oversized_bytes);
                if collection_len > remaining_budget {
                    continue;
                }
                let Ok(window_len_u64) = u64::try_from(window_len) else {
                    continue;
                };
                let Some(tail_offset) = address.checked_add(window_len_u64) else {
                    continue;
                };
                if let (Some(limits), Some(state)) = (security_limits, security_state) {
                    if state.try_reserve_alloc(collection_len, limits).is_err() {
                        continue;
                    }
                }
                pending_oversized_bytes = pending_oversized_bytes.saturating_add(collection_len);
                oversized.push(OversizedGcolTail {
                    address,
                    window_start,
                    window_len,
                    tail_offset,
                    collection_len,
                });
            }
        }

        if !oversized.is_empty() {
            let mut stitched: Vec<(u64, usize, u64, Vec<u8>)> = Vec::with_capacity(oversized.len());
            for req in oversized {
                let Some(window_end) = req.window_start.checked_add(req.window_len) else {
                    continue;
                };
                let Some(prefix) = initial_buf.get(req.window_start..window_end) else {
                    continue;
                };
                let mut buf = Vec::new();
                if buf.try_reserve_exact(req.collection_len).is_err() {
                    continue;
                }
                buf.extend_from_slice(prefix);
                buf.resize(req.collection_len, 0);
                stitched.push((req.address, req.window_len, req.tail_offset, buf));
            }

            if !stitched.is_empty() {
                let tail_ok = {
                    let mut tail_ops = Vec::with_capacity(stitched.len());
                    for (_, window_len, tail_offset, buf) in &mut stitched {
                        if let Some(tail) = buf.get_mut(*window_len..) {
                            tail_ops.push((*tail_offset, tail));
                        }
                    }
                    !tail_ops.is_empty() && storage.read_ranges_into(&mut tail_ops).is_ok()
                };

                if tail_ok {
                    for (address, _, _, buf) in stitched {
                        let mut cursor = Cursor::new(buf.as_slice());
                        let Ok(col) = Self::parse(&mut cursor, offset_size, length_size) else {
                            continue;
                        };
                        let obj_bytes = col.data_bytes();
                        let Some(next_cached) = cached_bytes.checked_add(obj_bytes) else {
                            continue;
                        };
                        if next_cached <= max_cache_bytes {
                            cached_bytes = next_cached;
                            parsed.push((address, Arc::new(col)));
                        }
                    }
                }
            }
        }

        parsed
    }

    /// Look up an object by its index within this collection.
    pub fn get_object(&self, index: u16) -> Option<&GlobalHeapObject> {
        // Writers number objects from 1 in order, so the position is usually the index.
        usize::from(index)
            .checked_sub(1)
            .and_then(|position| self.objects.get(position))
            .filter(|object| object.index == index)
            .or_else(|| self.objects.iter().find(|object| object.index == index))
    }

    fn data_bytes(&self) -> usize {
        self.objects
            .iter()
            .fold(0usize, |acc, object| acc.saturating_add(object.data.len()))
    }
}

/// Recently parsed collections by address, so that reading the elements of a
/// variable-length dataset parses each collection once rather than once per element.
pub(crate) struct GlobalHeapCache {
    collections: LruCache<u64, Arc<GlobalHeapCollection>>,
    bytes: usize,
    max_bytes: usize,
}

impl Default for GlobalHeapCache {
    fn default() -> Self {
        Self::with_max_bytes(GLOBAL_HEAP_CACHE_MAX_BYTES)
    }
}

impl GlobalHeapCache {
    fn with_max_bytes(max_bytes: usize) -> Self {
        Self {
            collections: LruCache::unbounded(),
            bytes: 0,
            max_bytes,
        }
    }

    pub(crate) fn get(&mut self, address: u64) -> Option<Arc<GlobalHeapCollection>> {
        self.collections.get(&address).cloned()
    }

    pub(crate) fn contains(&self, address: u64) -> bool {
        self.collections.contains(&address)
    }

    pub(crate) fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    /// Cache `collection`, evicting the least recently used entries once over
    /// budget. Collections larger than `max_bytes` are not retained.
    pub(crate) fn insert(&mut self, address: u64, collection: Arc<GlobalHeapCollection>) {
        let new_bytes = collection.data_bytes();
        if let Some(replaced) = self.collections.pop(&address) {
            self.bytes = self.bytes.saturating_sub(replaced.data_bytes());
        }
        if new_bytes > self.max_bytes {
            return;
        }
        self.bytes = self.bytes.saturating_add(new_bytes);
        let _ = self.collections.put(address, collection);
        while self.bytes > self.max_bytes {
            let Some((_, evicted)) = self.collections.pop_lru() else {
                break;
            };
            self.bytes = self.bytes.saturating_sub(evicted.data_bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a minimal global heap collection with the given objects.
    /// Each object is (index, ref_count, data).
    fn build_gcol(objects: &[(u16, u16, &[u8])], length_size: u8) -> Vec<u8> {
        let mut body = Vec::new();
        for &(index, ref_count, data) in objects {
            body.extend_from_slice(&index.to_le_bytes());
            body.extend_from_slice(&ref_count.to_le_bytes());
            body.extend_from_slice(&[0u8; 4]); // reserved
            match length_size {
                4 => body.extend_from_slice(&(data.len() as u32).to_le_bytes()),
                8 => body.extend_from_slice(&(data.len() as u64).to_le_bytes()),
                _ => panic!("test only supports 4/8"),
            }
            body.extend_from_slice(data);
            // Pad to 8-byte boundary
            let padded = (data.len() + 7) & !7;
            body.resize(body.len() + (padded - data.len()), 0);
        }
        // Free space sentinel (index 0)
        body.extend_from_slice(&0u16.to_le_bytes());

        // Build full collection
        let header_size = 4 + 1 + 3 + length_size as usize; // sig + ver + reserved + size
        let collection_size = header_size + body.len();

        let mut buf = Vec::new();
        buf.extend_from_slice(b"GCOL");
        buf.push(1); // version
        buf.extend_from_slice(&[0, 0, 0]); // reserved
        match length_size {
            4 => buf.extend_from_slice(&(collection_size as u32).to_le_bytes()),
            8 => buf.extend_from_slice(&(collection_size as u64).to_le_bytes()),
            _ => panic!("test only supports 4/8"),
        }
        buf.extend(body);
        buf
    }

    fn collection(objects: &[(u16, &[u8])]) -> Arc<GlobalHeapCollection> {
        Arc::new(GlobalHeapCollection {
            objects: objects
                .iter()
                .map(|&(index, data)| GlobalHeapObject {
                    index,
                    reference_count: 1,
                    data: data.to_vec(),
                })
                .collect(),
        })
    }

    #[test]
    fn get_object_finds_objects_stored_out_of_order() {
        let collection = collection(&[(2, b"b"), (1, b"a"), (9, b"z")]);
        assert_eq!(collection.get_object(1).unwrap().data, b"a");
        assert_eq!(collection.get_object(2).unwrap().data, b"b");
        assert_eq!(collection.get_object(9).unwrap().data, b"z");
        assert!(collection.get_object(0).is_none());
        assert!(collection.get_object(3).is_none());
    }

    #[test]
    fn cache_evicts_least_recently_used_collections_over_budget() {
        let mut cache = GlobalHeapCache::with_max_bytes(10);
        cache.insert(1, collection(&[(1, &[0; 4])]));
        cache.insert(2, collection(&[(1, &[0; 4])]));
        assert!(cache.get(1).is_some());

        cache.insert(3, collection(&[(1, &[0; 4])]));
        assert!(cache.get(2).is_none());
        assert!(cache.get(1).is_some());
        assert!(cache.get(3).is_some());
    }

    #[test]
    fn cache_rejects_a_collection_larger_than_its_budget() {
        let mut cache = GlobalHeapCache::with_max_bytes(10);
        cache.insert(1, collection(&[(1, &[0; 4])]));
        cache.insert(2, collection(&[(1, &[0; 64])]));
        assert!(cache.get(1).is_some());
        assert!(cache.get(2).is_none());
        cache.insert(1, collection(&[(1, &[0; 64])]));
        assert!(cache.get(1).is_none());
        assert_eq!(cache.bytes, 0);
    }

    #[test]
    fn replacing_a_cached_collection_does_not_leak_its_bytes() {
        let mut cache = GlobalHeapCache::with_max_bytes(10);
        cache.insert(1, collection(&[(1, &[0; 8])]));
        cache.insert(1, collection(&[(1, &[0; 8])]));
        cache.insert(2, collection(&[(1, &[0; 2])]));
        assert!(cache.get(1).is_some());
        assert!(cache.get(2).is_some());
    }

    #[test]
    fn sizes_that_overflow_are_errors() {
        // Collection size u64::MAX at offset 8: its end does not fit in u64.
        let mut data = vec![0u8; 8];
        let mut gcol = build_gcol(&[(1, 1, b"x")], 8);
        gcol[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
        data.extend(gcol);
        let mut cursor = Cursor::new(&data);
        cursor.set_position(8);
        assert!(matches!(
            GlobalHeapCollection::parse(&mut cursor, 8, 8),
            Err(Error::InvalidData(_))
        ));

        // Object size u64::MAX: past the end of the collection.
        let mut data = build_gcol(&[(1, 1, b"x")], 8);
        data[24..32].copy_from_slice(&u64::MAX.to_le_bytes());
        let mut cursor = Cursor::new(&data);
        assert!(matches!(
            GlobalHeapCollection::parse(&mut cursor, 8, 8),
            Err(Error::UnexpectedEof { .. })
        ));
    }

    #[test]
    fn parse_empty_collection() {
        let data = build_gcol(&[], 8);
        let mut cursor = Cursor::new(&data);
        let col = GlobalHeapCollection::parse(&mut cursor, 8, 8).unwrap();
        assert!(col.objects.is_empty());
    }

    #[test]
    fn parse_single_object() {
        let obj_data = b"hello world";
        let data = build_gcol(&[(1, 1, obj_data)], 8);
        let mut cursor = Cursor::new(&data);
        let col = GlobalHeapCollection::parse(&mut cursor, 8, 8).unwrap();

        assert_eq!(col.objects.len(), 1);
        assert_eq!(col.objects[0].index, 1);
        assert_eq!(col.objects[0].reference_count, 1);
        assert_eq!(col.objects[0].data, obj_data);
    }

    #[test]
    fn parse_multiple_objects() {
        let data = build_gcol(
            &[
                (1, 1, b"alpha"),
                (2, 3, b"beta"),
                (5, 0, b"gamma123"), // 8 bytes, no padding needed
            ],
            8,
        );
        let mut cursor = Cursor::new(&data);
        let col = GlobalHeapCollection::parse(&mut cursor, 8, 8).unwrap();

        assert_eq!(col.objects.len(), 3);

        let obj1 = col.get_object(1).unwrap();
        assert_eq!(obj1.data, b"alpha");
        assert_eq!(obj1.reference_count, 1);

        let obj2 = col.get_object(2).unwrap();
        assert_eq!(obj2.data, b"beta");
        assert_eq!(obj2.reference_count, 3);

        let obj5 = col.get_object(5).unwrap();
        assert_eq!(obj5.data, b"gamma123");

        assert!(col.get_object(99).is_none());
    }

    #[test]
    fn parse_4byte_lengths() {
        let data = build_gcol(&[(1, 2, b"test")], 4);
        let mut cursor = Cursor::new(&data);
        let col = GlobalHeapCollection::parse(&mut cursor, 4, 4).unwrap();

        assert_eq!(col.objects.len(), 1);
        assert_eq!(col.objects[0].data, b"test");
    }

    #[test]
    fn bad_signature() {
        let mut data = build_gcol(&[], 8);
        data[0] = b'X';
        let mut cursor = Cursor::new(&data);
        assert!(matches!(
            GlobalHeapCollection::parse(&mut cursor, 8, 8),
            Err(Error::InvalidGlobalHeapSignature)
        ));
    }

    #[test]
    fn bad_version() {
        let mut data = build_gcol(&[], 8);
        data[4] = 2; // version 2
        let mut cursor = Cursor::new(&data);
        assert!(matches!(
            GlobalHeapCollection::parse(&mut cursor, 8, 8),
            Err(Error::UnsupportedGlobalHeapVersion(2))
        ));
    }

    #[test]
    fn parse_at_storage_enforces_read_and_alloc_limits() {
        let data = build_gcol(&[(1, 1, &[b'a'; 32])], 8);
        let storage = crate::storage::BytesStorage::new(data.clone());
        let err =
            GlobalHeapCollection::parse_at_storage_with_security(&storage, 0, 8, 8, 24, None, None);
        assert!(matches!(err, Err(Error::ResourceLimit(_))));

        let limits = SecurityLimits::untrusted().with_max_total_alloc_bytes(24);
        let state = SecurityState::new();
        let err = GlobalHeapCollection::parse_at_storage_with_security(
            &storage,
            0,
            8,
            8,
            usize::MAX,
            Some(&limits),
            Some(&state),
        );
        assert!(matches!(err, Err(Error::ResourceLimit(_))));
    }

    fn build_padded_gcol(
        objects: &[(u16, u16, &[u8])],
        length_size: u8,
        min_size: usize,
    ) -> Vec<u8> {
        let mut raw = build_gcol(objects, length_size);
        if raw.len() < min_size {
            let new_len = min_size;
            raw.resize(new_len, 0);
            match length_size {
                4 => raw[8..12].copy_from_slice(&(new_len as u32).to_le_bytes()),
                8 => raw[8..16].copy_from_slice(&(new_len as u64).to_le_bytes()),
                _ => panic!("test only supports 4/8"),
            }
        }
        raw
    }

    #[test]
    fn prefetch_twenty_standard_collections_uses_single_multi_range_read() {
        let mut file_bytes = Vec::new();
        let mut addresses = Vec::new();
        for i in 0..20usize {
            let payload = format!("item-{i:02}");
            let gcol = build_padded_gcol(&[(1, 1, payload.as_bytes())], 8, 4096);
            assert_eq!(gcol.len(), 4096);
            addresses.push(file_bytes.len() as u64);
            file_bytes.extend_from_slice(&gcol);
        }

        let spy = crate::io::tests::SpyStorage::new(file_bytes);
        let config = GlobalHeapPrefetchConfig {
            offset_size: 8,
            length_size: 8,
            max_read_bytes: usize::MAX,
            max_cache_bytes: GLOBAL_HEAP_CACHE_MAX_BYTES,
            security_limits: None,
            security_state: None,
        };
        let fetched =
            GlobalHeapCollection::prefetch_from_storage_with_security(&spy, &addresses, &config);

        assert_eq!(fetched.len(), 20);
        assert_eq!(*spy.read_range_calls.lock().unwrap(), 0);
        assert_eq!(*spy.read_range_into_calls.lock().unwrap(), 0);
        assert_eq!(*spy.read_ranges_into_sizes.lock().unwrap(), vec![20]);
        for (i, (addr, col)) in fetched.iter().enumerate() {
            assert_eq!(*addr, addresses[i]);
            let expected = format!("item-{i:02}");
            assert_eq!(col.get_object(1).unwrap().data, expected.as_bytes());
        }
    }

    #[test]
    fn prefetch_mixed_standard_and_oversized_collections_uses_two_multi_range_reads() {
        let mut file_bytes = Vec::new();
        let mut addresses = Vec::new();
        let mut expected_payloads = Vec::new();
        for i in 0..10usize {
            let (payload, target_size) = if i % 3 == 0 {
                (vec![b'L'; 12 * 1024], 16 * 1024)
            } else {
                (format!("small-{i:02}").into_bytes(), 4096)
            };
            let gcol = build_padded_gcol(&[(1, 1, &payload)], 8, target_size);
            assert_eq!(gcol.len(), target_size);
            addresses.push(file_bytes.len() as u64);
            expected_payloads.push(payload);
            file_bytes.extend_from_slice(&gcol);
        }

        let spy = crate::io::tests::SpyStorage::new(file_bytes);
        let config = GlobalHeapPrefetchConfig {
            offset_size: 8,
            length_size: 8,
            max_read_bytes: usize::MAX,
            max_cache_bytes: GLOBAL_HEAP_CACHE_MAX_BYTES,
            security_limits: None,
            security_state: None,
        };
        let fetched =
            GlobalHeapCollection::prefetch_from_storage_with_security(&spy, &addresses, &config);

        assert_eq!(fetched.len(), 10);
        assert_eq!(*spy.read_range_calls.lock().unwrap(), 0);
        assert_eq!(*spy.read_range_into_calls.lock().unwrap(), 0);
        // 10 in the initial 4 KiB pass, 4 oversized (indices 0, 3, 6, 9) in the tail pass.
        assert_eq!(*spy.read_ranges_into_sizes.lock().unwrap(), vec![10, 4]);

        let by_addr: std::collections::HashMap<u64, Arc<GlobalHeapCollection>> =
            fetched.into_iter().collect();
        for (i, addr) in addresses.iter().enumerate() {
            let col = by_addr.get(addr).expect("collection cached");
            assert_eq!(col.get_object(1).unwrap().data, expected_payloads[i]);
        }
    }

    #[test]
    fn prefetch_clamps_near_eof_collection_without_unexpected_eof() {
        let first = build_padded_gcol(&[(1, 1, b"first")], 8, 4096);
        let tail_small = build_gcol(&[(1, 1, b"near-eof")], 8);
        assert!(tail_small.len() < 4096);

        let mut file_bytes = Vec::new();
        let addr0 = 0u64;
        file_bytes.extend_from_slice(&first);
        let addr1 = file_bytes.len() as u64;
        file_bytes.extend_from_slice(&tail_small);

        let spy = crate::io::tests::SpyStorage::new(file_bytes);
        let config = GlobalHeapPrefetchConfig {
            offset_size: 8,
            length_size: 8,
            max_read_bytes: usize::MAX,
            max_cache_bytes: GLOBAL_HEAP_CACHE_MAX_BYTES,
            security_limits: None,
            security_state: None,
        };
        let fetched = GlobalHeapCollection::prefetch_from_storage_with_security(
            &spy,
            &[addr0, addr1],
            &config,
        );

        assert_eq!(fetched.len(), 2);
        assert_eq!(*spy.read_ranges_into_sizes.lock().unwrap(), vec![2]);
        assert_eq!(fetched[0].1.get_object(1).unwrap().data, b"first");
        assert_eq!(fetched[1].1.get_object(1).unwrap().data, b"near-eof");
    }

    #[test]
    fn prefetch_skips_malformed_and_limit_exceeding_entries() {
        let good = build_padded_gcol(&[(1, 1, b"good")], 8, 4096);
        let mut bad_sig = build_padded_gcol(&[(1, 1, b"bad")], 8, 4096);
        bad_sig[0] = b'X';
        let oversized = build_padded_gcol(&[(1, 1, &[b'z'; 6000])], 8, 8192);

        let mut file_bytes = Vec::new();
        let addr_good = 0u64;
        file_bytes.extend_from_slice(&good);
        let addr_bad = file_bytes.len() as u64;
        file_bytes.extend_from_slice(&bad_sig);
        let addr_over = file_bytes.len() as u64;
        file_bytes.extend_from_slice(&oversized);

        let spy = crate::io::tests::SpyStorage::new(file_bytes);
        let config = GlobalHeapPrefetchConfig {
            offset_size: 8,
            length_size: 8,
            max_read_bytes: 5000,
            max_cache_bytes: GLOBAL_HEAP_CACHE_MAX_BYTES,
            security_limits: None,
            security_state: None,
        };
        let fetched = GlobalHeapCollection::prefetch_from_storage_with_security(
            &spy,
            &[addr_good, addr_bad, addr_over],
            &config,
        );

        // Only the valid collection is cached; bad_sig and oversized are deferred.
        assert_eq!(fetched.len(), 1);
        assert_eq!(fetched[0].0, addr_good);
        assert_eq!(fetched[0].1.get_object(1).unwrap().data, b"good");
        assert_eq!(*spy.read_ranges_into_sizes.lock().unwrap(), vec![3]);

        // Fallback single-address parsing reports the exact expected errors.
        assert!(matches!(
            GlobalHeapCollection::parse_at_storage_with_security(
                &spy, addr_bad, 8, 8, 5000, None, None
            ),
            Err(Error::InvalidGlobalHeapSignature)
        ));
        assert!(matches!(
            GlobalHeapCollection::parse_at_storage_with_security(
                &spy, addr_over, 8, 8, 5000, None, None
            ),
            Err(Error::ResourceLimit(_))
        ));
    }

    #[test]
    fn prefetch_skips_zero_copy_storage_and_single_address() {
        let mut file_bytes = Vec::new();
        let g0 = build_padded_gcol(&[(1, 1, b"a")], 8, 4096);
        let g1 = build_padded_gcol(&[(1, 1, b"b")], 8, 4096);
        let a0 = 0u64;
        file_bytes.extend_from_slice(&g0);
        let a1 = file_bytes.len() as u64;
        file_bytes.extend_from_slice(&g1);

        let zero_copy = crate::storage::BytesStorage::new(file_bytes.clone());
        let config = GlobalHeapPrefetchConfig {
            offset_size: 8,
            length_size: 8,
            max_read_bytes: usize::MAX,
            max_cache_bytes: GLOBAL_HEAP_CACHE_MAX_BYTES,
            security_limits: None,
            security_state: None,
        };
        assert!(GlobalHeapCollection::prefetch_from_storage_with_security(
            &zero_copy,
            &[a0, a1],
            &config,
        )
        .is_empty());

        let spy = crate::io::tests::SpyStorage::new(file_bytes);
        assert!(
            GlobalHeapCollection::prefetch_from_storage_with_security(&spy, &[a0], &config,)
                .is_empty()
        );
        assert_eq!(spy.total_round_trips(), 0);
    }

    #[test]
    fn prefetch_respects_cache_byte_budget() {
        let mut file_bytes = Vec::new();
        let mut addresses = Vec::new();
        for i in 0..5usize {
            let gcol = build_padded_gcol(&[(1, 1, &[i as u8; 2048])], 8, 4096);
            addresses.push(file_bytes.len() as u64);
            file_bytes.extend_from_slice(&gcol);
        }

        let spy = crate::io::tests::SpyStorage::new(file_bytes);
        let config = GlobalHeapPrefetchConfig {
            offset_size: 8,
            length_size: 8,
            max_read_bytes: usize::MAX,
            // Fits only 2 x 4 KiB windows.
            max_cache_bytes: 8192,
            security_limits: None,
            security_state: None,
        };
        let fetched =
            GlobalHeapCollection::prefetch_from_storage_with_security(&spy, &addresses, &config);
        assert_eq!(fetched.len(), 2);
        assert_eq!(*spy.read_ranges_into_sizes.lock().unwrap(), vec![2]);
    }
}
