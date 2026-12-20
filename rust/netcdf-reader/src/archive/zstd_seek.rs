//! Random-access [`Storage`] backend for Zstandard Seekable Format archives.
//!
//! Parses the trailing skippable frame (`0x184D2A5E`) containing the seek table
//! and footer (`0x8F92EAB1`), then decompresses only the frames overlapping each
//! `read_range` call using `netcdf_nczarr::codec::zstd::decompress`.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use hdf5_reader::error as h5_error;
use hdf5_reader::storage::{DynStorage, Storage, StorageBuffer};
use netcdf_nczarr::checksum::xxh64;
use netcdf_nczarr::codec::zstd as nczarr_zstd;

use super::DEFAULT_MAX_ARCHIVE_ENTRIES;
use crate::error::{Error, Result};

/// Skippable frame magic identifying a Zstd Seekable Format seek table.
pub const SEEKABLE_SKIPPABLE_MAGIC: u32 = 0x184d_2a5e;

/// Footer magic at the final 4 bytes of a Zstd Seekable Format stream.
pub const SEEKABLE_FOOTER_MAGIC: u32 = 0x8f92_eab1;

const MAX_CACHED_FRAMES: usize = 16;
const MAX_CACHED_BYTES: usize = 64 * 1024 * 1024;

/// Return `true` when `tail` (at least 9 bytes from EOF) carries a valid seekable Zstd footer.
pub fn has_seekable_footer(tail: &[u8]) -> bool {
    if tail.len() < 9 {
        return false;
    }
    let off = tail.len() - 9;
    let desc = tail[off + 4];
    let magic = u32::from_le_bytes([tail[off + 5], tail[off + 6], tail[off + 7], tail[off + 8]]);
    magic == SEEKABLE_FOOTER_MAGIC && (desc & 0x7f) == 0
}

#[derive(Debug, Clone, Copy)]
struct SeekFrame {
    comp_offset: u64,
    comp_size: u64,
    decomp_offset: u64,
    decomp_size: u64,
    checksum: Option<u32>,
}

struct FrameCache {
    entries: VecDeque<(usize, Arc<[u8]>)>,
    current_bytes: usize,
}

impl FrameCache {
    fn new() -> Self {
        Self {
            entries: VecDeque::new(),
            current_bytes: 0,
        }
    }

    fn get(&mut self, frame_idx: usize) -> Option<Arc<[u8]>> {
        let pos = self.entries.iter().position(|(idx, _)| *idx == frame_idx)?;
        let item = self.entries.remove(pos)?;
        let data = Arc::clone(&item.1);
        self.entries.push_back(item);
        Some(data)
    }

    fn insert(&mut self, frame_idx: usize, data: Arc<[u8]>) {
        if data.len() > MAX_CACHED_BYTES {
            return;
        }
        if let Some(pos) = self.entries.iter().position(|(idx, _)| *idx == frame_idx) {
            if let Some((_, old)) = self.entries.remove(pos) {
                self.current_bytes = self.current_bytes.saturating_sub(old.len());
            }
        }
        while self.entries.len() >= MAX_CACHED_FRAMES
            || self.current_bytes.saturating_add(data.len()) > MAX_CACHED_BYTES
        {
            let Some((_, old)) = self.entries.pop_front() else {
                break;
            };
            self.current_bytes = self.current_bytes.saturating_sub(old.len());
        }
        self.current_bytes = self.current_bytes.saturating_add(data.len());
        self.entries.push_back((frame_idx, data));
    }
}

/// Random-access `Storage` over a Zstandard Seekable Format stream.
pub struct SeekableZstdStorage {
    inner: DynStorage,
    frames: Vec<SeekFrame>,
    total_decomp_len: u64,
    max_frame_bytes: usize,
    cache: Mutex<FrameCache>,
}

impl SeekableZstdStorage {
    /// Parse the trailing seek table and construct a lazy random-access reader.
    pub fn open(inner: DynStorage, max_archive_bytes: usize) -> Result<Self> {
        let total_len = inner.len();
        if total_len < 17 {
            return Err(Error::InvalidData(
                "file too small for Zstd seekable footer".into(),
            ));
        }
        let footer = inner.read_range(total_len - 9, 9)?;
        let f = footer.as_ref();
        if !has_seekable_footer(f) {
            return Err(Error::InvalidData("invalid Zstd seekable footer".into()));
        }
        let num_frames = u32::from_le_bytes([f[0], f[1], f[2], f[3]]);
        let desc = f[4];
        let has_checksum = (desc & 0x80) != 0;
        let num_frames_usize = usize::try_from(num_frames)
            .map_err(|_| Error::InvalidData("Zstd seekable frame count exceeds usize".into()))?;
        if num_frames_usize > DEFAULT_MAX_ARCHIVE_ENTRIES {
            return Err(Error::InvalidData(format!(
                "Zstd seekable frame count {num_frames} exceeds limit ({DEFAULT_MAX_ARCHIVE_ENTRIES})"
            )));
        }

        let entry_size: u64 = if has_checksum { 12 } else { 8 };
        let table_body_len = u64::from(num_frames)
            .checked_mul(entry_size)
            .and_then(|v| v.checked_add(9))
            .ok_or_else(|| Error::InvalidData("Zstd seek table size overflow".into()))?;
        let table_frame_len = table_body_len
            .checked_add(8)
            .ok_or_else(|| Error::InvalidData("Zstd seek table frame size overflow".into()))?;
        if table_frame_len > total_len {
            return Err(Error::InvalidData(
                "Zstd seek table extends before start of file".into(),
            ));
        }
        let table_start = total_len - table_frame_len;
        let table_len_usize = usize::try_from(table_frame_len)
            .map_err(|_| Error::InvalidData("Zstd seek table exceeds usize".into()))?;
        let table_buf = inner.read_range(table_start, table_len_usize)?;
        let tb = table_buf.as_ref();

        let magic = u32::from_le_bytes([tb[0], tb[1], tb[2], tb[3]]);
        if magic != SEEKABLE_SKIPPABLE_MAGIC {
            return Err(Error::InvalidData(format!(
                "unexpected Zstd seek table magic 0x{magic:08x}"
            )));
        }
        let declared_body = u64::from(u32::from_le_bytes([tb[4], tb[5], tb[6], tb[7]]));
        if declared_body != table_body_len {
            return Err(Error::InvalidData(format!(
                "Zstd seek table size mismatch: declared {declared_body}, expected {table_body_len}"
            )));
        }

        let mut frames = Vec::with_capacity(num_frames_usize);
        let mut comp_cursor = 0u64;
        let mut decomp_cursor = 0u64;
        let mut pos = 8usize;
        let max_u64 = u64::try_from(max_archive_bytes).unwrap_or(u64::MAX);

        for idx in 0..num_frames_usize {
            let comp_size = u64::from(u32::from_le_bytes([
                tb[pos],
                tb[pos + 1],
                tb[pos + 2],
                tb[pos + 3],
            ]));
            let decomp_size = u64::from(u32::from_le_bytes([
                tb[pos + 4],
                tb[pos + 5],
                tb[pos + 6],
                tb[pos + 7],
            ]));
            pos += 8;
            let checksum = if has_checksum {
                let c = u32::from_le_bytes([tb[pos], tb[pos + 1], tb[pos + 2], tb[pos + 3]]);
                pos += 4;
                Some(c)
            } else {
                None
            };
            if decomp_size > max_u64 {
                return Err(Error::InvalidData(format!(
                    "Zstd seekable frame {idx} decompressed size ({decomp_size}) exceeds limit ({max_archive_bytes})"
                )));
            }
            let next_comp = comp_cursor.checked_add(comp_size).ok_or_else(|| {
                Error::InvalidData("Zstd seekable compressed offset overflow".into())
            })?;
            if next_comp > table_start {
                return Err(Error::InvalidData(format!(
                    "Zstd seekable frame {idx} overlaps seek table"
                )));
            }
            let next_decomp = decomp_cursor.checked_add(decomp_size).ok_or_else(|| {
                Error::InvalidData("Zstd seekable decompressed offset overflow".into())
            })?;
            frames.push(SeekFrame {
                comp_offset: comp_cursor,
                comp_size,
                decomp_offset: decomp_cursor,
                decomp_size,
                checksum,
            });
            comp_cursor = next_comp;
            decomp_cursor = next_decomp;
        }

        if comp_cursor != table_start {
            return Err(Error::InvalidData(
                "Zstd seekable frame table does not cover compressed payload".into(),
            ));
        }

        Ok(Self {
            inner,
            frames,
            total_decomp_len: decomp_cursor,
            max_frame_bytes: max_archive_bytes,
            cache: Mutex::new(FrameCache::new()),
        })
    }

    fn decode_frame(&self, frame_idx: usize) -> h5_error::Result<Arc<[u8]>> {
        if let Ok(mut guard) = self.cache.lock() {
            if let Some(hit) = guard.get(frame_idx) {
                return Ok(hit);
            }
        }
        let frame = self
            .frames
            .get(frame_idx)
            .ok_or_else(|| h5_error::Error::InvalidData("Zstd frame index out of range".into()))?;
        let comp_len = usize::try_from(frame.comp_size)
            .map_err(|_| h5_error::Error::OffsetOutOfBounds(frame.comp_offset))?;
        let raw = self.inner.read_range(frame.comp_offset, comp_len)?;
        let decoded =
            nczarr_zstd::decompress(raw.as_ref(), self.max_frame_bytes).map_err(|err| {
                h5_error::Error::InvalidData(format!("Zstd frame decode failed: {err}"))
            })?;
        if decoded.len() as u64 != frame.decomp_size {
            return Err(h5_error::Error::InvalidData(format!(
                "Zstd seekable frame {frame_idx} size mismatch: expected {}, got {}",
                frame.decomp_size,
                decoded.len()
            )));
        }
        if let Some(expected) = frame.checksum {
            let actual = xxh64(&decoded, 0) as u32;
            if actual != expected {
                return Err(h5_error::Error::InvalidData(format!(
                    "Zstd seekable frame {frame_idx} checksum mismatch: expected 0x{expected:08x}, got 0x{actual:08x}"
                )));
            }
        }
        let arc: Arc<[u8]> = Arc::from(decoded);
        if let Ok(mut guard) = self.cache.lock() {
            guard.insert(frame_idx, Arc::clone(&arc));
        }
        Ok(arc)
    }

    fn check_read_bounds(&self, offset: u64, len: usize) -> h5_error::Result<()> {
        let needed = u64::try_from(len).map_err(|_| h5_error::Error::OffsetOutOfBounds(offset))?;
        let end = offset
            .checked_add(needed)
            .ok_or(h5_error::Error::OffsetOutOfBounds(offset))?;
        if end > self.total_decomp_len {
            return Err(h5_error::Error::UnexpectedEof {
                offset,
                needed,
                available: self.total_decomp_len.saturating_sub(offset),
            });
        }
        Ok(())
    }

    fn read_into_inner(&self, offset: u64, dst: &mut [u8]) -> h5_error::Result<()> {
        self.check_read_bounds(offset, dst.len())?;
        if dst.is_empty() {
            return Ok(());
        }

        let mut frame_idx = self
            .frames
            .partition_point(|f| f.decomp_offset.saturating_add(f.decomp_size) <= offset);
        let mut cursor = offset;
        let mut written = 0usize;
        while written < dst.len() {
            let frame = self
                .frames
                .get(frame_idx)
                .ok_or(h5_error::Error::UnexpectedEof {
                    offset: cursor,
                    needed: (dst.len() - written) as u64,
                    available: 0,
                })?;
            if frame.decomp_size == 0 {
                frame_idx += 1;
                continue;
            }
            let data = self.decode_frame(frame_idx)?;
            let rel_start = usize::try_from(cursor.saturating_sub(frame.decomp_offset))
                .map_err(|_| h5_error::Error::OffsetOutOfBounds(cursor))?;
            let avail = data.len().saturating_sub(rel_start);
            let take = (dst.len() - written).min(avail);
            dst[written..written + take].copy_from_slice(&data[rel_start..rel_start + take]);
            written += take;
            cursor = cursor.saturating_add(take as u64);
            frame_idx += 1;
        }
        Ok(())
    }
}

impl Storage for SeekableZstdStorage {
    fn len(&self) -> u64 {
        self.total_decomp_len
    }

    fn read_range(&self, offset: u64, len: usize) -> h5_error::Result<StorageBuffer> {
        self.check_read_bounds(offset, len)?;
        let mut buf = vec![0u8; len];
        self.read_into_inner(offset, &mut buf)?;
        Ok(StorageBuffer::from_vec(buf))
    }

    fn read_range_into(&self, offset: u64, dst: &mut [u8]) -> h5_error::Result<()> {
        self.read_into_inner(offset, dst)
    }
}
