//! HDF5 1.14 Onion VFD (`H5FDonion`) append-only revision writer.
//!
//! Leaves the canonical base HDF5/NetCDF-4 file strictly read-only and
//! byte-for-byte immutable, storing amended pages, `ORRS` revision records,
//! `OWHS` history summaries, and the `OHDH` header with Fletcher32 checksums
//! in a companion `.onion` history file 1:1 wire-compatible with
//! `hdf5_reader::vfd::onion::OnionStorage`.

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use hdf5_core::{
    fletcher32, DEFAULT_MAX_ONION_METADATA_BYTES, DEFAULT_ONION_PAGE_SIZE,
    ONION_FLAG_PAGE_ALIGNMENT, ONION_FLAG_WRITE_LOCK, ONION_HEADER_SIG, ONION_HEADER_SIZE,
    ONION_HISTORY_FIXED_SIZE, ONION_HISTORY_SIG, ONION_INDEX_ENTRY_SIZE, ONION_RECORD_FIXED_SIZE,
    ONION_RECORD_PTR_SIZE, ONION_RECORD_SIG, ONION_VERSION_1,
};

use crate::{AppenderOptions, Error, Hdf5Appender, Result};

/// Configuration for [`OnionWriter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OnionWriterOptions {
    /// Logical page size in bytes (must be a positive power of two).
    pub page_size: u32,
    /// When `true`, align stored pages and metadata records to `page_size` and
    /// assert [`ONION_FLAG_PAGE_ALIGNMENT`] in the `OHDH` header.
    pub page_aligned: bool,
}

impl Default for OnionWriterOptions {
    fn default() -> Self {
        Self {
            page_size: DEFAULT_ONION_PAGE_SIZE,
            page_aligned: false,
        }
    }
}

impl OnionWriterOptions {
    pub fn with_page_size(mut self, page_size: u32) -> Self {
        self.page_size = page_size;
        self
    }

    pub fn with_page_aligned(mut self, enabled: bool) -> Self {
        self.page_aligned = enabled;
        self
    }

    fn validate(self) -> Result<()> {
        if self.page_size == 0 || !self.page_size.is_power_of_two() {
            return Err(Error::InvalidDefinition(format!(
                "invalid Onion page size {}: must be a positive power of two",
                self.page_size
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
struct RecordPointer {
    phys_addr: u64,
    record_size: u64,
}

/// Append-only HDF5 1.14 Onion VFD revision writer.
///
/// The canonical origin file is opened read-only and never modified. Writes
/// through [`Write`] / [`Seek`] / [`Self::with_appender`] accumulate in a
/// copy-on-write dirty page overlay until [`Self::commit`] appends the new
/// pages, `ORRS` revision record, and `OWHS` history summary and atomically
/// advances the `OHDH` header.
pub struct OnionWriter {
    origin: File,
    onion: File,
    page_size: u32,
    page_aligned: bool,
    origin_eof: u64,
    committed_eof: u64,
    /// Upper byte bound of committed/origin content still logically valid before uncommitted truncation.
    committed_valid_eof: u64,
    logical_eof: u64,
    position: u64,
    /// Cumulative committed `(logical_page -> phys_addr)` map for latest revision.
    committed_pages: BTreeMap<u64, u64>,
    /// Uncommitted copy-on-write page buffers (`page_size` bytes each).
    dirty_pages: BTreeMap<u64, Vec<u8>>,
    record_locs: Vec<RecordPointer>,
    history_addr: u64,
    history_size: u64,
    next_write_offset: u64,
    #[cfg(not(unix))]
    origin_lock: std::sync::Mutex<()>,
}

impl OnionWriter {
    /// Create a fresh companion `<origin_path>.onion` file alongside the
    /// read-only canonical `origin_path`.
    pub fn create(origin_path: impl AsRef<Path>, options: OnionWriterOptions) -> Result<Self> {
        let onion_path = default_onion_path(origin_path.as_ref());
        Self::create_with_paths(origin_path, onion_path, options)
    }

    /// Create a fresh `.onion` history file at an explicit `onion_path` for the
    /// read-only canonical `origin_path`.
    pub fn create_with_paths(
        origin_path: impl AsRef<Path>,
        onion_path: impl AsRef<Path>,
        options: OnionWriterOptions,
    ) -> Result<Self> {
        options.validate()?;
        let origin = File::open(origin_path.as_ref())?;
        let origin_eof = origin.metadata()?.len();
        let mut onion = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(onion_path.as_ref())?;

        let header_size_u64 = u64::try_from(ONION_HEADER_SIZE)
            .map_err(|_| Error::InvalidDefinition("onion header size overflow".into()))?;
        let mut cursor = align_offset(header_size_u64, options.page_size, options.page_aligned)?;
        let empty_summary = encode_history_summary(&[])?;
        let history_addr = cursor;
        let history_size = u64::try_from(empty_summary.len())
            .map_err(|_| Error::InvalidDefinition("onion history size overflow".into()))?;

        // Reserve header slot, write initial OWHS, sync, then publish OHDH.
        let zeros = [0u8; ONION_HEADER_SIZE];
        onion.seek(SeekFrom::Start(0))?;
        onion.write_all(&zeros)?;
        onion.seek(SeekFrom::Start(history_addr))?;
        onion.write_all(&empty_summary)?;
        onion.flush()?;
        onion.sync_all()?;

        cursor = cursor
            .checked_add(history_size)
            .ok_or_else(|| Error::InvalidDefinition("onion file offset overflow".into()))?;
        let flags = base_flags(options.page_aligned);
        let header = encode_header(
            flags,
            options.page_size,
            origin_eof,
            history_addr,
            history_size,
        );
        onion.seek(SeekFrom::Start(0))?;
        onion.write_all(&header)?;
        onion.flush()?;
        onion.sync_all()?;

        Ok(Self {
            origin,
            onion,
            page_size: options.page_size,
            page_aligned: options.page_aligned,
            origin_eof,
            committed_eof: origin_eof,
            committed_valid_eof: origin_eof,
            logical_eof: origin_eof,
            position: 0,
            committed_pages: BTreeMap::new(),
            dirty_pages: BTreeMap::new(),
            record_locs: Vec::new(),
            history_addr,
            history_size,
            next_write_offset: cursor,
            #[cfg(not(unix))]
            origin_lock: std::sync::Mutex::new(()),
        })
    }

    /// Open an existing `<origin_path>.onion` file for appending subsequent revisions.
    pub fn open(origin_path: impl AsRef<Path>) -> Result<Self> {
        let onion_path = default_onion_path(origin_path.as_ref());
        Self::open_with_paths(origin_path, onion_path)
    }

    /// Open an existing `.onion` history file at `onion_path` for appending
    /// subsequent revisions against the read-only canonical `origin_path`.
    pub fn open_with_paths(
        origin_path: impl AsRef<Path>,
        onion_path: impl AsRef<Path>,
    ) -> Result<Self> {
        Self::open_with_paths_and_limit(origin_path, onion_path, DEFAULT_MAX_ONION_METADATA_BYTES)
    }

    /// Same as [`Self::open_with_paths`] with an explicit ceiling on history
    /// summary and revision record allocations.
    pub fn open_with_paths_and_limit(
        origin_path: impl AsRef<Path>,
        onion_path: impl AsRef<Path>,
        max_metadata_bytes: usize,
    ) -> Result<Self> {
        let origin = File::open(origin_path.as_ref())?;
        let actual_origin_eof = origin.metadata()?.len();
        let mut onion = OpenOptions::new()
            .read(true)
            .write(true)
            .open(onion_path.as_ref())?;
        let onion_len = onion.metadata()?.len();

        let (flags, page_size, origin_eof, history_addr, history_size) =
            parse_header(&mut onion, onion_len)?;
        if (flags & ONION_FLAG_WRITE_LOCK) != 0 {
            return Err(Error::InvalidDefinition(
                "onion history write lock is set (unclean prior commit); refusing to reopen".into(),
            ));
        }
        if origin_eof != actual_origin_eof {
            return Err(Error::InvalidDefinition(format!(
                "onion header origin_eof ({origin_eof}) does not match origin file length ({actual_origin_eof})"
            )));
        }
        let page_aligned = (flags & ONION_FLAG_PAGE_ALIGNMENT) != 0;
        let record_locs = parse_history_summary(
            &mut onion,
            onion_len,
            history_addr,
            history_size,
            max_metadata_bytes,
        )?;
        let (committed_eof, committed_pages) = match record_locs.last().copied() {
            None => (origin_eof, BTreeMap::new()),
            Some(last) => {
                parse_revision_record(&mut onion, onion_len, last, page_size, max_metadata_bytes)?
            }
        };

        Ok(Self {
            origin,
            onion,
            page_size,
            page_aligned,
            origin_eof,
            committed_eof,
            committed_valid_eof: committed_eof,
            logical_eof: committed_eof,
            position: 0,
            committed_pages,
            dirty_pages: BTreeMap::new(),
            record_locs,
            history_addr,
            history_size,
            next_write_offset: onion_len,
            #[cfg(not(unix))]
            origin_lock: std::sync::Mutex::new(()),
        })
    }

    /// Number of committed revisions stored in the `.onion` history (`0` means origin only).
    pub fn current_revision(&self) -> u64 {
        u64::try_from(self.record_locs.len()).unwrap_or(u64::MAX)
    }

    /// Byte length of the immutable canonical origin file.
    pub fn origin_eof(&self) -> u64 {
        self.origin_eof
    }

    /// Current logical EOF including uncommitted writes.
    pub fn logical_eof(&self) -> u64 {
        self.logical_eof
    }

    /// Page size in bytes used by this history file.
    pub fn page_size(&self) -> u32 {
        self.page_size
    }

    /// True if there are uncommitted page writes or EOF changes.
    pub fn is_dirty(&self) -> bool {
        !self.dirty_pages.is_empty()
            || self.logical_eof != self.committed_eof
            || self.committed_valid_eof != self.committed_eof
    }

    /// Adjust the logical EOF of the uncommitted revision without modifying the origin file.
    pub fn set_len(&mut self, new_len: u64) {
        let prev_valid_eof = self.committed_valid_eof;
        self.logical_eof = new_len;
        self.committed_valid_eof = self.committed_valid_eof.min(new_len);
        let page_size_u64 = u64::from(self.page_size);
        let max_keep_page = new_len.div_ceil(page_size_u64);
        self.dirty_pages.retain(|&p, _| p < max_keep_page);

        let tail = usize::try_from(new_len % page_size_u64).unwrap_or(0);
        if tail != 0 {
            let boundary_page = new_len / page_size_u64;
            if let Some(dirty) = self.dirty_pages.get_mut(&boundary_page) {
                if tail < dirty.len() {
                    dirty[tail..].fill(0);
                }
            } else if new_len < prev_valid_eof {
                let boundary_base = boundary_page.saturating_mul(page_size_u64);
                if self.committed_pages.contains_key(&boundary_page)
                    || boundary_base < self.origin_eof
                {
                    if let Ok(page_size_usize) = usize::try_from(self.page_size) {
                        let mut page_buf = vec![0u8; page_size_usize];
                        if self
                            .read_committed_page(boundary_page, &mut page_buf)
                            .is_ok()
                        {
                            self.dirty_pages.insert(boundary_page, page_buf);
                        }
                    }
                }
            }
        }
    }

    /// Discard uncommitted page writes and restore the logical EOF to the last committed revision.
    pub fn discard(&mut self) {
        self.dirty_pages.clear();
        self.logical_eof = self.committed_eof;
        self.committed_valid_eof = self.committed_eof;
        self.position = 0;
    }

    /// Run a closure with the virtual cursor reset to offset `0`, restoring
    /// `(dirty_pages, logical_eof, position)` if the closure returns `Err`.
    pub fn with_overlay_rollback<R>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<R>,
    ) -> Result<R> {
        let saved_dirty = self.dirty_pages.clone();
        let saved_eof = self.logical_eof;
        let saved_valid_eof = self.committed_valid_eof;
        let saved_pos = self.position;
        self.position = 0;
        match f(self) {
            Ok(val) => Ok(val),
            Err(err) => {
                self.dirty_pages = saved_dirty;
                self.logical_eof = saved_eof;
                self.committed_valid_eof = saved_valid_eof;
                self.position = saved_pos;
                Err(err)
            }
        }
    }

    /// Run an incremental [`Hdf5Appender`] mutation session against the current
    /// uncommitted revision overlay, automatically flushing the appender before
    /// returning so [`Self::commit`] captures a clean HDF5 snapshot.
    pub fn with_appender<R>(
        &mut self,
        f: impl FnOnce(&mut Hdf5Appender<&mut Self>) -> Result<R>,
    ) -> Result<R> {
        self.with_appender_options(AppenderOptions::default(), f)
    }

    /// Same as [`Self::with_appender`] with explicit [`AppenderOptions`].
    pub fn with_appender_options<R>(
        &mut self,
        options: AppenderOptions,
        f: impl FnOnce(&mut Hdf5Appender<&mut Self>) -> Result<R>,
    ) -> Result<R> {
        if options
            .archival_profile
            .is_some_and(|p| p.forbid_swmr_and_onion)
        {
            return Err(Error::UnsupportedFeature(
                "archival profile forbids Onion VFD writes".into(),
            ));
        }
        self.with_overlay_rollback(|this| {
            let mut app = Hdf5Appender::open_with_options(&mut *this, options)?;
            let val = f(&mut app)?;
            let _ = app.finish()?;
            Ok(val)
        })
    }

    /// Append-only commit of all dirty pages as a new revision, returning the
    /// user-facing revision number (`1, 2, ...`) expected by
    /// `hdf5_reader::vfd::onion::OnionRevision::Number`.
    pub fn commit(&mut self, comment: &str) -> Result<u64> {
        let ts = format_utc_timestamp_16(SystemTime::now());
        self.commit_with_timestamp(&ts, comment)
    }

    /// Same as [`Self::commit`] with an explicit timestamp string (truncated to 16 UTF-8 bytes).
    pub fn commit_with_timestamp(&mut self, timestamp: &str, comment: &str) -> Result<u64> {
        let stored_rev_num = u64::try_from(self.record_locs.len())
            .map_err(|_| Error::InvalidDefinition("onion revision count overflow".into()))?;
        let stored_parent_num = if stored_rev_num == 0 {
            0
        } else {
            stored_rev_num.saturating_sub(1)
        };
        let user_rev_num = stored_rev_num
            .checked_add(1)
            .ok_or_else(|| Error::InvalidDefinition("onion revision number overflow".into()))?;

        // Build write-lock header before appending new data so interrupted commits are detectable.
        let locked_flags = base_flags(self.page_aligned) | ONION_FLAG_WRITE_LOCK;
        let locked_header = encode_header(
            locked_flags,
            self.page_size,
            self.origin_eof,
            self.history_addr,
            self.history_size,
        );
        self.onion.seek(SeekFrom::Start(0))?;
        self.onion.write_all(&locked_header)?;

        let mut next_offset =
            align_offset(self.next_write_offset, self.page_size, self.page_aligned)?;
        let page_size_u64 = u64::from(self.page_size);
        let max_keep_page = self.logical_eof.div_ceil(page_size_u64);
        let mut next_page_map = self.committed_pages.clone();
        next_page_map.retain(|&logical_page, _| logical_page < max_keep_page);

        // If truncation occurred and was followed by extending `logical_eof`, ensure any
        // previously backed pages in `committed_valid_eof..logical_eof` are explicitly
        // zeroed so stale committed or origin bytes cannot resurface on disk.
        if self.committed_valid_eof < self.logical_eof {
            let page_size_usize = usize::try_from(self.page_size)
                .map_err(|_| Error::InvalidDefinition("onion page size exceeds usize".into()))?;
            let start_page = self.committed_valid_eof / page_size_u64;
            let max_backing_page = self
                .origin_eof
                .div_ceil(page_size_u64)
                .max(next_page_map.keys().next_back().map_or(0, |&p| p + 1));
            for logical_page in start_page..max_keep_page.min(max_backing_page) {
                if self.dirty_pages.contains_key(&logical_page) {
                    continue;
                }
                let page_base = logical_page.saturating_mul(page_size_u64);
                if next_page_map.contains_key(&logical_page) || page_base < self.origin_eof {
                    let mut page_buf = vec![0u8; page_size_usize];
                    self.read_committed_page(logical_page, &mut page_buf)?;
                    self.dirty_pages.insert(logical_page, page_buf);
                }
            }
        }

        // Stage 1: append dirty pages strictly at EOF without overwriting committed pages.
        for (&logical_page, buf) in &self.dirty_pages {
            let phys_addr = align_offset(next_offset, self.page_size, self.page_aligned)?;
            self.onion.seek(SeekFrom::Start(phys_addr))?;
            self.onion.write_all(buf)?;
            next_page_map.insert(logical_page, phys_addr);
            next_offset = phys_addr
                .checked_add(page_size_u64)
                .ok_or_else(|| Error::InvalidDefinition("onion data offset overflow".into()))?;
        }

        // Stage 2: append ORRS revision record referencing the complete cumulative page map.
        let record_bytes = encode_revision_record(
            stored_rev_num,
            stored_parent_num,
            timestamp,
            self.logical_eof,
            self.page_size,
            &next_page_map,
            comment,
        )?;
        let record_addr = align_offset(next_offset, self.page_size, self.page_aligned)?;
        let record_size = u64::try_from(record_bytes.len())
            .map_err(|_| Error::InvalidDefinition("onion revision record size overflow".into()))?;
        self.onion.seek(SeekFrom::Start(record_addr))?;
        self.onion.write_all(&record_bytes)?;
        next_offset = record_addr
            .checked_add(record_size)
            .ok_or_else(|| Error::InvalidDefinition("onion record offset overflow".into()))?;

        // Stage 3: append updated OWHS history summary strictly after ORRS.
        let mut next_locs = self.record_locs.clone();
        next_locs.push(RecordPointer {
            phys_addr: record_addr,
            record_size,
        });
        let summary_bytes = encode_history_summary(&next_locs)?;
        let summary_addr = align_offset(next_offset, self.page_size, self.page_aligned)?;
        let summary_size = u64::try_from(summary_bytes.len())
            .map_err(|_| Error::InvalidDefinition("onion history summary size overflow".into()))?;
        self.onion.seek(SeekFrom::Start(summary_addr))?;
        self.onion.write_all(&summary_bytes)?;
        next_offset = summary_addr
            .checked_add(summary_size)
            .ok_or_else(|| Error::InvalidDefinition("onion summary offset overflow".into()))?;

        // Persist pages + ORRS + OWHS before publishing the updated OHDH header.
        self.onion.flush()?;
        self.onion.sync_all()?;

        // Stage 4: atomically publish updated OHDH pointing to the new OWHS (write lock cleared).
        let header = encode_header(
            base_flags(self.page_aligned),
            self.page_size,
            self.origin_eof,
            summary_addr,
            summary_size,
        );
        self.onion.seek(SeekFrom::Start(0))?;
        self.onion.write_all(&header)?;
        self.onion.flush()?;
        self.onion.sync_all()?;

        self.committed_pages = next_page_map;
        self.dirty_pages.clear();
        self.record_locs = next_locs;
        self.committed_eof = self.logical_eof;
        self.committed_valid_eof = self.logical_eof;
        self.history_addr = summary_addr;
        self.history_size = summary_size;
        self.next_write_offset = next_offset;

        Ok(user_rev_num)
    }

    /// Ensure the `OHDH` header is unlocked and synced, returning the `.onion` [`File`].
    pub fn finish(mut self) -> Result<File> {
        let header = encode_header(
            base_flags(self.page_aligned),
            self.page_size,
            self.origin_eof,
            self.history_addr,
            self.history_size,
        );
        self.onion.seek(SeekFrom::Start(0))?;
        self.onion.write_all(&header)?;
        self.onion.flush()?;
        self.onion.sync_all()?;
        Ok(self.onion)
    }

    fn read_origin_exact(&self, offset: u64, dst: &mut [u8]) -> io::Result<()> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            self.origin.read_exact_at(dst, offset)
        }
        #[cfg(not(unix))]
        {
            let _guard = self
                .origin_lock
                .lock()
                .map_err(|_| io::Error::other("onion origin reader lock poisoned"))?;
            let mut f = &self.origin;
            f.seek(SeekFrom::Start(offset))?;
            f.read_exact(dst)
        }
    }

    fn read_committed_page(&mut self, logical_page: u64, dst: &mut [u8]) -> io::Result<()> {
        let page_size = usize::try_from(self.page_size)
            .map_err(|_| io::Error::other("onion page size exceeds usize"))?;
        let take = dst.len().min(page_size);
        if let Some(dirty) = self.dirty_pages.get(&logical_page) {
            let copy_len = take.min(dirty.len());
            dst[..copy_len].copy_from_slice(&dirty[..copy_len]);
            if copy_len < dst.len() {
                dst[copy_len..].fill(0);
            }
            return Ok(());
        }
        let page_base = logical_page
            .checked_mul(u64::from(self.page_size))
            .ok_or_else(|| io::Error::other("onion logical page offset overflow"))?;
        let valid_bytes = if page_base < self.committed_valid_eof {
            usize::try_from(self.committed_valid_eof - page_base)
                .unwrap_or(take)
                .min(take)
        } else {
            0
        };
        dst.fill(0);
        if valid_bytes == 0 {
            return Ok(());
        }
        if let Some(&phys_addr) = self.committed_pages.get(&logical_page) {
            self.onion.seek(SeekFrom::Start(phys_addr))?;
            self.onion.read_exact(&mut dst[..valid_bytes])?;
            return Ok(());
        }
        if page_base < self.origin_eof {
            let avail = self.origin_eof.saturating_sub(page_base);
            let copy_len = usize::try_from(avail)
                .unwrap_or(valid_bytes)
                .min(valid_bytes);
            self.read_origin_exact(page_base, &mut dst[..copy_len])?;
        }
        Ok(())
    }
}

impl Read for OnionWriter {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() || self.position >= self.logical_eof {
            return Ok(0);
        }
        let rem_file = self.logical_eof.saturating_sub(self.position);
        let to_read = usize::try_from(rem_file)
            .unwrap_or(buf.len())
            .min(buf.len());
        let page_size_u64 = u64::from(self.page_size);
        let page_size_usize = usize::try_from(self.page_size)
            .map_err(|_| io::Error::other("onion page size exceeds usize"))?;
        let page_mask = page_size_u64.saturating_sub(1);
        let page_shift = self.page_size.trailing_zeros();

        let mut page_buf = vec![0u8; page_size_usize];
        let mut written = 0usize;
        while written < to_read {
            let logical_page = self.position >> page_shift;
            let head = usize::try_from(self.position & page_mask).unwrap_or(0);
            let take = page_size_usize
                .saturating_sub(head)
                .min(to_read.saturating_sub(written));
            let Some(dirty) = self.dirty_pages.get(&logical_page) else {
                self.read_committed_page(logical_page, &mut page_buf)?;
                buf[written..written + take].copy_from_slice(&page_buf[head..head + take]);
                self.position = self.position.saturating_add(take as u64);
                written += take;
                continue;
            };
            buf[written..written + take].copy_from_slice(&dirty[head..head + take]);
            self.position = self.position.saturating_add(take as u64);
            written += take;
        }
        Ok(written)
    }
}

impl Write for OnionWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let page_size_u64 = u64::from(self.page_size);
        let page_size_usize = usize::try_from(self.page_size)
            .map_err(|_| io::Error::other("onion page size exceeds usize"))?;
        let page_mask = page_size_u64.saturating_sub(1);
        let page_shift = self.page_size.trailing_zeros();

        let mut consumed = 0usize;
        while consumed < buf.len() {
            let logical_page = self.position >> page_shift;
            let head = usize::try_from(self.position & page_mask).unwrap_or(0);
            let take = page_size_usize
                .saturating_sub(head)
                .min(buf.len().saturating_sub(consumed));

            if !self.dirty_pages.contains_key(&logical_page) {
                let mut page_buf = vec![0u8; page_size_usize];
                if take < page_size_usize {
                    self.read_committed_page(logical_page, &mut page_buf)?;
                }
                self.dirty_pages.insert(logical_page, page_buf);
            }
            if let Some(dirty) = self.dirty_pages.get_mut(&logical_page) {
                dirty[head..head + take].copy_from_slice(&buf[consumed..consumed + take]);
            }
            self.position = self
                .position
                .checked_add(take as u64)
                .ok_or_else(|| io::Error::other("onion virtual file offset overflow"))?;
            if self.position > self.logical_eof {
                self.logical_eof = self.position;
            }
            consumed += take;
        }
        Ok(consumed)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.onion.flush()
    }
}

impl Seek for OnionWriter {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        let next = match pos {
            SeekFrom::Start(n) => Some(n),
            SeekFrom::Current(delta) => self.position.checked_add_signed(delta),
            SeekFrom::End(delta) => self.logical_eof.checked_add_signed(delta),
        };
        let target = next.ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid seek to a negative or overflowing offset",
            )
        })?;
        self.position = target;
        Ok(target)
    }
}

fn default_onion_path(origin: &Path) -> PathBuf {
    let mut os = origin.as_os_str().to_os_string();
    os.push(".onion");
    PathBuf::from(os)
}

fn base_flags(page_aligned: bool) -> u32 {
    if page_aligned {
        ONION_FLAG_PAGE_ALIGNMENT
    } else {
        0
    }
}

fn align_offset(offset: u64, page_size: u32, page_aligned: bool) -> Result<u64> {
    if !page_aligned {
        return Ok(offset);
    }
    let align = u64::from(page_size);
    let rem = offset % align;
    if rem == 0 {
        Ok(offset)
    } else {
        offset
            .checked_add(align.saturating_sub(rem))
            .ok_or_else(|| Error::InvalidDefinition("onion page alignment overflow".into()))
    }
}

fn encode_header(
    flags: u32,
    page_size: u32,
    origin_eof: u64,
    history_addr: u64,
    history_size: u64,
) -> [u8; ONION_HEADER_SIZE] {
    let mut out = [0u8; ONION_HEADER_SIZE];
    out[0..4].copy_from_slice(ONION_HEADER_SIG);
    out[4] = ONION_VERSION_1;
    let flag_bytes = flags.to_le_bytes();
    out[5..8].copy_from_slice(&flag_bytes[0..3]);
    out[8..12].copy_from_slice(&page_size.to_le_bytes());
    out[12..20].copy_from_slice(&origin_eof.to_le_bytes());
    out[20..28].copy_from_slice(&history_addr.to_le_bytes());
    out[28..36].copy_from_slice(&history_size.to_le_bytes());
    let checksum = fletcher32(&out[0..36]);
    out[36..40].copy_from_slice(&checksum.to_le_bytes());
    out
}

fn encode_history_summary(locs: &[RecordPointer]) -> Result<Vec<u8>> {
    let n_revisions = u64::try_from(locs.len())
        .map_err(|_| Error::InvalidDefinition("onion revision count overflow".into()))?;
    let body_len = locs
        .len()
        .checked_mul(ONION_RECORD_PTR_SIZE)
        .and_then(|n| n.checked_add(ONION_HISTORY_FIXED_SIZE))
        .ok_or_else(|| Error::InvalidDefinition("onion history summary size overflow".into()))?;
    let mut out = Vec::with_capacity(body_len);
    out.extend_from_slice(ONION_HISTORY_SIG);
    out.push(ONION_VERSION_1);
    out.extend_from_slice(&[0u8; 3]);
    out.extend_from_slice(&n_revisions.to_le_bytes());
    for loc in locs {
        let mut entry = [0u8; 16];
        entry[0..8].copy_from_slice(&loc.phys_addr.to_le_bytes());
        entry[8..16].copy_from_slice(&loc.record_size.to_le_bytes());
        let entry_sum = fletcher32(&entry);
        out.extend_from_slice(&entry);
        out.extend_from_slice(&entry_sum.to_le_bytes());
    }
    let total_sum = fletcher32(&out);
    out.extend_from_slice(&total_sum.to_le_bytes());
    Ok(out)
}

fn encode_revision_record(
    stored_revision_num: u64,
    stored_parent_num: u64,
    timestamp: &str,
    logical_eof: u64,
    page_size: u32,
    page_map: &BTreeMap<u64, u64>,
    comment: &str,
) -> Result<Vec<u8>> {
    let comment_bytes = comment.as_bytes();
    let comment_size = u32::try_from(comment_bytes.len())
        .map_err(|_| Error::InvalidDefinition("onion comment length exceeds u32".into()))?;
    let n_entries = u64::try_from(page_map.len())
        .map_err(|_| Error::InvalidDefinition("onion index entry count overflow".into()))?;
    let total_len = page_map
        .len()
        .checked_mul(ONION_INDEX_ENTRY_SIZE)
        .and_then(|n| n.checked_add(comment_bytes.len()))
        .and_then(|n| n.checked_add(ONION_RECORD_FIXED_SIZE))
        .ok_or_else(|| Error::InvalidDefinition("onion revision record size overflow".into()))?;
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(ONION_RECORD_SIG);
    out.push(ONION_VERSION_1);
    out.extend_from_slice(&[0u8; 3]);
    out.extend_from_slice(&stored_revision_num.to_le_bytes());
    out.extend_from_slice(&stored_parent_num.to_le_bytes());
    let mut ts_buf = [0u8; 16];
    let ts_copy_len = truncate_utf8_prefix(timestamp, 16).len();
    ts_buf[..ts_copy_len].copy_from_slice(&timestamp.as_bytes()[..ts_copy_len]);
    out.extend_from_slice(&ts_buf);
    out.extend_from_slice(&logical_eof.to_le_bytes());
    out.extend_from_slice(&page_size.to_le_bytes());
    out.extend_from_slice(&n_entries.to_le_bytes());
    out.extend_from_slice(&comment_size.to_le_bytes());

    let page_size_u64 = u64::from(page_size);
    for (&logical_page, &phys_addr) in page_map {
        let logical_addr = logical_page
            .checked_mul(page_size_u64)
            .ok_or_else(|| Error::InvalidDefinition("onion logical address overflow".into()))?;
        let mut entry = [0u8; 16];
        entry[0..8].copy_from_slice(&logical_addr.to_le_bytes());
        entry[8..16].copy_from_slice(&phys_addr.to_le_bytes());
        let entry_sum = fletcher32(&entry);
        out.extend_from_slice(&entry);
        out.extend_from_slice(&entry_sum.to_le_bytes());
    }
    out.extend_from_slice(comment_bytes);
    let record_sum = fletcher32(&out);
    out.extend_from_slice(&record_sum.to_le_bytes());
    Ok(out)
}

fn read_exact_checked(
    file: &mut File,
    file_len: u64,
    offset: u64,
    len: usize,
    max_bytes: usize,
) -> Result<Vec<u8>> {
    if len > max_bytes {
        return Err(Error::InvalidDefinition(format!(
            "onion metadata size {len} bytes exceeds limit {max_bytes} bytes"
        )));
    }
    let end = offset
        .checked_add(u64::try_from(len).unwrap_or(u64::MAX))
        .ok_or_else(|| Error::InvalidDefinition("onion read offset overflow".into()))?;
    if end > file_len {
        return Err(Error::InvalidDefinition(format!(
            "onion file truncated at {offset:#x} (need {len} bytes, file length {file_len})"
        )));
    }
    let mut buf = Vec::new();
    buf.try_reserve_exact(len).map_err(|err| {
        Error::InvalidDefinition(format!(
            "onion metadata allocation failed for {len} bytes: {err}"
        ))
    })?;
    buf.resize(len, 0);
    file.seek(SeekFrom::Start(offset))?;
    file.read_exact(&mut buf)?;
    Ok(buf)
}

fn read_u32_le(bytes: &[u8]) -> Result<u32> {
    let arr: [u8; 4] = bytes
        .try_into()
        .map_err(|_| Error::InvalidDefinition("truncated u32 field".into()))?;
    Ok(u32::from_le_bytes(arr))
}

fn read_u64_le(bytes: &[u8]) -> Result<u64> {
    let arr: [u8; 8] = bytes
        .try_into()
        .map_err(|_| Error::InvalidDefinition("truncated u64 field".into()))?;
    Ok(u64::from_le_bytes(arr))
}

fn parse_header(file: &mut File, file_len: u64) -> Result<(u32, u32, u64, u64, u64)> {
    let buf = read_exact_checked(file, file_len, 0, ONION_HEADER_SIZE, ONION_HEADER_SIZE)?;
    if &buf[0..4] != ONION_HEADER_SIG {
        return Err(Error::InvalidDefinition(
            "invalid Onion header signature".into(),
        ));
    }
    let stored = read_u32_le(&buf[36..40])?;
    if fletcher32(&buf[0..36]) != stored {
        return Err(Error::InvalidDefinition(
            "Onion header Fletcher32 checksum mismatch".into(),
        ));
    }
    if buf[4] != ONION_VERSION_1 {
        return Err(Error::InvalidDefinition(format!(
            "unsupported Onion header version {}",
            buf[4]
        )));
    }
    let flags = u32::from_le_bytes([buf[5], buf[6], buf[7], 0]);
    let page_size = read_u32_le(&buf[8..12])?;
    if page_size == 0 || !page_size.is_power_of_two() {
        return Err(Error::InvalidDefinition(format!(
            "invalid Onion page size {page_size}"
        )));
    }
    let origin_eof = read_u64_le(&buf[12..20])?;
    let history_addr = read_u64_le(&buf[20..28])?;
    let history_size = read_u64_le(&buf[28..36])?;
    Ok((flags, page_size, origin_eof, history_addr, history_size))
}

fn parse_history_summary(
    file: &mut File,
    file_len: u64,
    history_addr: u64,
    history_size: u64,
    max_metadata_bytes: usize,
) -> Result<Vec<RecordPointer>> {
    let size = usize::try_from(history_size)
        .map_err(|_| Error::InvalidDefinition("onion history summary size exceeds usize".into()))?;
    if size < ONION_HISTORY_FIXED_SIZE {
        return Err(Error::InvalidDefinition(
            "onion history summary smaller than fixed header".into(),
        ));
    }
    let buf = read_exact_checked(file, file_len, history_addr, size, max_metadata_bytes)?;
    if &buf[0..4] != ONION_HISTORY_SIG || buf[4] != ONION_VERSION_1 {
        return Err(Error::InvalidDefinition(
            "invalid Onion history summary header".into(),
        ));
    }
    let stored = read_u32_le(&buf[size - 4..size])?;
    if fletcher32(&buf[..size - 4]) != stored {
        return Err(Error::InvalidDefinition(
            "Onion history summary Fletcher32 checksum mismatch".into(),
        ));
    }
    let n_revisions = usize::try_from(read_u64_le(&buf[8..16])?)
        .map_err(|_| Error::InvalidDefinition("onion revision count exceeds usize".into()))?;
    let expected = n_revisions
        .checked_mul(ONION_RECORD_PTR_SIZE)
        .and_then(|n| n.checked_add(ONION_HISTORY_FIXED_SIZE))
        .ok_or_else(|| Error::InvalidDefinition("onion history summary size overflow".into()))?;
    if expected != size {
        return Err(Error::InvalidDefinition(
            "onion history summary size mismatch".into(),
        ));
    }
    let mut locs = Vec::with_capacity(n_revisions);
    for i in 0..n_revisions {
        let base = 16 + i * ONION_RECORD_PTR_SIZE;
        let entry_sum = read_u32_le(&buf[base + 16..base + 20])?;
        if fletcher32(&buf[base..base + 16]) != entry_sum {
            return Err(Error::InvalidDefinition(
                "Onion history record pointer checksum mismatch".into(),
            ));
        }
        locs.push(RecordPointer {
            phys_addr: read_u64_le(&buf[base..base + 8])?,
            record_size: read_u64_le(&buf[base + 8..base + 16])?,
        });
    }
    Ok(locs)
}

fn parse_revision_record(
    file: &mut File,
    file_len: u64,
    loc: RecordPointer,
    expected_page_size: u32,
    max_metadata_bytes: usize,
) -> Result<(u64, BTreeMap<u64, u64>)> {
    let size = usize::try_from(loc.record_size)
        .map_err(|_| Error::InvalidDefinition("onion revision record size exceeds usize".into()))?;
    if size < ONION_RECORD_FIXED_SIZE {
        return Err(Error::InvalidDefinition(
            "onion revision record smaller than fixed header".into(),
        ));
    }
    let buf = read_exact_checked(file, file_len, loc.phys_addr, size, max_metadata_bytes)?;
    if &buf[0..4] != ONION_RECORD_SIG || buf[4] != ONION_VERSION_1 {
        return Err(Error::InvalidDefinition(
            "invalid Onion revision record header".into(),
        ));
    }
    let stored = read_u32_le(&buf[size - 4..size])?;
    if fletcher32(&buf[..size - 4]) != stored {
        return Err(Error::InvalidDefinition(
            "Onion revision record Fletcher32 checksum mismatch".into(),
        ));
    }
    let logical_eof = read_u64_le(&buf[40..48])?;
    let page_size = read_u32_le(&buf[48..52])?;
    if page_size != expected_page_size {
        return Err(Error::InvalidDefinition(format!(
            "onion revision record page size {page_size} does not match header {expected_page_size}"
        )));
    }
    let n_entries = usize::try_from(read_u64_le(&buf[52..60])?)
        .map_err(|_| Error::InvalidDefinition("onion index entry count exceeds usize".into()))?;
    let comment_size = usize::try_from(read_u32_le(&buf[60..64])?)
        .map_err(|_| Error::InvalidDefinition("onion comment size exceeds usize".into()))?;
    let expected = n_entries
        .checked_mul(ONION_INDEX_ENTRY_SIZE)
        .and_then(|n| n.checked_add(comment_size))
        .and_then(|n| n.checked_add(ONION_RECORD_FIXED_SIZE))
        .ok_or_else(|| Error::InvalidDefinition("onion revision record size overflow".into()))?;
    if expected != size {
        return Err(Error::InvalidDefinition(
            "onion revision record size mismatch".into(),
        ));
    }
    let page_mask = u64::from(page_size).saturating_sub(1);
    let page_shift = page_size.trailing_zeros();
    let mut map = BTreeMap::new();
    for i in 0..n_entries {
        let base = 64 + i * ONION_INDEX_ENTRY_SIZE;
        let entry_sum = read_u32_le(&buf[base + 16..base + 20])?;
        if fletcher32(&buf[base..base + 16]) != entry_sum {
            return Err(Error::InvalidDefinition(
                "Onion archival index entry checksum mismatch".into(),
            ));
        }
        let logical_addr = read_u64_le(&buf[base..base + 8])?;
        if (logical_addr & page_mask) != 0 {
            return Err(Error::InvalidDefinition(
                "Onion archival index logical address is not page-aligned".into(),
            ));
        }
        let phys_addr = read_u64_le(&buf[base + 8..base + 16])?;
        map.insert(logical_addr >> page_shift, phys_addr);
    }
    Ok((logical_eof, map))
}

fn truncate_utf8_prefix(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn format_utc_timestamp_16(now: SystemTime) -> String {
    let secs = now.duration_since(UNIX_EPOCH).unwrap_or_default().as_secs();
    let days = secs / 86_400;
    let rem = secs % 86_400;
    let hour = rem / 3_600;
    let min = (rem % 3_600) / 60;
    let sec = rem % 60;

    // Howard Hinnant's civil_from_days algorithm (Gregorian calendar).
    let z = days.saturating_add(719_468);
    let era = z / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    format!("{year:04}{m:02}{d:02}T{hour:02}{min:02}{sec:02}Z")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_len_and_commit_do_not_resurrect_truncated_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let origin_path = dir.path().join("origin.h5");
        let onion_path = dir.path().join("origin.h5.onion");
        std::fs::write(&origin_path, vec![0xAAu8; 8192]).unwrap();

        let mut writer = OnionWriter::create_with_paths(
            &origin_path,
            &onion_path,
            OnionWriterOptions::default(),
        )
        .unwrap();

        // Revision 1: overwrite page 1 with 0xBB and commit.
        writer.seek(SeekFrom::Start(4096)).unwrap();
        writer.write_all(&[0xBBu8; 4096]).unwrap();
        writer
            .commit_with_timestamp("20270102T000001Z", "rev1")
            .unwrap();

        // Revision 2: page-aligned truncate to 4096 and commit, then extend at 4096.
        writer.set_len(4096);
        writer
            .commit_with_timestamp("20270102T000002Z", "rev2")
            .unwrap();
        writer.seek(SeekFrom::Start(4096)).unwrap();
        writer.write_all(&[0xCCu8; 4]).unwrap();
        writer.set_len(4112);

        let mut tail = [0xFFu8; 12];
        writer.seek(SeekFrom::Start(4100)).unwrap();
        writer.read_exact(&mut tail).unwrap();
        assert_eq!(tail, [0u8; 12]);

        // Non-page-aligned truncation: write 0xBB across page 1, truncate to 4100, commit,
        // then extend at 4200 and verify bytes 4100..4200 and 4204..4220 are zeroed.
        writer.seek(SeekFrom::Start(4096)).unwrap();
        writer.write_all(&[0xBBu8; 4096]).unwrap();
        writer
            .commit_with_timestamp("20270102T000003Z", "rev3")
            .unwrap();

        writer.set_len(4100);
        writer
            .commit_with_timestamp("20270102T000004Z", "rev4")
            .unwrap();

        writer.seek(SeekFrom::Start(4200)).unwrap();
        writer.write_all(&[0xDDu8; 4]).unwrap();
        writer
            .commit_with_timestamp("20270102T000005Z", "rev5")
            .unwrap();

        let mut page1_head = [0u8; 4];
        writer.seek(SeekFrom::Start(4096)).unwrap();
        writer.read_exact(&mut page1_head).unwrap();
        assert_eq!(page1_head, [0xBBu8; 4]);

        let mut gap = [0xFFu8; 100];
        writer.seek(SeekFrom::Start(4100)).unwrap();
        writer.read_exact(&mut gap).unwrap();
        assert_eq!(gap, [0u8; 100]);

        writer.set_len(4300);
        let mut post_tail = [0xFFu8; 16];
        writer.seek(SeekFrom::Start(4204)).unwrap();
        writer.read_exact(&mut post_tail).unwrap();
        assert_eq!(post_tail, [0u8; 16]);
    }
}
