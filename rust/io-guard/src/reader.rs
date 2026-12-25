//! Guarded positional file reader unifying single-syscall open metadata,
//! filesystem classification, process-local access leases, optional advisory
//! locks, snapshot-drift checks, and transient I/O retries.

use std::fs::File;
use std::mem::MaybeUninit;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

use crate::advice::{apply_file_open_advice, CacheAdvice};
use crate::fs_detect::{detect_filesystem_and_medium, FilesystemKind, StorageMedium};
use crate::locking::{
    acquire_advisory_lock, resolve_file_locking_mode, AdvisoryLockGuard, FileLockingMode,
};
use crate::path::{display_clean_path, open_readonly_shared};
use crate::registry::{global_registry, AccessMode, FileAccessLease};
use crate::retry::{
    open_file_with_retry, read_exact_at_uninit_with_policy, read_exact_at_with_policy,
    read_ranges_preadv_with_policy, IoRetryPolicy,
};
use crate::snapshot::{check_snapshot, read_open_metadata_with_probe, FileSnapshot};
use crate::Result;

/// Options controlling guarded read-only file opens.
#[derive(Debug, Clone, Copy, Default)]
pub struct FileOpenPolicy {
    /// Explicit advisory locking mode (`None` falls back to `HDF5_USE_FILE_LOCKING`,
    /// defaulting to lockless [`FileLockingMode::None`]).
    pub locking: Option<FileLockingMode>,
    /// Bounded retry policy for transient `EINTR`, `EAGAIN`, and optional `ESTALE`.
    pub retry: IoRetryPolicy,
    /// When `true`, verify file snapshot metadata before every positional read
    /// rather than only on unexpected short reads / EOF.
    pub strict_snapshot: bool,
    /// Opt-in OS page-cache access-pattern and streaming-eviction advice.
    pub cache_advice: CacheAdvice,
}

enum FileSlot {
    Immutable {
        file: Arc<File>,
        _lock_guard: Option<AdvisoryLockGuard>,
    },
    Reopenable {
        path: PathBuf,
        locking: FileLockingMode,
        inner: RwLock<(Arc<File>, Option<AdvisoryLockGuard>)>,
    },
}

/// Shared guarded handle backing stateless positional reads (`pread` / `seek_read`).
pub struct PositionalReader {
    slot: FileSlot,
    len: u64,
    path_display: String,
    snapshot: FileSnapshot,
    filesystem_kind: FilesystemKind,
    storage_medium: StorageMedium,
    locking_mode: FileLockingMode,
    retry_policy: IoRetryPolicy,
    strict_snapshot: bool,
    cache_advice: CacheAdvice,
    _access_lease: FileAccessLease,
}

impl PositionalReader {
    /// Open `path` read-only with a single `open`, single `fstat`, and single `fstatfs`.
    pub fn open(path: &Path, policy: FileOpenPolicy) -> Result<Self> {
        let locking_mode = resolve_file_locking_mode(policy.locking, false)?;
        let file = open_file_with_retry(path, policy.retry)?;
        Self::build(file, Some(path), policy, locking_mode)
    }

    /// Adopt an already-opened read-only [`File`] without reopening it.
    pub fn from_file(file: File, path: Option<&Path>, policy: FileOpenPolicy) -> Result<Self> {
        let locking_mode = resolve_file_locking_mode(policy.locking, false)?;
        Self::build(file, path, policy, locking_mode)
    }

    fn build(
        file: File,
        path: Option<&Path>,
        policy: FileOpenPolicy,
        locking_mode: FileLockingMode,
    ) -> Result<Self> {
        let (meta, probe) = read_open_metadata_with_probe(&file, path)?;
        let (filesystem_kind, storage_medium) =
            detect_filesystem_and_medium(&file, path, meta.snapshot.dev, meta.size, &probe);
        if policy.cache_advice != CacheAdvice::Default {
            apply_file_open_advice(&file, policy.cache_advice);
        }
        let path_display = path
            .map(display_clean_path)
            .unwrap_or_else(|| "<fd>".to_string());
        let access_lease =
            global_registry().acquire(meta.file_id, AccessMode::Read, path_display.clone())?;
        let file = Arc::new(file);
        let lock_guard = acquire_advisory_lock(Arc::clone(&file), locking_mode, false)?;
        let slot = if policy.retry.retry_estale {
            if let Some(p) = path {
                FileSlot::Reopenable {
                    path: p.to_path_buf(),
                    locking: locking_mode,
                    inner: RwLock::new((file, lock_guard)),
                }
            } else {
                FileSlot::Immutable {
                    file,
                    _lock_guard: lock_guard,
                }
            }
        } else {
            FileSlot::Immutable {
                file,
                _lock_guard: lock_guard,
            }
        };
        Ok(Self {
            slot,
            len: meta.size,
            path_display,
            snapshot: meta.snapshot,
            filesystem_kind,
            storage_medium,
            locking_mode,
            retry_policy: policy.retry,
            strict_snapshot: policy.strict_snapshot,
            cache_advice: policy.cache_advice,
            _access_lease: access_lease,
        })
    }

    /// Byte length captured at open time.
    pub fn len(&self) -> u64 {
        self.len
    }

    /// Returns `true` when the opened file has length 0.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Classified filesystem kind detected from the open handle.
    pub fn filesystem_kind(&self) -> FilesystemKind {
        self.filesystem_kind
    }

    /// Classified physical or archival storage medium detected from the open handle.
    pub fn storage_medium(&self) -> StorageMedium {
        self.storage_medium
    }

    /// Cached rotational-device hint (`Some(true)` = HDD, `Some(false)` = SSD/NVMe).
    pub fn is_rotational_device(&self) -> Option<bool> {
        self.storage_medium.is_rotational()
    }

    /// Open-time advisory cache policy configured on this reader.
    pub fn cache_advice(&self) -> CacheAdvice {
        self.cache_advice
    }

    /// Resolved advisory locking mode active for this handle.
    pub fn file_locking_mode(&self) -> FileLockingMode {
        self.locking_mode
    }

    /// Retry policy configured on this reader.
    pub fn retry_policy(&self) -> IoRetryPolicy {
        self.retry_policy
    }

    /// Whether snapshot drift is checked prior to every read call.
    pub fn strict_snapshot(&self) -> bool {
        self.strict_snapshot
    }

    /// File snapshot recorded at open time.
    pub fn snapshot(&self) -> FileSnapshot {
        self.snapshot
    }

    pub(crate) fn snapshot_ref(&self) -> &FileSnapshot {
        &self.snapshot
    }

    /// Display path (or `"<fd>"` if adopted without a path).
    pub fn path_display(&self) -> &str {
        &self.path_display
    }

    /// Return a cloned `Arc<File>` handle for OS advisories or memory mapping.
    pub fn file(&self) -> Arc<File> {
        match &self.slot {
            FileSlot::Immutable { file, .. } => Arc::clone(file),
            FileSlot::Reopenable { inner, .. } => {
                let guard = inner.read().unwrap_or_else(|e| e.into_inner());
                Arc::clone(&guard.0)
            }
        }
    }

    /// Verify that the underlying file still matches the open-time snapshot.
    pub fn check_snapshot(&self) -> Result<()> {
        let file = self.file();
        check_snapshot(&file, &self.snapshot, &self.path_display)
    }

    /// Fill `dst` from `offset` using positional reads with retry and snapshot-drift checks.
    pub fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        read_exact_at_with_policy(
            || self.file(),
            || self.reopen_if_configured(),
            dst,
            offset,
            self.retry_policy,
            Some(&self.snapshot),
            self.strict_snapshot,
            &self.path_display,
        )
    }

    /// Fill uninitialized `dst` from `offset` using zero-fill-free Unix `pread`
    /// with retry and snapshot-drift checks.
    pub fn read_exact_at_uninit(&self, offset: u64, dst: &mut [MaybeUninit<u8>]) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        read_exact_at_uninit_with_policy(
            || self.file(),
            || self.reopen_if_configured(),
            dst,
            offset,
            self.retry_policy,
            Some(&self.snapshot),
            self.strict_snapshot,
            &self.path_display,
        )
    }

    /// Fill multiple `(offset, dst)` ranges, coalescing contiguous runs into
    /// batched Unix `preadv` calls.
    pub fn read_ranges_into(&self, ops: &mut [(u64, &mut [u8])]) -> Result<()> {
        read_ranges_preadv_with_policy(
            || self.file(),
            || self.reopen_if_configured(),
            ops,
            self.retry_policy,
            Some(&self.snapshot),
            self.strict_snapshot,
            &self.path_display,
        )
    }

    /// Construct an optional [`crate::io_uring::IoUringPrefetcher`] bound to
    /// this reader's classified [`StorageMedium`].
    pub fn io_uring_prefetcher(
        &self,
        config: crate::io_uring::IoUringPrefetchConfig,
    ) -> Result<crate::io_uring::IoUringPrefetcher> {
        crate::io_uring::IoUringPrefetcher::for_reader(self, config)
    }

    /// Fill multiple `(offset, dst)` ranges using `prefetcher`, strictly
    /// gated on [`StorageMedium::SolidState`] with safe fallback to
    /// [`PositionalReader::read_ranges_into`].
    pub fn read_ranges_with_io_uring(
        &self,
        prefetcher: &crate::io_uring::IoUringPrefetcher,
        ops: &mut [(u64, &mut [u8])],
    ) -> Result<crate::io_uring::IoUringReadOutcome> {
        prefetcher.read_ranges_for_reader(self, ops)
    }

    /// Verify snapshot metadata after a bounds check failure so external
    /// truncation is reported as [`crate::GuardError::FileModifiedExternally`].
    pub fn verify_snapshot_after_eof(&self) -> Result<()> {
        self.check_snapshot()
    }

    pub(crate) fn reopen_if_configured(&self) -> Result<()> {
        let FileSlot::Reopenable {
            path,
            locking,
            inner,
        } = &self.slot
        else {
            return Ok(());
        };
        // Single open attempt per callback; `retry_io_with_sleep` owns the unified retry budget.
        let reopened = Arc::new(open_readonly_shared(path)?);
        let (meta, _probe) = read_open_metadata_with_probe(&reopened, Some(path))?;
        // `verify_against` guarantees `(dev, ino)` match, so `self._access_lease` stays valid.
        self.snapshot
            .verify_against(&meta.snapshot, &self.path_display)?;
        let new_lock = acquire_advisory_lock(Arc::clone(&reopened), *locking, false)?;
        if self.cache_advice != CacheAdvice::Default {
            apply_file_open_advice(&reopened, self.cache_advice);
        }
        let old = {
            let mut guard = inner.write().unwrap_or_else(|e| e.into_inner());
            std::mem::replace(&mut *guard, (reopened, new_lock))
        };
        drop(old);
        Ok(())
    }
}

/// Guards held by an explicit read-only memory map backed by a disk file.
pub struct MmapGuards {
    pub snapshot: FileSnapshot,
    pub filesystem_kind: FilesystemKind,
    pub storage_medium: StorageMedium,
    pub locking_mode: FileLockingMode,
    pub _access_lease: FileAccessLease,
    pub _lock_guard: Option<AdvisoryLockGuard>,
}

/// Acquire the read lease, filesystem kind, and optional advisory lock for a
/// disk-backed memory map without reopening `file`.
pub fn guard_mmap_file(
    file: Arc<File>,
    path: Option<&Path>,
    policy: FileOpenPolicy,
) -> Result<MmapGuards> {
    let locking_mode = resolve_file_locking_mode(policy.locking, false)?;
    let (meta, probe) = read_open_metadata_with_probe(&file, path)?;
    let (filesystem_kind, storage_medium) =
        detect_filesystem_and_medium(&file, path, meta.snapshot.dev, meta.size, &probe);
    let display = path
        .map(display_clean_path)
        .unwrap_or_else(|| "<fd>".to_string());
    let access_lease = global_registry().acquire(meta.file_id, AccessMode::Read, display)?;
    let lock_guard = acquire_advisory_lock(file, locking_mode, false)?;
    Ok(MmapGuards {
        snapshot: meta.snapshot,
        filesystem_kind,
        storage_medium,
        locking_mode,
        _access_lease: access_lease,
        _lock_guard: lock_guard,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GuardError;

    #[test]
    fn reopen_rejects_replaced_file_with_snapshot_drift() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("target.bin");
        let replacement = dir.path().join("replacement.bin");
        std::fs::write(&target, b"original-content").unwrap();

        let reader = PositionalReader::open(
            &target,
            FileOpenPolicy {
                locking: Some(FileLockingMode::None),
                retry: IoRetryPolicy {
                    max_retries: 2,
                    retry_estale: true,
                    ..IoRetryPolicy::default()
                },
                strict_snapshot: false,
                cache_advice: CacheAdvice::Default,
            },
        )
        .unwrap();

        std::fs::write(&replacement, b"replaced-with-new-inode").unwrap();
        std::fs::rename(&replacement, &target).unwrap();

        let err = reader.reopen_if_configured().unwrap_err();
        assert!(matches!(err, GuardError::FileModifiedExternally { .. }));

        let mut buf = [0u8; 8];
        reader.read_exact_at(0, &mut buf).unwrap();
        assert_eq!(&buf, b"original");
    }
}
