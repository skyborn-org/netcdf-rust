//! Process-local reader/writer access isolation registry keyed by canonical file identity.

use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

use crate::locking::{
    acquire_advisory_lock, resolve_file_locking_mode, AdvisoryLockGuard, FileLockingMode,
};
use crate::path::{display_clean_path, open_options_for_path};
use crate::snapshot::read_open_metadata;
use crate::{GuardError, Result};

/// Access mode requested by a file handle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccessMode {
    Read,
    Write,
}

impl fmt::Display for AccessMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Read => f.write_str("read"),
            Self::Write => f.write_str("write"),
        }
    }
}

/// Canonical process-local identity of a file across symlinks and hardlinks.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum FileId {
    /// OS device/volume serial and inode/file-index pair.
    DeviceInode { dev: u64, ino: u64 },
    /// Fallback normalized path used when the OS cannot supply a device/inode pair.
    Path(String),
}

#[derive(Default)]
struct AccessEntry {
    readers: usize,
    writer: bool,
}

/// Process-local coordinator blocking concurrent read + in-place write handles
/// (and concurrent write + write handles) on the same canonical file.
#[derive(Default)]
pub struct FileAccessRegistry {
    entries: Mutex<HashMap<FileId, AccessEntry>>,
}

impl FileAccessRegistry {
    /// Create an empty isolated registry (primarily for unit tests).
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Acquire a reader or exclusive writer lease on `id`.
    ///
    /// Multiple concurrent readers on the same file are allowed. Opening a writer
    /// while any reader or writer is active (or opening a reader while a writer
    /// is active) fails immediately with [`GuardError::ConcurrentAccess`].
    pub fn acquire(
        self: &Arc<Self>,
        id: FileId,
        mode: AccessMode,
        path_display: impl Into<String>,
    ) -> Result<FileAccessLease> {
        let path_display = path_display.into();
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let entry = guard.entry(id.clone()).or_default();
        match mode {
            AccessMode::Read => {
                if entry.writer {
                    return Err(GuardError::ConcurrentAccess {
                        path: path_display,
                        requested: mode,
                        existing: "writer",
                    });
                }
                entry.readers = entry.readers.checked_add(1).ok_or_else(|| {
                    GuardError::InvalidPolicy("reader reference count overflow".to_string())
                })?;
            }
            AccessMode::Write => {
                if entry.writer {
                    return Err(GuardError::ConcurrentAccess {
                        path: path_display,
                        requested: mode,
                        existing: "writer",
                    });
                }
                if entry.readers > 0 {
                    return Err(GuardError::ConcurrentAccess {
                        path: path_display,
                        requested: mode,
                        existing: "reader",
                    });
                }
                entry.writer = true;
            }
        }
        Ok(FileAccessLease {
            registry: Arc::clone(self),
            id,
            mode,
        })
    }

    /// Number of distinct file identities currently tracked (zero once all leases drop).
    pub fn active_file_count(&self) -> usize {
        let guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard.len()
    }

    fn release(&self, id: &FileId, mode: AccessMode) {
        let mut guard = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let should_remove = if let Some(entry) = guard.get_mut(id) {
            match mode {
                AccessMode::Read => {
                    entry.readers = entry.readers.saturating_sub(1);
                }
                AccessMode::Write => {
                    entry.writer = false;
                }
            }
            entry.readers == 0 && !entry.writer
        } else {
            false
        };
        if should_remove {
            guard.remove(id);
        }
    }
}

/// RAII lease releasing a handle's registration automatically on [`Drop`].
pub struct FileAccessLease {
    registry: Arc<FileAccessRegistry>,
    id: FileId,
    mode: AccessMode,
}

impl fmt::Debug for FileAccessLease {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FileAccessLease")
            .field("id", &self.id)
            .field("mode", &self.mode)
            .finish()
    }
}

impl FileAccessLease {
    /// Canonical file identity held by this lease.
    pub fn file_id(&self) -> &FileId {
        &self.id
    }

    /// Access mode held by this lease.
    pub fn mode(&self) -> AccessMode {
        self.mode
    }
}

impl Drop for FileAccessLease {
    fn drop(&mut self) {
        self.registry.release(&self.id, self.mode);
    }
}

/// Return the process-wide [`FileAccessRegistry`] singleton.
pub fn global_registry() -> &'static Arc<FileAccessRegistry> {
    static REGISTRY: OnceLock<Arc<FileAccessRegistry>> = OnceLock::new();
    REGISTRY.get_or_init(FileAccessRegistry::new)
}

/// Resolve the canonical [`FileId`] of an already-opened [`File`].
pub fn file_id_from_file(file: &File, fallback_path: Option<&Path>) -> io::Result<FileId> {
    Ok(read_open_metadata(file, fallback_path)?.file_id)
}

/// Exclusive lease and optional advisory lock held by a file writer handle.
pub struct WriterGuards {
    pub locking_mode: FileLockingMode,
    pub _access_lease: FileAccessLease,
    pub _lock_guard: Option<AdvisoryLockGuard>,
}

/// Acquire an exclusive [`AccessMode::Write`] lease and optional advisory lock
/// on an already-opened read-write [`File`].
pub fn guard_writer_file(
    file: &File,
    path: Option<&Path>,
    explicit_locking: Option<FileLockingMode>,
) -> Result<WriterGuards> {
    let locking_mode = resolve_file_locking_mode(explicit_locking, true)?;
    let display = path
        .map(display_clean_path)
        .unwrap_or_else(|| "<fd>".to_string());
    let file_id = file_id_from_file(file, path)?;
    let access_lease = global_registry().acquire(file_id, AccessMode::Write, display)?;
    let lock_guard = if locking_mode == FileLockingMode::None {
        None
    } else {
        let cloned = Arc::new(file.try_clone()?);
        acquire_advisory_lock(cloned, locking_mode, true)?
    };
    Ok(WriterGuards {
        locking_mode,
        _access_lease: access_lease,
        _lock_guard: lock_guard,
    })
}

/// Open an existing file read-write for incremental append with exclusive
/// in-process isolation and optional advisory locking.
pub fn open_writer_for_append(
    path: &Path,
    explicit_locking: Option<FileLockingMode>,
) -> Result<(File, WriterGuards)> {
    let (normalized, mut opts) = open_options_for_path(path);
    let file = opts.read(true).write(true).open(normalized)?;
    let guards = guard_writer_file(&file, Some(path), explicit_locking)?;
    Ok((file, guards))
}

/// Open `path` for overwriting without truncating until an exclusive
/// [`AccessMode::Write`] lease is acquired in [`global_registry`].
///
/// If an active in-process reader or writer holds the same canonical file
/// (including through symlinks or hardlinks), this fails with
/// [`GuardError::ConcurrentAccess`] leaving the existing file contents intact.
pub fn open_write_without_truncate(path: &Path) -> Result<(File, FileAccessLease)> {
    let (file, guards) = open_writer_for_overwrite(path, Some(FileLockingMode::None))?;
    Ok((file, guards._access_lease))
}

/// Same as [`open_write_without_truncate`] with optional advisory write locking.
pub fn open_writer_for_overwrite(
    path: &Path,
    explicit_locking: Option<FileLockingMode>,
) -> Result<(File, WriterGuards)> {
    let (normalized, mut opts) = open_options_for_path(path);
    let file = opts
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(normalized)?;
    let guards = guard_writer_file(&file, Some(path), explicit_locking)?;
    file.set_len(0)?;
    Ok((file, guards))
}

/// Create a new file exclusively (`O_CREAT | O_EXCL` / `create_new(true)`)
/// and acquire an exclusive [`AccessMode::Write`] lease and optional advisory
/// lock. Fails with [`std::io::ErrorKind::AlreadyExists`] if `path` exists,
/// leaving existing contents untouched.
pub fn open_writer_for_exclusive_create(
    path: &Path,
    explicit_locking: Option<FileLockingMode>,
) -> Result<(File, WriterGuards)> {
    let (normalized, mut opts) = open_options_for_path(path);
    let file = opts
        .read(true)
        .write(true)
        .create_new(true)
        .open(normalized)?;
    match guard_writer_file(&file, Some(path), explicit_locking) {
        Ok(guards) => Ok((file, guards)),
        Err(err) => {
            drop(file);
            let _ = std::fs::remove_file(path);
            Err(err)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_allows_multiple_readers_and_blocks_writer_aliasing() {
        let reg = FileAccessRegistry::new();
        let id = FileId::DeviceInode { dev: 1, ino: 100 };
        let r1 = reg.acquire(id.clone(), AccessMode::Read, "a.nc").unwrap();
        let r2 = reg.acquire(id.clone(), AccessMode::Read, "a.nc").unwrap();
        assert_eq!(reg.active_file_count(), 1);
        assert!(matches!(
            reg.acquire(id.clone(), AccessMode::Write, "a.nc"),
            Err(GuardError::ConcurrentAccess {
                requested: AccessMode::Write,
                existing: "reader",
                ..
            })
        ));
        drop(r1);
        assert!(matches!(
            reg.acquire(id.clone(), AccessMode::Write, "a.nc"),
            Err(GuardError::ConcurrentAccess { .. })
        ));
        drop(r2);
        assert_eq!(reg.active_file_count(), 0);

        let w1 = reg.acquire(id.clone(), AccessMode::Write, "a.nc").unwrap();
        assert!(matches!(
            reg.acquire(id.clone(), AccessMode::Read, "a.nc"),
            Err(GuardError::ConcurrentAccess {
                requested: AccessMode::Read,
                existing: "writer",
                ..
            })
        ));
        assert!(matches!(
            reg.acquire(id.clone(), AccessMode::Write, "a.nc"),
            Err(GuardError::ConcurrentAccess {
                requested: AccessMode::Write,
                existing: "writer",
                ..
            })
        ));
        drop(w1);
        assert_eq!(reg.active_file_count(), 0);
    }

    #[cfg(unix)]
    #[test]
    fn symlink_and_hardlink_share_canonical_file_id() {
        let dir = tempfile::tempdir().unwrap();
        let real = dir.path().join("data.nc");
        let hard = dir.path().join("hard.nc");
        let sym = dir.path().join("sym.nc");
        std::fs::write(&real, b"hello").unwrap();
        std::fs::hard_link(&real, &hard).unwrap();
        std::os::unix::fs::symlink(&real, &sym).unwrap();

        let id_real = file_id_from_file(&File::open(&real).unwrap(), Some(&real)).unwrap();
        let id_hard = file_id_from_file(&File::open(&hard).unwrap(), Some(&hard)).unwrap();
        let id_sym = file_id_from_file(&File::open(&sym).unwrap(), Some(&sym)).unwrap();
        assert_eq!(id_real, id_hard);
        assert_eq!(id_real, id_sym);

        let reg = FileAccessRegistry::new();
        let _r = reg.acquire(id_real, AccessMode::Read, "data.nc").unwrap();
        assert!(matches!(
            reg.acquire(id_hard, AccessMode::Write, "hard.nc"),
            Err(GuardError::ConcurrentAccess { .. })
        ));
        assert!(matches!(
            reg.acquire(id_sym, AccessMode::Write, "sym.nc"),
            Err(GuardError::ConcurrentAccess { .. })
        ));
    }

    #[test]
    fn open_write_without_truncate_preserves_existing_file_on_conflict() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("keep.nc");
        std::fs::write(&path, b"precious").unwrap();
        let file = File::open(&path).unwrap();
        let id = file_id_from_file(&file, Some(&path)).unwrap();
        let _lease = global_registry()
            .acquire(id, AccessMode::Read, path.to_string_lossy())
            .unwrap();
        let err = open_write_without_truncate(&path).unwrap_err();
        assert!(matches!(err, GuardError::ConcurrentAccess { .. }));
        assert_eq!(std::fs::read(&path).unwrap(), b"precious");
    }

    #[test]
    fn open_writer_for_exclusive_create_rejects_existing_without_truncating() {
        let dir = tempfile::tempdir().unwrap();
        let existing = dir.path().join("existing.nc");
        std::fs::write(&existing, b"original-bytes").unwrap();
        let err = match open_writer_for_exclusive_create(&existing, None) {
            Ok(_) => panic!("expected AlreadyExists error"),
            Err(e) => e,
        };
        assert!(matches!(
            err,
            GuardError::Io(ref io_err) if io_err.kind() == std::io::ErrorKind::AlreadyExists
        ));
        assert_eq!(std::fs::read(&existing).unwrap(), b"original-bytes");

        let fresh = dir.path().join("fresh.nc");
        let (mut file, _guards) = open_writer_for_exclusive_create(&fresh, None).unwrap();
        use std::io::Write as _;
        file.write_all(b"created").unwrap();
        drop(file);
        assert_eq!(std::fs::read(&fresh).unwrap(), b"created");
    }
}
