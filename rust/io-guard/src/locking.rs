//! Lockless read defaults and optional cross-platform advisory file locking.

use std::fs::File;
use std::io;
use std::sync::Arc;

use crate::{GuardError, Result};

/// Standard HDF5 environment variable controlling advisory file locking.
pub const HDF5_USE_FILE_LOCKING_ENV: &str = "HDF5_USE_FILE_LOCKING";

/// Advisory file-locking mode for reader and writer handles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FileLockingMode {
    /// Never issue advisory `flock` / `LockFileEx` syscalls (true lockless default for reads).
    #[default]
    None,
    /// Acquire a non-blocking shared advisory lock.
    AdvisoryShared,
    /// Acquire a non-blocking exclusive advisory lock.
    AdvisoryExclusive,
    /// Attempt the appropriate advisory lock, ignoring unsupported-lock errors
    /// (`ENOLCK`, `EOPNOTSUPP`, `ENOTSUP`, `ENOSYS`).
    BestEffort,
}

impl FileLockingMode {
    /// Parse a locking mode string (`"none"`, `"shared"`, `"exclusive"`, `"best_effort"`).
    pub fn parse(value: &str) -> Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "none" | "false" | "off" | "lockless" => Ok(Self::None),
            "shared" | "advisory_shared" | "advisory-shared" => Ok(Self::AdvisoryShared),
            "exclusive" | "advisory_exclusive" | "advisory-exclusive" => {
                Ok(Self::AdvisoryExclusive)
            }
            "best_effort" | "best-effort" | "besteffort" => Ok(Self::BestEffort),
            other => Err(GuardError::InvalidPolicy(format!(
                "unsupported file locking mode '{other}'; expected 'none', 'shared', 'exclusive', or 'best_effort'"
            ))),
        }
    }

    /// Stable lowercase diagnostic label.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::AdvisoryShared => "shared",
            Self::AdvisoryExclusive => "exclusive",
            Self::BestEffort => "best_effort",
        }
    }
}

/// Map an `HDF5_USE_FILE_LOCKING` value onto [`FileLockingMode`].
///
/// Unset, empty, and `FALSE` values map to [`FileLockingMode::None`] so reads
/// remain lockless on parallel filesystems where locking stalls or fails.
pub fn parse_hdf5_file_locking_env(
    value: Option<&str>,
    for_write: bool,
) -> Result<FileLockingMode> {
    let Some(raw) = value else {
        return Ok(FileLockingMode::None);
    };
    match raw.trim().to_ascii_uppercase().as_str() {
        "" | "FALSE" | "0" | "NO" => Ok(FileLockingMode::None),
        "TRUE" | "1" | "YES" => Ok(if for_write {
            FileLockingMode::AdvisoryExclusive
        } else {
            FileLockingMode::AdvisoryShared
        }),
        "BEST_EFFORT" => Ok(FileLockingMode::BestEffort),
        other => Err(GuardError::InvalidPolicy(format!(
            "unsupported {HDF5_USE_FILE_LOCKING_ENV} value '{other}'; expected FALSE, TRUE, or BEST_EFFORT"
        ))),
    }
}

/// Resolve an explicit locking option, falling back to `HDF5_USE_FILE_LOCKING`
/// when `explicit` is `None`.
pub fn resolve_file_locking_mode(
    explicit: Option<FileLockingMode>,
    for_write: bool,
) -> Result<FileLockingMode> {
    if let Some(mode) = explicit {
        return Ok(mode);
    }
    let env_val = std::env::var(HDF5_USE_FILE_LOCKING_ENV).ok();
    parse_hdf5_file_locking_env(env_val.as_deref(), for_write)
}

/// Returns `true` when an OS error indicates advisory locking is unsupported on
/// the underlying filesystem.
pub fn is_lock_unsupported(err: &io::Error) -> bool {
    if err.kind() == io::ErrorKind::Unsupported {
        return true;
    }
    #[cfg(unix)]
    {
        matches!(
            err.raw_os_error(),
            Some(code)
                if code == libc::ENOLCK
                    || code == libc::EOPNOTSUPP
                    || code == libc::ENOTSUP
                    || code == libc::ENOSYS
        )
    }
    #[cfg(target_os = "windows")]
    {
        const ERROR_INVALID_FUNCTION: i32 = 1;
        const ERROR_NOT_SUPPORTED: i32 = 50;
        matches!(
            err.raw_os_error(),
            Some(ERROR_INVALID_FUNCTION | ERROR_NOT_SUPPORTED)
        )
    }
    #[cfg(not(any(unix, target_os = "windows")))]
    {
        let _ = err;
        true
    }
}

/// Pluggable OS lock backend enabling syscall-free unit testing.
pub trait LockSyscalls: Send + Sync {
    fn lock_shared_nb(&self, file: &File) -> io::Result<()>;
    fn lock_exclusive_nb(&self, file: &File) -> io::Result<()>;
    fn unlock(&self, file: &File);
}

struct OsLockSyscalls;

impl LockSyscalls for OsLockSyscalls {
    fn lock_shared_nb(&self, file: &File) -> io::Result<()> {
        os_lock_nb(file, false)
    }

    fn lock_exclusive_nb(&self, file: &File) -> io::Result<()> {
        os_lock_nb(file, true)
    }

    fn unlock(&self, file: &File) {
        os_unlock(file);
    }
}

/// RAII guard releasing an acquired advisory lock on [`Drop`].
pub struct AdvisoryLockGuard {
    file: Arc<File>,
    syscalls: Arc<dyn LockSyscalls>,
}

impl Drop for AdvisoryLockGuard {
    fn drop(&mut self) {
        self.syscalls.unlock(&self.file);
    }
}

/// Acquire an advisory lock on `file` using the OS lock backend.
///
/// Under [`FileLockingMode::None`], zero locking syscalls are issued and
/// `Ok(None)` is returned immediately.
pub fn acquire_advisory_lock(
    file: Arc<File>,
    mode: FileLockingMode,
    for_write: bool,
) -> Result<Option<AdvisoryLockGuard>> {
    if mode == FileLockingMode::None {
        return Ok(None);
    }
    acquire_advisory_lock_with(file, mode, for_write, Arc::new(OsLockSyscalls))
}

/// Acquire an advisory lock using a custom [`LockSyscalls`] implementation.
pub fn acquire_advisory_lock_with(
    file: Arc<File>,
    mode: FileLockingMode,
    for_write: bool,
    syscalls: Arc<dyn LockSyscalls>,
) -> Result<Option<AdvisoryLockGuard>> {
    if mode == FileLockingMode::None {
        return Ok(None);
    }
    let attempt = match mode {
        FileLockingMode::None => return Ok(None),
        FileLockingMode::AdvisoryShared => syscalls.lock_shared_nb(&file),
        FileLockingMode::AdvisoryExclusive => syscalls.lock_exclusive_nb(&file),
        FileLockingMode::BestEffort => {
            if for_write {
                syscalls.lock_exclusive_nb(&file)
            } else {
                syscalls.lock_shared_nb(&file)
            }
        }
    };
    match attempt {
        Ok(()) => Ok(Some(AdvisoryLockGuard { file, syscalls })),
        Err(err) if mode == FileLockingMode::BestEffort && is_lock_unsupported(&err) => Ok(None),
        Err(err) => Err(GuardError::LockFailed { mode, source: err }),
    }
}

/// Attempt a single non-blocking advisory lock (`flock` / `LockFileEx`).
pub fn try_lock_file_nb(file: &File, exclusive: bool) -> io::Result<()> {
    os_lock_nb(file, exclusive)
}

/// Returns `true` when a non-blocking lock attempt failed because another
/// handle currently holds a conflicting lock.
pub fn is_lock_contention(err: &io::Error) -> bool {
    if err.kind() == io::ErrorKind::WouldBlock {
        return true;
    }
    #[cfg(target_os = "windows")]
    {
        const ERROR_LOCK_VIOLATION: i32 = 33;
        return err.raw_os_error() == Some(ERROR_LOCK_VIOLATION);
    }
    #[cfg(not(target_os = "windows"))]
    {
        false
    }
}

/// Release an advisory lock on `file` (`LOCK_UN` / `UnlockFileEx`).
pub fn unlock_file(file: &File) {
    os_unlock(file);
}

#[cfg(unix)]
fn os_lock_nb(file: &File, exclusive: bool) -> io::Result<()> {
    use std::os::fd::AsRawFd;

    let op = if exclusive {
        libc::LOCK_EX | libc::LOCK_NB
    } else {
        libc::LOCK_SH | libc::LOCK_NB
    };
    for _ in 0..64 {
        // SAFETY: `file` owns a live descriptor for the duration of this call.
        let rc = unsafe { libc::flock(file.as_raw_fd(), op) };
        if rc == 0 {
            return Ok(());
        }
        let err = io::Error::last_os_error();
        if err.raw_os_error() != Some(libc::EINTR) {
            return Err(err);
        }
    }
    Err(io::Error::from_raw_os_error(libc::EINTR))
}

#[cfg(unix)]
fn os_unlock(file: &File) {
    use std::os::fd::AsRawFd;

    // SAFETY: `file` owns a live descriptor for the duration of this call.
    unsafe {
        let _ = libc::flock(file.as_raw_fd(), libc::LOCK_UN);
    }
}

#[cfg(target_os = "windows")]
mod win_lock {
    use core::ffi::c_void;
    use std::fs::File;
    use std::io;
    use std::os::windows::io::AsRawHandle;

    const LOCKFILE_FAIL_IMMEDIATELY: u32 = 0x0000_0001;
    const LOCKFILE_EXCLUSIVE_LOCK: u32 = 0x0000_0002;
    const WIN_LOCK_OFFSET: u32 = 0x7FFF_FFFE;

    #[repr(C)]
    #[derive(Default)]
    struct Overlapped {
        internal: usize,
        internal_high: usize,
        offset: u32,
        offset_high: u32,
        h_event: *mut c_void,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn LockFileEx(
            h_file: *mut c_void,
            dw_flags: u32,
            dw_reserved: u32,
            n_bytes_low: u32,
            n_bytes_high: u32,
            lp_overlapped: *mut Overlapped,
        ) -> i32;
        fn UnlockFileEx(
            h_file: *mut c_void,
            dw_reserved: u32,
            n_bytes_low: u32,
            n_bytes_high: u32,
            lp_overlapped: *mut Overlapped,
        ) -> i32;
    }

    pub fn lock_nb(file: &File, exclusive: bool) -> io::Result<()> {
        let mut overlapped = Overlapped {
            offset: WIN_LOCK_OFFSET,
            ..Overlapped::default()
        };
        let flags = if exclusive {
            LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY
        } else {
            LOCKFILE_FAIL_IMMEDIATELY
        };
        // SAFETY: `file` is open and `overlapped` is a valid writable `OVERLAPPED`.
        let ok = unsafe {
            LockFileEx(
                file.as_raw_handle().cast::<c_void>(),
                flags,
                0,
                1,
                0,
                &mut overlapped,
            )
        };
        if ok != 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }

    pub fn unlock(file: &File) {
        let mut overlapped = Overlapped {
            offset: WIN_LOCK_OFFSET,
            ..Overlapped::default()
        };
        // SAFETY: `file` is open and `overlapped` matches the locked byte range.
        unsafe {
            let _ = UnlockFileEx(
                file.as_raw_handle().cast::<c_void>(),
                0,
                1,
                0,
                &mut overlapped,
            );
        }
    }
}

#[cfg(target_os = "windows")]
fn os_lock_nb(file: &File, exclusive: bool) -> io::Result<()> {
    win_lock::lock_nb(file, exclusive)
}

#[cfg(target_os = "windows")]
fn os_unlock(file: &File) {
    win_lock::unlock(file);
}

#[cfg(not(any(unix, target_os = "windows")))]
fn os_lock_nb(_file: &File, _exclusive: bool) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "advisory file locking is unavailable on this target",
    ))
}

#[cfg(not(any(unix, target_os = "windows")))]
fn os_unlock(_file: &File) {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct MockLockBackend {
        shared_calls: AtomicUsize,
        exclusive_calls: AtomicUsize,
        unlock_calls: AtomicUsize,
        fail_with: Option<i32>,
    }

    impl MockLockBackend {
        fn new(fail_with: Option<i32>) -> Arc<Self> {
            Arc::new(Self {
                shared_calls: AtomicUsize::new(0),
                exclusive_calls: AtomicUsize::new(0),
                unlock_calls: AtomicUsize::new(0),
                fail_with,
            })
        }
    }

    impl LockSyscalls for MockLockBackend {
        fn lock_shared_nb(&self, _file: &File) -> io::Result<()> {
            self.shared_calls.fetch_add(1, Ordering::SeqCst);
            match self.fail_with {
                Some(code) => Err(io::Error::from_raw_os_error(code)),
                None => Ok(()),
            }
        }

        fn lock_exclusive_nb(&self, _file: &File) -> io::Result<()> {
            self.exclusive_calls.fetch_add(1, Ordering::SeqCst);
            match self.fail_with {
                Some(code) => Err(io::Error::from_raw_os_error(code)),
                None => Ok(()),
            }
        }

        fn unlock(&self, _file: &File) {
            self.unlock_calls.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn env_mapping_matches_hdf5_semantics() {
        assert_eq!(
            parse_hdf5_file_locking_env(None, false).unwrap(),
            FileLockingMode::None
        );
        assert_eq!(
            parse_hdf5_file_locking_env(Some(""), true).unwrap(),
            FileLockingMode::None
        );
        assert_eq!(
            parse_hdf5_file_locking_env(Some("FALSE"), false).unwrap(),
            FileLockingMode::None
        );
        assert_eq!(
            parse_hdf5_file_locking_env(Some("TRUE"), false).unwrap(),
            FileLockingMode::AdvisoryShared
        );
        assert_eq!(
            parse_hdf5_file_locking_env(Some("true"), true).unwrap(),
            FileLockingMode::AdvisoryExclusive
        );
        assert_eq!(
            parse_hdf5_file_locking_env(Some("BEST_EFFORT"), false).unwrap(),
            FileLockingMode::BestEffort
        );
        assert!(parse_hdf5_file_locking_env(Some("MAYBE"), false).is_err());
    }

    #[test]
    fn lockless_mode_skips_all_lock_syscalls() {
        let tmp = tempfile::NamedTempFile::new().unwrap();
        let file = Arc::new(File::open(tmp.path()).unwrap());
        let backend = MockLockBackend::new(None);
        let guard = acquire_advisory_lock_with(
            file,
            FileLockingMode::None,
            false,
            Arc::clone(&backend) as Arc<dyn LockSyscalls>,
        )
        .unwrap();
        assert!(guard.is_none());
        assert_eq!(backend.shared_calls.load(Ordering::SeqCst), 0);
        assert_eq!(backend.exclusive_calls.load(Ordering::SeqCst), 0);
        assert_eq!(backend.unlock_calls.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn best_effort_ignores_unsupported_lock_errors() {
        let tmp = tempfile::NamedTempFile::new().unwrap();
        let file = Arc::new(File::open(tmp.path()).unwrap());
        #[cfg(unix)]
        let unsupported = libc::ENOLCK;
        #[cfg(target_os = "windows")]
        let unsupported = 50;
        #[cfg(not(any(unix, target_os = "windows")))]
        let unsupported = 0;

        let backend = MockLockBackend::new(Some(unsupported));
        let guard = acquire_advisory_lock_with(
            Arc::clone(&file),
            FileLockingMode::BestEffort,
            true,
            Arc::clone(&backend) as Arc<dyn LockSyscalls>,
        )
        .unwrap();
        assert!(guard.is_none());
        assert_eq!(backend.exclusive_calls.load(Ordering::SeqCst), 1);

        let strict_backend = MockLockBackend::new(Some(unsupported));
        let err = acquire_advisory_lock_with(
            file,
            FileLockingMode::AdvisoryExclusive,
            true,
            strict_backend,
        );
        assert!(matches!(err, Err(GuardError::LockFailed { .. })));
    }

    #[test]
    fn advisory_guard_unlocks_on_drop() {
        let tmp = tempfile::NamedTempFile::new().unwrap();
        let file = Arc::new(File::open(tmp.path()).unwrap());
        let backend = MockLockBackend::new(None);
        let guard = acquire_advisory_lock_with(
            file,
            FileLockingMode::AdvisoryShared,
            false,
            Arc::clone(&backend) as Arc<dyn LockSyscalls>,
        )
        .unwrap();
        assert!(guard.is_some());
        assert_eq!(backend.shared_calls.load(Ordering::SeqCst), 1);
        drop(guard);
        assert_eq!(backend.unlock_calls.load(Ordering::SeqCst), 1);
    }
}
