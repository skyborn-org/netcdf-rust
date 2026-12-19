//! Cross-process cooperative RAM/CPU host lease backed by OS advisory file locks.
//!
//! Tracks both reserved bytes and reserved CPU slots so concurrent MPI ranks,
//! scheduler array tasks, or worker processes sharing a node can account for
//! live peer reservations with automatic kernel release on abnormal exit.

use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::{PlannerError, Result};

const DEFAULT_LEDGER_SUBDIR: &str = "netcdfrust_resource_leases_v1";
const LEASE_PREFIX: &str = "lease.";
#[cfg(unix)]
const LEASE_STAGING_PREFIX: &str = ".tmp.";
const LEASE_SUFFIX: &str = ".lock";
#[cfg(not(unix))]
const STALE_PRUNE_GRACE: std::time::Duration = std::time::Duration::from_secs(5);

static LEASE_SEQ: AtomicU64 = AtomicU64::new(0);

#[cfg(unix)]
fn current_effective_uid() -> u32 {
    extern "C" {
        fn geteuid() -> u32;
    }
    // SAFETY: `geteuid` takes no arguments and always returns the calling process's effective UID.
    unsafe { geteuid() }
}

fn default_ledger_subdir_name() -> String {
    #[cfg(unix)]
    {
        format!("{DEFAULT_LEDGER_SUBDIR}_{}", current_effective_uid())
    }
    #[cfg(not(unix))]
    {
        DEFAULT_LEDGER_SUBDIR.to_string()
    }
}

/// Snapshot of active cross-process reservations in a cooperative ledger directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CooperativeLedgerSnapshot {
    pub ledger_dir: PathBuf,
    pub active_leases: usize,
    pub reserved_bytes: u64,
    pub reserved_cpus: usize,
    pub cleaned_stale: usize,
}

impl CooperativeLedgerSnapshot {
    /// Return an empty snapshot pointing at `ledger_dir`.
    pub fn empty(ledger_dir: PathBuf) -> Self {
        Self {
            ledger_dir,
            active_leases: 0,
            reserved_bytes: 0,
            reserved_cpus: 0,
            cleaned_stale: 0,
        }
    }
}

/// Resolve the default cooperative lease directory without touching disk.
///
/// Scoped per effective UID on Unix so concurrent HPC users sharing `/dev/shm`
/// never collide on directory or `0o600` lock-file permissions.
pub fn default_cooperative_ledger_dir(override_dir: Option<&Path>) -> PathBuf {
    if let Some(dir) = override_dir {
        return dir.to_path_buf();
    }
    let subdir = default_ledger_subdir_name();
    #[cfg(target_os = "linux")]
    {
        let shm = Path::new("/dev/shm");
        if fs::metadata(shm).is_ok_and(|m| m.is_dir() && !m.permissions().readonly()) {
            return shm.join(&subdir);
        }
    }
    std::env::temp_dir().join(subdir)
}

#[cfg(unix)]
mod lock_impl {
    use std::fs::File;
    use std::io;
    use std::os::unix::io::AsRawFd;

    const LOCK_EX: i32 = 2;
    const LOCK_NB: i32 = 4;
    const LOCK_UN: i32 = 8;

    extern "C" {
        fn flock(fd: i32, operation: i32) -> i32;
    }

    pub fn try_lock_exclusive(file: &File) -> io::Result<bool> {
        // SAFETY: `file` remains open for the call duration, so `as_raw_fd()` is valid.
        let rc = unsafe { flock(file.as_raw_fd(), LOCK_EX | LOCK_NB) };
        if rc == 0 {
            return Ok(true);
        }
        let err = io::Error::last_os_error();
        if err.kind() == io::ErrorKind::WouldBlock {
            return Ok(false);
        }
        Err(err)
    }

    pub fn unlock(file: &File) {
        // SAFETY: `file` remains open for the call duration, so `as_raw_fd()` is valid.
        unsafe {
            let _ = flock(file.as_raw_fd(), LOCK_UN);
        }
    }
}

#[cfg(windows)]
mod lock_impl {
    use core::ffi::c_void;
    use std::fs::File;
    use std::io;
    use std::os::windows::io::AsRawHandle;

    const LOCKFILE_FAIL_IMMEDIATELY: u32 = 0x0000_0001;
    const LOCKFILE_EXCLUSIVE_LOCK: u32 = 0x0000_0002;
    const ERROR_LOCK_VIOLATION: i32 = 33;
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

    pub fn try_lock_exclusive(file: &File) -> io::Result<bool> {
        let mut overlapped = Overlapped {
            offset: WIN_LOCK_OFFSET,
            ..Overlapped::default()
        };
        // SAFETY: `file` is open and `overlapped` is a valid writable `OVERLAPPED` struct.
        let ok = unsafe {
            LockFileEx(
                file.as_raw_handle().cast::<c_void>(),
                LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY,
                0,
                1,
                0,
                &mut overlapped,
            )
        };
        if ok != 0 {
            return Ok(true);
        }
        let err = io::Error::last_os_error();
        if err.raw_os_error() == Some(ERROR_LOCK_VIOLATION)
            || err.kind() == io::ErrorKind::WouldBlock
        {
            return Ok(false);
        }
        Err(err)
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

#[cfg(not(any(unix, windows)))]
mod lock_impl {
    use std::fs::File;
    use std::io;

    pub fn try_lock_exclusive(_file: &File) -> io::Result<bool> {
        Ok(true)
    }

    pub fn unlock(_file: &File) {}
}

fn parse_lease_filename(name: &str) -> Option<(u32, u64, usize)> {
    let body = name
        .strip_prefix(LEASE_PREFIX)?
        .strip_suffix(LEASE_SUFFIX)?;
    let mut parts = body.split('.');
    let pid = parts.next()?.parse::<u32>().ok()?;
    let reserved_bytes = parts.next()?.parse::<u64>().ok()?;
    let reserved_cpus = parts.next()?.parse::<usize>().ok()?;
    let token = parts.next()?;
    if parts.next().is_some() || token.is_empty() || !token.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    Some((pid, reserved_bytes, reserved_cpus))
}

fn open_rw_lockfile(path: &Path, create: bool) -> std::io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.read(true).write(true);
    if create {
        opts.create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
    }
    opts.open(path)
}

fn next_lease_token(pid: u32) -> String {
    let seq = LEASE_SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0u128, |d| d.as_nanos());
    let mixed = nanos ^ (u128::from(pid) << 64) ^ (u128::from(seq) << 32);
    format!("{:016x}", mixed & 0xffff_ffff_ffff_ffff)
}

/// Active exclusive OS lock reservation for one worker process or rank.
#[derive(Debug)]
pub struct CooperativeHostLease {
    path: PathBuf,
    file: Option<File>,
    reserved_bytes: u64,
    reserved_cpus: usize,
    pid: u32,
}

impl CooperativeHostLease {
    /// Acquire a non-blocking exclusive host lease for `reserved_bytes` and `reserved_cpus`.
    ///
    /// On Unix the file is created under a hidden `.tmp.*` name, exclusively locked
    /// via `flock`, populated, and only then atomically renamed into `lease.*.lock`
    /// so concurrent ledger scans never observe or unlink an unlocked live lease.
    pub fn acquire(
        reserved_bytes: u64,
        reserved_cpus: usize,
        ledger_dir: Option<&Path>,
    ) -> Result<Self> {
        let dir = default_cooperative_ledger_dir(ledger_dir);
        let mut builder = fs::DirBuilder::new();
        builder.recursive(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        builder.create(&dir)?;
        let pid = std::process::id();
        let cpus = reserved_cpus.max(1);
        let token = next_lease_token(pid);
        let final_path = dir.join(format!(
            "{LEASE_PREFIX}{pid}.{reserved_bytes}.{cpus}.{token}{LEASE_SUFFIX}"
        ));
        #[cfg(unix)]
        let open_path = dir.join(format!("{LEASE_STAGING_PREFIX}{pid}.{token}{LEASE_SUFFIX}"));
        #[cfg(not(unix))]
        let open_path = final_path.clone();

        let mut file = open_rw_lockfile(&open_path, true)?;
        let acquired = match lock_impl::try_lock_exclusive(&file) {
            Ok(v) => v,
            Err(err) => {
                drop(file);
                let _ = fs::remove_file(&open_path);
                return Err(PlannerError::Io(err));
            }
        };
        if !acquired {
            drop(file);
            let _ = fs::remove_file(&open_path);
            return Err(PlannerError::LeaseContended(format!(
                "failed to lock cooperative lease file {}",
                final_path.display()
            )));
        }

        let payload = format!("pid={pid}\nreserved_bytes={reserved_bytes}\nreserved_cpus={cpus}\n");
        if let Err(err) = file.write_all(payload.as_bytes()) {
            lock_impl::unlock(&file);
            drop(file);
            let _ = fs::remove_file(&open_path);
            return Err(PlannerError::Io(err));
        }

        #[cfg(unix)]
        if let Err(err) = fs::rename(&open_path, &final_path) {
            lock_impl::unlock(&file);
            drop(file);
            let _ = fs::remove_file(&open_path);
            return Err(PlannerError::Io(err));
        }

        Ok(Self {
            path: final_path,
            file: Some(file),
            reserved_bytes,
            reserved_cpus: cpus,
            pid,
        })
    }

    /// Path of the active OS lock file.
    #[inline]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Bytes reserved by this lease.
    #[inline]
    pub fn reserved_bytes(&self) -> u64 {
        self.reserved_bytes
    }

    /// CPU slots reserved by this lease.
    #[inline]
    pub fn reserved_cpus(&self) -> usize {
        self.reserved_cpus
    }

    /// Owning OS process ID.
    #[inline]
    pub fn pid(&self) -> u32 {
        self.pid
    }

    /// `true` while the OS lock is still held.
    #[inline]
    pub fn is_active(&self) -> bool {
        self.file.is_some()
    }

    /// Explicitly unlock, close, and unlink the lease file.
    pub fn release(&mut self) {
        if let Some(file) = self.file.take() {
            lock_impl::unlock(&file);
            drop(file);
            let _ = fs::remove_file(&self.path);
        }
    }
}

impl Drop for CooperativeHostLease {
    fn drop(&mut self) {
        self.release();
    }
}

/// Inspect active leases in `ledger_dir` and prune stale lockfiles left by exited processes.
pub fn read_cooperative_ledger(
    ledger_dir: Option<&Path>,
    exclude_path: Option<&Path>,
) -> Result<CooperativeLedgerSnapshot> {
    let resolved = default_cooperative_ledger_dir(ledger_dir);
    if !resolved.is_dir() {
        return Ok(CooperativeLedgerSnapshot::empty(resolved));
    }

    let mut active_leases = 0usize;
    let mut reserved_bytes = 0u64;
    let mut reserved_cpus = 0usize;
    let mut cleaned_stale = 0usize;

    for entry_res in fs::read_dir(&resolved)? {
        let entry = match entry_res {
            Ok(e) => e,
            Err(_) => continue,
        };
        let path = entry.path();
        if exclude_path == Some(path.as_path()) {
            continue;
        }
        let Some(name_str) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        let Some((_pid, entry_bytes, entry_cpus)) = parse_lease_filename(&name_str) else {
            continue;
        };

        let file = match open_rw_lockfile(&path, false) {
            Ok(f) => f,
            Err(_) => {
                #[cfg(windows)]
                {
                    active_leases = active_leases.saturating_add(1);
                    reserved_bytes = reserved_bytes.saturating_add(entry_bytes);
                    reserved_cpus = reserved_cpus.saturating_add(entry_cpus);
                }
                continue;
            }
        };

        match lock_impl::try_lock_exclusive(&file) {
            Ok(true) => {
                #[cfg(not(unix))]
                let can_prune = file
                    .metadata()
                    .and_then(|m| m.modified())
                    .ok()
                    .and_then(|mtime| SystemTime::now().duration_since(mtime).ok())
                    .is_some_and(|age| age >= STALE_PRUNE_GRACE);
                #[cfg(unix)]
                let can_prune = true;
                lock_impl::unlock(&file);
                drop(file);
                if can_prune {
                    let _ = fs::remove_file(&path);
                    cleaned_stale = cleaned_stale.saturating_add(1);
                }
            }
            Ok(false) => {
                drop(file);
                active_leases = active_leases.saturating_add(1);
                reserved_bytes = reserved_bytes.saturating_add(entry_bytes);
                reserved_cpus = reserved_cpus.saturating_add(entry_cpus);
            }
            Err(_) => {
                drop(file);
            }
        }
    }

    Ok(CooperativeLedgerSnapshot {
        ledger_dir: resolved,
        active_leases,
        reserved_bytes,
        reserved_cpus,
        cleaned_stale,
    })
}
