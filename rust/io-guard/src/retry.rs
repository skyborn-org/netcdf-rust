//! Bounded exponential backoff retries for transient parallel-filesystem errors.

use std::fs::File;
use std::io;
use std::mem::MaybeUninit;
use std::path::Path;
use std::time::Duration;

use crate::snapshot::{check_snapshot, FileSnapshot};
use crate::{GuardError, Result};

/// Safety ceiling on consecutive `EINTR` retries so fault-injecting tests or
/// signal storms cannot loop indefinitely.
pub(crate) const MAX_EINTR_RETRIES: usize = 64;

/// Maximum transfer length passed to a single Unix `pread` / Linux `io_uring`
/// read call (Linux caps transfers at `0x7fff_f000`; macOS fails with `EINVAL`
/// for lengths >= 2 GiB).
pub(crate) const MAX_PREAD_LEN: usize = 0x7fff_f000;

/// Policy governing retries of transient `EINTR`, `EAGAIN`, and `ESTALE` I/O errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IoRetryPolicy {
    /// Maximum retries for `EAGAIN`/`EWOULDBLOCK` and (when enabled) `ESTALE`.
    /// Default is `0` (opt-in); `EINTR` is always retried regardless.
    pub max_retries: usize,
    /// Initial backoff delay before the first retry.
    pub initial_backoff: Duration,
    /// Upper bound on backoff delay between retries.
    pub max_backoff: Duration,
    /// Whether NFS stale file handles (`ESTALE`) should be retried.
    pub retry_estale: bool,
}

impl Default for IoRetryPolicy {
    fn default() -> Self {
        Self {
            max_retries: 0,
            initial_backoff: Duration::from_millis(5),
            max_backoff: Duration::from_millis(200),
            retry_estale: false,
        }
    }
}

pub(crate) fn exp_backoff(initial: Duration, max: Duration, attempt: usize) -> Duration {
    let shift = u32::try_from(attempt.min(31)).unwrap_or(31);
    let factor = 1u32.checked_shl(shift).unwrap_or(u32::MAX);
    initial.saturating_mul(factor).min(max)
}

impl IoRetryPolicy {
    /// Compute the bounded exponential backoff delay for zero-based `attempt`.
    pub fn backoff_for_attempt(self, attempt: usize) -> Duration {
        exp_backoff(self.initial_backoff, self.max_backoff, attempt)
    }
}

/// Returns `true` when `err` represents `EINTR` / interrupted syscall.
pub fn is_eintr_error(err: &io::Error) -> bool {
    if err.kind() == io::ErrorKind::Interrupted {
        return true;
    }
    #[cfg(unix)]
    {
        err.raw_os_error() == Some(libc::EINTR)
    }
    #[cfg(not(unix))]
    {
        false
    }
}

/// Returns `true` when `err` represents transient `EAGAIN` / `EWOULDBLOCK`.
pub fn is_eagain_error(err: &io::Error) -> bool {
    if err.kind() == io::ErrorKind::WouldBlock {
        return true;
    }
    #[cfg(unix)]
    {
        matches!(err.raw_os_error(), Some(code) if code == libc::EAGAIN || code == libc::EWOULDBLOCK)
    }
    #[cfg(not(unix))]
    {
        false
    }
}

/// Returns `true` when `err` represents a stale NFS file handle (`ESTALE`).
pub fn is_estale_error(err: &io::Error) -> bool {
    #[cfg(unix)]
    {
        err.raw_os_error() == Some(libc::ESTALE)
    }
    #[cfg(not(unix))]
    {
        let _ = err;
        false
    }
}

fn contextual_io_error(label: &str, attempts: usize, err: io::Error) -> io::Error {
    let kind = err.kind();
    let code = err.raw_os_error();
    let detail = match code {
        Some(c) => format!("{label} failed after {attempts} attempt(s) (os error {c}): {err}"),
        None => format!("{label} failed after {attempts} attempt(s): {err}"),
    };
    io::Error::new(kind, detail)
}

/// Execute `op` with bounded retry/backoff on transient `EINTR`, `EAGAIN`, and `ESTALE`.
pub fn retry_io<T, F, R>(label: &str, policy: IoRetryPolicy, op: F, on_estale: R) -> io::Result<T>
where
    F: FnMut() -> io::Result<T>,
    R: FnMut() -> io::Result<()>,
{
    retry_io_with_sleep(label, policy, op, on_estale, std::thread::sleep)
}

/// Same as [`retry_io`] with an injectable sleeper for deterministic tests.
pub fn retry_io_with_sleep<T, F, R, S>(
    label: &str,
    policy: IoRetryPolicy,
    mut op: F,
    mut on_estale: R,
    mut sleep_fn: S,
) -> io::Result<T>
where
    F: FnMut() -> io::Result<T>,
    R: FnMut() -> io::Result<()>,
    S: FnMut(Duration),
{
    let eintr_limit = policy.max_retries.max(MAX_EINTR_RETRIES);
    let mut eintr_count = 0usize;
    let mut transient_count = 0usize;
    let mut attempts = 0usize;
    loop {
        attempts = attempts.saturating_add(1);
        match op() {
            Ok(val) => return Ok(val),
            Err(err) if is_eintr_error(&err) => {
                if eintr_count >= eintr_limit {
                    return Err(contextual_io_error(label, attempts, err));
                }
                eintr_count = eintr_count.saturating_add(1);
            }
            Err(err) if is_eagain_error(&err) => {
                if transient_count >= policy.max_retries {
                    return Err(contextual_io_error(label, attempts, err));
                }
                sleep_fn(policy.backoff_for_attempt(transient_count));
                transient_count = transient_count.saturating_add(1);
            }
            Err(err) if policy.retry_estale && is_estale_error(&err) => {
                if transient_count >= policy.max_retries {
                    return Err(contextual_io_error(label, attempts, err));
                }
                sleep_fn(policy.backoff_for_attempt(transient_count));
                transient_count = transient_count.saturating_add(1);
                loop {
                    match on_estale() {
                        Ok(()) => break,
                        Err(reopen_err) if is_eintr_error(&reopen_err) => {
                            if eintr_count >= eintr_limit {
                                return Err(contextual_io_error(label, attempts, reopen_err));
                            }
                            eintr_count = eintr_count.saturating_add(1);
                        }
                        Err(reopen_err)
                            if is_eagain_error(&reopen_err) || is_estale_error(&reopen_err) =>
                        {
                            if transient_count >= policy.max_retries {
                                return Err(contextual_io_error(label, attempts, reopen_err));
                            }
                            sleep_fn(policy.backoff_for_attempt(transient_count));
                            transient_count = transient_count.saturating_add(1);
                        }
                        Err(reopen_err) => {
                            return Err(contextual_io_error(label, attempts, reopen_err));
                        }
                    }
                }
            }
            Err(err) => return Err(err),
        }
    }
}

/// Open a read-only file with Windows extended-length path normalization,
/// `FILE_SHARE_*` flags, and transient `EINTR` / `EAGAIN` / optional `ESTALE` retry.
pub fn open_file_with_retry(path: &Path, policy: IoRetryPolicy) -> io::Result<File> {
    retry_io(
        "file open",
        policy,
        || crate::path::open_readonly_shared(path),
        || Ok(()),
    )
}

/// Perform a single positional read chunk without advancing the file cursor.
#[cfg(unix)]
fn read_at_once(file: &File, dst: &mut [u8], offset: u64) -> io::Result<usize> {
    use std::os::unix::fs::FileExt;
    file.read_at(dst, offset)
}

#[cfg(target_os = "windows")]
fn read_at_once(file: &File, dst: &mut [u8], offset: u64) -> io::Result<usize> {
    use std::os::windows::fs::FileExt;
    file.seek_read(dst, offset)
}

#[cfg(not(any(unix, target_os = "windows")))]
fn read_at_once(_file: &File, _dst: &mut [u8], _offset: u64) -> io::Result<usize> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "positional file reads are unavailable on this target",
    ))
}

#[cfg(unix)]
fn read_at_once_uninit(file: &File, dst: &mut [MaybeUninit<u8>], offset: u64) -> io::Result<usize> {
    use std::os::fd::AsRawFd;

    let off = libc::off_t::try_from(offset)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "offset overflow"))?;
    let len = dst.len().min(MAX_PREAD_LEN);
    // SAFETY: `file` owns a live descriptor and `dst` points to `dst.len()` writable
    // bytes (possibly uninitialized), so `len <= dst.len()` is always in bounds.
    // `pread` only writes `0..n` on success without reading uninitialized memory.
    let rc = unsafe {
        libc::pread(
            file.as_raw_fd(),
            dst.as_mut_ptr().cast::<libc::c_void>(),
            len,
            off,
        )
    };
    if rc < 0 {
        Err(io::Error::last_os_error())
    } else {
        usize::try_from(rc)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "pread byte count overflow"))
    }
}

/// Fill `dst` from `offset` using stateless positional reads (`pread` / `seek_read`),
/// retrying transient errors according to `policy` and checking `expected_snapshot`
/// whenever an unexpected EOF is encountered (and before reading when `strict_snapshot`
/// is enabled).
#[expect(
    clippy::too_many_arguments,
    reason = "shared positional read core used by both initialized and uninitialized wrappers"
)]
pub fn read_exact_at_with_policy<FGet, FReopen>(
    get_file: FGet,
    reopen: FReopen,
    dst: &mut [u8],
    offset: u64,
    policy: IoRetryPolicy,
    expected_snapshot: Option<&FileSnapshot>,
    strict_snapshot: bool,
    path_display: &str,
) -> Result<()>
where
    FGet: Fn() -> std::sync::Arc<File>,
    FReopen: FnMut() -> Result<()>,
{
    read_loop_with_policy(
        get_file,
        reopen,
        dst,
        offset,
        policy,
        expected_snapshot,
        strict_snapshot,
        path_display,
        read_at_once,
    )
}

/// Same as [`read_exact_at_with_policy`] writing directly into uninitialized memory
/// on Unix (`pread`) without a prior zero-fill.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors read_exact_at_with_policy for zero-fill-free Unix pread"
)]
pub fn read_exact_at_uninit_with_policy<FGet, FReopen>(
    get_file: FGet,
    reopen: FReopen,
    dst: &mut [MaybeUninit<u8>],
    offset: u64,
    policy: IoRetryPolicy,
    expected_snapshot: Option<&FileSnapshot>,
    strict_snapshot: bool,
    path_display: &str,
) -> Result<()>
where
    FGet: Fn() -> std::sync::Arc<File>,
    FReopen: FnMut() -> Result<()>,
{
    #[cfg(unix)]
    {
        read_loop_with_policy(
            get_file,
            reopen,
            dst,
            offset,
            policy,
            expected_snapshot,
            strict_snapshot,
            path_display,
            read_at_once_uninit,
        )
    }
    #[cfg(not(unix))]
    {
        dst.fill(MaybeUninit::new(0));
        // SAFETY: every element of `dst` was just initialized to zero.
        let init =
            unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u8>(), dst.len()) };
        read_exact_at_with_policy(
            get_file,
            reopen,
            init,
            offset,
            policy,
            expected_snapshot,
            strict_snapshot,
            path_display,
        )
    }
}

#[cfg(unix)]
fn unix_iov_max() -> usize {
    use std::sync::OnceLock;
    static IOV_MAX: OnceLock<usize> = OnceLock::new();
    *IOV_MAX.get_or_init(|| {
        // SAFETY: `sysconf(_SC_IOV_MAX)` has no preconditions.
        let raw = unsafe { libc::sysconf(libc::_SC_IOV_MAX) };
        usize::try_from(raw)
            .ok()
            .filter(|&v| v > 0)
            .unwrap_or(16)
            .min(1024)
    })
}

/// Read multiple `(offset, dst)` ranges, coalescing strictly contiguous
/// non-overlapping runs into batched Unix `preadv` calls capped to `IOV_MAX`
/// and `MAX_PREAD_LEN`.
///
/// Handles empty `ops`, zero-length buffers, reverse-ordered offsets,
/// overlapping ranges (split into separate calls), short reads, `EINTR` /
/// `EAGAIN` / optional `ESTALE` retries, and snapshot-drift checks.
pub fn read_ranges_preadv_with_policy<FGet, FReopen>(
    get_file: FGet,
    mut reopen: FReopen,
    ops: &mut [(u64, &mut [u8])],
    policy: IoRetryPolicy,
    expected_snapshot: Option<&FileSnapshot>,
    strict_snapshot: bool,
    path_display: &str,
) -> Result<()>
where
    FGet: Fn() -> std::sync::Arc<File>,
    FReopen: FnMut() -> Result<()>,
{
    #[cfg(unix)]
    {
        if ops.is_empty() {
            return Ok(());
        }
        if strict_snapshot {
            if let Some(expected) = expected_snapshot {
                let file = get_file();
                check_snapshot(&file, expected, path_display)?;
            }
        }
        let mut sorted: Vec<(u64, *mut u8, usize)> = Vec::with_capacity(ops.len());
        for (offset, dst) in ops.iter_mut() {
            if !dst.is_empty() {
                sorted.push((*offset, dst.as_mut_ptr(), dst.len()));
            }
        }
        if sorted.is_empty() {
            return Ok(());
        }
        sorted.sort_unstable_by_key(|&(off, _, _)| off);
        let iov_cap = unix_iov_max();
        let mut iov_buf: Vec<libc::iovec> = Vec::with_capacity(iov_cap.min(sorted.len()));
        let mut idx = 0usize;
        while idx < sorted.len() {
            let group_start = sorted[idx].0;
            let mut group_end = group_start;
            let mut total_bytes = 0usize;
            iov_buf.clear();
            while idx < sorted.len() && iov_buf.len() < iov_cap {
                let (off, ptr, len) = sorted[idx];
                if !iov_buf.is_empty() && off != group_end {
                    break;
                }
                let room = MAX_PREAD_LEN.saturating_sub(total_bytes);
                if !iov_buf.is_empty() && len > room {
                    break;
                }
                let Some(next_end) = off.checked_add(u64::try_from(len).unwrap_or(u64::MAX)) else {
                    break;
                };
                if len > MAX_PREAD_LEN {
                    // Single oversized entry falls back to the looping scalar pread path.
                    break;
                }
                iov_buf.push(libc::iovec {
                    iov_base: ptr.cast::<libc::c_void>(),
                    iov_len: len,
                });
                group_end = next_end;
                total_bytes = total_bytes.saturating_add(len);
                idx = idx.saturating_add(1);
            }
            if iov_buf.is_empty() {
                let (off, ptr, len) = sorted[idx];
                idx = idx.saturating_add(1);
                // SAFETY: `ptr..ptr+len` originates from an exclusive `&mut [u8]` in `ops`
                // and is accessed solely by this single call while `ops` is borrowed mutably.
                let slice = unsafe { std::slice::from_raw_parts_mut(ptr, len) };
                read_exact_at_with_policy(
                    &get_file,
                    &mut reopen,
                    slice,
                    off,
                    policy,
                    expected_snapshot,
                    false,
                    path_display,
                )?;
                continue;
            }
            read_iov_batch(
                &get_file,
                &mut reopen,
                group_start,
                &mut iov_buf,
                total_bytes,
                policy,
                expected_snapshot,
                path_display,
            )?;
        }
        Ok(())
    }
    #[cfg(not(unix))]
    {
        for (offset, dst) in ops.iter_mut() {
            if dst.is_empty() {
                continue;
            }
            read_exact_at_with_policy(
                &get_file,
                &mut reopen,
                dst,
                *offset,
                policy,
                expected_snapshot,
                strict_snapshot,
                path_display,
            )?;
        }
        Ok(())
    }
}

#[cfg(unix)]
#[expect(
    clippy::too_many_arguments,
    reason = "shared vectored preadv retry/short-read loop"
)]
fn read_iov_batch<FGet, FReopen>(
    get_file: &FGet,
    reopen: &mut FReopen,
    mut offset: u64,
    iov: &mut [libc::iovec],
    mut remaining: usize,
    policy: IoRetryPolicy,
    expected_snapshot: Option<&FileSnapshot>,
    path_display: &str,
) -> Result<()>
where
    FGet: Fn() -> std::sync::Arc<File>,
    FReopen: FnMut() -> Result<()>,
{
    use std::os::fd::AsRawFd;

    let mut head = 0usize;
    while remaining > 0 {
        let active = &iov[head..];
        let off = libc::off_t::try_from(offset).map_err(|_| {
            GuardError::Io(io::Error::new(
                io::ErrorKind::InvalidInput,
                "offset overflow",
            ))
        })?;
        let count = libc::c_int::try_from(active.len()).map_err(|_| {
            GuardError::Io(io::Error::new(
                io::ErrorKind::InvalidInput,
                "iov count overflow",
            ))
        })?;
        let n = run_retryable_read(get_file, reopen, policy, "vectored read", || {
            let file = get_file();
            // SAFETY: `file` owns a live descriptor, `active` points to `count` valid
            // `iovec` entries referencing disjoint writable slices derived from `ops`,
            // and `remaining <= MAX_PREAD_LEN`.
            let rc = unsafe { libc::preadv(file.as_raw_fd(), active.as_ptr(), count, off) };
            if rc < 0 {
                Err(io::Error::last_os_error())
            } else {
                usize::try_from(rc).map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidData, "preadv byte count overflow")
                })
            }
        })?;
        if n == 0 {
            return Err(eof_with_snapshot_check(
                &get_file(),
                expected_snapshot,
                path_display,
                "failed to fill vectored buffer",
            ));
        }
        if n > remaining {
            return Err(GuardError::Io(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("preadv returned {n} bytes for {remaining}-byte batch"),
            )));
        }
        offset = offset.saturating_add(u64::try_from(n).unwrap_or(u64::MAX));
        remaining -= n;
        let mut advance = n;
        while advance > 0 && head < iov.len() {
            let entry = &mut iov[head];
            if advance >= entry.iov_len {
                advance -= entry.iov_len;
                head = head.saturating_add(1);
            } else {
                // SAFETY: `advance < entry.iov_len`, so the advanced pointer stays within
                // the original writable slice bounds.
                entry.iov_base = unsafe { entry.iov_base.cast::<u8>().add(advance).cast() };
                entry.iov_len -= advance;
                advance = 0;
            }
        }
    }
    Ok(())
}

pub(crate) fn eof_with_snapshot_check(
    file: &File,
    expected_snapshot: Option<&FileSnapshot>,
    path_display: &str,
    msg: &'static str,
) -> GuardError {
    if let Some(expected) = expected_snapshot {
        if let Err(err) = check_snapshot(file, expected, path_display) {
            return err;
        }
    }
    GuardError::Io(io::Error::new(io::ErrorKind::UnexpectedEof, msg))
}

fn map_reopen_result(
    res: Result<()>,
    fatal_reopen_err: &mut Option<GuardError>,
    last_lock_mode: &mut Option<crate::locking::FileLockingMode>,
) -> io::Result<()> {
    match res {
        Ok(()) => {
            *last_lock_mode = None;
            Ok(())
        }
        Err(GuardError::Io(err)) => {
            *last_lock_mode = None;
            Err(err)
        }
        Err(GuardError::LockFailed { mode, source })
            if is_eintr_error(&source) || is_eagain_error(&source) || is_estale_error(&source) =>
        {
            *last_lock_mode = Some(mode);
            Err(source)
        }
        Err(other) => {
            *last_lock_mode = None;
            *fatal_reopen_err = Some(other);
            Err(io::Error::other("guarded reopen aborted"))
        }
    }
}

fn finish_mapped_retry<T>(
    res: io::Result<T>,
    fatal_reopen_err: Option<GuardError>,
    last_lock_mode: Option<crate::locking::FileLockingMode>,
) -> Result<T> {
    match res {
        Ok(val) => Ok(val),
        Err(io_err) => {
            if let Some(err) = fatal_reopen_err {
                return Err(err);
            }
            if let Some(mode) = last_lock_mode {
                return Err(GuardError::LockFailed {
                    mode,
                    source: io_err,
                });
            }
            Err(GuardError::Io(io_err))
        }
    }
}

#[cfg(any(target_os = "linux", all(unix, test)))]
pub(crate) fn reopen_with_retry<FReopen>(
    label: &str,
    policy: IoRetryPolicy,
    reopen: &mut FReopen,
) -> Result<()>
where
    FReopen: FnMut() -> Result<()>,
{
    let mut fatal_reopen_err: Option<GuardError> = None;
    let mut last_lock_mode: Option<crate::locking::FileLockingMode> = None;
    let res = retry_io(
        label,
        policy,
        || map_reopen_result(reopen(), &mut fatal_reopen_err, &mut last_lock_mode),
        || Ok(()),
    );
    finish_mapped_retry(res, fatal_reopen_err, last_lock_mode)
}

fn run_retryable_read<FGet, FReopen, FOp>(
    _get_file: &FGet,
    reopen: &mut FReopen,
    policy: IoRetryPolicy,
    label: &str,
    op: FOp,
) -> Result<usize>
where
    FGet: Fn() -> std::sync::Arc<File>,
    FReopen: FnMut() -> Result<()>,
    FOp: FnMut() -> io::Result<usize>,
{
    let mut fatal_reopen_err: Option<GuardError> = None;
    let mut last_lock_mode: Option<crate::locking::FileLockingMode> = None;
    let read_result = retry_io(label, policy, op, || {
        map_reopen_result(reopen(), &mut fatal_reopen_err, &mut last_lock_mode)
    });
    finish_mapped_retry(read_result, fatal_reopen_err, last_lock_mode)
}

#[expect(
    clippy::too_many_arguments,
    reason = "generic retry and snapshot-drift loop over initialized or uninitialized slices"
)]
fn read_loop_with_policy<T, FGet, FReopen, FRead>(
    get_file: FGet,
    mut reopen: FReopen,
    mut dst: &mut [T],
    mut offset: u64,
    policy: IoRetryPolicy,
    expected_snapshot: Option<&FileSnapshot>,
    strict_snapshot: bool,
    path_display: &str,
    mut read_once: FRead,
) -> Result<()>
where
    FGet: Fn() -> std::sync::Arc<File>,
    FReopen: FnMut() -> Result<()>,
    FRead: FnMut(&File, &mut [T], u64) -> io::Result<usize>,
{
    if strict_snapshot {
        if let Some(expected) = expected_snapshot {
            let file = get_file();
            check_snapshot(&file, expected, path_display)?;
        }
    }

    while !dst.is_empty() {
        let n = run_retryable_read(&get_file, &mut reopen, policy, "positional read", || {
            let file = get_file();
            read_once(&file, dst, offset)
        })?;
        if n == 0 {
            return Err(eof_with_snapshot_check(
                &get_file(),
                expected_snapshot,
                path_display,
                "failed to fill whole buffer",
            ));
        }
        if n > dst.len() {
            return Err(GuardError::Io(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("read returned {n} bytes for a {}-byte buffer", dst.len()),
            )));
        }
        offset = offset.saturating_add(u64::try_from(n).unwrap_or(u64::MAX));
        dst = &mut dst[n..];
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn retry_recovers_from_eintr_eagain_and_estale() {
        let calls = AtomicUsize::new(0);
        let reopens = AtomicUsize::new(0);
        let mut sleeps = Vec::new();
        let policy = IoRetryPolicy {
            max_retries: 3,
            initial_backoff: Duration::from_millis(2),
            max_backoff: Duration::from_millis(5),
            retry_estale: true,
        };
        let result = retry_io_with_sleep(
            "test read",
            policy,
            || {
                let n = calls.fetch_add(1, Ordering::SeqCst);
                match n {
                    0 => Err(io::Error::new(io::ErrorKind::Interrupted, "EINTR")),
                    1 => Err(io::Error::new(io::ErrorKind::WouldBlock, "EAGAIN")),
                    2 => {
                        #[cfg(unix)]
                        {
                            Err(io::Error::from_raw_os_error(libc::ESTALE))
                        }
                        #[cfg(not(unix))]
                        {
                            Err(io::Error::new(io::ErrorKind::WouldBlock, "retryable"))
                        }
                    }
                    _ => Ok(42usize),
                }
            },
            || {
                reopens.fetch_add(1, Ordering::SeqCst);
                Ok(())
            },
            |d| sleeps.push(d),
        )
        .unwrap();

        assert_eq!(result, 42);
        assert_eq!(calls.load(Ordering::SeqCst), 4);
        assert_eq!(sleeps.len(), 2);
        assert_eq!(sleeps[0], Duration::from_millis(2));
        assert_eq!(sleeps[1], Duration::from_millis(4));
        #[cfg(unix)]
        assert_eq!(reopens.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn retry_exhaustion_returns_contextual_error() {
        let policy = IoRetryPolicy {
            max_retries: 2,
            initial_backoff: Duration::from_millis(1),
            max_backoff: Duration::from_millis(10),
            retry_estale: true,
        };
        let mut sleeps = Vec::new();
        let err = retry_io_with_sleep(
            "chunk read",
            policy,
            || -> io::Result<()> { Err(io::Error::new(io::ErrorKind::WouldBlock, "busy")) },
            || Ok(()),
            |d| sleeps.push(d),
        )
        .unwrap_err();

        assert_eq!(err.kind(), io::ErrorKind::WouldBlock);
        assert_eq!(
            sleeps,
            vec![Duration::from_millis(1), Duration::from_millis(2)]
        );
        assert!(err
            .to_string()
            .contains("chunk read failed after 3 attempt(s)"));
    }

    #[test]
    fn truncation_triggers_snapshot_drift_error() {
        let tmp = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(tmp.path(), b"0123456789abcdef").unwrap();
        let file = std::sync::Arc::new(File::open(tmp.path()).unwrap());
        let snap = FileSnapshot::from_file(&file).unwrap();

        // External truncation in place.
        let writer = std::fs::OpenOptions::new()
            .write(true)
            .open(tmp.path())
            .unwrap();
        writer.set_len(4).unwrap();
        drop(writer);

        let mut buf = [0u8; 8];
        let err = read_exact_at_with_policy(
            || std::sync::Arc::clone(&file),
            || Ok(()),
            &mut buf,
            4,
            IoRetryPolicy::default(),
            Some(&snap),
            false,
            "truncated.nc",
        )
        .unwrap_err();
        assert!(matches!(err, GuardError::FileModifiedExternally { .. }));
    }

    #[test]
    fn pread_chunk_limit_matches_cross_platform_cap() {
        assert_eq!(MAX_PREAD_LEN, 0x7fff_f000);
    }

    #[cfg(unix)]
    #[test]
    fn estale_reopen_retries_transient_errors_before_retrying_op() {
        let op_calls = AtomicUsize::new(0);
        let reopen_calls = AtomicUsize::new(0);
        let mut sleeps = Vec::new();
        let policy = IoRetryPolicy {
            max_retries: 4,
            initial_backoff: Duration::from_millis(1),
            max_backoff: Duration::from_millis(10),
            retry_estale: true,
        };
        let value = retry_io_with_sleep(
            "estale read",
            policy,
            || {
                let n = op_calls.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    Err(io::Error::from_raw_os_error(libc::ESTALE))
                } else {
                    Ok(99usize)
                }
            },
            || {
                let n = reopen_calls.fetch_add(1, Ordering::SeqCst);
                match n {
                    0 => Err(io::Error::new(io::ErrorKind::Interrupted, "EINTR")),
                    1 => Err(io::Error::new(io::ErrorKind::WouldBlock, "EAGAIN")),
                    2 => Err(io::Error::from_raw_os_error(libc::ESTALE)),
                    _ => Ok(()),
                }
            },
            |d| sleeps.push(d),
        )
        .unwrap();

        assert_eq!(value, 99);
        assert_eq!(op_calls.load(Ordering::SeqCst), 2);
        assert_eq!(reopen_calls.load(Ordering::SeqCst), 4);
        assert_eq!(
            sleeps,
            vec![
                Duration::from_millis(1),
                Duration::from_millis(2),
                Duration::from_millis(4),
            ]
        );
    }

    #[cfg(unix)]
    #[test]
    fn estale_reopen_exhaustion_stops_without_retrying_stale_handle() {
        let op_calls = AtomicUsize::new(0);
        let reopen_calls = AtomicUsize::new(0);
        let policy = IoRetryPolicy {
            max_retries: 1,
            initial_backoff: Duration::ZERO,
            max_backoff: Duration::ZERO,
            retry_estale: true,
        };
        let err = retry_io_with_sleep(
            "estale read",
            policy,
            || -> io::Result<usize> {
                op_calls.fetch_add(1, Ordering::SeqCst);
                Err(io::Error::from_raw_os_error(libc::ESTALE))
            },
            || {
                reopen_calls.fetch_add(1, Ordering::SeqCst);
                Err(io::Error::new(io::ErrorKind::WouldBlock, "busy"))
            },
            |_| {},
        )
        .unwrap_err();

        assert_eq!(err.kind(), io::ErrorKind::WouldBlock);
        assert_eq!(op_calls.load(Ordering::SeqCst), 1);
        assert_eq!(reopen_calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn read_loop_rejects_oversized_byte_count() {
        let tmp = tempfile::NamedTempFile::new().unwrap();
        let file = std::sync::Arc::new(File::open(tmp.path()).unwrap());
        let mut buf = [0u8; 4];
        let err = read_loop_with_policy(
            || std::sync::Arc::clone(&file),
            || Ok(()),
            &mut buf,
            0,
            IoRetryPolicy::default(),
            None,
            false,
            "oversize.bin",
            |_, _, _| Ok(8),
        )
        .unwrap_err();
        assert!(matches!(
            err,
            GuardError::Io(ref io_err) if io_err.kind() == io::ErrorKind::InvalidData
        ));
    }

    #[cfg(unix)]
    #[test]
    fn read_loop_preserves_fatal_and_retryable_reopen_errors() {
        let tmp = tempfile::NamedTempFile::new().unwrap();
        let file = std::sync::Arc::new(File::open(tmp.path()).unwrap());
        let policy = IoRetryPolicy {
            max_retries: 2,
            initial_backoff: Duration::ZERO,
            max_backoff: Duration::ZERO,
            retry_estale: true,
        };
        let mut buf = [0u8; 4];
        let fatal = read_loop_with_policy(
            || std::sync::Arc::clone(&file),
            || {
                Err(GuardError::FileModifiedExternally {
                    path: "swap.bin".into(),
                    reason: "inode changed".into(),
                })
            },
            &mut buf,
            0,
            policy,
            None,
            false,
            "swap.bin",
            |_, _, _| Err(io::Error::from_raw_os_error(libc::ESTALE)),
        )
        .unwrap_err();
        assert!(matches!(fatal, GuardError::FileModifiedExternally { .. }));

        let op_calls = AtomicUsize::new(0);
        let reopen_calls = AtomicUsize::new(0);
        let lock_err = read_loop_with_policy(
            || std::sync::Arc::clone(&file),
            || {
                reopen_calls.fetch_add(1, Ordering::SeqCst);
                Err(GuardError::LockFailed {
                    mode: crate::locking::FileLockingMode::AdvisoryShared,
                    source: io::Error::new(io::ErrorKind::WouldBlock, "locked"),
                })
            },
            &mut buf,
            0,
            policy,
            None,
            false,
            "locked.bin",
            |_, _, _| {
                op_calls.fetch_add(1, Ordering::SeqCst);
                Err(io::Error::from_raw_os_error(libc::ESTALE))
            },
        )
        .unwrap_err();
        assert!(matches!(
            lock_err,
            GuardError::LockFailed {
                mode: crate::locking::FileLockingMode::AdvisoryShared,
                ref source,
            } if source.kind() == io::ErrorKind::WouldBlock
        ));
        assert_eq!(op_calls.load(Ordering::SeqCst), 1);
        assert_eq!(reopen_calls.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn read_ranges_preadv_handles_empty_zero_contiguous_overlap_and_reverse() {
        let tmp = tempfile::NamedTempFile::new().unwrap();
        let data: Vec<u8> = (0u8..=255).cycle().take(1024).collect();
        std::fs::write(tmp.path(), &data).unwrap();
        let file = std::sync::Arc::new(File::open(tmp.path()).unwrap());

        let mut empty_ops: Vec<(u64, &mut [u8])> = Vec::new();
        read_ranges_preadv_with_policy(
            || std::sync::Arc::clone(&file),
            || Ok(()),
            &mut empty_ops,
            IoRetryPolicy::default(),
            None,
            false,
            "vec.bin",
        )
        .unwrap();

        let mut a = vec![0u8; 16];
        let mut b = vec![0u8; 24];
        let mut c = vec![0u8; 12];
        let mut z = Vec::<u8>::new();
        let mut d = vec![0u8; 10];
        let mut ops: Vec<(u64, &mut [u8])> = vec![
            (100, &mut d),
            (16, &mut b),
            (8, &mut c), // overlaps (16, 24)
            (0, &mut z),
            (0, &mut a), // contiguous with (16, 24)
        ];
        read_ranges_preadv_with_policy(
            || std::sync::Arc::clone(&file),
            || Ok(()),
            &mut ops,
            IoRetryPolicy::default(),
            None,
            false,
            "vec.bin",
        )
        .unwrap();
        assert_eq!(a, data[0..16]);
        assert_eq!(b, data[16..40]);
        assert_eq!(c, data[8..20]);
        assert_eq!(d, data[100..110]);
        assert!(z.is_empty());

        let mut past_eof = vec![0u8; 16];
        let mut eof_ops: Vec<(u64, &mut [u8])> = vec![(1016, &mut past_eof)];
        let err = read_ranges_preadv_with_policy(
            || std::sync::Arc::clone(&file),
            || Ok(()),
            &mut eof_ops,
            IoRetryPolicy::default(),
            None,
            false,
            "vec.bin",
        )
        .unwrap_err();
        assert!(matches!(
            err,
            GuardError::Io(ref io_err) if io_err.kind() == io::ErrorKind::UnexpectedEof
        ));
    }
}
