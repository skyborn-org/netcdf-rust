//! Cross-platform OS page-cache advice (`posix_fadvise`, `madvise`, macOS
//! `F_RDADVISE` / `F_NOCACHE` / `F_RDAHEAD` / `MADV_FREE`).

use std::fs::File;
#[cfg(unix)]
use std::sync::OnceLock;

use crate::{GuardError, Result};

/// Opt-in advisory page-cache policy for file-backed and mapped reads.
///
/// [`CacheAdvice::Default`] performs zero extra syscalls and preserves existing
/// reader behavior across all platforms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CacheAdvice {
    /// Leave OS read-ahead and page-cache retention at kernel defaults.
    #[default]
    Default,
    /// Hint linear sequential access (`POSIX_FADV_SEQUENTIAL` / `F_RDAHEAD=1` / `MADV_SEQUENTIAL`).
    Sequential,
    /// Hint random chunk access (`POSIX_FADV_RANDOM` / `F_RDAHEAD=0` / `MADV_RANDOM`).
    Random,
    /// Hint sequential streaming access and release consumed byte ranges
    /// (`POSIX_FADV_DONTNEED` / `MADV_DONTNEED` / `MADV_FREE`) after decode.
    StreamEvict,
}

impl CacheAdvice {
    /// Parse a cache-advice label (`"default"`, `"sequential"`, `"random"`, `"stream_evict"`).
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "default" | "none" => Ok(Self::Default),
            "sequential" | "seq" => Ok(Self::Sequential),
            "random" | "rand" => Ok(Self::Random),
            "stream_evict" | "stream-evict" | "streamevict" | "evict" => Ok(Self::StreamEvict),
            other => Err(GuardError::InvalidPolicy(format!(
                "unsupported cache advice '{other}'; expected 'default', 'sequential', 'random', or 'stream_evict'"
            ))),
        }
    }

    /// Stable lowercase diagnostic label.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Sequential => "sequential",
            Self::Random => "random",
            Self::StreamEvict => "stream_evict",
        }
    }

    /// Returns `true` when consumed chunk spans should invoke `release_range`.
    #[inline]
    pub fn should_release_ranges(self) -> bool {
        matches!(self, Self::StreamEvict)
    }
}

/// Cached OS virtual-memory page size in bytes (falls back to 4096 bytes).
pub fn page_size() -> usize {
    #[cfg(unix)]
    {
        static PAGE_SIZE: OnceLock<usize> = OnceLock::new();
        *PAGE_SIZE.get_or_init(|| {
            // SAFETY: `sysconf(_SC_PAGESIZE)` has no preconditions and returns the OS page size.
            let value = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
            usize::try_from(value)
                .ok()
                .filter(|&v| v > 0)
                .unwrap_or(4096)
        })
    }
    #[cfg(not(unix))]
    {
        4096
    }
}

/// Apply open-time sequential or random access-pattern advice to a file descriptor.
///
/// This is strictly advisory and ignores unsupported-filesystem errors.
pub fn apply_file_open_advice(file: &File, advice: CacheAdvice) {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;

        let flag = match advice {
            CacheAdvice::Default => return,
            CacheAdvice::Sequential | CacheAdvice::StreamEvict => libc::POSIX_FADV_SEQUENTIAL,
            CacheAdvice::Random => libc::POSIX_FADV_RANDOM,
        };
        // SAFETY: `file` owns a live descriptor and `posix_fadvise(fd, 0, 0, flag)` is advisory.
        unsafe {
            let _ = libc::posix_fadvise(file.as_raw_fd(), 0, 0, flag);
        }
    }
    #[cfg(target_os = "macos")]
    {
        use std::os::fd::AsRawFd;

        let enable: libc::c_int = match advice {
            CacheAdvice::Default => return,
            CacheAdvice::Sequential | CacheAdvice::StreamEvict => 1,
            CacheAdvice::Random => 0,
        };
        // SAFETY: `file` owns a live descriptor and `F_RDAHEAD` is advisory.
        unsafe {
            let _ = libc::fcntl(file.as_raw_fd(), libc::F_RDAHEAD, enable);
        }
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        let _ = (file, advice);
    }
}

/// Toggle page-cache bypass on macOS (`fcntl(fd, F_NOCACHE, enable)`).
///
/// Returns `Ok(())` as a no-op on non-macOS targets.
pub fn set_file_nocache(file: &File, enable: bool) -> std::io::Result<()> {
    #[cfg(target_os = "macos")]
    {
        use std::os::fd::AsRawFd;

        let flag = libc::c_int::from(enable);
        // SAFETY: `file` owns a live descriptor and `F_NOCACHE` takes an integer boolean.
        let rc = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, flag) };
        if rc < 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(())
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (file, enable);
        Ok(())
    }
}

/// Issue an advisory prefetch hint for `offset..offset+len` on a file descriptor.
///
/// Uses `POSIX_FADV_WILLNEED` on Linux and `fcntl(F_RDADVISE)` on macOS.
pub fn advise_file_prefetch(file: &File, total_len: u64, offset: u64, len: usize) {
    #[cfg(target_os = "linux")]
    {
        advise_linux_fadvise(file, total_len, offset, len, libc::POSIX_FADV_WILLNEED);
    }
    #[cfg(target_os = "macos")]
    {
        advise_macos_rdadvise(file, total_len, offset, len);
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        let _ = (file, total_len, offset, len);
    }
}

/// Issue an advisory release hint for `offset..offset+len` on a file descriptor.
///
/// Uses `POSIX_FADV_DONTNEED` on Linux; no-op elsewhere.
pub fn advise_file_release(file: &File, total_len: u64, offset: u64, len: usize) {
    #[cfg(target_os = "linux")]
    {
        advise_linux_fadvise(file, total_len, offset, len, libc::POSIX_FADV_DONTNEED);
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (file, total_len, offset, len);
    }
}

/// Apply open-time sequential or random advice across an entire read-only mapping.
pub fn advise_mmap_open(bytes: &[u8], advice: CacheAdvice) {
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        let flag = match advice {
            CacheAdvice::Default => return,
            CacheAdvice::Sequential | CacheAdvice::StreamEvict => libc::MADV_SEQUENTIAL,
            CacheAdvice::Random => libc::MADV_RANDOM,
        };
        // SAFETY: `MADV_SEQUENTIAL` and `MADV_RANDOM` are purely advisory and do not discard pages.
        unsafe { advise_mmap_span(bytes, 0, bytes.len(), flag) };
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        let _ = (bytes, advice);
    }
}

/// Issue an advisory `MADV_WILLNEED` hint on `offset..offset+len` of a mapping.
pub fn advise_mmap_prefetch(bytes: &[u8], offset: u64, len: usize) {
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        // SAFETY: `MADV_WILLNEED` is purely advisory and does not discard or mutate pages.
        unsafe { advise_mmap_span(bytes, offset, len, libc::MADV_WILLNEED) };
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        let _ = (bytes, offset, len);
    }
}

/// Issue an advisory page-release hint on `offset..offset+len` of a mapping
/// (`MADV_DONTNEED` on Linux, `MADV_FREE` on macOS).
///
/// # Safety
/// `bytes` must back a read-only file-backed memory mapping (not anonymous
/// heap, stack, or writable memory). On Linux `MADV_DONTNEED` zeroes
/// anonymous pages and on macOS `MADV_FREE` discards dirty anonymous pages,
/// which violates `&[u8]` immutability and corrupts memory if called on
/// non-file-backed slices.
pub unsafe fn advise_mmap_release(bytes: &[u8], offset: u64, len: usize) {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: caller guarantees `bytes` backs a read-only file-backed mapping.
        unsafe { advise_mmap_span(bytes, offset, len, libc::MADV_DONTNEED) };
    }
    #[cfg(target_os = "macos")]
    {
        // SAFETY: caller guarantees `bytes` backs a read-only file-backed mapping.
        unsafe { advise_mmap_span(bytes, offset, len, libc::MADV_FREE) };
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        let _ = (bytes, offset, len);
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn clamp_file_advice_range(total_len: u64, offset: u64, len: usize) -> Option<(libc::off_t, u64)> {
    if len == 0 || offset >= total_len {
        return None;
    }
    let clamped_len = u64::try_from(len)
        .unwrap_or(u64::MAX)
        .min(total_len.saturating_sub(offset));
    if clamped_len == 0 {
        return None;
    }
    let off = libc::off_t::try_from(offset).ok()?;
    Some((off, clamped_len))
}

#[cfg(target_os = "linux")]
fn advise_linux_fadvise(file: &File, total_len: u64, offset: u64, len: usize, advice: libc::c_int) {
    use std::os::fd::AsRawFd;

    let Some((off, clamped)) = clamp_file_advice_range(total_len, offset, len) else {
        return;
    };
    let Ok(adv_len) = libc::off_t::try_from(clamped) else {
        return;
    };
    // SAFETY: `file` owns a live descriptor and `posix_fadvise` is purely advisory.
    unsafe {
        let _ = libc::posix_fadvise(file.as_raw_fd(), off, adv_len, advice);
    }
}

#[cfg(target_os = "macos")]
fn advise_macos_rdadvise(file: &File, total_len: u64, offset: u64, len: usize) {
    use std::os::fd::AsRawFd;

    let Some((off, clamped)) = clamp_file_advice_range(total_len, offset, len) else {
        return;
    };
    let count = libc::c_int::try_from(clamped).unwrap_or(libc::c_int::MAX);
    if count <= 0 {
        return;
    }
    let adv = libc::radvisory {
        ra_offset: off,
        ra_count: count,
    };
    // SAFETY: `file` owns a live descriptor and `adv` points to an initialized
    // `libc::radvisory` struct for the duration of the advisory `fcntl` call.
    unsafe {
        let _ = libc::fcntl(file.as_raw_fd(), libc::F_RDADVISE, &adv);
    }
}

/// # Safety
/// For discarding advice (`MADV_DONTNEED` / `MADV_FREE`), `bytes` must back a
/// read-only file-backed mapping whose contents remain immutable across the call.
#[cfg(any(target_os = "linux", target_os = "macos"))]
unsafe fn advise_mmap_span(bytes: &[u8], offset: u64, len: usize, advice: libc::c_int) {
    if len == 0 {
        return;
    }
    let Ok(start) = usize::try_from(offset) else {
        return;
    };
    let total = bytes.len();
    if start >= total {
        return;
    }
    let Some(end) = start.checked_add(len).map(|e| e.min(total)) else {
        return;
    };
    let page = page_size();
    if page == 0 || (bytes.as_ptr() as usize) % page != 0 {
        return;
    }
    let aligned_start = start & !(page.saturating_sub(1));
    let aligned_len = end.saturating_sub(aligned_start);
    if aligned_len == 0 {
        return;
    }
    // SAFETY: `bytes.as_ptr()` and `aligned_start` are both page-aligned,
    // `aligned_start + aligned_len <= bytes.len()`, and the caller upholds the
    // mapping's immutability contract for `advice`.
    unsafe {
        let ptr = bytes
            .as_ptr()
            .add(aligned_start)
            .cast_mut()
            .cast::<libc::c_void>();
        let _ = libc::madvise(ptr, aligned_len, advice);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_advice_parses_and_reports_eviction() {
        assert_eq!(CacheAdvice::default(), CacheAdvice::Default);
        assert_eq!(CacheAdvice::parse("DEFAULT").unwrap(), CacheAdvice::Default);
        assert_eq!(
            CacheAdvice::parse("sequential").unwrap(),
            CacheAdvice::Sequential
        );
        assert_eq!(CacheAdvice::parse("rand").unwrap(), CacheAdvice::Random);
        assert_eq!(
            CacheAdvice::parse("stream-evict").unwrap(),
            CacheAdvice::StreamEvict
        );
        assert_eq!(CacheAdvice::StreamEvict.as_str(), "stream_evict");
        assert!(CacheAdvice::StreamEvict.should_release_ranges());
        assert!(!CacheAdvice::Default.should_release_ranges());
        assert!(!CacheAdvice::Sequential.should_release_ranges());
        assert!(!CacheAdvice::Random.should_release_ranges());
        assert!(CacheAdvice::parse("bogus").is_err());
    }

    #[test]
    fn page_size_is_positive_power_of_two() {
        let page = page_size();
        assert!(page >= 512);
        assert!(page.is_power_of_two());
    }

    #[test]
    fn advise_mmap_span_ignores_unaligned_heap_slice() {
        let page = page_size();
        let buf = vec![0xAAu8; page * 3];
        // Unaligned subslice (`+1`) must be rejected by the virtual alignment guard.
        let unaligned = &buf[1..];
        // SAFETY: `unaligned` fails the `(as_ptr() as usize) % page == 0` guard before any `madvise`.
        unsafe {
            advise_mmap_release(unaligned, 0, unaligned.len());
        }
        assert!(buf.iter().all(|&b| b == 0xAA));
    }
}
