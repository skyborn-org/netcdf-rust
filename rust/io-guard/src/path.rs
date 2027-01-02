//! Cross-platform filesystem path normalization, Windows extended-length (`\\?\`)
//! and share-mode helpers, and bounded transient replace retry utilities.

use std::borrow::Cow;
use std::fs::{File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::retry::exp_backoff;

/// UTF-16 code-unit threshold above which absolute Windows paths gain `\\?\`
/// (or `\\?\UNC\`), leaving headroom below `MAX_PATH` (260).
pub const WINDOWS_EXTENDED_PATH_THRESHOLD_UTF16: usize = 240;

/// Win32 `FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE`.
///
/// Opening read-only handles with all three share flags allows concurrent
/// atomic renames/deletes without raising `ERROR_SHARING_VIOLATION` (`WinError 32`).
pub const WINDOWS_FILE_SHARE_ALL: u32 = 0x0000_0001 | 0x0000_0002 | 0x0000_0004;

const WIN_ERROR_ACCESS_DENIED: i32 = 5;
const WIN_ERROR_SHARING_VIOLATION: i32 = 32;
const WIN_ERROR_LOCK_VIOLATION: i32 = 33;

const BS: u16 = b'\\' as u16;
const SL: u16 = b'/' as u16;
const COLON: u16 = b':' as u16;
const DOT: u16 = b'.' as u16;
const QMARK: u16 = b'?' as u16;

const EXT_PREFIX: &[u16] = &[BS, BS, QMARK, BS];
const EXT_UNC_PREFIX: &[u16] = &[BS, BS, QMARK, BS, b'U' as u16, b'N' as u16, b'C' as u16, BS];

#[inline]
fn is_sep(unit: u16) -> bool {
    unit == BS || unit == SL
}

#[inline]
fn is_ascii_alpha(unit: u16) -> bool {
    matches!(unit, 0x41..=0x5A | 0x61..=0x7A)
}

/// Returns `true` when `units` already begins with a Windows extended/device prefix
/// (`\\?\` or `\\.\`, accepting either slash direction).
pub fn is_windows_extended_prefix_utf16(units: &[u16]) -> bool {
    units.len() >= 4
        && is_sep(units[0])
        && is_sep(units[1])
        && (units[2] == QMARK || units[2] == DOT)
        && is_sep(units[3])
}

/// Normalize a path component list, skipping `.` and resolving `..` without
/// allowing traversal past the root of the drive or UNC share.
fn normalize_segments_utf16(tail: &[u16]) -> Vec<u16> {
    let mut parts: Vec<&[u16]> = Vec::new();
    let mut start = 0usize;
    for idx in 0..=tail.len() {
        if idx < tail.len() && !is_sep(tail[idx]) {
            continue;
        }
        let seg = &tail[start..idx];
        start = idx + 1;
        if seg.is_empty() || seg == [DOT] {
            continue;
        }
        if seg == [DOT, DOT] {
            parts.pop();
            continue;
        }
        parts.push(seg);
    }
    let mut out = Vec::with_capacity(tail.len());
    for (i, seg) in parts.iter().enumerate() {
        if i > 0 {
            out.push(BS);
        }
        out.extend_from_slice(seg);
    }
    out
}

/// Normalize an arbitrary UTF-16 Windows path representation without any lossy
/// UTF-8 conversion.
///
/// Absolute drive-letter paths (`X:\...`) and UNC shares (`\\server\share\...`)
/// whose normalized length exceeds `threshold_utf16` UTF-16 code units are
/// rewritten with `\\?\` or `\\?\UNC\`, forward slashes converted to `\`, and
/// `.`/`..` collapsed without escaping the drive or share root. Already-prefixed
/// device/extended paths, relative paths, and drive-relative paths (`C:foo`) are
/// returned unchanged.
pub fn normalize_windows_path_utf16(units: &[u16], threshold_utf16: usize) -> Vec<u16> {
    if is_windows_extended_prefix_utf16(units) {
        return units.to_vec();
    }

    // Drive-letter absolute path: `X:\...` or `X:/...`.
    if units.len() >= 3 && is_ascii_alpha(units[0]) && units[1] == COLON && is_sep(units[2]) {
        let rest = normalize_segments_utf16(&units[3..]);
        let norm_len = 3usize.saturating_add(rest.len());
        if units.len() > threshold_utf16 || norm_len > threshold_utf16 {
            let prefix = if norm_len > threshold_utf16 {
                EXT_PREFIX
            } else {
                &[]
            };
            let mut out = Vec::with_capacity(prefix.len() + norm_len);
            out.extend_from_slice(prefix);
            out.push(units[0]);
            out.push(COLON);
            out.push(BS);
            out.extend_from_slice(&rest);
            return out;
        }
        return units.to_vec();
    }

    // UNC share path: `\\server\share...` or `//server/share...`.
    if units.len() >= 2 && is_sep(units[0]) && is_sep(units[1]) {
        let mut cursor = 2usize;
        while cursor < units.len() && is_sep(units[cursor]) {
            cursor += 1;
        }
        let server_start = cursor;
        while cursor < units.len() && !is_sep(units[cursor]) {
            cursor += 1;
        }
        let server = &units[server_start..cursor];
        if server.is_empty() || server == [QMARK] || server == [DOT] {
            return units.to_vec();
        }
        while cursor < units.len() && is_sep(units[cursor]) {
            cursor += 1;
        }
        let share_start = cursor;
        while cursor < units.len() && !is_sep(units[cursor]) {
            cursor += 1;
        }
        let share = &units[share_start..cursor];
        if share.is_empty() {
            return units.to_vec();
        }
        let tail = if cursor < units.len() {
            &units[cursor + 1..]
        } else {
            &[]
        };
        let rest = normalize_segments_utf16(tail);
        let unc_body_len = 2usize
            .saturating_add(server.len())
            .saturating_add(1)
            .saturating_add(share.len())
            .saturating_add(if rest.is_empty() { 0 } else { 1 + rest.len() });
        if units.len() > threshold_utf16 || unc_body_len > threshold_utf16 {
            let mut out = Vec::with_capacity(EXT_UNC_PREFIX.len() + unc_body_len);
            if unc_body_len > threshold_utf16 {
                out.extend_from_slice(EXT_UNC_PREFIX);
            } else {
                out.push(BS);
                out.push(BS);
            }
            out.extend_from_slice(server);
            out.push(BS);
            out.extend_from_slice(share);
            if !rest.is_empty() {
                out.push(BS);
                out.extend_from_slice(&rest);
            }
            return out;
        }
        return units.to_vec();
    }

    units.to_vec()
}

/// Normalize a filesystem path for opening while preserving native `OsStr`
/// bytes/code units end-to-end (zero lossy UTF-8 conversions).
///
/// On Windows, absolute paths exceeding [`WINDOWS_EXTENDED_PATH_THRESHOLD_UTF16`]
/// UTF-16 code units are converted to extended-length form (`\\?\` or `\\?\UNC\`).
/// On non-Windows targets this returns an unmodified `PathBuf` clone.
pub fn normalize_open_path(path: &Path) -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        use std::ffi::OsString;
        use std::os::windows::ffi::{OsStrExt, OsStringExt};

        let wide: Vec<u16> = path.as_os_str().encode_wide().collect();
        let normalized = normalize_windows_path_utf16(&wide, WINDOWS_EXTENDED_PATH_THRESHOLD_UTF16);
        PathBuf::from(OsString::from_wide(&normalized))
    }
    #[cfg(not(target_os = "windows"))]
    {
        path.to_path_buf()
    }
}

/// Split a Windows extended/device prefix (`\\?\`, `\\.\`, `//?/`, `//./`)
/// from `raw`, returning `(is_device_dot, remainder)`.
pub(crate) fn split_windows_extended_prefix_str(raw: &str) -> Option<(bool, &str)> {
    let b = raw.as_bytes();
    if b.len() >= 4
        && matches!(b[0], b'\\' | b'/')
        && matches!(b[1], b'\\' | b'/')
        && matches!(b[2], b'?' | b'.')
        && matches!(b[3], b'\\' | b'/')
    {
        Some((b[2] == b'.', &raw[4..]))
    } else {
        None
    }
}

/// Strip Windows extended-length and device prefixes (`\\?\UNC\` / `\\.\UNC\` -> `\\`,
/// `\\?\` / `\\.\` / `//?/` / `//./` -> ``) from a formatted path string for clean
/// user-facing diagnostics.
pub fn strip_windows_extended_prefix_str(raw: &str) -> Cow<'_, str> {
    let Some((_is_dot, rest)) = split_windows_extended_prefix_str(raw) else {
        return Cow::Borrowed(raw);
    };
    let rb = rest.as_bytes();
    if rb.len() >= 4 && rb[..3].eq_ignore_ascii_case(b"UNC") && matches!(rb[3], b'\\' | b'/') {
        Cow::Owned(format!(r"\\{}", &rest[4..]))
    } else {
        Cow::Borrowed(rest)
    }
}

/// Format `path` for error messages without internal Windows `\\?\` prefixes.
pub fn display_clean_path(path: &Path) -> String {
    let raw = path.to_string_lossy();
    strip_windows_extended_prefix_str(&raw).into_owned()
}

/// Build an [`OpenOptions`] and normalized path configured with explicit Windows
/// sharing flags (`FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE`).
pub fn open_options_for_path(path: &Path) -> (PathBuf, OpenOptions) {
    let normalized = normalize_open_path(path);
    #[cfg(target_os = "windows")]
    let opts = {
        use std::os::windows::fs::OpenOptionsExt;
        let mut opts = OpenOptions::new();
        opts.share_mode(WINDOWS_FILE_SHARE_ALL);
        opts
    };
    #[cfg(not(target_os = "windows"))]
    let opts = OpenOptions::new();
    (normalized, opts)
}

/// Open `path` read-only using extended-length path normalization and explicit
/// Windows `FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE` share flags.
pub fn open_readonly_shared(path: &Path) -> io::Result<File> {
    let (normalized, mut opts) = open_options_for_path(path);
    opts.read(true).open(normalized)
}

/// Returns `true` for transient Win32 error codes caused by antivirus scanners,
/// search indexers, or overlapping file handles during atomic replace.
pub fn is_windows_transient_lock_code(code: i32) -> bool {
    matches!(
        code,
        WIN_ERROR_ACCESS_DENIED | WIN_ERROR_SHARING_VIOLATION | WIN_ERROR_LOCK_VIOLATION
    )
}

/// Returns `true` when `err` is a transient Windows access/sharing/lock violation.
pub fn is_windows_transient_lock_error(err: &io::Error) -> bool {
    #[cfg(target_os = "windows")]
    {
        err.raw_os_error()
            .is_some_and(is_windows_transient_lock_code)
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = err;
        false
    }
}

/// Bounded retry configuration for atomic temp-file replacement operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AtomicReplacePolicy {
    /// Maximum number of retries on transient lock/sharing violations.
    pub max_retries: usize,
    /// Initial sleep delay before the first retry.
    pub initial_backoff: Duration,
    /// Upper bound on delay between retries.
    pub max_backoff: Duration,
}

impl Default for AtomicReplacePolicy {
    fn default() -> Self {
        Self {
            max_retries: 8,
            initial_backoff: Duration::from_millis(5),
            max_backoff: Duration::from_millis(100),
        }
    }
}

impl AtomicReplacePolicy {
    /// Compute the bounded exponential backoff delay for zero-based `attempt`.
    pub fn backoff_for_attempt(self, attempt: usize) -> Duration {
        exp_backoff(self.initial_backoff, self.max_backoff, attempt)
    }
}

/// Retry helper for atomic file replacement, accepting injectable retryable
/// predicate and sleeper for deterministic cross-platform testing.
pub fn replace_file_with_retry_fn<F, P, S>(
    label: &str,
    policy: AtomicReplacePolicy,
    mut op: F,
    mut is_retryable: P,
    mut sleep_fn: S,
) -> io::Result<()>
where
    F: FnMut() -> io::Result<()>,
    P: FnMut(&io::Error) -> bool,
    S: FnMut(Duration),
{
    let mut attempt = 0usize;
    loop {
        match op() {
            Ok(()) => return Ok(()),
            Err(err) if is_retryable(&err) && attempt < policy.max_retries => {
                let delay = policy.backoff_for_attempt(attempt);
                if !delay.is_zero() {
                    sleep_fn(delay);
                }
                attempt = attempt.saturating_add(1);
            }
            Err(err) => {
                let attempts = attempt.saturating_add(1);
                let kind = err.kind();
                let detail = match err.raw_os_error() {
                    Some(code) => {
                        format!(
                            "{label} failed after {attempts} attempt(s) (os error {code}): {err}"
                        )
                    }
                    None => format!("{label} failed after {attempts} attempt(s): {err}"),
                };
                return Err(io::Error::new(kind, detail));
            }
        }
    }
}

/// Atomically rename `from` over `to`, normalizing extended-length Windows paths
/// and retrying transient Windows `ERROR_ACCESS_DENIED` / `ERROR_SHARING_VIOLATION`
/// / `ERROR_LOCK_VIOLATION` locks with bounded exponential backoff.
pub fn replace_file_with_retry(
    from: &Path,
    to: &Path,
    policy: AtomicReplacePolicy,
) -> io::Result<()> {
    let norm_from = normalize_open_path(from);
    let norm_to = normalize_open_path(to);
    replace_file_with_retry_fn(
        "atomic file replace",
        policy,
        || std::fs::rename(&norm_from, &norm_to),
        is_windows_transient_lock_error,
        std::thread::sleep,
    )
}

/// Atomically publish `tmp_path` to `target` only if `target` does not already exist.
///
/// Uses `hard_link` (atomic `EEXIST` without overwriting) and removes `tmp_path` on
/// success. If `hard_link` is unsupported by the filesystem, falls back to checking
/// existence before `replace_file_with_retry`.
pub fn publish_exclusive_temp_file(tmp_path: &Path, target: &Path) -> io::Result<()> {
    let norm_tmp = normalize_open_path(tmp_path);
    let norm_dst = normalize_open_path(target);
    match std::fs::hard_link(&norm_tmp, &norm_dst) {
        Ok(()) => {
            let _ = std::fs::remove_file(&norm_tmp);
            Ok(())
        }
        Err(err) if err.kind() == io::ErrorKind::AlreadyExists => Err(err),
        Err(_) => {
            if norm_dst.exists() {
                return Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    format!("File already exists: '{}'", target.display()),
                ));
            }
            replace_file_with_retry(tmp_path, target, AtomicReplacePolicy::default())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn to_u16(s: &str) -> Vec<u16> {
        s.encode_utf16().collect()
    }

    fn from_u16(u: &[u16]) -> String {
        String::from_utf16(u).unwrap()
    }

    #[test]
    fn normalizes_long_drive_paths_with_threshold_boundary() {
        let short = r"C:\data\sample.nc";
        assert_eq!(
            from_u16(&normalize_windows_path_utf16(
                &to_u16(short),
                WINDOWS_EXTENDED_PATH_THRESHOLD_UTF16
            )),
            short
        );

        let exact_240 = format!(r"C:\{}.nc", "a".repeat(234));
        assert_eq!(exact_240.encode_utf16().count(), 240);
        assert_eq!(
            from_u16(&normalize_windows_path_utf16(
                &to_u16(&exact_240),
                WINDOWS_EXTENDED_PATH_THRESHOLD_UTF16
            )),
            exact_240
        );

        let over_240 = format!(r"C:\{}.nc", "a".repeat(235));
        assert_eq!(over_240.encode_utf16().count(), 241);
        assert_eq!(
            from_u16(&normalize_windows_path_utf16(
                &to_u16(&over_240),
                WINDOWS_EXTENDED_PATH_THRESHOLD_UTF16
            )),
            format!(r"\\?\{over_240}")
        );

        let over_300 = format!(r"D:/deep/{}/nested/{}.nc", "x".repeat(150), "y".repeat(150));
        let norm = from_u16(&normalize_windows_path_utf16(
            &to_u16(&over_300),
            WINDOWS_EXTENDED_PATH_THRESHOLD_UTF16,
        ));
        assert!(norm.starts_with(r"\\?\D:\deep\"));
        assert!(!norm.contains('/'));
    }

    #[test]
    fn normalizes_unc_shares_and_preserves_already_extended_paths() {
        let short_unc = r"\\server\share\data.nc";
        assert_eq!(
            from_u16(&normalize_windows_path_utf16(
                &to_u16(short_unc),
                WINDOWS_EXTENDED_PATH_THRESHOLD_UTF16
            )),
            short_unc
        );

        let long_unc = format!(r"\\fileserver\climate\{}\file.nc", "cmip6_dir_".repeat(30));
        let norm_unc = from_u16(&normalize_windows_path_utf16(
            &to_u16(&long_unc),
            WINDOWS_EXTENDED_PATH_THRESHOLD_UTF16,
        ));
        assert_eq!(norm_unc, format!(r"\\?\UNC\{}", &long_unc[2..]));

        let long_fwd_unc = format!(r"//fileserver/climate/{}/file.nc", "dir_".repeat(70));
        let norm_fwd = from_u16(&normalize_windows_path_utf16(
            &to_u16(&long_fwd_unc),
            WINDOWS_EXTENDED_PATH_THRESHOLD_UTF16,
        ));
        assert!(norm_fwd.starts_with(r"\\?\UNC\fileserver\climate\"));
        assert!(!norm_fwd.contains('/'));

        let already_ext = format!(r"\\?\C:\{}\data.nc", "z".repeat(260));
        assert_eq!(
            from_u16(&normalize_windows_path_utf16(
                &to_u16(&already_ext),
                WINDOWS_EXTENDED_PATH_THRESHOLD_UTF16
            )),
            already_ext
        );
        let already_unc = format!(r"\\?\UNC\srv\sh\{}\data.nc", "z".repeat(260));
        assert_eq!(
            from_u16(&normalize_windows_path_utf16(
                &to_u16(&already_unc),
                WINDOWS_EXTENDED_PATH_THRESHOLD_UTF16
            )),
            already_unc
        );
    }

    #[test]
    fn clamps_traversal_and_leaves_relative_paths_untouched() {
        let rel = format!(r"relative\{}\file.nc", "r".repeat(280));
        assert_eq!(
            from_u16(&normalize_windows_path_utf16(
                &to_u16(&rel),
                WINDOWS_EXTENDED_PATH_THRESHOLD_UTF16
            )),
            rel
        );
        let drive_rel = format!(r"C:{}\file.nc", "r".repeat(280));
        assert_eq!(
            from_u16(&normalize_windows_path_utf16(
                &to_u16(&drive_rel),
                WINDOWS_EXTENDED_PATH_THRESHOLD_UTF16
            )),
            drive_rel
        );
        let server_only = format!(r"\\{}", "s".repeat(280));
        assert_eq!(
            from_u16(&normalize_windows_path_utf16(
                &to_u16(&server_only),
                WINDOWS_EXTENDED_PATH_THRESHOLD_UTF16
            )),
            server_only
        );

        let clamped_drive = format!(r"C:\..\..\alpha\.\beta\..\{}\data.nc", "g".repeat(250));
        let norm_drive = from_u16(&normalize_windows_path_utf16(
            &to_u16(&clamped_drive),
            WINDOWS_EXTENDED_PATH_THRESHOLD_UTF16,
        ));
        assert_eq!(
            norm_drive,
            format!(r"\\?\C:\alpha\{}\data.nc", "g".repeat(250))
        );

        let clamped_unc = format!(r"\\srv\sh\..\..\..\dir\{}\data.nc", "g".repeat(250));
        let norm_unc = from_u16(&normalize_windows_path_utf16(
            &to_u16(&clamped_unc),
            WINDOWS_EXTENDED_PATH_THRESHOLD_UTF16,
        ));
        assert_eq!(
            norm_unc,
            format!(r"\\?\UNC\srv\sh\dir\{}\data.nc", "g".repeat(250))
        );

        let collapsed_below = format!(r"C:\{}\..\short.nc", "a".repeat(260));
        assert!(collapsed_below.encode_utf16().count() > WINDOWS_EXTENDED_PATH_THRESHOLD_UTF16);
        assert_eq!(
            from_u16(&normalize_windows_path_utf16(
                &to_u16(&collapsed_below),
                WINDOWS_EXTENDED_PATH_THRESHOLD_UTF16,
            )),
            r"C:\short.nc"
        );
    }

    #[test]
    fn preserves_unicode_and_unpaired_utf16_surrogates() {
        let unicode = format!(r"C:\气象数据\café naïve\ocean 🌊\{}.nc", "数据_".repeat(90));
        let norm = from_u16(&normalize_windows_path_utf16(
            &to_u16(&unicode),
            WINDOWS_EXTENDED_PATH_THRESHOLD_UTF16,
        ));
        assert_eq!(norm, format!(r"\\?\{unicode}"));

        // Emoji counts as 2 UTF-16 code units, so threshold triggers on UTF-16 units not chars.
        let emoji_tail = "🌊".repeat(120); // 240 UTF-16 units, 120 chars
        let emoji_path = format!(r"C:\{emoji_tail}");
        assert_eq!(emoji_path.chars().count(), 123);
        assert_eq!(emoji_path.encode_utf16().count(), 243);
        let emoji_norm = from_u16(&normalize_windows_path_utf16(
            &to_u16(&emoji_path),
            WINDOWS_EXTENDED_PATH_THRESHOLD_UTF16,
        ));
        assert_eq!(emoji_norm, format!(r"\\?\{emoji_path}"));

        // Unpaired surrogate must roundtrip verbatim without replacement character U+FFFD.
        let mut raw = to_u16(r"C:\");
        raw.push(0xD800);
        raw.extend(std::iter::repeat_n(b'x' as u16, 250));
        let out = normalize_windows_path_utf16(&raw, WINDOWS_EXTENDED_PATH_THRESHOLD_UTF16);
        assert!(out.starts_with(EXT_PREFIX));
        assert!(out.contains(&0xD800));
        assert!(!out.contains(&0xFFFD));
    }

    #[test]
    fn strips_extended_prefix_for_display_and_detects_lock_codes() {
        assert_eq!(
            strip_windows_extended_prefix_str(r"\\?\C:\data\a.nc"),
            r"C:\data\a.nc"
        );
        assert_eq!(
            strip_windows_extended_prefix_str(r"\\.\C:\data\a.nc"),
            r"C:\data\a.nc"
        );
        assert_eq!(
            strip_windows_extended_prefix_str(r"//?/C:/data/a.nc"),
            r"C:/data/a.nc"
        );
        assert_eq!(
            strip_windows_extended_prefix_str(r"//./C:/data/a.nc"),
            r"C:/data/a.nc"
        );
        assert_eq!(
            strip_windows_extended_prefix_str(r"\\?\UNC\srv\sh\a.nc"),
            r"\\srv\sh\a.nc"
        );
        assert_eq!(
            strip_windows_extended_prefix_str(r"\\?\unc\srv\sh\a.nc"),
            r"\\srv\sh\a.nc"
        );
        assert_eq!(
            strip_windows_extended_prefix_str(r"//./UNC/srv/sh/a.nc"),
            r"\\srv/sh/a.nc"
        );
        assert_eq!(
            strip_windows_extended_prefix_str(r"C:\data\a.nc"),
            r"C:\data\a.nc"
        );
        assert!(is_windows_transient_lock_code(5));
        assert!(is_windows_transient_lock_code(32));
        assert!(is_windows_transient_lock_code(33));
        assert!(!is_windows_transient_lock_code(2));
    }

    #[test]
    fn replace_retry_recovers_and_bounds_exhaustion() {
        let attempts = AtomicUsize::new(0);
        let mut sleeps = Vec::new();
        let policy = AtomicReplacePolicy {
            max_retries: 3,
            initial_backoff: Duration::from_millis(2),
            max_backoff: Duration::from_millis(5),
        };
        replace_file_with_retry_fn(
            "replace",
            policy,
            || {
                if attempts.fetch_add(1, Ordering::SeqCst) < 2 {
                    Err(io::Error::from_raw_os_error(WIN_ERROR_SHARING_VIOLATION))
                } else {
                    Ok(())
                }
            },
            |err| {
                err.raw_os_error()
                    .is_some_and(is_windows_transient_lock_code)
            },
            |d| sleeps.push(d),
        )
        .unwrap();
        assert_eq!(attempts.load(Ordering::SeqCst), 3);
        assert_eq!(
            sleeps,
            vec![Duration::from_millis(2), Duration::from_millis(4)]
        );

        let fails = AtomicUsize::new(0);
        let err = replace_file_with_retry_fn(
            "replace",
            AtomicReplacePolicy {
                max_retries: 2,
                initial_backoff: Duration::from_millis(1),
                max_backoff: Duration::from_millis(4),
            },
            || {
                fails.fetch_add(1, Ordering::SeqCst);
                Err(io::Error::from_raw_os_error(WIN_ERROR_ACCESS_DENIED))
            },
            |err| {
                err.raw_os_error()
                    .is_some_and(is_windows_transient_lock_code)
            },
            |_| {},
        )
        .unwrap_err();
        assert_eq!(fails.load(Ordering::SeqCst), 3);
        assert!(err.to_string().contains("failed after 3 attempt(s)"));
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn replace_file_with_retry_overwrites_open_shared_reader() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("target.nc");
        let replacement = dir.path().join("replacement.nc");
        std::fs::write(&target, b"old-payload").unwrap();
        std::fs::write(&replacement, b"new-payload").unwrap();

        let reader = open_readonly_shared(&target).unwrap();
        replace_file_with_retry(&replacement, &target, AtomicReplacePolicy::default()).unwrap();
        drop(reader);

        assert_eq!(std::fs::read(&target).unwrap(), b"new-payload");
        assert!(!replacement.exists());
    }
}
