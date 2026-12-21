//! File snapshot metadata for detecting external in-place modification or truncation.

use std::fs::File;
use std::io;
use std::path::Path;
#[cfg(any(test, not(unix)))]
use std::time::UNIX_EPOCH;

use crate::registry::FileId;
use crate::{GuardError, Result};

/// Snapshot of a file's identity, size, and modification timestamp recorded at open.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileSnapshot {
    pub dev: u64,
    pub ino: u64,
    pub size: u64,
    pub mtime_secs: i64,
    pub mtime_nanos: u32,
}

/// Identity, snapshot, and byte size captured from a single metadata call on an open handle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpenMetadata {
    pub file_id: FileId,
    pub snapshot: FileSnapshot,
    pub size: u64,
}

/// Platform-specific raw metadata bits captured alongside [`OpenMetadata`] from
/// the same `fstat` / `GetFileInformationByHandle` call (zero extra syscalls).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct StorageProbeMeta {
    #[cfg(target_os = "linux")]
    pub(crate) blocks: u64,
    #[cfg(target_os = "macos")]
    pub(crate) bsd_flags: u32,
    #[cfg(target_os = "windows")]
    pub(crate) file_attributes: u32,
    #[cfg(target_os = "windows")]
    pub(crate) volume_serial_number: u32,
}

impl FileSnapshot {
    /// Capture a snapshot from an already-open [`File`] using a single metadata call.
    pub fn from_file(file: &File) -> io::Result<Self> {
        Ok(read_open_metadata(file, None)?.snapshot)
    }

    /// Compare `self` (recorded at open) against `current` and report any drift.
    pub fn verify_against(&self, current: &FileSnapshot, path: &str) -> Result<()> {
        if self.dev != current.dev || self.ino != current.ino {
            return Err(GuardError::FileModifiedExternally {
                path: path.to_string(),
                reason: format!(
                    "file identity changed (dev:ino {}:{} -> {}:{})",
                    self.dev, self.ino, current.dev, current.ino
                ),
            });
        }
        if self.size != current.size {
            return Err(GuardError::FileModifiedExternally {
                path: path.to_string(),
                reason: format!(
                    "file size changed ({} -> {} bytes)",
                    self.size, current.size
                ),
            });
        }
        if self.mtime_secs != current.mtime_secs || self.mtime_nanos != current.mtime_nanos {
            return Err(GuardError::FileModifiedExternally {
                path: path.to_string(),
                reason: format!(
                    "file modification time changed ({}.{:09} -> {}.{:09})",
                    self.mtime_secs, self.mtime_nanos, current.mtime_secs, current.mtime_nanos
                ),
            });
        }
        Ok(())
    }
}

/// Capture [`OpenMetadata`] from an open [`File`] using a single `fstat` /
/// `GetFileInformationByHandle` call whenever supported by the OS.
pub fn read_open_metadata(file: &File, fallback_path: Option<&Path>) -> io::Result<OpenMetadata> {
    Ok(read_open_metadata_with_probe(file, fallback_path)?.0)
}

/// Capture [`OpenMetadata`] plus raw OS storage-medium flags from one metadata call.
pub(crate) fn read_open_metadata_with_probe(
    file: &File,
    fallback_path: Option<&Path>,
) -> io::Result<(OpenMetadata, StorageProbeMeta)> {
    #[cfg(unix)]
    {
        let _ = fallback_path;
        unix_open_metadata(file)
    }
    #[cfg(target_os = "windows")]
    {
        windows_open_metadata(file, fallback_path)
    }
    #[cfg(not(any(unix, target_os = "windows")))]
    {
        Ok((
            generic_open_metadata(file, fallback_path)?,
            StorageProbeMeta::default(),
        ))
    }
}

/// Re-query `file`'s current metadata and verify it still matches `expected`.
pub fn check_snapshot(file: &File, expected: &FileSnapshot, path: &str) -> Result<()> {
    let current = FileSnapshot::from_file(file)?;
    expected.verify_against(&current, path)
}

#[cfg(unix)]
fn unix_open_metadata(file: &File) -> io::Result<(OpenMetadata, StorageProbeMeta)> {
    use std::os::unix::fs::MetadataExt;

    let meta = file.metadata()?;
    let dev = meta.dev();
    let ino = meta.ino();
    let size = meta.len();
    let mtime_secs = meta.mtime();
    let mtime_nanos = u32::try_from(meta.mtime_nsec().clamp(0, 999_999_999)).unwrap_or(0);
    #[cfg(target_os = "linux")]
    let probe = StorageProbeMeta {
        blocks: meta.blocks(),
    };
    #[cfg(target_os = "macos")]
    let probe = {
        use std::os::macos::fs::MetadataExt as MacosMetadataExt;
        StorageProbeMeta {
            bsd_flags: meta.st_flags(),
        }
    };
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    let probe = StorageProbeMeta::default();
    Ok((
        OpenMetadata {
            file_id: FileId::DeviceInode { dev, ino },
            snapshot: FileSnapshot {
                dev,
                ino,
                size,
                mtime_secs,
                mtime_nanos,
            },
            size,
        },
        probe,
    ))
}

#[cfg(target_os = "windows")]
#[repr(C)]
#[derive(Default)]
pub(crate) struct WindowsByHandleFileInfo {
    pub(crate) file_attributes: u32,
    creation_time: WindowsFileTime,
    last_access_time: WindowsFileTime,
    last_write_time: WindowsFileTime,
    pub(crate) volume_serial_number: u32,
    file_size_high: u32,
    file_size_low: u32,
    number_of_links: u32,
    file_index_high: u32,
    file_index_low: u32,
}

#[cfg(target_os = "windows")]
#[repr(C)]
#[derive(Default)]
struct WindowsFileTime {
    low: u32,
    high: u32,
}

#[cfg(target_os = "windows")]
pub(crate) fn windows_file_info_by_handle(file: &File) -> Option<WindowsByHandleFileInfo> {
    use core::ffi::c_void;
    use std::os::windows::io::AsRawHandle;

    #[link(name = "kernel32")]
    extern "system" {
        fn GetFileInformationByHandle(
            h_file: *mut c_void,
            lp_file_information: *mut WindowsByHandleFileInfo,
        ) -> i32;
    }

    let mut info = WindowsByHandleFileInfo::default();
    // SAFETY: `file` is open and `info` is a valid writable `BY_HANDLE_FILE_INFORMATION`.
    let ok =
        unsafe { GetFileInformationByHandle(file.as_raw_handle().cast::<c_void>(), &mut info) };
    (ok != 0).then_some(info)
}

#[cfg(target_os = "windows")]
fn windows_open_metadata(
    file: &File,
    fallback_path: Option<&Path>,
) -> io::Result<(OpenMetadata, StorageProbeMeta)> {
    const WINDOWS_EPOCH_OFFSET_100NS: i128 = 116_444_736_000_000_000;
    let Some(info) = windows_file_info_by_handle(file) else {
        return Ok((
            generic_open_metadata(file, fallback_path)?,
            StorageProbeMeta::default(),
        ));
    };
    let dev = u64::from(info.volume_serial_number);
    let ino = (u64::from(info.file_index_high) << 32) | u64::from(info.file_index_low);
    let size = (u64::from(info.file_size_high) << 32) | u64::from(info.file_size_low);
    let ticks = (u64::from(info.last_write_time.high) << 32) | u64::from(info.last_write_time.low);
    let unix_100ns = i128::from(ticks) - WINDOWS_EPOCH_OFFSET_100NS;
    let mtime_secs = i64::try_from(unix_100ns.div_euclid(10_000_000)).unwrap_or(0);
    let rem_100ns = unix_100ns.rem_euclid(10_000_000);
    let mtime_nanos = u32::try_from(rem_100ns.saturating_mul(100)).unwrap_or(0);
    let file_id = if dev != 0 || ino != 0 {
        FileId::DeviceInode { dev, ino }
    } else {
        fallback_file_id(fallback_path)
    };
    let probe = StorageProbeMeta {
        file_attributes: info.file_attributes,
        volume_serial_number: info.volume_serial_number,
    };
    Ok((
        OpenMetadata {
            file_id,
            snapshot: FileSnapshot {
                dev,
                ino,
                size,
                mtime_secs,
                mtime_nanos,
            },
            size,
        },
        probe,
    ))
}

#[cfg(any(test, not(unix)))]
fn unix_secs_nanos(ts: std::time::SystemTime) -> (i64, u32) {
    match ts.duration_since(UNIX_EPOCH) {
        Ok(d) => (
            i64::try_from(d.as_secs()).unwrap_or(i64::MAX),
            d.subsec_nanos(),
        ),
        Err(e) => {
            let d = e.duration();
            let secs = i64::try_from(d.as_secs()).unwrap_or(i64::MAX);
            let subsec = d.subsec_nanos();
            if subsec == 0 {
                (secs.saturating_neg(), 0)
            } else {
                (
                    secs.saturating_neg().saturating_sub(1),
                    1_000_000_000 - subsec,
                )
            }
        }
    }
}

#[cfg(any(target_os = "windows", not(any(unix, target_os = "windows"))))]
fn generic_open_metadata(file: &File, fallback_path: Option<&Path>) -> io::Result<OpenMetadata> {
    let meta = file.metadata()?;
    let size = meta.len();
    let (mtime_secs, mtime_nanos) = meta.modified().ok().map(unix_secs_nanos).unwrap_or((0, 0));
    Ok(OpenMetadata {
        file_id: fallback_file_id(fallback_path),
        snapshot: FileSnapshot {
            dev: 0,
            ino: 0,
            size,
            mtime_secs,
            mtime_nanos,
        },
        size,
    })
}

#[cfg(any(target_os = "windows", not(any(unix, target_os = "windows"))))]
fn fallback_file_id(fallback_path: Option<&Path>) -> FileId {
    let normalized = fallback_path
        .map(|p| {
            p.canonicalize()
                .unwrap_or_else(|_| p.to_path_buf())
                .to_string_lossy()
                .to_ascii_lowercase()
        })
        .unwrap_or_default();
    FileId::Path(normalized)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_detects_identity_size_and_mtime_drift() {
        let base = FileSnapshot {
            dev: 1,
            ino: 42,
            size: 1024,
            mtime_secs: 1_700_000_000,
            mtime_nanos: 500,
        };
        assert!(base.verify_against(&base, "sample.nc").is_ok());

        let replaced = FileSnapshot { ino: 99, ..base };
        assert!(matches!(
            base.verify_against(&replaced, "sample.nc"),
            Err(GuardError::FileModifiedExternally { .. })
        ));

        let truncated = FileSnapshot { size: 512, ..base };
        assert!(matches!(
            base.verify_against(&truncated, "sample.nc"),
            Err(GuardError::FileModifiedExternally { .. })
        ));

        let touched = FileSnapshot {
            mtime_nanos: 999,
            ..base
        };
        assert!(matches!(
            base.verify_against(&touched, "sample.nc"),
            Err(GuardError::FileModifiedExternally { .. })
        ));
    }

    #[test]
    fn open_metadata_matches_file_len() {
        let tmp = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(tmp.path(), b"abcdef1234").unwrap();
        let file = File::open(tmp.path()).unwrap();
        let meta = read_open_metadata(&file, Some(tmp.path())).unwrap();
        assert_eq!(meta.size, 10);
        assert_eq!(meta.snapshot.size, 10);
        assert!(check_snapshot(&file, &meta.snapshot, "tmp").is_ok());
    }

    #[test]
    fn epoch_conversion_handles_pre_epoch_fractional_timestamps() {
        use std::time::Duration;

        assert_eq!(
            unix_secs_nanos(UNIX_EPOCH + Duration::new(1, 250_000_000)),
            (1, 250_000_000)
        );
        assert_eq!(
            unix_secs_nanos(UNIX_EPOCH - Duration::from_secs(1)),
            (-1, 0)
        );
        assert_eq!(
            unix_secs_nanos(UNIX_EPOCH - Duration::from_millis(250)),
            (-1, 750_000_000)
        );
        assert_eq!(
            unix_secs_nanos(UNIX_EPOCH - Duration::new(1, 250_000_000)),
            (-2, 750_000_000)
        );
    }
}
