//! Filesystem classification for `SIGBUS`-safe storage selection.

use std::fs::File;
use std::path::Path;

/// Coarse classification of the filesystem backing an opened file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilesystemKind {
    /// Verified local block/memory filesystem (ext4, XFS, Btrfs, APFS, HFS+, NTFS fixed, tmpfs).
    Local,
    /// Network or clustered parallel filesystem (NFS, Lustre, GPFS, BeeGFS, CephFS, CIFS/SMB, 9P, AFS).
    Network,
    /// Userspace filesystem mounted via FUSE (sshfs, object-store FUSE, GlusterFS, macFUSE).
    Fuse,
    /// Unrecognized or unqueryable filesystem; treated conservatively as non-local.
    Unknown,
}

impl FilesystemKind {
    /// Returns `true` only when the filesystem is verified local and memory mapping
    /// avoids remote-disconnect / remote-truncation `SIGBUS` hazards.
    ///
    /// Note that local in-place truncation by another process can still trigger
    /// `SIGBUS` under `mmap`; callers must only map immutable snapshots.
    pub fn is_mmap_safe(self) -> bool {
        matches!(self, Self::Local)
    }

    /// Stable lowercase diagnostic label.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::Network => "network",
            Self::Fuse => "fuse",
            Self::Unknown => "unknown",
        }
    }
}

/// Concrete storage backend chosen after resolving an automatic policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolvedStorageKind {
    File,
    Mmap,
    BlockCache,
}

impl ResolvedStorageKind {
    /// Stable lowercase diagnostic label.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::File => "file",
            Self::Mmap => "mmap",
            Self::BlockCache => "block_cache",
        }
    }
}

/// Resolve automatic storage selection for a classified filesystem.
///
/// Network, FUSE, and unknown filesystems always select positional
/// [`ResolvedStorageKind::File`] I/O (`pread` / `seek_read`) to prevent
/// uncatchable `SIGBUS` crashes. Verified local filesystems also default to
/// positional reads under `Auto` so external in-place truncation yields a
/// deterministic error instead of a signal; callers needing memory mapping on
/// immutable local snapshots can opt in explicitly.
pub fn resolve_auto_storage_kind(fs_kind: FilesystemKind) -> ResolvedStorageKind {
    match fs_kind {
        FilesystemKind::Network | FilesystemKind::Fuse | FilesystemKind::Unknown => {
            ResolvedStorageKind::File
        }
        FilesystemKind::Local => ResolvedStorageKind::File,
    }
}

// Verified Linux `statfs.f_type` magic constants (32-bit bit patterns).
const LINUX_NFS_SUPER_MAGIC: u64 = 0x0000_6969;
const LINUX_SMB_SUPER_MAGIC: u64 = 0x0000_517B;
const LINUX_SMB2_MAGIC_NUMBER: u64 = 0xFE53_4D42;
const LINUX_CIFS_MAGIC_NUMBER: u64 = 0xFF53_4D42;
const LINUX_FUSE_SUPER_MAGIC: u64 = 0x6573_5546;
const LINUX_FUSE_CTL_SUPER_MAGIC: u64 = 0x6573_5543;
const LINUX_V9FS_MAGIC: u64 = 0x0102_1997;
const LINUX_CEPH_SUPER_MAGIC: u64 = 0x00C3_6400;
const LINUX_LUSTRE_SUPER_MAGIC: u64 = 0x0BD0_0BD0;
const LINUX_GPFS_SUPER_MAGIC: u64 = 0x4750_4653;
const LINUX_BEEGFS_SUPER_MAGIC: u64 = 0x1983_0326;
const LINUX_AFS_SUPER_MAGIC: u64 = 0x5346_414F;
const LINUX_CODA_SUPER_MAGIC: u64 = 0x7375_7245;
const LINUX_NCP_SUPER_MAGIC: u64 = 0x0000_564C;
const LINUX_OCFS2_SUPER_MAGIC: u64 = 0x7461_636F;
const LINUX_GFS2_MAGIC: u64 = 0x0116_1970;
const LINUX_ORANGEFS_SUPER_MAGIC: u64 = 0x2003_0528;

const LINUX_EXT4_SUPER_MAGIC: u64 = 0x0000_EF53;
const LINUX_XFS_SUPER_MAGIC: u64 = 0x5846_5342;
const LINUX_BTRFS_SUPER_MAGIC: u64 = 0x9123_683E;
const LINUX_TMPFS_MAGIC: u64 = 0x0102_1994;
const LINUX_RAMFS_MAGIC: u64 = 0x8584_58F6;
const LINUX_F2FS_MAGIC: u64 = 0xF2F5_2010;
const LINUX_ZFS_SUPER_MAGIC: u64 = 0x2FC1_2FC1;
const LINUX_HFSPLUS_SUPER_MAGIC: u64 = 0x0000_482B;

/// Classify a Linux `statfs.f_type` magic value.
///
/// The input is masked to 32 bits so signed 32-bit targets with high-bit magics
/// (such as `CIFS_MAGIC_NUMBER` or `SMB2_MAGIC_NUMBER`) compare identically on
/// 32-bit and 64-bit kernels.
pub fn classify_linux_fs_type(f_type: u64) -> FilesystemKind {
    match f_type & 0xFFFF_FFFF {
        LINUX_FUSE_SUPER_MAGIC | LINUX_FUSE_CTL_SUPER_MAGIC => FilesystemKind::Fuse,
        LINUX_NFS_SUPER_MAGIC
        | LINUX_SMB_SUPER_MAGIC
        | LINUX_SMB2_MAGIC_NUMBER
        | LINUX_CIFS_MAGIC_NUMBER
        | LINUX_V9FS_MAGIC
        | LINUX_CEPH_SUPER_MAGIC
        | LINUX_LUSTRE_SUPER_MAGIC
        | LINUX_GPFS_SUPER_MAGIC
        | LINUX_BEEGFS_SUPER_MAGIC
        | LINUX_AFS_SUPER_MAGIC
        | LINUX_CODA_SUPER_MAGIC
        | LINUX_NCP_SUPER_MAGIC
        | LINUX_OCFS2_SUPER_MAGIC
        | LINUX_GFS2_MAGIC
        | LINUX_ORANGEFS_SUPER_MAGIC => FilesystemKind::Network,
        LINUX_EXT4_SUPER_MAGIC
        | LINUX_XFS_SUPER_MAGIC
        | LINUX_BTRFS_SUPER_MAGIC
        | LINUX_TMPFS_MAGIC
        | LINUX_RAMFS_MAGIC
        | LINUX_F2FS_MAGIC
        | LINUX_ZFS_SUPER_MAGIC
        | LINUX_HFSPLUS_SUPER_MAGIC => FilesystemKind::Local,
        _ => FilesystemKind::Unknown,
    }
}

/// Classify a macOS `statfs.f_fstypename` filesystem name.
pub fn classify_macos_fs_name(name: &str) -> FilesystemKind {
    let lower = name.trim().to_ascii_lowercase();
    if lower.contains("fuse") || lower == "sshfs" {
        return FilesystemKind::Fuse;
    }
    match lower.as_str() {
        "nfs" | "nfs4" | "smbfs" | "cifs" | "afpfs" | "webdav" | "ftp" | "autofs" | "lustre"
        | "gpfs" | "ceph" | "beegfs" | "glusterfs" | "9p" => FilesystemKind::Network,
        "apfs" | "hfs" | "tmpfs" => FilesystemKind::Local,
        _ => FilesystemKind::Unknown,
    }
}

/// Windows `GetDriveTypeW` return values.
pub const WINDOWS_DRIVE_REMOVABLE: u32 = 2;
pub const WINDOWS_DRIVE_FIXED: u32 = 3;
pub const WINDOWS_DRIVE_REMOTE: u32 = 4;
pub const WINDOWS_DRIVE_CDROM: u32 = 5;
pub const WINDOWS_DRIVE_RAMDISK: u32 = 6;

/// Classify a Windows drive type from `GetDriveTypeW` plus UNC path detection.
pub fn classify_windows_drive_type(drive_type: u32, is_unc: bool) -> FilesystemKind {
    if is_unc || drive_type == WINDOWS_DRIVE_REMOTE {
        return FilesystemKind::Network;
    }
    match drive_type {
        WINDOWS_DRIVE_FIXED
        | WINDOWS_DRIVE_RAMDISK
        | WINDOWS_DRIVE_REMOVABLE
        | WINDOWS_DRIVE_CDROM => FilesystemKind::Local,
        _ => FilesystemKind::Unknown,
    }
}

/// Classify whether a Windows path string is a UNC network share and extract a
/// drive root (e.g. `"C:\\"`) when local.
pub fn parse_windows_path_root(path: &str) -> (Option<String>, bool) {
    let normalized = path.replace('/', "\\");
    if let Some(rest) = normalized.strip_prefix("\\\\?\\UNC\\") {
        let _ = rest;
        return (None, true);
    }
    if let Some(rest) = normalized.strip_prefix("\\\\?\\") {
        let mut chars = rest.chars();
        if let (Some(drive), Some(':')) = (chars.next(), chars.next()) {
            if drive.is_ascii_alphabetic() {
                return (Some(format!("{}:\\", drive.to_ascii_uppercase())), false);
            }
        }
        if rest
            .get(..7)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("volume{"))
        {
            if let Some(end) = rest.find("}\\") {
                return (Some(format!("\\\\?\\{}", &rest[..=end + 1])), false);
            }
        }
        return (None, false);
    }
    if normalized.starts_with("\\\\") {
        return (None, true);
    }
    let mut chars = normalized.chars();
    if let (Some(drive), Some(':')) = (chars.next(), chars.next()) {
        if drive.is_ascii_alphabetic() {
            return (Some(format!("{}:\\", drive.to_ascii_uppercase())), false);
        }
    }
    (None, false)
}

/// Detect the filesystem kind backing an already-open [`File`] handle.
///
/// On Linux and macOS this uses a single `fstatfs(fd)` call with zero path
/// traversal. On Windows it checks UNC prefixes and calls `GetDriveTypeW` on
/// the drive root. Elsewhere it returns [`FilesystemKind::Unknown`].
pub fn detect_filesystem_for_file(file: &File, path: Option<&Path>) -> FilesystemKind {
    #[cfg(target_os = "linux")]
    {
        let _ = path;
        detect_linux_fstatfs(file)
    }
    #[cfg(target_os = "macos")]
    {
        let _ = path;
        detect_macos_fstatfs(file)
    }
    #[cfg(target_os = "windows")]
    {
        let _ = file;
        path.map(detect_windows_drive)
            .unwrap_or(FilesystemKind::Unknown)
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        let _ = (file, path);
        FilesystemKind::Unknown
    }
}

#[cfg(target_os = "linux")]
fn detect_linux_fstatfs(file: &File) -> FilesystemKind {
    use std::os::fd::AsRawFd;

    let mut stat = std::mem::MaybeUninit::<libc::statfs>::zeroed();
    // SAFETY: `file` owns a live descriptor and `stat` is a writable `libc::statfs` buffer.
    let rc = unsafe { libc::fstatfs(file.as_raw_fd(), stat.as_mut_ptr()) };
    if rc != 0 {
        return FilesystemKind::Unknown;
    }
    // SAFETY: `fstatfs` returned 0, so `stat` was initialized by the kernel.
    let stat = unsafe { stat.assume_init() };
    #[expect(
        clippy::cast_sign_loss,
        reason = "Linux statfs f_type encodes filesystem magic constants as bit patterns"
    )]
    let raw_bits = stat.f_type as u64;
    classify_linux_fs_type(raw_bits)
}

#[cfg(target_os = "macos")]
fn detect_macos_fstatfs(file: &File) -> FilesystemKind {
    use std::os::fd::AsRawFd;

    let mut stat = std::mem::MaybeUninit::<libc::statfs>::zeroed();
    // SAFETY: `file` owns a live descriptor and `stat` is a writable `libc::statfs` buffer.
    let rc = unsafe { libc::fstatfs(file.as_raw_fd(), stat.as_mut_ptr()) };
    if rc != 0 {
        return FilesystemKind::Unknown;
    }
    // SAFETY: `fstatfs` returned 0, so `stat` was initialized by the kernel.
    let stat = unsafe { stat.assume_init() };
    let mut bytes = [0u8; 16];
    let mut len = 0usize;
    for &ch in stat.f_fstypename.iter().take(bytes.len()) {
        if ch == 0 {
            break;
        }
        #[expect(
            clippy::cast_sign_loss,
            reason = "macOS f_fstypename stores a NUL-terminated ASCII string in c_char"
        )]
        {
            bytes[len] = ch as u8;
        }
        len += 1;
    }
    match std::str::from_utf8(&bytes[..len]) {
        Ok(name) => classify_macos_fs_name(name),
        Err(_) => FilesystemKind::Unknown,
    }
}

#[cfg(target_os = "windows")]
fn detect_windows_drive(path: &Path) -> FilesystemKind {
    use std::os::windows::ffi::OsStrExt;

    #[link(name = "kernel32")]
    extern "system" {
        fn GetDriveTypeW(lp_root_path_name: *const u16) -> u32;
    }

    let raw = path.to_string_lossy();
    let (root_opt, is_unc) = parse_windows_path_root(&raw);
    if is_unc {
        return FilesystemKind::Network;
    }
    let Some(root) = root_opt else {
        if raw.starts_with(r"\\?\") {
            return FilesystemKind::Unknown;
        }
        // SAFETY: null requests the drive type of the current working directory's root.
        let drive_type = unsafe { GetDriveTypeW(std::ptr::null()) };
        return classify_windows_drive_type(drive_type, false);
    };
    let mut wide: Vec<u16> = std::ffi::OsStr::new(&root).encode_wide().collect();
    wide.push(0);
    // SAFETY: `wide` is NUL-terminated UTF-16.
    let drive_type = unsafe { GetDriveTypeW(wide.as_ptr()) };
    classify_windows_drive_type(drive_type, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linux_fs_classification_covers_network_fuse_local_and_unknown() {
        assert_eq!(classify_linux_fs_type(0x6969), FilesystemKind::Network);
        assert_eq!(classify_linux_fs_type(0x0BD0_0BD0), FilesystemKind::Network);
        assert_eq!(classify_linux_fs_type(0x4750_4653), FilesystemKind::Network);
        assert_eq!(classify_linux_fs_type(0x1983_0326), FilesystemKind::Network);
        assert_eq!(classify_linux_fs_type(0x00C3_6400), FilesystemKind::Network);
        assert_eq!(classify_linux_fs_type(0xFF53_4D42), FilesystemKind::Network);
        assert_eq!(
            classify_linux_fs_type(0xFFFF_FFFF_FF53_4D42),
            FilesystemKind::Network
        );
        assert_eq!(classify_linux_fs_type(0xFE53_4D42), FilesystemKind::Network);
        assert_eq!(classify_linux_fs_type(0x0102_1997), FilesystemKind::Network);
        assert_eq!(classify_linux_fs_type(0x6573_5546), FilesystemKind::Fuse);
        assert_eq!(classify_linux_fs_type(0x6573_5543), FilesystemKind::Fuse);
        assert_eq!(classify_linux_fs_type(0xEF53), FilesystemKind::Local);
        assert_eq!(classify_linux_fs_type(0x5846_5342), FilesystemKind::Local);
        assert_eq!(classify_linux_fs_type(0x9123_683E), FilesystemKind::Local);
        assert_eq!(classify_linux_fs_type(0x0102_1994), FilesystemKind::Local);
        assert_eq!(classify_linux_fs_type(0x1234_5678), FilesystemKind::Unknown);
        assert!(FilesystemKind::Local.is_mmap_safe());
        assert!(!FilesystemKind::Network.is_mmap_safe());
        assert!(!FilesystemKind::Fuse.is_mmap_safe());
        assert!(!FilesystemKind::Unknown.is_mmap_safe());
    }

    #[test]
    fn macos_fs_classification_covers_network_fuse_local_and_unknown() {
        assert_eq!(classify_macos_fs_name("nfs"), FilesystemKind::Network);
        assert_eq!(classify_macos_fs_name("smbfs"), FilesystemKind::Network);
        assert_eq!(classify_macos_fs_name("lustre"), FilesystemKind::Network);
        assert_eq!(classify_macos_fs_name("gpfs"), FilesystemKind::Network);
        assert_eq!(classify_macos_fs_name("beegfs"), FilesystemKind::Network);
        assert_eq!(classify_macos_fs_name("ceph"), FilesystemKind::Network);
        assert_eq!(classify_macos_fs_name("glusterfs"), FilesystemKind::Network);
        assert_eq!(classify_macos_fs_name("9p"), FilesystemKind::Network);
        assert_eq!(classify_macos_fs_name("macfuse"), FilesystemKind::Fuse);
        assert_eq!(classify_macos_fs_name("osxfuse"), FilesystemKind::Fuse);
        assert_eq!(classify_macos_fs_name("fuse-t"), FilesystemKind::Fuse);
        assert_eq!(classify_macos_fs_name("sshfs"), FilesystemKind::Fuse);
        assert_eq!(classify_macos_fs_name("apfs"), FilesystemKind::Local);
        assert_eq!(classify_macos_fs_name("hfs"), FilesystemKind::Local);
        assert_eq!(classify_macos_fs_name("tmpfs"), FilesystemKind::Local);
        assert_eq!(classify_macos_fs_name("mystery"), FilesystemKind::Unknown);
    }

    #[test]
    fn windows_drive_and_unc_classification_work() {
        assert_eq!(
            parse_windows_path_root(r"\\server\share\data.nc"),
            (None, true)
        );
        assert_eq!(
            parse_windows_path_root(r"\\?\UNC\server\share\data.nc"),
            (None, true)
        );
        assert_eq!(
            parse_windows_path_root(r"\\?\c:\data\a.nc"),
            (Some("C:\\".to_string()), false)
        );
        assert_eq!(
            parse_windows_path_root(r"\\?\Volume{1234-5678}\data.nc"),
            (Some(r"\\?\Volume{1234-5678}\".to_string()), false)
        );
        assert_eq!(
            parse_windows_path_root(r"\\?\volume{1234-5678}\data.nc"),
            (Some(r"\\?\volume{1234-5678}\".to_string()), false)
        );
        assert_eq!(
            parse_windows_path_root(r"\\?\Volume{1234-5678}"),
            (None, false)
        );
        assert_eq!(
            parse_windows_path_root(r"d:/data/a.nc"),
            (Some("D:\\".to_string()), false)
        );
        assert_eq!(
            classify_windows_drive_type(WINDOWS_DRIVE_FIXED, true),
            FilesystemKind::Network
        );
        assert_eq!(
            classify_windows_drive_type(WINDOWS_DRIVE_REMOTE, false),
            FilesystemKind::Network
        );
        assert_eq!(
            classify_windows_drive_type(WINDOWS_DRIVE_FIXED, false),
            FilesystemKind::Local
        );
        assert_eq!(
            classify_windows_drive_type(WINDOWS_DRIVE_RAMDISK, false),
            FilesystemKind::Local
        );
        assert_eq!(
            classify_windows_drive_type(0, false),
            FilesystemKind::Unknown
        );
    }

    #[test]
    fn auto_storage_defaults_to_positional_file_io() {
        for kind in [
            FilesystemKind::Local,
            FilesystemKind::Network,
            FilesystemKind::Fuse,
            FilesystemKind::Unknown,
        ] {
            assert_eq!(resolve_auto_storage_kind(kind), ResolvedStorageKind::File);
        }
    }
}
