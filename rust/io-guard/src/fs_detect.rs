//! Filesystem classification for `SIGBUS`-safe storage selection.

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use crate::snapshot::StorageProbeMeta;
use crate::{GuardError, Result};

/// Maximum `slaves/` recursion depth when traversing Linux stacked block devices
/// (LVM, device-mapper, MD RAID).
pub const MAX_SYSFS_SLAVE_DEPTH: usize = 8;

/// macOS `st_flags` bit indicating a dataless/offline cloud or HSM stub file.
pub const MACOS_SF_DATALESS: u32 = 0x4000_0000;

/// Windows file attribute indicating data has been moved to offline storage.
pub const WINDOWS_FILE_ATTRIBUTE_OFFLINE: u32 = 0x0000_1000;
/// Windows file attribute indicating data is recalled on file open.
pub const WINDOWS_FILE_ATTRIBUTE_RECALL_ON_OPEN: u32 = 0x0004_0000;
/// Windows file attribute indicating data is recalled on data access.
pub const WINDOWS_FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS: u32 = 0x0040_0000;

/// Physical or archival storage medium class backing an opened file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StorageMedium {
    /// Non-rotational solid-state media (NVMe, SSD).
    SolidState,
    /// Rotational magnetic media (HDD) or stacked device with a rotational slave.
    Rotational,
    /// Tape/LTFS mount or offline HSM/dataless stub file.
    TapeOrOffline,
    /// Unrecognized, virtual, opaque network, or unqueryable backing storage.
    Unknown,
}

impl StorageMedium {
    /// Stable lowercase diagnostic label.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SolidState => "solid_state",
            Self::Rotational => "rotational",
            Self::TapeOrOffline => "tape_or_offline",
            Self::Unknown => "unknown",
        }
    }

    /// Map medium classification back to the legacy rotational-device hint.
    #[inline]
    pub fn is_rotational(self) -> Option<bool> {
        match self {
            Self::Rotational => Some(true),
            Self::SolidState => Some(false),
            Self::TapeOrOffline | Self::Unknown => None,
        }
    }
}

/// Policy governing opens and reads when [`StorageMedium::TapeOrOffline`] is detected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OfflineStoragePolicy {
    /// Serialize opens and reads with sequential cache advice (default).
    #[default]
    Sequential,
    /// Same as [`Self::Sequential`], additionally emitting a diagnostic warning.
    WarnSequential,
    /// Reject the file before reading metadata or payload to avoid blocking recalls.
    FailFast,
}

impl OfflineStoragePolicy {
    /// Stable lowercase diagnostic label.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Sequential => "sequential",
            Self::WarnSequential => "warn_sequential",
            Self::FailFast => "fail_fast",
        }
    }

    /// Parse a policy name (`"sequential"`, `"warn_sequential"`, or `"fail_fast"`).
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "sequential" => Ok(Self::Sequential),
            "warn_sequential" => Ok(Self::WarnSequential),
            "fail_fast" => Ok(Self::FailFast),
            other => Err(GuardError::InvalidPolicy(format!(
                "unsupported offline_storage_policy '{other}'; expected 'sequential', 'warn_sequential', or 'fail_fast'"
            ))),
        }
    }
}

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

#[cfg(any(target_os = "linux", target_os = "macos", target_os = "windows"))]
struct DeviceCache<K: Eq + std::hash::Hash + 'static, V: Copy + 'static> {
    inner: std::sync::OnceLock<std::sync::Mutex<HashMap<K, V>>>,
}

#[cfg(any(target_os = "linux", target_os = "macos", target_os = "windows"))]
impl<K: Eq + std::hash::Hash + 'static, V: Copy + 'static> DeviceCache<K, V> {
    const fn new() -> Self {
        Self {
            inner: std::sync::OnceLock::new(),
        }
    }

    fn get(&self, key: &K) -> Option<V> {
        self.inner
            .get_or_init(|| std::sync::Mutex::new(HashMap::new()))
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(key)
            .copied()
    }

    fn get_or_insert_with(&self, key: K, probe: impl FnOnce() -> V) -> V {
        if let Some(cached) = self.get(&key) {
            return cached;
        }
        let detected = probe();
        self.inner
            .get_or_init(|| std::sync::Mutex::new(HashMap::new()))
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, detected);
        detected
    }
}

/// Classify whether a Windows path string is a UNC network share and extract a
/// drive root (e.g. `"C:\\"`) when local.
pub fn parse_windows_path_root(path: &str) -> (Option<String>, bool) {
    let normalized = path.replace('/', "\\");
    if let Some((is_dot, rest)) = crate::path::split_windows_extended_prefix_str(&normalized) {
        if rest
            .get(..4)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("UNC\\"))
        {
            return (None, true);
        }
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
                let prefix = if is_dot { r"\\.\" } else { r"\\?\" };
                return (Some(format!("{prefix}{}", &rest[..=end + 1])), false);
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

/// Parse a Linux sysfs `queue/rotational` value (`"0"` = non-rotational, `"1"` = rotational).
pub fn parse_sysfs_rotational(raw: &str) -> Option<bool> {
    match raw.trim() {
        "0" => Some(false),
        "1" => Some(true),
        _ => None,
    }
}

/// Candidate `queue/rotational` paths for a canonical `/sys/dev/block/<maj>:<min>`
/// target, checking both the device itself and its parent (for partitions).
pub fn sysfs_rotational_candidates(resolved_sysfs_path: &Path) -> [Option<PathBuf>; 2] {
    [
        Some(resolved_sysfs_path.join("queue").join("rotational")),
        resolved_sysfs_path
            .parent()
            .map(|parent| parent.join("queue").join("rotational")),
    ]
}

/// Check whether a Linux file looks like an HSM/tape offline stub.
///
/// Restricted strictly to non-local (`Network` / `Fuse`) mounts so ordinary local
/// sparse files on ext4/XFS/Btrfs/tmpfs never trigger false positives.
#[inline]
pub fn is_linux_offline_stub(fs_kind: FilesystemKind, size: u64, blocks: u64) -> bool {
    matches!(fs_kind, FilesystemKind::Network | FilesystemKind::Fuse) && size > 0 && blocks == 0
}

/// Return `true` for explicit Linux tape/LTFS filesystem type hints.
pub fn is_linux_tape_fs_type(fstype: &str) -> bool {
    let lower = fstype.trim().to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "ltfs" | "fuse.ltfs" | "tape" | "fuse.tape" | "hpss" | "fuse.hpss" | "dmf" | "fuse.dmf"
    ) || lower.starts_with("fuse.ltfs.")
        || lower.starts_with("fuse.tape.")
}

/// Parse `/proc/self/mountinfo` to determine whether `major:minor` is mounted
/// with an explicit tape/LTFS filesystem type.
pub fn linux_mountinfo_is_tape(mountinfo: &str, major: u32, minor: u32) -> bool {
    let target = format!("{major}:{minor}");
    for line in mountinfo.lines() {
        let Some((left, right)) = line.split_once(" - ") else {
            continue;
        };
        if left.split_whitespace().nth(2) != Some(target.as_str()) {
            continue;
        }
        if let Some(fstype) = right.split_whitespace().next() {
            if is_linux_tape_fs_type(fstype) {
                return true;
            }
        }
    }
    false
}

/// Return `true` when macOS `st_flags` carries `SF_DATALESS`.
#[inline]
pub fn is_macos_dataless_flags(st_flags: u32) -> bool {
    (st_flags & MACOS_SF_DATALESS) != 0
}

/// Extract a BSD disk name (e.g. `"disk3s1s1"`) from macOS `statfs.f_mntfromname`.
pub fn parse_macos_bsd_disk_name(mntfromname: &str) -> Option<&str> {
    let trimmed = mntfromname.trim();
    let rest = trimmed
        .strip_prefix("/dev/rdisk")
        .map(|s| ("disk", s))
        .or_else(|| trimmed.strip_prefix("/dev/disk").map(|s| ("disk", s)))?;
    let suffix = rest.1;
    let first = suffix.as_bytes().first()?;
    if !first.is_ascii_digit() || !suffix.bytes().all(|b| b.is_ascii_alphanumeric()) {
        return None;
    }
    let start = trimmed.len() - (rest.0.len() + suffix.len());
    trimmed.get(start..)
}

/// Classify macOS IOKit `kIOPropertyMediumTypeKey` string values.
pub fn parse_macos_medium_type(raw: &str) -> StorageMedium {
    let norm = raw.trim().to_ascii_lowercase();
    if norm == "solid state" {
        StorageMedium::SolidState
    } else if norm == "rotational" {
        StorageMedium::Rotational
    } else {
        StorageMedium::Unknown
    }
}

/// Return `true` when Windows file attributes mark an offline or recall-on-access stub.
#[inline]
pub fn is_windows_offline_attributes(file_attributes: u32) -> bool {
    const OFFLINE_MASK: u32 = WINDOWS_FILE_ATTRIBUTE_OFFLINE
        | WINDOWS_FILE_ATTRIBUTE_RECALL_ON_OPEN
        | WINDOWS_FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS;
    (file_attributes & OFFLINE_MASK) != 0
}

/// Convert a normalized Windows volume root (`"C:\\"`, `"\\\\?\\Volume{...}\\"`,
/// or `"\\\\.\\Volume{...}\\"`) into a device path accepted by `CreateFileW` for
/// `IOCTL_STORAGE_QUERY_PROPERTY`.
pub fn windows_volume_device_path(root: &str) -> Option<String> {
    let trimmed = root.trim();
    let bytes = trimmed.as_bytes();
    if bytes.len() == 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && matches!(bytes[2], b'\\' | b'/')
    {
        let drive = char::from(bytes[0].to_ascii_uppercase());
        return Some(format!(r"\\.\{drive}:"));
    }
    let norm = trimmed.replace('/', "\\");
    if norm.get(..11).is_some_and(|p| {
        p.eq_ignore_ascii_case(r"\\?\volume{") || p.eq_ignore_ascii_case(r"\\.\volume{")
    }) && norm.ends_with("}\\")
    {
        return Some(norm.trim_end_matches('\\').to_string());
    }
    None
}

/// Map Windows `DEVICE_SEEK_PENALTY_DESCRIPTOR.IncursSeekPenalty` to [`StorageMedium`].
#[inline]
pub fn parse_windows_seek_penalty(incurs_seek_penalty: u8) -> StorageMedium {
    if incurs_seek_penalty != 0 {
        StorageMedium::Rotational
    } else {
        StorageMedium::SolidState
    }
}

/// Parse a Windows `VOLUME_DISK_EXTENTS` output buffer into its backing
/// `DISK_EXTENT.DiskNumber` entries.
///
/// Validates the 8-byte `VOLUME_DISK_EXTENTS` header (`NumberOfDiskExtents` at
/// byte offset 0 plus 4 bytes of `LARGE_INTEGER` alignment padding) and each
/// 24-byte `DISK_EXTENT` record without relying on target-specific C struct
/// alignment, returning `None` if `buf` is truncated or `NumberOfDiskExtents`
/// overflows the buffer bounds.
pub fn parse_windows_volume_disk_extents(buf: &[u8]) -> Option<Vec<u32>> {
    const HEADER_SIZE: usize = 8;
    const DISK_EXTENT_SIZE: usize = 24;

    if buf.len() < HEADER_SIZE {
        return None;
    }
    let count_bytes: [u8; 4] = buf.get(..4)?.try_into().ok()?;
    let count = usize::try_from(u32::from_le_bytes(count_bytes)).ok()?;
    let extents_bytes = count.checked_mul(DISK_EXTENT_SIZE)?;
    let required_len = HEADER_SIZE.checked_add(extents_bytes)?;
    let extent_slice = buf.get(HEADER_SIZE..required_len)?;

    let mut disk_numbers = Vec::with_capacity(count);
    for chunk in extent_slice.as_chunks::<DISK_EXTENT_SIZE>().0 {
        let disk_bytes: [u8; 4] = chunk.get(..4)?.try_into().ok()?;
        disk_numbers.push(u32::from_le_bytes(disk_bytes));
    }
    Some(disk_numbers)
}

/// Conservatively aggregate per-extent [`StorageMedium`] results for a
/// multi-extent Windows volume.
///
/// Returns [`StorageMedium::Rotational`] if any extent incurs seek penalty,
/// [`StorageMedium::SolidState`] when `media` is non-empty and all extents are
/// solid-state, and [`StorageMedium::Unknown`] when `media` is empty or any
/// extent failed or reported unknown/offline without a rotational extent.
pub fn aggregate_windows_extent_media(media: &[StorageMedium]) -> StorageMedium {
    if media.is_empty() {
        return StorageMedium::Unknown;
    }
    let mut all_solid_state = true;
    for &medium in media {
        match medium {
            StorageMedium::Rotational => return StorageMedium::Rotational,
            StorageMedium::SolidState => {}
            StorageMedium::TapeOrOffline | StorageMedium::Unknown => {
                all_solid_state = false;
            }
        }
    }
    if all_solid_state {
        StorageMedium::SolidState
    } else {
        StorageMedium::Unknown
    }
}

fn read_sysfs_direct_medium(dev_dir: &Path) -> StorageMedium {
    for candidate in sysfs_rotational_candidates(dev_dir).into_iter().flatten() {
        if let Ok(raw) = std::fs::read_to_string(candidate) {
            if let Some(flag) = parse_sysfs_rotational(&raw) {
                return if flag {
                    StorageMedium::Rotational
                } else {
                    StorageMedium::SolidState
                };
            }
        }
    }
    StorageMedium::Unknown
}

fn probe_sysfs_medium_rec(
    dev_dir: &Path,
    depth: usize,
    max_depth: usize,
    memo: &mut HashMap<PathBuf, Option<StorageMedium>>,
) -> Option<StorageMedium> {
    let canon = std::fs::canonicalize(dev_dir).unwrap_or_else(|_| dev_dir.to_path_buf());
    if let Some(&state) = memo.get(&canon) {
        return state;
    }
    // Insert `None` while active on the call stack to break cycles; overwrite
    // with `Some(medium)` on completion so diamond DAG edges reuse the result.
    memo.insert(canon.clone(), None);

    let slaves_dir = canon.join("slaves");
    if let Ok(entries) = std::fs::read_dir(&slaves_dir) {
        let mut saw_any_entry = false;
        let mut saw_resolved = false;
        let mut all_solid_state = true;
        for entry in entries.flatten() {
            saw_any_entry = true;
            if depth >= max_depth {
                memo.remove(&canon);
                return Some(StorageMedium::Unknown);
            }
            let slave_path = entry.path();
            match probe_sysfs_medium_rec(&slave_path, depth + 1, max_depth, memo) {
                Some(StorageMedium::Rotational) => {
                    memo.insert(canon, Some(StorageMedium::Rotational));
                    return Some(StorageMedium::Rotational);
                }
                Some(StorageMedium::SolidState) => saw_resolved = true,
                Some(StorageMedium::TapeOrOffline | StorageMedium::Unknown) => {
                    saw_resolved = true;
                    all_solid_state = false;
                }
                None => {}
            }
        }
        if saw_any_entry && saw_resolved {
            let resolved = if all_solid_state {
                StorageMedium::SolidState
            } else {
                StorageMedium::Unknown
            };
            memo.insert(canon, Some(resolved));
            return Some(resolved);
        }
    }

    let direct = read_sysfs_direct_medium(&canon);
    memo.insert(canon, Some(direct));
    Some(direct)
}

/// Probe a Linux sysfs block-device directory, recursively traversing `slaves/`
/// with cycle protection and a bounded depth cap.
///
/// When `slaves/` contains resolved entries: any rotational slave yields
/// [`StorageMedium::Rotational`], all solid-state slaves yield
/// [`StorageMedium::SolidState`], and any other combination yields
/// [`StorageMedium::Unknown`]. Devices with no slaves fall back to their own
/// (or parent partition's) `queue/rotational` attribute.
pub fn probe_sysfs_medium_at(dev_dir: &Path, max_depth: usize) -> StorageMedium {
    let mut memo = HashMap::new();
    probe_sysfs_medium_rec(dev_dir, 0, max_depth, &mut memo).unwrap_or(StorageMedium::Unknown)
}

/// Recommend a decoupled I/O concurrency ceiling from classified storage medium
/// and filesystem hints.
///
/// Returns `None` for [`StorageMedium::SolidState`] so SSD/NVMe drives stay on
/// the zero-overhead coupled fast path, and `None` when the capped concurrency
/// would not be strictly below `compute_threads`.
pub fn recommend_io_concurrency_for_medium(
    fs_kind: FilesystemKind,
    medium: StorageMedium,
    compute_threads: usize,
    rotational_cap: usize,
    tape_cap: usize,
    network_cap: Option<usize>,
) -> Option<usize> {
    let threads = compute_threads.max(1);
    match medium {
        StorageMedium::SolidState => None,
        StorageMedium::Rotational => {
            let cap = rotational_cap.max(1);
            (cap < threads).then_some(cap)
        }
        StorageMedium::TapeOrOffline => {
            let cap = tape_cap.max(1);
            (cap < threads).then_some(cap)
        }
        StorageMedium::Unknown => {
            if matches!(fs_kind, FilesystemKind::Network | FilesystemKind::Fuse) {
                network_cap.map(|c| c.max(1)).filter(|&cap| cap < threads)
            } else {
                None
            }
        }
    }
}

/// Recommend a decoupled I/O concurrency ceiling from portable OS storage hints.
///
/// Returns `None` when the existing coupled fast path should be preserved (e.g.
/// NVMe/SSD, local memory FS, parallel cluster FS with `network_cap = None`, or
/// when `rotational_cap >= compute_threads`).
pub fn recommend_io_concurrency(
    fs_kind: FilesystemKind,
    is_rotational: Option<bool>,
    compute_threads: usize,
    rotational_cap: usize,
    network_cap: Option<usize>,
) -> Option<usize> {
    let medium = match is_rotational {
        Some(true) => StorageMedium::Rotational,
        Some(false) => StorageMedium::SolidState,
        None => StorageMedium::Unknown,
    };
    recommend_io_concurrency_for_medium(
        fs_kind,
        medium,
        compute_threads,
        rotational_cap,
        1,
        network_cap,
    )
}

/// Query whether `file`'s backing block device reports rotational media.
///
/// Returns `Some(true)` for rotational HDDs, `Some(false)` for SSD/NVMe, and
/// `None` for tape/offline stubs, network/virtual mounts, or unknown media.
pub fn detect_device_is_rotational(file: &File) -> Option<bool> {
    detect_storage_medium(file, None).is_rotational()
}

/// Cached variant of [`detect_device_is_rotational`] reusing an already-fetched
/// `st_dev` (or Windows volume serial number).
pub fn detect_device_is_rotational_for_dev(dev: u64) -> Option<bool> {
    detect_storage_medium_for_dev(dev).is_rotational()
}

/// Return the cached (or on Linux, sysfs-probed) block-device [`StorageMedium`]
/// for a device ID without inspecting per-file offline stub attributes.
pub fn detect_storage_medium_for_dev(dev: u64) -> StorageMedium {
    #[cfg(target_os = "linux")]
    {
        cached_linux_dev_medium(dev)
    }
    #[cfg(target_os = "macos")]
    {
        MACOS_DEV_CACHE.get(&dev).unwrap_or(StorageMedium::Unknown)
    }
    #[cfg(target_os = "windows")]
    {
        u32::try_from(dev)
            .ok()
            .filter(|&serial| serial != 0)
            .and_then(|serial| WINDOWS_VOL_CACHE.get(&serial))
            .unwrap_or(StorageMedium::Unknown)
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        let _ = dev;
        StorageMedium::Unknown
    }
}

/// Dynamically classify the [`StorageMedium`] backing an opened [`File`].
///
/// Per-file offline/dataless stub flags are evaluated on every call and are
/// never cached across different files on the same mount.
pub fn detect_storage_medium(file: &File, path: Option<&Path>) -> StorageMedium {
    let Ok((meta, probe)) = crate::snapshot::read_open_metadata_with_probe(file, path) else {
        return StorageMedium::Unknown;
    };
    detect_filesystem_and_medium(file, path, meta.snapshot.dev, meta.size, &probe).1
}

/// Classify both [`FilesystemKind`] and [`StorageMedium`] for an already-open
/// file, reusing open-time `fstat` / `GetFileInformationByHandle` metadata to
/// avoid redundant syscalls.
pub(crate) fn detect_filesystem_and_medium(
    file: &File,
    path: Option<&Path>,
    dev: u64,
    size: u64,
    probe: &StorageProbeMeta,
) -> (FilesystemKind, StorageMedium) {
    #[cfg(target_os = "linux")]
    {
        let _ = path;
        let fs_kind = detect_linux_fstatfs(file);
        let medium = detect_linux_storage_medium(fs_kind, dev, size, probe.blocks);
        (fs_kind, medium)
    }
    #[cfg(target_os = "macos")]
    {
        let _ = (path, size);
        detect_macos_fs_and_medium(file, dev, probe.bsd_flags)
    }
    #[cfg(target_os = "windows")]
    {
        let _ = (dev, size);
        let fs_kind = detect_windows_drive_for_file(file, path);
        let medium = detect_windows_storage_medium(
            file,
            path,
            fs_kind,
            probe.file_attributes,
            probe.volume_serial_number,
        );
        (fs_kind, medium)
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        let _ = (file, path, dev, size, probe);
        (FilesystemKind::Unknown, StorageMedium::Unknown)
    }
}

/// Public helper for callers that already fetched Linux `st_blocks` from `file.metadata()`.
#[cfg(target_os = "linux")]
pub fn detect_storage_for_open_file_linux(
    file: &File,
    dev: u64,
    size: u64,
    blocks: u64,
) -> (FilesystemKind, StorageMedium) {
    let fs_kind = detect_linux_fstatfs(file);
    let medium = detect_linux_storage_medium(fs_kind, dev, size, blocks);
    (fs_kind, medium)
}

#[cfg(target_os = "linux")]
static LINUX_DEV_CACHE: DeviceCache<u64, StorageMedium> = DeviceCache::new();

#[cfg(target_os = "linux")]
static LINUX_TAPE_CACHE: DeviceCache<u64, bool> = DeviceCache::new();

#[cfg(target_os = "linux")]
fn cached_linux_dev_medium(dev: u64) -> StorageMedium {
    LINUX_DEV_CACHE.get_or_insert_with(dev, || probe_linux_dev_medium(dev))
}

#[cfg(target_os = "linux")]
fn cached_linux_mount_is_tape(dev: u64) -> bool {
    LINUX_TAPE_CACHE.get_or_insert_with(dev, || {
        std::fs::read_to_string("/proc/self/mountinfo")
            .ok()
            .is_some_and(|raw| linux_mountinfo_is_tape(&raw, libc::major(dev), libc::minor(dev)))
    })
}

#[cfg(target_os = "linux")]
fn detect_linux_storage_medium(
    fs_kind: FilesystemKind,
    dev: u64,
    size: u64,
    blocks: u64,
) -> StorageMedium {
    if is_linux_offline_stub(fs_kind, size, blocks) {
        return StorageMedium::TapeOrOffline;
    }
    if matches!(fs_kind, FilesystemKind::Fuse | FilesystemKind::Unknown)
        && cached_linux_mount_is_tape(dev)
    {
        return StorageMedium::TapeOrOffline;
    }
    cached_linux_dev_medium(dev)
}

#[cfg(target_os = "linux")]
fn probe_linux_dev_medium(dev: u64) -> StorageMedium {
    let maj = libc::major(dev);
    let min = libc::minor(dev);
    if maj == 0 {
        // Anonymous/virtual backing devices (tmpfs, network mounts) have major 0.
        return StorageMedium::Unknown;
    }
    let dev_link = PathBuf::from(format!("/sys/dev/block/{maj}:{min}"));
    let Ok(resolved) = std::fs::canonicalize(&dev_link) else {
        return StorageMedium::Unknown;
    };
    probe_sysfs_medium_at(&resolved, MAX_SYSFS_SLAVE_DEPTH)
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
        detect_windows_drive_for_file(file, path)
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
fn macos_c_char_array_to_str<'a>(buf: &[libc::c_char], scratch: &'a mut [u8]) -> Option<&'a str> {
    let mut len = 0usize;
    for &ch in buf.iter().take(scratch.len()) {
        if ch == 0 {
            break;
        }
        scratch[len] = u8::from_ne_bytes(ch.to_ne_bytes());
        len += 1;
    }
    std::str::from_utf8(&scratch[..len]).ok()
}

#[cfg(target_os = "macos")]
static MACOS_DEV_CACHE: DeviceCache<u64, StorageMedium> = DeviceCache::new();

#[cfg(target_os = "macos")]
fn detect_macos_statfs(file: &File) -> Option<libc::statfs> {
    use std::os::fd::AsRawFd;

    let mut stat = std::mem::MaybeUninit::<libc::statfs>::zeroed();
    // SAFETY: `file` owns a live descriptor and `stat` is a writable `libc::statfs` buffer.
    let rc = unsafe { libc::fstatfs(file.as_raw_fd(), stat.as_mut_ptr()) };
    if rc != 0 {
        return None;
    }
    // SAFETY: `fstatfs` returned 0, so `stat` was initialized by the kernel.
    Some(unsafe { stat.assume_init() })
}

#[cfg(target_os = "macos")]
fn detect_macos_fstatfs(file: &File) -> FilesystemKind {
    let Some(stat) = detect_macos_statfs(file) else {
        return FilesystemKind::Unknown;
    };
    let mut bytes = [0u8; 16];
    macos_c_char_array_to_str(&stat.f_fstypename, &mut bytes)
        .map(classify_macos_fs_name)
        .unwrap_or(FilesystemKind::Unknown)
}

#[cfg(target_os = "macos")]
fn detect_macos_fs_and_medium(
    file: &File,
    dev: u64,
    bsd_flags: u32,
) -> (FilesystemKind, StorageMedium) {
    let Some(stat) = detect_macos_statfs(file) else {
        let medium = if is_macos_dataless_flags(bsd_flags) {
            StorageMedium::TapeOrOffline
        } else {
            StorageMedium::Unknown
        };
        return (FilesystemKind::Unknown, medium);
    };
    let mut fs_buf = [0u8; 16];
    let fs_kind = macos_c_char_array_to_str(&stat.f_fstypename, &mut fs_buf)
        .map(classify_macos_fs_name)
        .unwrap_or(FilesystemKind::Unknown);
    if is_macos_dataless_flags(bsd_flags) {
        return (fs_kind, StorageMedium::TapeOrOffline);
    }
    let detected = MACOS_DEV_CACHE.get_or_insert_with(dev, || {
        let mut mnt_buf = [0u8; 1024];
        if fs_kind == FilesystemKind::Local {
            macos_c_char_array_to_str(&stat.f_mntfromname, &mut mnt_buf)
                .and_then(parse_macos_bsd_disk_name)
                .map(probe_macos_iokit_medium)
                .unwrap_or(StorageMedium::Unknown)
        } else {
            StorageMedium::Unknown
        }
    });
    (fs_kind, detected)
}

#[cfg(target_os = "macos")]
fn probe_macos_iokit_medium(bsd_name: &str) -> StorageMedium {
    use core::ffi::{c_char, c_void, CStr};
    use std::ffi::CString;

    type IoObjectT = u32;
    type IoRegistryEntryT = IoObjectT;
    type IoIteratorT = IoObjectT;
    type MachPortT = u32;
    type KernReturnT = i32;
    type CfAllocatorRef = *const c_void;
    type CfTypeRef = *const c_void;
    type CfStringRef = *const c_void;
    type CfDictionaryRef = *const c_void;
    type CfMutableDictionaryRef = *mut c_void;
    type CfIndex = isize;
    type CfStringEncoding = u32;

    const K_CF_STRING_ENCODING_UTF8: CfStringEncoding = 0x0800_0100;
    const K_IO_MAIN_PORT_DEFAULT: MachPortT = 0;
    const K_IO_RETURN_SUCCESS: KernReturnT = 0;
    const K_IO_REGISTRY_ITERATE_RECURSIVELY: u32 = 0x0000_0001;
    const K_IO_REGISTRY_ITERATE_PARENTS: u32 = 0x0000_0002;
    const MAX_IOKIT_PARENT_STEPS: usize = 64;

    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        fn CFRelease(cf: CfTypeRef);
        fn CFGetTypeID(cf: CfTypeRef) -> usize;
        fn CFDictionaryGetTypeID() -> usize;
        fn CFStringGetTypeID() -> usize;
        fn CFStringCreateWithBytes(
            alloc: CfAllocatorRef,
            bytes: *const u8,
            num_bytes: CfIndex,
            encoding: CfStringEncoding,
            is_external_representation: u8,
        ) -> CfStringRef;
        fn CFStringGetCString(
            the_string: CfStringRef,
            buffer: *mut c_char,
            buffer_size: CfIndex,
            encoding: CfStringEncoding,
        ) -> u8;
        fn CFDictionaryGetValue(the_dict: CfDictionaryRef, key: *const c_void) -> *const c_void;
    }

    #[link(name = "IOKit", kind = "framework")]
    extern "C" {
        fn IOBSDNameMatching(
            main_port: MachPortT,
            options: u32,
            bsd_name: *const c_char,
        ) -> CfMutableDictionaryRef;
        fn IOServiceGetMatchingService(
            main_port: MachPortT,
            matching: CfDictionaryRef,
        ) -> IoObjectT;
        fn IORegistryEntryCreateCFProperty(
            entry: IoRegistryEntryT,
            key: CfStringRef,
            allocator: CfAllocatorRef,
            options: u32,
        ) -> CfTypeRef;
        fn IORegistryEntryCreateIterator(
            entry: IoRegistryEntryT,
            plane: *const c_char,
            options: u32,
            iterator: *mut IoIteratorT,
        ) -> KernReturnT;
        fn IOIteratorNext(iterator: IoIteratorT) -> IoObjectT;
        fn IOObjectRelease(object: IoObjectT) -> KernReturnT;
    }

    struct OwnedCf(CfTypeRef);
    impl Drop for OwnedCf {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `OwnedCf` holds a +1 retained CoreFoundation object reference.
                unsafe {
                    CFRelease(self.0);
                }
            }
        }
    }

    struct OwnedIo(IoObjectT);
    impl Drop for OwnedIo {
        fn drop(&mut self) {
            if self.0 != 0 {
                // SAFETY: `OwnedIo` holds an owned IOKit object handle.
                unsafe {
                    let _ = IOObjectRelease(self.0);
                }
            }
        }
    }

    let make_cf_string = |bytes: &[u8]| -> Option<OwnedCf> {
        let len = CfIndex::try_from(bytes.len()).ok()?;
        // SAFETY: `bytes` points to valid UTF-8 for `len` bytes; returned ref is +1 owned.
        let s = unsafe {
            CFStringCreateWithBytes(
                std::ptr::null(),
                bytes.as_ptr(),
                len,
                K_CF_STRING_ENCODING_UTF8,
                0,
            )
        };
        (!s.is_null()).then_some(OwnedCf(s))
    };

    let entry_medium = |entry: IoRegistryEntryT,
                        dev_chars_key: CfStringRef,
                        medium_key: CfStringRef| {
        // SAFETY: `entry` is a live IOKit registry entry and `dev_chars_key` is a live CFString.
        let raw_chars =
            unsafe { IORegistryEntryCreateCFProperty(entry, dev_chars_key, std::ptr::null(), 0) };
        if raw_chars.is_null() {
            return StorageMedium::Unknown;
        }
        let chars_guard = OwnedCf(raw_chars);
        // SAFETY: `chars_guard.0` is non-null and `CFDictionaryGetTypeID` has no preconditions.
        let is_dict = unsafe { CFGetTypeID(chars_guard.0) == CFDictionaryGetTypeID() };
        if !is_dict {
            return StorageMedium::Unknown;
        }
        // SAFETY: `chars_guard.0` was verified to be a CFDictionary and `medium_key` is a CFString.
        let val = unsafe { CFDictionaryGetValue(chars_guard.0, medium_key) };
        if val.is_null() {
            return StorageMedium::Unknown;
        }
        // SAFETY: `val` is a non-null borrowed CFTypeRef valid for the lifetime of `chars_guard`.
        let is_str = unsafe { CFGetTypeID(val) == CFStringGetTypeID() };
        if !is_str {
            return StorageMedium::Unknown;
        }
        let mut buf = [0 as c_char; 64];
        let Ok(cap) = CfIndex::try_from(buf.len()) else {
            return StorageMedium::Unknown;
        };
        // SAFETY: `val` is a verified CFString and `buf` is writable for `cap` bytes.
        let ok =
            unsafe { CFStringGetCString(val, buf.as_mut_ptr(), cap, K_CF_STRING_ENCODING_UTF8) };
        if ok == 0 {
            return StorageMedium::Unknown;
        }
        // SAFETY: `CFStringGetCString` succeeded and guarantees a NUL-terminated string in `buf`.
        let s = unsafe { CStr::from_ptr(buf.as_ptr()) };
        s.to_str()
            .map(parse_macos_medium_type)
            .unwrap_or(StorageMedium::Unknown)
    };

    let Ok(c_bsd_name) = CString::new(bsd_name) else {
        return StorageMedium::Unknown;
    };
    let (Some(dev_chars_key), Some(medium_key)) = (
        make_cf_string(b"Device Characteristics"),
        make_cf_string(b"Medium Type"),
    ) else {
        return StorageMedium::Unknown;
    };

    // SAFETY: `c_bsd_name` is NUL-terminated ASCII. `IOServiceGetMatchingService`
    // consumes the returned `matching` dictionary reference even when returning 0.
    let matching = unsafe { IOBSDNameMatching(K_IO_MAIN_PORT_DEFAULT, 0, c_bsd_name.as_ptr()) };
    if matching.is_null() {
        return StorageMedium::Unknown;
    }
    // SAFETY: `matching` is non-null and ownership transfers to `IOServiceGetMatchingService`.
    let start_raw = unsafe { IOServiceGetMatchingService(K_IO_MAIN_PORT_DEFAULT, matching) };
    if start_raw == 0 {
        return StorageMedium::Unknown;
    }
    let start = OwnedIo(start_raw);

    let mut saw_solid_state = false;
    match entry_medium(start.0, dev_chars_key.0, medium_key.0) {
        StorageMedium::Rotational => return StorageMedium::Rotational,
        StorageMedium::SolidState => saw_solid_state = true,
        StorageMedium::TapeOrOffline | StorageMedium::Unknown => {}
    }

    let mut iter_raw: IoIteratorT = 0;
    // SAFETY: `start.0` is live, plane name is NUL-terminated static bytes, and `iter_raw` is writable.
    let kr = unsafe {
        IORegistryEntryCreateIterator(
            start.0,
            c"IOService".as_ptr(),
            K_IO_REGISTRY_ITERATE_RECURSIVELY | K_IO_REGISTRY_ITERATE_PARENTS,
            &mut iter_raw,
        )
    };
    if kr == K_IO_RETURN_SUCCESS && iter_raw != 0 {
        let iter = OwnedIo(iter_raw);
        for _ in 0..MAX_IOKIT_PARENT_STEPS {
            // SAFETY: `iter.0` is a live `io_iterator_t`.
            let parent_raw = unsafe { IOIteratorNext(iter.0) };
            if parent_raw == 0 {
                break;
            }
            let parent = OwnedIo(parent_raw);
            match entry_medium(parent.0, dev_chars_key.0, medium_key.0) {
                StorageMedium::Rotational => return StorageMedium::Rotational,
                StorageMedium::SolidState => saw_solid_state = true,
                StorageMedium::TapeOrOffline | StorageMedium::Unknown => {}
            }
        }
    }

    if saw_solid_state {
        StorageMedium::SolidState
    } else {
        StorageMedium::Unknown
    }
}

#[cfg(any(target_os = "windows", test))]
fn resolve_windows_relative_with_cwd<'a>(
    path_str: &'a str,
    cwd: Option<&Path>,
) -> std::borrow::Cow<'a, str> {
    let (root_opt, is_unc) = parse_windows_path_root(path_str);
    if is_unc
        || root_opt.is_some()
        || crate::path::split_windows_extended_prefix_str(path_str).is_some()
    {
        return std::borrow::Cow::Borrowed(path_str);
    }
    if let Some(base) = cwd {
        return std::borrow::Cow::Owned(base.join(path_str).to_string_lossy().into_owned());
    }
    std::borrow::Cow::Borrowed(path_str)
}

#[cfg(target_os = "windows")]
static WINDOWS_VOL_CACHE: DeviceCache<u32, StorageMedium> = DeviceCache::new();

#[cfg(target_os = "windows")]
fn windows_final_path_for_handle(file: &File, flags: u32) -> Option<String> {
    use core::ffi::c_void;
    use std::ffi::OsString;
    use std::os::windows::ffi::OsStringExt;
    use std::os::windows::io::AsRawHandle;

    #[link(name = "kernel32")]
    extern "system" {
        fn GetFinalPathNameByHandleW(
            h_file: *mut c_void,
            lpsz_file_path: *mut u16,
            cch_file_path: u32,
            dw_flags: u32,
        ) -> u32;
    }

    let handle = file.as_raw_handle().cast::<c_void>();
    // SAFETY: `handle` is a live open file handle; passing null/0 queries required UTF-16 buffer length.
    let needed = unsafe { GetFinalPathNameByHandleW(handle, std::ptr::null_mut(), 0, flags) };
    if needed == 0 {
        return None;
    }
    let mut buf = vec![0u16; usize::try_from(needed).ok()?];
    // SAFETY: `buf` has capacity `needed` UTF-16 code units including trailing NUL.
    let written = unsafe { GetFinalPathNameByHandleW(handle, buf.as_mut_ptr(), needed, flags) };
    if written == 0 || written >= needed {
        return None;
    }
    let end = usize::try_from(written).ok()?;
    Some(
        OsString::from_wide(&buf[..end])
            .to_string_lossy()
            .into_owned(),
    )
}

#[cfg(target_os = "windows")]
fn detect_windows_storage_medium(
    file: &File,
    path: Option<&Path>,
    fs_kind: FilesystemKind,
    file_attributes: u32,
    volume_serial: u32,
) -> StorageMedium {
    const VOLUME_NAME_DOS: u32 = 0x0;
    const VOLUME_NAME_GUID: u32 = 0x1;

    if is_windows_offline_attributes(file_attributes) {
        return StorageMedium::TapeOrOffline;
    }
    if fs_kind != FilesystemKind::Local {
        return StorageMedium::Unknown;
    }
    if volume_serial != 0 {
        if let Some(cached) = WINDOWS_VOL_CACHE.get(&volume_serial) {
            return cached;
        }
    }
    let resolved_handle_path = windows_final_path_for_handle(file, VOLUME_NAME_GUID)
        .or_else(|| windows_final_path_for_handle(file, VOLUME_NAME_DOS));
    let owned_raw;
    let raw: &str = if let Some(ref resolved) = resolved_handle_path {
        resolved.as_str()
    } else if let Some(p) = path {
        owned_raw = p.to_string_lossy().into_owned();
        &owned_raw
    } else {
        return StorageMedium::Unknown;
    };
    let cwd = std::env::current_dir().ok();
    let effective = resolve_windows_relative_with_cwd(raw, cwd.as_deref());
    let (root_opt, is_unc) = parse_windows_path_root(&effective);
    if is_unc {
        return StorageMedium::Unknown;
    }
    let Some(dev_path) = root_opt.as_deref().and_then(windows_volume_device_path) else {
        return StorageMedium::Unknown;
    };
    if volume_serial != 0 {
        WINDOWS_VOL_CACHE.get_or_insert_with(volume_serial, || {
            probe_windows_volume_seek_penalty(&dev_path)
        })
    } else {
        probe_windows_volume_seek_penalty(&dev_path)
    }
}

#[cfg(target_os = "windows")]
mod win_storage {
    use core::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;

    use super::{
        aggregate_windows_extent_media, parse_windows_seek_penalty,
        parse_windows_volume_disk_extents, StorageMedium,
    };

    const FILE_SHARE_READ: u32 = 0x0000_0001;
    const FILE_SHARE_WRITE: u32 = 0x0000_0002;
    const OPEN_EXISTING: u32 = 3;
    const IOCTL_STORAGE_QUERY_PROPERTY: u32 = 0x002D_1400;
    const IOCTL_VOLUME_GET_VOLUME_DISK_EXTENTS: u32 = 0x0056_0000;
    const STORAGE_DEVICE_SEEK_PENALTY_PROPERTY: u32 = 7;
    const PROPERTY_STANDARD_QUERY: u32 = 0;
    const MIN_SEEK_PENALTY_BYTES: usize = 9;
    const WIN_ERROR_MORE_DATA: i32 = 234;
    const INITIAL_DISK_EXTENTS_BUF_BYTES: usize = 256;
    const MAX_DISK_EXTENTS_BUF_BYTES: usize = 64 * 1024;
    const MAX_DISK_EXTENTS_ATTEMPTS: usize = 10;
    const VOLUME_DISK_EXTENTS_HEADER_BYTES: usize = 8;
    const DISK_EXTENT_BYTES: usize = 24;

    #[repr(C)]
    struct StoragePropertyQuery {
        property_id: u32,
        query_type: u32,
        additional_parameters: [u8; 1],
    }

    #[repr(C)]
    #[derive(Default)]
    struct DeviceSeekPenaltyDescriptor {
        version: u32,
        size: u32,
        incurs_seek_penalty: u8,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateFileW(
            lp_file_name: *const u16,
            dw_desired_access: u32,
            dw_share_mode: u32,
            lp_security_attributes: *mut c_void,
            dw_creation_disposition: u32,
            dw_flags_and_attributes: u32,
            h_template_file: *mut c_void,
        ) -> *mut c_void;
        fn DeviceIoControl(
            h_device: *mut c_void,
            dw_io_control_code: u32,
            lp_in_buffer: *const c_void,
            n_in_buffer_size: u32,
            lp_out_buffer: *mut c_void,
            n_out_buffer_size: u32,
            lp_bytes_returned: *mut u32,
            lp_overlapped: *mut c_void,
        ) -> i32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
    }

    struct OwnedHandle(*mut c_void);

    impl Drop for OwnedHandle {
        fn drop(&mut self) {
            if !self.0.is_null() && self.0 != std::ptr::without_provenance_mut::<c_void>(usize::MAX)
            {
                // SAFETY: `OwnedHandle` holds a valid open Win32 handle.
                unsafe {
                    let _ = CloseHandle(self.0);
                }
            }
        }
    }

    fn open_device_zero_access(device_path: &str) -> Option<OwnedHandle> {
        let invalid_handle = std::ptr::without_provenance_mut::<c_void>(usize::MAX);
        let mut wide: Vec<u16> = std::ffi::OsStr::new(device_path).encode_wide().collect();
        wide.push(0);
        // SAFETY: `wide` is NUL-terminated UTF-16 and `dw_desired_access = 0` performs
        // a zero-privilege metadata-only device open.
        let raw_handle = unsafe {
            CreateFileW(
                wide.as_ptr(),
                0,
                FILE_SHARE_READ | FILE_SHARE_WRITE,
                std::ptr::null_mut(),
                OPEN_EXISTING,
                0,
                std::ptr::null_mut(),
            )
        };
        if raw_handle.is_null() || raw_handle == invalid_handle {
            return None;
        }
        Some(OwnedHandle(raw_handle))
    }

    fn query_handle_seek_penalty(handle: &OwnedHandle) -> Option<StorageMedium> {
        let query = StoragePropertyQuery {
            property_id: STORAGE_DEVICE_SEEK_PENALTY_PROPERTY,
            query_type: PROPERTY_STANDARD_QUERY,
            additional_parameters: [0],
        };
        let mut desc = DeviceSeekPenaltyDescriptor::default();
        let mut bytes_returned: u32 = 0;
        let in_len = u32::try_from(std::mem::size_of::<StoragePropertyQuery>()).ok()?;
        let out_len = u32::try_from(std::mem::size_of::<DeviceSeekPenaltyDescriptor>()).ok()?;
        // SAFETY: `handle.0` is an open Win32 device handle; `query` and `desc` are
        // `#[repr(C)]` buffers matching their declared byte sizes, and `bytes_returned`
        // is a valid writable `u32`.
        let ok = unsafe {
            DeviceIoControl(
                handle.0,
                IOCTL_STORAGE_QUERY_PROPERTY,
                std::ptr::from_ref(&query).cast::<c_void>(),
                in_len,
                std::ptr::from_mut(&mut desc).cast::<c_void>(),
                out_len,
                &mut bytes_returned,
                std::ptr::null_mut(),
            )
        };
        if ok == 0
            || usize::try_from(bytes_returned)
                .ok()
                .is_none_or(|n| n < MIN_SEEK_PENALTY_BYTES)
        {
            return None;
        }
        Some(parse_windows_seek_penalty(desc.incurs_seek_penalty))
    }

    fn query_volume_disk_extents(handle: &OwnedHandle) -> Option<Vec<u32>> {
        let mut buf_bytes = INITIAL_DISK_EXTENTS_BUF_BYTES;
        for _ in 0..MAX_DISK_EXTENTS_ATTEMPTS {
            let word_count = buf_bytes.div_ceil(std::mem::size_of::<u64>());
            // Use `Vec<u64>` so the output buffer is guaranteed 8-byte aligned for
            // `VOLUME_DISK_EXTENTS` (`LARGE_INTEGER` members) without packed/UB reads.
            let mut words = vec![0u64; word_count];
            let byte_cap = words.len().checked_mul(std::mem::size_of::<u64>())?;
            let out_len = u32::try_from(byte_cap).ok()?;
            let mut bytes_returned: u32 = 0;
            // SAFETY: `handle.0` is an open Win32 volume handle; `words` provides an
            // 8-byte-aligned writable buffer of `out_len` bytes, and `bytes_returned`
            // is a valid writable `u32`.
            let ok = unsafe {
                DeviceIoControl(
                    handle.0,
                    IOCTL_VOLUME_GET_VOLUME_DISK_EXTENTS,
                    std::ptr::null(),
                    0,
                    words.as_mut_ptr().cast::<c_void>(),
                    out_len,
                    &mut bytes_returned,
                    std::ptr::null_mut(),
                )
            };
            if ok != 0 {
                let returned = usize::try_from(bytes_returned).ok()?;
                if returned > byte_cap {
                    return None;
                }
                let word_len = returned.div_ceil(std::mem::size_of::<u64>());
                let mut raw = Vec::with_capacity(returned);
                for word in words.iter().take(word_len) {
                    raw.extend_from_slice(&word.to_ne_bytes());
                }
                raw.truncate(returned);
                return parse_windows_volume_disk_extents(&raw);
            }
            if std::io::Error::last_os_error().raw_os_error() != Some(WIN_ERROR_MORE_DATA) {
                return None;
            }
            if buf_bytes >= MAX_DISK_EXTENTS_BUF_BYTES {
                return None;
            }
            let header_bytes = words.first()?.to_ne_bytes();
            let count_bytes: [u8; 4] = header_bytes.get(..4)?.try_into().ok()?;
            let hinted_count = usize::try_from(u32::from_le_bytes(count_bytes)).ok()?;
            let hinted_bytes = hinted_count
                .checked_mul(DISK_EXTENT_BYTES)
                .and_then(|n| n.checked_add(VOLUME_DISK_EXTENTS_HEADER_BYTES));
            let doubled = buf_bytes.saturating_mul(2);
            let next_bytes = hinted_bytes
                .map_or(doubled, |hint| hint.max(doubled))
                .min(MAX_DISK_EXTENTS_BUF_BYTES);
            if next_bytes <= buf_bytes {
                return None;
            }
            buf_bytes = next_bytes;
        }
        None
    }

    pub(super) fn probe_volume_seek_penalty(device_path: &str) -> StorageMedium {
        let Some(volume_handle) = open_device_zero_access(device_path) else {
            return StorageMedium::Unknown;
        };
        if let Some(medium) = query_handle_seek_penalty(&volume_handle) {
            return medium;
        }
        let Some(disk_numbers) = query_volume_disk_extents(&volume_handle) else {
            return StorageMedium::Unknown;
        };
        if disk_numbers.is_empty() {
            return StorageMedium::Unknown;
        }
        let mut seen_disks = Vec::with_capacity(disk_numbers.len());
        let mut extent_media = Vec::with_capacity(disk_numbers.len());
        for disk_number in disk_numbers {
            if seen_disks.contains(&disk_number) {
                continue;
            }
            seen_disks.push(disk_number);
            let drive_path = format!(r"\\.\PhysicalDrive{disk_number}");
            let medium = open_device_zero_access(&drive_path)
                .and_then(|drive_handle| query_handle_seek_penalty(&drive_handle))
                .unwrap_or(StorageMedium::Unknown);
            if medium == StorageMedium::Rotational {
                return StorageMedium::Rotational;
            }
            extent_media.push(medium);
        }
        aggregate_windows_extent_media(&extent_media)
    }
}

#[cfg(target_os = "windows")]
fn probe_windows_volume_seek_penalty(device_path: &str) -> StorageMedium {
    win_storage::probe_volume_seek_penalty(device_path)
}

#[cfg(target_os = "windows")]
fn detect_windows_drive_for_file(file: &File, path: Option<&Path>) -> FilesystemKind {
    if let Some(final_path) = windows_final_path_for_handle(file, 0) {
        return detect_windows_drive(Path::new(&final_path));
    }
    path.map(detect_windows_drive)
        .unwrap_or(FilesystemKind::Unknown)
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
        if crate::path::split_windows_extended_prefix_str(&raw).is_some() {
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
            parse_windows_path_root(r"\\?\unc\server\share\data.nc"),
            (None, true)
        );
        assert_eq!(
            parse_windows_path_root(r"//?/UnC/server/share/data.nc"),
            (None, true)
        );
        assert_eq!(
            parse_windows_path_root(r"\\.\UNC\server\share\data.nc"),
            (None, true)
        );
        assert_eq!(
            parse_windows_path_root(r"\\?\c:\data\a.nc"),
            (Some("C:\\".to_string()), false)
        );
        assert_eq!(
            parse_windows_path_root(r"\\.\c:\data\a.nc"),
            (Some("C:\\".to_string()), false)
        );
        assert_eq!(
            parse_windows_path_root(r"//./d:/data/a.nc"),
            (Some("D:\\".to_string()), false)
        );
        assert_eq!(
            parse_windows_path_root(r"//?/e:/data/a.nc"),
            (Some("E:\\".to_string()), false)
        );
        assert_eq!(
            parse_windows_path_root(r"\\.\PhysicalDrive0"),
            (None, false)
        );
        assert_eq!(
            parse_windows_path_root(r"//./PhysicalDrive0"),
            (None, false)
        );
        assert_eq!(
            parse_windows_path_root(r"\\?\Volume{1234-5678}\data.nc"),
            (Some(r"\\?\Volume{1234-5678}\".to_string()), false)
        );
        assert_eq!(
            parse_windows_path_root(r"\\.\Volume{1234-5678}\data.nc"),
            (Some(r"\\.\Volume{1234-5678}\".to_string()), false)
        );
        assert_eq!(
            parse_windows_path_root(r"//./Volume{1234-5678}/data.nc"),
            (Some(r"\\.\Volume{1234-5678}\".to_string()), false)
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
        let resolved_rel =
            resolve_windows_relative_with_cwd(r"sub\file.nc", Some(Path::new(r"D:\work")));
        assert_eq!(
            parse_windows_path_root(&resolved_rel),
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

    #[test]
    fn rotational_parsing_and_io_concurrency_recommendation() {
        assert_eq!(parse_sysfs_rotational("0\n"), Some(false));
        assert_eq!(parse_sysfs_rotational(" 1 "), Some(true));
        assert_eq!(parse_sysfs_rotational("2"), None);
        assert_eq!(parse_sysfs_rotational(""), None);

        let part = Path::new("/sys/devices/pci0000/block/sda/sda1");
        let [direct, parent] = sysfs_rotational_candidates(part);
        assert_eq!(
            direct.as_deref(),
            Some(Path::new(
                "/sys/devices/pci0000/block/sda/sda1/queue/rotational"
            ))
        );
        assert_eq!(
            parent.as_deref(),
            Some(Path::new("/sys/devices/pci0000/block/sda/queue/rotational"))
        );

        assert_eq!(
            recommend_io_concurrency(FilesystemKind::Local, Some(true), 8, 1, None),
            Some(1)
        );
        assert_eq!(
            recommend_io_concurrency(FilesystemKind::Local, Some(true), 1, 1, None),
            None
        );
        assert_eq!(
            recommend_io_concurrency(FilesystemKind::Local, Some(false), 8, 1, None),
            None
        );
        assert_eq!(
            recommend_io_concurrency(FilesystemKind::Network, None, 8, 1, None),
            None
        );
        assert_eq!(
            recommend_io_concurrency(FilesystemKind::Network, None, 8, 1, Some(2)),
            Some(2)
        );
        assert_eq!(
            recommend_io_concurrency(FilesystemKind::Fuse, None, 4, 1, Some(8)),
            None
        );
        assert_eq!(
            recommend_io_concurrency_for_medium(
                FilesystemKind::Network,
                StorageMedium::SolidState,
                8,
                1,
                1,
                Some(2),
            ),
            None
        );
        assert_eq!(
            recommend_io_concurrency_for_medium(
                FilesystemKind::Local,
                StorageMedium::Rotational,
                8,
                2,
                1,
                None,
            ),
            Some(2)
        );
        assert_eq!(
            recommend_io_concurrency_for_medium(
                FilesystemKind::Network,
                StorageMedium::TapeOrOffline,
                8,
                2,
                1,
                Some(4),
            ),
            Some(1)
        );
        assert_eq!(
            recommend_io_concurrency_for_medium(
                FilesystemKind::Network,
                StorageMedium::TapeOrOffline,
                1,
                2,
                1,
                None,
            ),
            None
        );
    }

    #[test]
    fn storage_medium_and_offline_policy_helpers() {
        assert_eq!(StorageMedium::SolidState.as_str(), "solid_state");
        assert_eq!(StorageMedium::Rotational.as_str(), "rotational");
        assert_eq!(StorageMedium::TapeOrOffline.as_str(), "tape_or_offline");
        assert_eq!(StorageMedium::Unknown.as_str(), "unknown");
        assert_eq!(StorageMedium::SolidState.is_rotational(), Some(false));
        assert_eq!(StorageMedium::Rotational.is_rotational(), Some(true));
        assert_eq!(StorageMedium::TapeOrOffline.is_rotational(), None);
        assert_eq!(StorageMedium::Unknown.is_rotational(), None);

        assert_eq!(
            OfflineStoragePolicy::default(),
            OfflineStoragePolicy::Sequential
        );
        assert_eq!(
            OfflineStoragePolicy::parse("sequential").unwrap(),
            OfflineStoragePolicy::Sequential
        );
        assert_eq!(
            OfflineStoragePolicy::parse("warn-sequential").unwrap(),
            OfflineStoragePolicy::WarnSequential
        );
        assert_eq!(
            OfflineStoragePolicy::parse("FAIL_FAST").unwrap(),
            OfflineStoragePolicy::FailFast
        );
        assert_eq!(
            OfflineStoragePolicy::WarnSequential.as_str(),
            "warn_sequential"
        );
        assert!(OfflineStoragePolicy::parse("invalid").is_err());

        // Linux offline stubs must never false-positive on local sparse files.
        assert!(!is_linux_offline_stub(FilesystemKind::Local, 4096, 0));
        assert!(!is_linux_offline_stub(FilesystemKind::Unknown, 4096, 0));
        assert!(!is_linux_offline_stub(FilesystemKind::Network, 0, 0));
        assert!(!is_linux_offline_stub(FilesystemKind::Network, 4096, 8));
        assert!(is_linux_offline_stub(FilesystemKind::Network, 4096, 0));
        assert!(is_linux_offline_stub(FilesystemKind::Fuse, 1024, 0));

        let mountinfo = "\
32 24 8:1 / / rw - ext4 /dev/sda1 rw\n\
35 24 0:42 / /mnt/archive rw - fuse.ltfs /dev/nst0 rw\n\
36 24 0:43 / /mnt/data rw - fuse.testfs src rw\n";
        assert!(!linux_mountinfo_is_tape(mountinfo, 8, 1));
        assert!(linux_mountinfo_is_tape(mountinfo, 0, 42));
        assert!(!linux_mountinfo_is_tape(mountinfo, 0, 43));
        assert!(!linux_mountinfo_is_tape(mountinfo, 9, 9));

        assert!(is_macos_dataless_flags(MACOS_SF_DATALESS));
        assert!(!is_macos_dataless_flags(0));
        assert_eq!(
            parse_macos_bsd_disk_name("/dev/disk3s1s1"),
            Some("disk3s1s1")
        );
        assert_eq!(parse_macos_bsd_disk_name("/dev/rdisk0s2"), Some("disk0s2"));
        assert_eq!(parse_macos_bsd_disk_name("/dev/disk12"), Some("disk12"));
        assert_eq!(parse_macos_bsd_disk_name("server:/export"), None);
        assert_eq!(parse_macos_bsd_disk_name("/dev/null"), None);
        assert_eq!(
            parse_macos_medium_type("Solid State"),
            StorageMedium::SolidState
        );
        assert_eq!(
            parse_macos_medium_type("Rotational"),
            StorageMedium::Rotational
        );
        assert_eq!(parse_macos_medium_type("Virtual"), StorageMedium::Unknown);

        assert!(!is_windows_offline_attributes(0));
        assert!(is_windows_offline_attributes(
            WINDOWS_FILE_ATTRIBUTE_OFFLINE
        ));
        assert!(is_windows_offline_attributes(
            WINDOWS_FILE_ATTRIBUTE_RECALL_ON_OPEN
        ));
        assert!(is_windows_offline_attributes(
            WINDOWS_FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS
        ));
        assert_eq!(
            windows_volume_device_path(r"c:\").as_deref(),
            Some(r"\\.\C:")
        );
        assert_eq!(
            windows_volume_device_path(r"\\?\Volume{1234-5678}\").as_deref(),
            Some(r"\\?\Volume{1234-5678}")
        );
        assert_eq!(
            windows_volume_device_path(r"\\.\Volume{1234-5678}\").as_deref(),
            Some(r"\\.\Volume{1234-5678}")
        );
        assert_eq!(
            windows_volume_device_path(r"//./Volume{1234-5678}/").as_deref(),
            Some(r"\\.\Volume{1234-5678}")
        );
        assert_eq!(windows_volume_device_path(r"\\server\share"), None);
        assert_eq!(parse_windows_seek_penalty(0), StorageMedium::SolidState);
        assert_eq!(parse_windows_seek_penalty(1), StorageMedium::Rotational);
    }

    fn encode_volume_disk_extents(count_header: u32, disk_numbers: &[u32]) -> Vec<u8> {
        let mut buf = Vec::with_capacity(8 + disk_numbers.len() * 24);
        buf.extend_from_slice(&count_header.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        for (idx, &disk_num) in disk_numbers.iter().enumerate() {
            buf.extend_from_slice(&disk_num.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
            let offset = i64::try_from(idx).unwrap_or(0) * 1_048_576;
            buf.extend_from_slice(&offset.to_le_bytes());
            buf.extend_from_slice(&1_048_576_i64.to_le_bytes());
        }
        buf
    }

    #[test]
    fn windows_volume_disk_extents_parsing_handles_valid_truncated_and_overflow_buffers() {
        // Single extent (typical USB external disk or single-disk volume).
        let single = encode_volume_disk_extents(1, &[4]);
        assert_eq!(single.len(), 32);
        assert_eq!(parse_windows_volume_disk_extents(&single), Some(vec![4]));

        // Multi-extent spanned/striped volume with oversized trailing buffer bytes.
        let mut multi = encode_volume_disk_extents(3, &[0, 2, 7]);
        multi.extend_from_slice(&[0xAA; 16]);
        assert_eq!(
            parse_windows_volume_disk_extents(&multi),
            Some(vec![0, 2, 7])
        );

        // Zero extents with valid 8-byte header yields empty vector.
        let empty = encode_volume_disk_extents(0, &[]);
        assert_eq!(parse_windows_volume_disk_extents(&empty), Some(Vec::new()));

        // Truncated header (< 8 bytes) returns None.
        for len in 0..8 {
            assert_eq!(parse_windows_volume_disk_extents(&empty[..len]), None);
        }

        // Truncated extent record returns None rather than partially parsing.
        let two_claim_one_present = encode_volume_disk_extents(2, &[1]);
        assert_eq!(
            parse_windows_volume_disk_extents(&two_claim_one_present),
            None
        );
        assert_eq!(parse_windows_volume_disk_extents(&single[..31]), None);

        // Overflowing / malformed extent counts return None without allocating.
        let overflow_max = encode_volume_disk_extents(u32::MAX, &[0]);
        assert_eq!(parse_windows_volume_disk_extents(&overflow_max), None);
        let overflow_large = encode_volume_disk_extents(0x1000_0000, &[0]);
        assert_eq!(parse_windows_volume_disk_extents(&overflow_large), None);
    }

    #[test]
    fn windows_extent_medium_aggregation_is_conservative() {
        assert_eq!(aggregate_windows_extent_media(&[]), StorageMedium::Unknown);
        assert_eq!(
            aggregate_windows_extent_media(&[StorageMedium::SolidState]),
            StorageMedium::SolidState
        );
        assert_eq!(
            aggregate_windows_extent_media(&[StorageMedium::SolidState, StorageMedium::SolidState]),
            StorageMedium::SolidState
        );
        assert_eq!(
            aggregate_windows_extent_media(&[StorageMedium::Rotational]),
            StorageMedium::Rotational
        );
        assert_eq!(
            aggregate_windows_extent_media(&[StorageMedium::SolidState, StorageMedium::Rotational]),
            StorageMedium::Rotational
        );
        assert_eq!(
            aggregate_windows_extent_media(&[StorageMedium::Rotational, StorageMedium::SolidState]),
            StorageMedium::Rotational
        );
        assert_eq!(
            aggregate_windows_extent_media(&[StorageMedium::Unknown, StorageMedium::Rotational]),
            StorageMedium::Rotational
        );
        assert_eq!(
            aggregate_windows_extent_media(&[StorageMedium::SolidState, StorageMedium::Unknown]),
            StorageMedium::Unknown
        );
        assert_eq!(
            aggregate_windows_extent_media(&[StorageMedium::Unknown]),
            StorageMedium::Unknown
        );
        assert_eq!(
            aggregate_windows_extent_media(&[
                StorageMedium::SolidState,
                StorageMedium::TapeOrOffline
            ]),
            StorageMedium::Unknown
        );
    }

    #[cfg(unix)]
    #[test]
    fn sysfs_slaves_traversal_handles_hdd_ssd_nested_cycles_and_depth_limit() {
        use std::os::unix::fs::symlink;

        let root = tempfile::tempdir().unwrap();
        let make_dev = |name: &str, rot: Option<&str>| {
            let dir = root.path().join(name);
            std::fs::create_dir_all(dir.join("slaves")).unwrap();
            if let Some(v) = rot {
                std::fs::create_dir_all(dir.join("queue")).unwrap();
                std::fs::write(dir.join("queue").join("rotational"), v).unwrap();
            }
            dir
        };

        let nvme0 = make_dev("nvme0n1", Some("0\n"));
        let nvme1 = make_dev("nvme1n1", Some("0\n"));
        let hdd0 = make_dev("sda", Some("1\n"));
        let unknown_dev = make_dev("loop0", None);

        // LVM over HDD (even if dm reports queue/rotational=0) must classify as Rotational.
        let dm_hdd = make_dev("dm-hdd", Some("0\n"));
        symlink(&hdd0, dm_hdd.join("slaves").join("sda")).unwrap();
        assert_eq!(
            probe_sysfs_medium_at(&dm_hdd, MAX_SYSFS_SLAVE_DEPTH),
            StorageMedium::Rotational
        );

        // Mixed SSD + HDD RAID array must classify as Rotational.
        let md_mixed = make_dev("md-mixed", Some("0\n"));
        symlink(&nvme0, md_mixed.join("slaves").join("nvme0n1")).unwrap();
        symlink(&hdd0, md_mixed.join("slaves").join("sda")).unwrap();
        assert_eq!(
            probe_sysfs_medium_at(&md_mixed, MAX_SYSFS_SLAVE_DEPTH),
            StorageMedium::Rotational
        );

        // All-SSD RAID array must classify as SolidState.
        let md_ssd = make_dev("md-ssd", None);
        symlink(&nvme0, md_ssd.join("slaves").join("nvme0n1")).unwrap();
        symlink(&nvme1, md_ssd.join("slaves").join("nvme1n1")).unwrap();
        assert_eq!(
            probe_sysfs_medium_at(&md_ssd, MAX_SYSFS_SLAVE_DEPTH),
            StorageMedium::SolidState
        );

        // Nested dm -> md -> hdd chain resolves to Rotational.
        let dm_nested = make_dev("dm-nested", Some("0\n"));
        symlink(&md_mixed, dm_nested.join("slaves").join("md-mixed")).unwrap();
        assert_eq!(
            probe_sysfs_medium_at(&dm_nested, MAX_SYSFS_SLAVE_DEPTH),
            StorageMedium::Rotational
        );

        // Unknown slave degrades stacked array to Unknown (not SolidState).
        let md_partial = make_dev("md-partial", Some("0\n"));
        symlink(&nvme0, md_partial.join("slaves").join("nvme0n1")).unwrap();
        symlink(&unknown_dev, md_partial.join("slaves").join("loop0")).unwrap();
        assert_eq!(
            probe_sysfs_medium_at(&md_partial, MAX_SYSFS_SLAVE_DEPTH),
            StorageMedium::Unknown
        );

        // Mutual cycle terminates cleanly without stack overflow.
        let cyc_a = make_dev("cyc-a", Some("0\n"));
        let cyc_b = make_dev("cyc-b", None);
        symlink(&cyc_b, cyc_a.join("slaves").join("cyc-b")).unwrap();
        symlink(&cyc_a, cyc_b.join("slaves").join("cyc-a")).unwrap();
        assert_eq!(
            probe_sysfs_medium_at(&cyc_a, MAX_SYSFS_SLAVE_DEPTH),
            StorageMedium::Unknown
        );

        // Self-cycle with own rotational=1 falls back to self.
        let self_cyc = make_dev("self-cyc", Some("1\n"));
        symlink(&self_cyc, self_cyc.join("slaves").join("self-cyc")).unwrap();
        assert_eq!(
            probe_sysfs_medium_at(&self_cyc, MAX_SYSFS_SLAVE_DEPTH),
            StorageMedium::Rotational
        );

        // Diamond DAG over shared SSD leaf must stay SolidState (not degrade to Unknown).
        let md_left = make_dev("md-left", None);
        let md_right = make_dev("md-right", None);
        symlink(&nvme0, md_left.join("slaves").join("nvme0n1")).unwrap();
        symlink(&nvme0, md_right.join("slaves").join("nvme0n1")).unwrap();
        let dm_diamond_ssd = make_dev("dm-diamond-ssd", None);
        symlink(&md_left, dm_diamond_ssd.join("slaves").join("md-left")).unwrap();
        symlink(&md_right, dm_diamond_ssd.join("slaves").join("md-right")).unwrap();
        assert_eq!(
            probe_sysfs_medium_at(&dm_diamond_ssd, MAX_SYSFS_SLAVE_DEPTH),
            StorageMedium::SolidState
        );

        // Depth limit stops traversal and returns Unknown instead of overflowing.
        assert_eq!(probe_sysfs_medium_at(&dm_nested, 1), StorageMedium::Unknown);
    }
}
