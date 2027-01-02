//! Cross-platform filesystem classification, in-process reader/writer
//! isolation, snapshot-drift checks, advisory file locking, SWMR consistency
//! policies, and bounded transient I/O retry helpers.

pub mod advice;
pub mod consistency;
pub mod fs_detect;
pub mod io_uring;
pub mod locking;
pub mod path;
pub mod reader;
pub mod registry;
pub mod retry;
pub mod snapshot;

pub use advice::{
    advise_file_prefetch, advise_file_release, advise_mmap_open, advise_mmap_prefetch,
    advise_mmap_release, apply_file_open_advice, page_size, set_file_nocache, CacheAdvice,
};
pub use consistency::{
    evaluate_consistency_policy, is_writer_in_progress, ConsistencyPolicy,
    HDF5_CONSISTENCY_SWMR_WRITE, HDF5_CONSISTENCY_WRITE_ACCESS,
};
#[cfg(target_os = "linux")]
pub use fs_detect::detect_storage_for_open_file_linux;
pub use fs_detect::{
    aggregate_windows_extent_media, classify_linux_fs_type, classify_macos_fs_name,
    classify_windows_drive_type, detect_device_is_rotational, detect_device_is_rotational_for_dev,
    detect_filesystem_for_file, detect_storage_medium, detect_storage_medium_for_dev,
    is_linux_offline_stub, is_linux_tape_fs_type, is_macos_dataless_flags,
    is_windows_offline_attributes, linux_mountinfo_is_tape, parse_macos_bsd_disk_name,
    parse_macos_medium_type, parse_sysfs_rotational, parse_windows_seek_penalty,
    parse_windows_volume_disk_extents, probe_sysfs_medium_at, recommend_io_concurrency,
    recommend_io_concurrency_for_medium, resolve_auto_storage_kind, sysfs_rotational_candidates,
    windows_volume_device_path, FilesystemKind, OfflineStoragePolicy, ResolvedStorageKind,
    StorageMedium, MACOS_SF_DATALESS, MAX_SYSFS_SLAVE_DEPTH, WINDOWS_FILE_ATTRIBUTE_OFFLINE,
    WINDOWS_FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS, WINDOWS_FILE_ATTRIBUTE_RECALL_ON_OPEN,
};
pub use io_uring::{
    IoUringDispatchMode, IoUringFallbackPolicy, IoUringFallbackReason, IoUringPrefetchConfig,
    IoUringPrefetcher, IoUringReadOutcome, IoUringTelemetrySnapshot,
    DEFAULT_IO_URING_MAX_BATCH_SIZE, DEFAULT_IO_URING_MAX_EINTR_RETRIES,
    DEFAULT_IO_URING_MAX_SQE_BYTES, DEFAULT_IO_URING_MIN_BATCH_RANGES,
    DEFAULT_IO_URING_QUEUE_DEPTH, MAX_IO_URING_SQE_BYTES,
};
pub use locking::{
    acquire_advisory_lock, parse_hdf5_file_locking_env, resolve_file_locking_mode,
    AdvisoryLockGuard, FileLockingMode, LockSyscalls, HDF5_USE_FILE_LOCKING_ENV,
};
pub use path::{
    display_clean_path, is_windows_extended_prefix_utf16, is_windows_transient_lock_code,
    is_windows_transient_lock_error, normalize_open_path, normalize_windows_path_utf16,
    open_options_for_path, open_readonly_shared, publish_exclusive_temp_file,
    replace_file_with_retry, replace_file_with_retry_fn, strip_windows_extended_prefix_str,
    AtomicReplacePolicy, WINDOWS_EXTENDED_PATH_THRESHOLD_UTF16, WINDOWS_FILE_SHARE_ALL,
};
pub use reader::{guard_mmap_file, FileOpenPolicy, MmapGuards, PositionalReader};
pub use registry::{
    file_id_from_file, global_registry, guard_writer_file, open_write_without_truncate,
    open_writer_for_append, open_writer_for_exclusive_create, open_writer_for_overwrite,
    AccessMode, FileAccessLease, FileAccessRegistry, FileId, WriterGuards,
};
pub use retry::{
    is_eagain_error, is_eintr_error, is_estale_error, open_file_with_retry,
    read_exact_at_uninit_with_policy, read_exact_at_with_policy, read_ranges_preadv_with_policy,
    retry_io, IoRetryPolicy,
};
pub use snapshot::{check_snapshot, FileSnapshot, OpenMetadata};

/// Errors produced by `io-guard` safety, locking, and consistency checks.
#[derive(Debug, thiserror::Error)]
pub enum GuardError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("concurrent {requested} access conflicts with active {existing} handle on '{path}'")]
    ConcurrentAccess {
        path: String,
        requested: AccessMode,
        existing: &'static str,
    },

    #[error("file modified externally while open ('{path}'): {reason}")]
    FileModifiedExternally { path: String, reason: String },

    #[error("HDF5 SWMR write-in-progress flag is set (consistency_flags={flags:#x})")]
    SwmrWriterInProgress { flags: u32 },

    #[error("file locking ({mode:?}) failed: {source}")]
    LockFailed {
        mode: FileLockingMode,
        #[source]
        source: std::io::Error,
    },

    #[error("invalid I/O policy: {0}")]
    InvalidPolicy(String),

    #[error("refusing to access offline/archival storage file '{path}' (storage_medium={medium}) under offline_storage_policy='fail_fast'")]
    OfflineStorageRejected { path: String, medium: &'static str },
}

pub type Result<T> = std::result::Result<T, GuardError>;
