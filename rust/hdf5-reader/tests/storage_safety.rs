use std::fs::{File, OpenOptions};
use std::io::Write;
use std::sync::Arc;
use std::time::Duration;

use hdf5_reader::checksum::jenkins_lookup3;
use hdf5_reader::storage::{FileStorage, Storage};
use hdf5_reader::superblock::HDF5_MAGIC;
use hdf5_reader::{
    global_registry, AccessMode, ConsistencyPolicy, FileLockingMode, FileOpenPolicy,
    FilesystemKind, GuardError, Hdf5File, IoRetryPolicy, OpenOptions as H5OpenOptions, StorageMode,
};

fn build_v3_header_with_flags(consistency_flags: u8) -> Vec<u8> {
    let mut sb = Vec::with_capacity(48);
    sb.extend_from_slice(&HDF5_MAGIC);
    sb.push(3); // superblock v3
    sb.push(8); // offset size
    sb.push(8); // length size
    sb.push(consistency_flags);
    sb.extend_from_slice(&0u64.to_le_bytes()); // base_address
    sb.extend_from_slice(&u64::MAX.to_le_bytes()); // extension_address (undefined)
    sb.extend_from_slice(&64u64.to_le_bytes()); // eof_address
    sb.extend_from_slice(&48u64.to_le_bytes()); // root_object_header_address
    let csum = jenkins_lookup3(&sb[..44]);
    sb.extend_from_slice(&csum.to_le_bytes());
    sb.resize(64, 0);
    sb
}

#[test]
fn consistency_policy_handles_superblock_v3_writer_flags() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("swmr_active.h5");
    std::fs::write(&path, build_v3_header_with_flags(0x05)).unwrap();

    let ignore = Hdf5File::open_with_storage_mode(
        &path,
        StorageMode::File,
        H5OpenOptions::default().with_consistency_policy(ConsistencyPolicy::Ignore),
    )
    .unwrap();
    assert_eq!(ignore.superblock().consistency_flags, 0x05);
    assert_eq!(ignore.storage_kind(), "file");
    assert_eq!(ignore.file_locking_mode(), FileLockingMode::None);
    drop(ignore);

    let warn = Hdf5File::open_with_storage_mode(
        &path,
        StorageMode::File,
        H5OpenOptions::default().with_consistency_policy(ConsistencyPolicy::Warn),
    )
    .unwrap();
    drop(warn);

    let err = match Hdf5File::open_with_storage_mode(
        &path,
        StorageMode::File,
        H5OpenOptions::default().with_consistency_policy(ConsistencyPolicy::Error),
    ) {
        Ok(_) => panic!("expected SwmrWriterInProgress error"),
        Err(err) => err,
    };
    assert!(matches!(
        err,
        hdf5_reader::error::Error::Guard(GuardError::SwmrWriterInProgress { flags: 0x05 })
    ));

    let retry_err = match Hdf5File::open_with_storage_mode(
        &path,
        StorageMode::File,
        H5OpenOptions::default().with_consistency_policy(ConsistencyPolicy::Retry {
            max_attempts: 2,
            initial_backoff: Duration::from_millis(1),
        }),
    ) {
        Ok(_) => panic!("expected SwmrWriterInProgress error after retries"),
        Err(err) => err,
    };
    assert!(matches!(
        retry_err,
        hdf5_reader::error::Error::Guard(GuardError::SwmrWriterInProgress { flags: 0x05 })
    ));
}

#[test]
fn external_truncation_and_modification_trigger_snapshot_drift_errors() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("drift.bin");
    std::fs::write(&path, b"0123456789abcdef").unwrap();

    // Default mode: zero extra fstat on healthy reads; truncation triggers error on short read.
    let storage = FileStorage::open(&path).unwrap();
    assert_eq!(storage.read_range(0, 4).unwrap().as_ref(), b"0123");
    let writer = OpenOptions::new().write(true).open(&path).unwrap();
    writer.set_len(6).unwrap();
    drop(writer);

    let err = match storage.read_range(0, 16) {
        Ok(_) => panic!("expected FileModifiedExternally after external truncation"),
        Err(err) => err,
    };
    assert!(matches!(
        err,
        hdf5_reader::error::Error::Guard(GuardError::FileModifiedExternally { .. })
    ));
    drop(storage);

    // Strict mode detects in-place overwrite even when size is unchanged.
    std::fs::write(&path, b"aaaaaaaaaaaaaaaa").unwrap();
    let strict = FileStorage::open_with_policy(
        &path,
        FileOpenPolicy {
            locking: Some(FileLockingMode::None),
            retry: IoRetryPolicy::default(),
            strict_snapshot: true,
        },
    )
    .unwrap();
    std::thread::sleep(Duration::from_millis(20));
    let mut overwrite = OpenOptions::new().write(true).open(&path).unwrap();
    overwrite.write_all(b"bbbb").unwrap();
    overwrite.flush().unwrap();
    drop(overwrite);

    let err = match strict.read_range(0, 4) {
        Ok(_) => panic!("expected FileModifiedExternally under strict_snapshot"),
        Err(err) => err,
    };
    assert!(matches!(
        err,
        hdf5_reader::error::Error::Guard(GuardError::FileModifiedExternally { .. })
    ));
}

#[test]
fn file_storage_reports_diagnostics_and_releases_registry_lease_on_drop() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("diag.bin");
    std::fs::write(&path, b"abcdef").unwrap();

    let storage = FileStorage::open_with_policy(
        &path,
        FileOpenPolicy {
            locking: Some(FileLockingMode::None),
            retry: IoRetryPolicy {
                max_retries: 1,
                retry_estale: true,
                ..IoRetryPolicy::default()
            },
            strict_snapshot: false,
        },
    )
    .unwrap();
    assert_eq!(storage.storage_kind(), "file");
    assert_eq!(storage.file_locking_mode(), FileLockingMode::None);
    assert_ne!(storage.filesystem_kind().as_str(), "");
    let _ = FilesystemKind::Local.is_mmap_safe();

    let file = File::open(&path).unwrap();
    let id = io_guard::file_id_from_file(&file, Some(&path)).unwrap();
    assert!(matches!(
        global_registry().acquire(id.clone(), AccessMode::Write, "diag.bin"),
        Err(GuardError::ConcurrentAccess { .. })
    ));
    drop(storage);

    let writer_lease = global_registry()
        .acquire(id, AccessMode::Write, "diag.bin")
        .unwrap();
    drop(writer_lease);
    let _ = Arc::new(0u8);
}
