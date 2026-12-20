#![cfg(feature = "netcdf4")]

use hdf5_writer::Hdf5Appender;
use netcdf_reader::{FileLockingMode, GuardError, NcFile, NcOpenOptions, NcStorageMode};
use netcdf_writer::{
    Nc4Appender, NcFileBuilder, NcWriteFormat, NcWriteOptions, StreamingNcSchema,
    StreamingNetcdfWriter,
};

fn write_sample_nc4(path: &std::path::Path) {
    let mut builder = NcFileBuilder::new();
    let time = builder.add_unlimited_dimension("time").unwrap();
    let x = builder.add_dimension("x", 4).unwrap();
    let v = builder.add_variable::<f32>("temp", &[time, x]).unwrap();
    builder.set_variable_chunking(v, [2, 4]).unwrap();
    let data: Vec<f32> = (0..8).map(|i| i as f32).collect();
    builder.write_variable(v, &data).unwrap();
    let (_, bytes) = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();
    std::fs::write(path, bytes).unwrap();
}

fn write_sample_classic(path: &std::path::Path) {
    let mut builder = NcFileBuilder::new();
    let x = builder.add_dimension("x", 4).unwrap();
    let v = builder.add_variable::<f32>("temp", &[x]).unwrap();
    builder
        .write_variable(v, &[1.0_f32, 2.0, 3.0, 4.0])
        .unwrap();
    let (_, bytes) = builder
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Classic,
        })
        .unwrap();
    std::fs::write(path, bytes).unwrap();
}

fn sample_schema() -> StreamingNcSchema {
    let mut schema = StreamingNcSchema::new();
    let x = schema.add_dimension("x", 4).unwrap();
    let _v = schema.add_variable::<f32>("temp", &[x]).unwrap();
    schema
}

#[test]
fn nc4_reader_blocks_concurrent_appenders_and_overwrite_writers_across_links() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("sample.nc");
    write_sample_nc4(&path);
    let original_bytes = std::fs::read(&path).unwrap();

    let hard = dir.path().join("sample_hard.nc");
    std::fs::hard_link(&path, &hard).unwrap();
    #[cfg(unix)]
    let sym = {
        let s = dir.path().join("sample_sym.nc");
        std::os::unix::fs::symlink(&path, &s).unwrap();
        s
    };

    let reader = NcFile::open_with_options(
        &path,
        NcOpenOptions::default()
            .with_storage_mode(NcStorageMode::Auto)
            .with_file_locking(FileLockingMode::None),
    )
    .unwrap();
    assert_eq!(reader.storage_kind(), "file");
    assert_eq!(reader.file_locking_mode(), FileLockingMode::None);

    // Concurrent second reader is permitted.
    let reader2 = NcFile::open(&hard).unwrap();
    assert_eq!(reader2.read_variable::<f32>("temp").unwrap().len(), 8);

    // In-place appenders fail fast against live readers (direct, hardlink, symlink).
    assert!(matches!(
        Nc4Appender::open_path(&path),
        Err(netcdf_writer::Error::Guard(
            GuardError::ConcurrentAccess { .. }
        ))
    ));
    assert!(matches!(
        Nc4Appender::open_path(&hard),
        Err(netcdf_writer::Error::Guard(
            GuardError::ConcurrentAccess { .. }
        ))
    ));
    assert!(matches!(
        Hdf5Appender::open_path(&path),
        Err(hdf5_writer::Error::Guard(
            GuardError::ConcurrentAccess { .. }
        ))
    ));
    #[cfg(unix)]
    assert!(matches!(
        Nc4Appender::open_path(&sym),
        Err(netcdf_writer::Error::Guard(
            GuardError::ConcurrentAccess { .. }
        ))
    ));

    // Overwrite streaming writer rejects active readers WITHOUT truncating the file.
    assert!(matches!(
        StreamingNetcdfWriter::create_path(
            &path,
            sample_schema(),
            NcWriteOptions {
                format: NcWriteFormat::Classic,
            },
        ),
        Err(netcdf_writer::Error::Guard(
            GuardError::ConcurrentAccess { .. }
        ))
    ));
    assert_eq!(std::fs::read(&path).unwrap(), original_bytes);

    drop(reader2);
    // Still blocked while first reader remains live.
    assert!(matches!(
        Nc4Appender::open_path(&path),
        Err(netcdf_writer::Error::Guard(
            GuardError::ConcurrentAccess { .. }
        ))
    ));

    drop(reader);

    // Once all readers drop, writer succeeds and blocks new readers until finish/drop.
    let appender = Nc4Appender::open_path_with_locking(&path, FileLockingMode::BestEffort).unwrap();
    assert_eq!(appender.file_locking_mode(), FileLockingMode::BestEffort);
    assert!(matches!(
        NcFile::open(&path),
        Err(netcdf_reader::Error::Guard(
            GuardError::ConcurrentAccess { .. }
        ))
    ));
    let file = appender.finish().unwrap();
    drop(file);

    // Reopening as reader succeeds cleanly after writer finishes.
    let reopened = NcFile::open(&path).unwrap();
    assert_eq!(reopened.read_variable::<f32>("temp").unwrap().len(), 8);
}

#[test]
fn classic_reader_blocks_overwrite_writer_and_cleans_up_on_drop() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("classic.nc");
    write_sample_classic(&path);
    let original = std::fs::read(&path).unwrap();

    let reader = NcFile::open(&path).unwrap();
    assert_eq!(reader.storage_kind(), "file");
    assert!(matches!(
        StreamingNetcdfWriter::create_path(
            &path,
            sample_schema(),
            NcWriteOptions {
                format: NcWriteFormat::Classic,
            },
        ),
        Err(netcdf_writer::Error::Guard(
            GuardError::ConcurrentAccess { .. }
        ))
    ));
    assert_eq!(std::fs::read(&path).unwrap(), original);
    drop(reader);

    let writer = StreamingNetcdfWriter::create_path(
        &path,
        sample_schema(),
        NcWriteOptions {
            format: NcWriteFormat::Classic,
        },
    )
    .unwrap();
    assert!(matches!(
        NcFile::open(&path),
        Err(netcdf_reader::Error::Guard(
            GuardError::ConcurrentAccess { .. }
        ))
    ));
    let _ = writer.file_locking_mode();
    let _ = writer.finish().unwrap();

    let reopened = NcFile::open(&path).unwrap();
    assert_eq!(reopened.read_variable::<f32>("temp").unwrap().len(), 4);
}
