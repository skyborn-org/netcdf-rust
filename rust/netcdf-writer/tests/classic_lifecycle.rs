use std::fs::OpenOptions;
use std::io::{Read, Seek, SeekFrom};
use std::time::Instant;

use netcdf_core::{NcAttrValue, NcAttribute, NcFormat};
use netcdf_reader::NcFile;
use netcdf_writer::{
    ClassicEditorConfig, ClassicEnddefParams, ClassicFileEditor, ClassicRecordSlice, LayoutHints,
    NcFileBuilder, NcWriteFormat, NcWriteOptions,
};

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3u64);
    }
    hash
}

fn build_classic_with_hints(format: NcWriteFormat, hints: LayoutHints, nrecs: u64) -> Vec<u8> {
    let mut b = NcFileBuilder::new();
    let time = b.add_unlimited_dimension("time").unwrap();
    let x = b.add_dimension("x", 16).unwrap();
    let lat = b.add_variable::<f64>("lat", &[x]).unwrap();
    let temp = b.add_variable::<f32>("temp", &[time, x]).unwrap();
    b.add_attribute("title", NcAttrValue::Chars("classic-lifecycle".into()))
        .unwrap();
    b.add_variable_attribute(lat, "units", NcAttrValue::Chars("degrees_north".into()))
        .unwrap();
    b.add_variable_attribute(temp, "units", NcAttrValue::Chars("K".into()))
        .unwrap();
    let lat_vals: Vec<f64> = (0..16).map(|i| -75.0 + i as f64 * 10.0).collect();
    b.write_variable(lat, &lat_vals).unwrap();
    let temp_vals: Vec<f32> = (0..(nrecs as usize * 16))
        .map(|i| 250.0 + i as f32 * 0.25)
        .collect();
    b.write_variable(temp, &temp_vals).unwrap();
    b.set_layout_hints(hints);
    let (_fmt, bytes) = b.to_vec(NcWriteOptions { format }).unwrap();
    bytes
}

#[test]
fn classic_slack_hints_and_hundred_attr_in_place_edits() {
    let dir = tempfile::tempdir().unwrap();
    for (label, fmt, expected_fmt) in [
        ("cdf1", NcWriteFormat::Classic, NcFormat::Classic),
        ("cdf2", NcWriteFormat::Offset64, NcFormat::Offset64),
        ("cdf5", NcWriteFormat::Cdf5, NcFormat::Cdf5),
    ] {
        let hints = LayoutHints::default()
            .header_min_free(16 * 1024)
            .nc_var_align_size(512)
            .var_min_free(1024)
            .nc_record_align_size(1024);
        let bytes = build_classic_with_hints(fmt, hints, 4);
        let path = dir.path().join(format!("{label}.nc"));
        std::fs::write(&path, &bytes).unwrap();

        let mut editor = ClassicFileEditor::open_path(&path).unwrap();
        assert_eq!(editor.format(), expected_fmt);
        let orig_data_start = editor.data_start();
        assert!(
            editor.header_slack() >= 16 * 1024,
            "{label}: expected >= 16 KiB header slack, got {}",
            editor.header_slack()
        );
        assert_eq!(orig_data_start % 512, 0, "{label}: var_align violated");

        // Snapshot exact raw data payload bytes before edits.
        let mut raw_before = vec![0u8; bytes.len() - orig_data_start as usize];
        let mut rf = std::fs::File::open(&path).unwrap();
        rf.seek(SeekFrom::Start(orig_data_start)).unwrap();
        rf.read_exact(&mut raw_before).unwrap();
        let hash_before = fnv1a64(&raw_before);

        editor.redef().unwrap();
        assert!(editor.in_define_mode());
        let mut total_written = 0u64;
        for i in 0..100usize {
            let outcome = editor
                .set_attribute(
                    None,
                    NcAttribute {
                        name: format!("meta_{i:03}"),
                        value: NcAttrValue::Chars(format!("val_{i:03}")),
                    },
                )
                .unwrap();
            assert!(outcome.in_place, "{label}: attr {i} triggered rewrite");
            total_written += outcome.bytes_written;
        }
        let end = editor.enddef(ClassicEnddefParams::default()).unwrap();
        assert!(end.in_place, "{label}: enddef triggered rewrite");
        total_written += end.bytes_written;
        assert_eq!(editor.data_start(), orig_data_start);
        assert!(total_written < 1024 * 1024);

        // Equal-width name-only rename patch.
        let eq = editor.rename_variable("temp", "tair").unwrap();
        assert!(eq.in_place);
        assert!(eq.name_only_patch);
        let eq_dim = editor.rename_dimension("x", "y").unwrap();
        assert!(eq_dim.in_place);
        assert!(eq_dim.name_only_patch);
        let eq_attr = editor
            .rename_attribute(Some("tair"), "units", "scale")
            .unwrap();
        assert!(eq_attr.in_place);

        // Shorter rename + delete attribute stay in place.
        let sh = editor.rename_variable("tair", "t").unwrap();
        assert!(sh.in_place);
        let (removed, del_out) = editor.delete_attribute(None, "meta_050").unwrap();
        assert!(removed);
        assert!(del_out.unwrap().in_place);

        // Longer rename fits inside remaining slack.
        let lg = editor.rename_variable("t", "temperature_2m").unwrap();
        assert!(lg.in_place);

        editor.flush().unwrap();
        editor.sync().unwrap();
        drop(editor.finish().unwrap());

        // Raw data bytes after data_start must be bit-for-bit unchanged.
        let mut raw_after = vec![0u8; raw_before.len()];
        let mut rf2 = std::fs::File::open(&path).unwrap();
        rf2.seek(SeekFrom::Start(orig_data_start)).unwrap();
        rf2.read_exact(&mut raw_after).unwrap();
        assert_eq!(
            fnv1a64(&raw_after),
            hash_before,
            "{label}: data bytes mutated"
        );

        let reader = NcFile::open(&path).unwrap();
        assert!(reader.global_attribute("meta_000").is_ok());
        assert!(reader.global_attribute("meta_099").is_ok());
        assert!(reader.global_attribute("meta_050").is_err());
        let var = reader.variable("temperature_2m").unwrap();
        assert_eq!(var.dimensions[1].name, "y");
        assert!(var.attribute("scale").is_some());
        let vals = reader.read_variable::<f32>("temperature_2m").unwrap();
        assert_eq!(vals.len(), 64);
        assert_eq!(vals.as_slice().unwrap()[0], 250.0);
        assert_eq!(vals.as_slice().unwrap()[63], 250.0 + 63.0 * 0.25);
    }
}

#[test]
fn classic_rewrite_fallback_and_record_append_and_diskless() {
    let dir = tempfile::tempdir().unwrap();
    // Minimal header without slack forces safe streaming rewrite on large attr growth.
    let bytes = build_classic_with_hints(NcWriteFormat::Classic, LayoutHints::default(), 2);
    let path = dir.path().join("grow.nc");
    std::fs::write(&path, &bytes).unwrap();

    let mut editor = ClassicFileEditor::open_path(&path).unwrap();
    let orig_data_start = editor.data_start();
    let big_val = "X".repeat(2048);
    let out = editor
        .set_attribute(
            None,
            NcAttribute {
                name: "long_history".into(),
                value: NcAttrValue::Chars(big_val.clone()),
            },
        )
        .unwrap();
    assert!(
        !out.in_place,
        "expected safe rewrite fallback when slack exceeded"
    );
    assert!(editor.data_start() > orig_data_start);

    // Append 2 records: only numrecs header bytes patched (not full header).
    let rec_buf: Vec<u8> = (32..64usize)
        .flat_map(|i| (250.0 + i as f32 * 0.25).to_be_bytes())
        .collect();
    let slices = [ClassicRecordSlice::from_be_bytes(
        "temp",
        netcdf_core::NcType::Float,
        &rec_buf,
    )];
    let new_nrecs = editor.append_records(2, &slices).unwrap();
    assert_eq!(new_nrecs, 4);
    drop(editor.finish().unwrap());

    let reader = NcFile::open(&path).unwrap();
    assert_eq!(
        reader
            .global_attribute("long_history")
            .unwrap()
            .value
            .as_string()
            .as_deref(),
        Some(big_val.as_str())
    );
    let vals = reader.read_variable::<f32>("temp").unwrap();
    assert_eq!(vals.shape(), &[4, 16]);
    assert_eq!(vals.as_slice().unwrap()[63], 250.0 + 63.0 * 0.25);

    // Diskless + persist mode without touching disk until persist_to.
    let diskless_path = dir.path().join("diskless.nc");
    let mut db = NcFileBuilder::new();
    let dx = db.add_dimension("x", 4).unwrap();
    let dv = db.add_variable::<f32>("v", &[dx]).unwrap();
    db.write_variable(dv, &[1.0f32, 2.0, 3.0, 4.0]).unwrap();
    let mut mem = ClassicFileEditor::create_diskless_persist(
        &diskless_path,
        &db,
        NcWriteOptions {
            format: NcWriteFormat::Classic,
        },
        ClassicEditorConfig::default(),
    )
    .unwrap();
    assert!(!diskless_path.exists());
    mem.set_attribute(
        None,
        NcAttribute {
            name: "source".into(),
            value: NcAttrValue::Chars("in-memory".into()),
        },
    )
    .unwrap();
    let persisted = mem.finish_diskless().unwrap();
    assert!(diskless_path.exists());
    assert_eq!(std::fs::read(&diskless_path).unwrap(), persisted);
    let r2 = NcFile::open(&diskless_path).unwrap();
    assert_eq!(
        r2.global_attribute("source")
            .unwrap()
            .value
            .as_string()
            .as_deref(),
        Some("in-memory")
    );
}

#[test]
#[ignore = "10 GiB sparse padded Classic benchmark; run explicitly with --ignored --nocapture"]
fn bench_classic_padded_hundred_attrs() {
    let dir = tempfile::tempdir().unwrap();
    let hints = LayoutHints::default()
        .header_min_free(16 * 1024)
        .nc_var_align_size(4096)
        .nc_record_align_size(4096);
    let header_bytes = build_classic_with_hints(NcWriteFormat::Offset64, hints, 2);
    let path = dir.path().join("padded_10g.nc");
    std::fs::write(&path, &header_bytes).unwrap();
    // Extend sparse file to 10 GiB logical size to mirror real large-file rewrite cost.
    let target_len = 10u64 * 1024 * 1024 * 1024;
    let f = OpenOptions::new().write(true).open(&path).unwrap();
    f.set_len(target_len).unwrap();
    drop(f);

    let mut editor = ClassicFileEditor::open_path(&path).unwrap();
    let start = Instant::now();
    editor.redef().unwrap();
    let mut written = 0u64;
    for i in 0..100usize {
        let out = editor
            .set_attribute(
                None,
                NcAttribute {
                    name: format!("attr_{i:03}"),
                    value: NcAttrValue::Chars(format!("v{i:03}")),
                },
            )
            .unwrap();
        assert!(out.in_place);
        written += out.bytes_written;
    }
    let end = editor.enddef(ClassicEnddefParams::default()).unwrap();
    assert!(end.in_place);
    written += end.bytes_written;
    editor.sync().unwrap();
    let elapsed = start.elapsed();
    println!(
        "CLASSIC_100_ATTRS_IN_PLACE elapsed_ms={:.3} bytes_written={} logical_file_bytes={}",
        elapsed.as_secs_f64() * 1000.0,
        written,
        target_len
    );
    assert!(
        elapsed.as_millis() < 100,
        "expected <100 ms, got {elapsed:?}"
    );
    assert!(
        written < 1024 * 1024,
        "expected <1 MiB written, got {written}"
    );
}

#[test]
fn classic_diskless_shrink_sync_persist_and_rollback_on_io_error() {
    use std::io::{Cursor, Seek, Write};
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    };

    // 1. Diskless shrink rewrite truncates stale trailing bytes.
    let bytes = build_classic_with_hints(NcWriteFormat::Classic, LayoutHints::default(), 2);
    let mut mem = ClassicFileEditor::open_bytes(bytes, ClassicEditorConfig::default()).unwrap();
    let big_val = "Z".repeat(4096);
    mem.set_attribute(
        None,
        NcAttribute {
            name: "big_attr".into(),
            value: NcAttrValue::Chars(big_val),
        },
    )
    .unwrap();
    let expanded_len = mem.as_bytes().len();
    assert!(expanded_len > 4096);
    mem.redef().unwrap();
    let (removed, _) = mem.delete_attribute(None, "big_attr").unwrap();
    assert!(removed);
    let shrink_out = mem
        .enddef(ClassicEnddefParams {
            v_align: 512,
            ..ClassicEnddefParams::default()
        })
        .unwrap();
    assert!(
        !shrink_out.in_place,
        "expected rewrite fallback on v_align mismatch"
    );
    let shrunk_len = mem.as_bytes().len();
    assert!(
        shrunk_len < expanded_len,
        "expected diskless shrink rewrite ({expanded_len} -> {shrunk_len})"
    );
    assert_eq!(shrunk_len as u64, shrink_out.bytes_written);
    let reopened = NcFile::from_bytes(mem.as_bytes()).unwrap();
    assert!(reopened.global_attribute("big_attr").is_err());
    assert_eq!(
        reopened.read_variable::<f32>("temp").unwrap().shape(),
        &[2, 16]
    );

    // 2. create_diskless_persist: sync() persists atomically to persist_path.
    let dir = tempfile::tempdir().unwrap();
    let persist_path = dir.path().join("sync_persist.nc");
    let mut db = NcFileBuilder::new();
    let dx = db.add_dimension("x", 4).unwrap();
    let dv = db.add_variable::<f32>("v", &[dx]).unwrap();
    db.write_variable(dv, &[10.0f32, 20.0, 30.0, 40.0]).unwrap();
    let mut pmem = ClassicFileEditor::create_diskless_persist(
        &persist_path,
        &db,
        NcWriteOptions {
            format: NcWriteFormat::Classic,
        },
        ClassicEditorConfig::default(),
    )
    .unwrap();
    assert!(!persist_path.exists());
    pmem.set_attribute(
        None,
        NcAttribute {
            name: "persist_state".into(),
            value: NcAttrValue::Chars("synced".into()),
        },
    )
    .unwrap();
    pmem.sync().unwrap();
    assert!(persist_path.exists());
    assert_eq!(std::fs::read(&persist_path).unwrap(), pmem.as_bytes());
    let synced_reader = NcFile::open(&persist_path).unwrap();
    assert_eq!(
        synced_reader
            .global_attribute("persist_state")
            .unwrap()
            .value
            .as_string()
            .as_deref(),
        Some("synced")
    );

    // 3. Failed write rolls back in-memory header metadata cleanly.
    use std::sync::Mutex;
    #[derive(Clone)]
    struct FailWriteSink {
        inner: Arc<Mutex<Cursor<Vec<u8>>>>,
        fail: Arc<AtomicBool>,
    }
    impl Read for FailWriteSink {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            self.inner.lock().unwrap().read(buf)
        }
    }
    impl Seek for FailWriteSink {
        fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
            self.inner.lock().unwrap().seek(pos)
        }
    }
    impl Write for FailWriteSink {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            if self.fail.load(Ordering::SeqCst) {
                return Err(std::io::Error::other("injected write failure"));
            }
            self.inner.lock().unwrap().write(buf)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            self.inner.lock().unwrap().flush()
        }
    }

    let init_bytes = build_classic_with_hints(
        NcWriteFormat::Classic,
        LayoutHints::default().header_min_free(4096),
        2,
    );
    let fail = Arc::new(AtomicBool::new(false));
    let shared = Arc::new(Mutex::new(Cursor::new(init_bytes)));
    let sink = FailWriteSink {
        inner: Arc::clone(&shared),
        fail: Arc::clone(&fail),
    };
    let mut ed = ClassicFileEditor::open_with_config(sink, ClassicEditorConfig::default()).unwrap();
    fail.store(true, Ordering::SeqCst);
    assert!(ed
        .set_attribute(
            None,
            NcAttribute {
                name: "phantom".into(),
                value: NcAttrValue::Chars("should-rollback".into()),
            },
        )
        .is_err());
    assert!(ed.rename_variable("temp", "tbad").is_err());
    assert!(ed.delete_attribute(None, "title").is_err());
    fail.store(false, Ordering::SeqCst);
    ed.set_attribute(
        None,
        NcAttribute {
            name: "after_recovery".into(),
            value: NcAttrValue::Chars("ok".into()),
        },
    )
    .unwrap();
    ed.sync().unwrap();
    drop(ed);
    let final_bytes = shared.lock().unwrap().get_ref().clone();
    let after = NcFile::from_bytes(&final_bytes).unwrap();
    assert!(after.global_attribute("after_recovery").is_ok());
    assert!(after.global_attribute("phantom").is_err());
    assert!(after.global_attribute("title").is_ok());
    assert!(after.variable("temp").is_ok());
    assert!(after.variable("tbad").is_err());
}

#[test]
fn classic_editor_rejects_invalid_names_and_huge_attr_count() {
    let init = build_classic_with_hints(NcWriteFormat::Classic, LayoutHints::default(), 2);
    let mut ed = ClassicFileEditor::open_with_config(
        std::io::Cursor::new(init.clone()),
        ClassicEditorConfig::default(),
    )
    .unwrap();
    for bad in ["trail ", "a/b", "bad\x01name", "del\x7fname"] {
        assert!(
            ed.rename_variable("temp", bad).is_err(),
            "expected invalid name rejection for {bad:?}"
        );
    }

    // Corrupt global attribute count in CDF-1 header to a huge value.
    // Layout: magic(4) + numrecs(4) + dim_tag(4) + dim_count(4) + dims...
    let mut corrupt = init;
    // Locate NC_ATTRIBUTE (0x0000000C) in the header.
    let attr_tag_pos = corrupt
        .windows(4)
        .position(|w| w == 12u32.to_be_bytes())
        .unwrap();
    corrupt[attr_tag_pos + 4..attr_tag_pos + 8].copy_from_slice(&0x7FFF_FFFFu32.to_be_bytes());
    assert!(
        ClassicFileEditor::open_with_config(
            std::io::Cursor::new(corrupt),
            ClassicEditorConfig::default()
        )
        .is_err(),
        "corrupt oversized attribute count must fail cleanly without OOM"
    );
}

fn assert_concurrent_read_and_write_blocked(
    path: &std::path::Path,
    locking: io_guard::FileLockingMode,
) {
    assert!(
        matches!(
            NcFile::open(path),
            Err(netcdf_reader::Error::Guard(
                io_guard::GuardError::ConcurrentAccess {
                    requested: io_guard::AccessMode::Read,
                    existing: "writer",
                    ..
                }
            ))
        ),
        "expected ConcurrentAccess when opening reader on rewritten file"
    );
    assert!(
        matches!(
            ClassicFileEditor::open_path_with_locking(
                path,
                locking,
                ClassicEditorConfig::default()
            ),
            Err(netcdf_writer::Error::Guard(
                io_guard::GuardError::ConcurrentAccess {
                    requested: io_guard::AccessMode::Write,
                    existing: "writer",
                    ..
                }
            ))
        ),
        "expected ConcurrentAccess when opening second writer on rewritten file"
    );
}

fn trigger_streaming_rewrite(editor: &mut ClassicFileEditor<std::fs::File>) {
    let out = editor
        .set_attribute(
            None,
            NcAttribute {
                name: "long_history".into(),
                value: NcAttrValue::Chars("R".repeat(2048)),
            },
        )
        .unwrap();
    assert!(
        !out.in_place,
        "expected out-of-place streaming rewrite when header slack is exceeded"
    );
}

#[test]
fn classic_streaming_rewrite_rotates_lease_to_new_inode() {
    use io_guard::{file_id_from_file, global_registry, AccessMode, FileLockingMode, GuardError};

    let dir = tempfile::tempdir().unwrap();
    let bytes = build_classic_with_hints(NcWriteFormat::Classic, LayoutHints::default(), 2);
    let path = dir.path().join("rewrite_lease.nc");
    std::fs::write(&path, &bytes).unwrap();

    // On Unix, keep an unguarded raw fd pinned to the original inode so no
    // parallel test can recycle `old_id` while this test inspects the registry.
    #[cfg(unix)]
    let _pin_old = std::fs::File::open(&path).unwrap();
    let old_id = file_id_from_file(&std::fs::File::open(&path).unwrap(), Some(&path)).unwrap();

    let mut editor = ClassicFileEditor::open_path_with_locking(
        &path,
        FileLockingMode::None,
        ClassicEditorConfig::default(),
    )
    .unwrap();
    trigger_streaming_rewrite(&mut editor);

    let new_id = file_id_from_file(&std::fs::File::open(&path).unwrap(), Some(&path)).unwrap();
    assert_ne!(
        new_id, old_id,
        "streaming rewrite must replace target with a new inode"
    );

    // Old unlinked inode lease must already be released.
    let old_probe = global_registry()
        .acquire(old_id, AccessMode::Write, "old-inode")
        .expect("old unlinked inode lease must be released before replace");
    drop(old_probe);

    // New inode must hold the exclusive writer lease and block concurrent opens.
    assert!(matches!(
        global_registry().acquire(new_id.clone(), AccessMode::Read, "new-inode"),
        Err(GuardError::ConcurrentAccess {
            requested: AccessMode::Read,
            existing: "writer",
            ..
        })
    ));
    assert_concurrent_read_and_write_blocked(&path, FileLockingMode::None);

    // Unrelated sibling file opens cleanly with no stale lease collision.
    let other = dir.path().join("other.nc");
    std::fs::write(&other, &bytes).unwrap();
    let other_ed = ClassicFileEditor::open_path_with_locking(
        &other,
        FileLockingMode::None,
        ClassicEditorConfig::default(),
    )
    .unwrap();
    drop(other_ed.finish().unwrap());

    drop(editor.finish().unwrap());

    // Closing the editor releases the replacement inode lease cleanly.
    let after_finish = global_registry()
        .acquire(new_id, AccessMode::Write, "new-inode-after-finish")
        .expect("new inode lease must be released when editor finishes");
    drop(after_finish);
}

#[test]
fn classic_streaming_rewrite_preserves_advisory_locking() {
    use io_guard::locking::{is_lock_contention, try_lock_file_nb, unlock_file};
    use io_guard::{file_id_from_file, global_registry, AccessMode, FileLockingMode};

    let dir = tempfile::tempdir().unwrap();
    let bytes = build_classic_with_hints(NcWriteFormat::Classic, LayoutHints::default(), 2);

    fn open_rw(path: &std::path::Path) -> std::fs::File {
        OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .unwrap()
    }

    for mode in [
        FileLockingMode::AdvisoryExclusive,
        FileLockingMode::BestEffort,
    ] {
        let path = dir.path().join(format!("locked_{}.nc", mode.as_str()));
        std::fs::write(&path, &bytes).unwrap();

        #[cfg(unix)]
        let pin_old = open_rw(&path);
        let old_id = file_id_from_file(&std::fs::File::open(&path).unwrap(), Some(&path)).unwrap();

        let mut editor =
            ClassicFileEditor::open_path_with_locking(&path, mode, ClassicEditorConfig::default())
                .unwrap();

        let probe_before = open_rw(&path);
        let err_before = try_lock_file_nb(&probe_before, true).unwrap_err();
        assert!(
            is_lock_contention(&err_before),
            "{mode:?}: expected lock contention before rewrite, got {err_before:?}"
        );
        drop(probe_before);

        trigger_streaming_rewrite(&mut editor);

        let new_id = file_id_from_file(&std::fs::File::open(&path).unwrap(), Some(&path)).unwrap();
        assert_ne!(new_id, old_id, "{mode:?}: expected replacement inode");

        // Old inode lease and advisory lock must both have been released.
        let old_probe = global_registry()
            .acquire(old_id, AccessMode::Write, "old-locked-inode")
            .expect("old inode lease must be released after rewrite");
        drop(old_probe);
        #[cfg(unix)]
        {
            try_lock_file_nb(&pin_old, true)
                .expect("old inode advisory lock must be released on rewrite");
            unlock_file(&pin_old);
        }

        // Replaced inode must carry both the registry lease and advisory lock.
        assert_concurrent_read_and_write_blocked(&path, mode);
        let probe_after_rewrite = open_rw(&path);
        let err_after = try_lock_file_nb(&probe_after_rewrite, true).unwrap_err();
        assert!(
            is_lock_contention(&err_after),
            "{mode:?}: expected lock contention on rewritten inode, got {err_after:?}"
        );
        drop(probe_after_rewrite);

        drop(editor.finish().unwrap());

        // Finishing releases both the lock and the registry lease.
        let probe_after_finish = open_rw(&path);
        try_lock_file_nb(&probe_after_finish, true)
            .expect("advisory lock must be released after finish");
        unlock_file(&probe_after_finish);
        let lease_after_finish = global_registry()
            .acquire(new_id, AccessMode::Write, "new-locked-inode-after-finish")
            .expect("new inode lease must be released after finish");
        drop(lease_after_finish);
    }
}

#[test]
fn classic_lifecycle_parses_headers_over_64kib_across_cdf1_cdf2_cdf5() {
    let dir = tempfile::tempdir().unwrap();
    for (label, fmt, expected_fmt) in [
        ("cdf1_big", NcWriteFormat::Classic, NcFormat::Classic),
        ("cdf2_big", NcWriteFormat::Offset64, NcFormat::Offset64),
        ("cdf5_big", NcWriteFormat::Cdf5, NcFormat::Cdf5),
    ] {
        let mut b = NcFileBuilder::new();
        let x = b.add_dimension("x", 4).unwrap();
        let v = b.add_variable::<i32>("val", &[x]).unwrap();
        b.write_variable(v, &[10_i32, 20, 30, 40]).unwrap();
        // > 5,600 short global attributes push every CDF-1/2/5 header cleanly past 64 KiB.
        for i in 0..5600usize {
            b.add_attribute(format!("a{i:04}"), NcAttrValue::Ints(vec![i as i32]))
                .unwrap();
        }
        let (_fmt, bytes) = b.to_vec(NcWriteOptions { format: fmt }).unwrap();
        assert!(
            bytes.len() > 80 * 1024,
            "{label}: expected >80 KiB header file, got {} bytes",
            bytes.len()
        );
        let path = dir.path().join(format!("{label}.nc"));
        std::fs::write(&path, &bytes).unwrap();

        let mut editor = ClassicFileEditor::open_path(&path).expect(label);
        assert_eq!(editor.format(), expected_fmt);
        assert_eq!(editor.global_attributes().len(), 5600);
        editor.redef().unwrap();
        editor
            .set_attribute(
                None,
                NcAttribute {
                    name: "added_after_open".into(),
                    value: NcAttrValue::Chars("ok".into()),
                },
            )
            .unwrap();
        editor.enddef(ClassicEnddefParams::default()).unwrap();
        editor.finish().unwrap();

        let reopened = NcFile::open(&path).unwrap();
        assert_eq!(reopened.format(), expected_fmt);
        assert_eq!(reopened.global_attributes().unwrap().len(), 5601);
        assert_eq!(
            reopened
                .read_variable::<i32>("val")
                .unwrap()
                .as_slice()
                .unwrap(),
            &[10, 20, 30, 40]
        );

        // Truncating the header mid-stream must still fail cleanly with InvalidDefinition.
        let trunc_path = dir.path().join(format!("{label}_trunc.nc"));
        std::fs::write(&trunc_path, &bytes[..70 * 1024]).unwrap();
        let err = match ClassicFileEditor::open_path(&trunc_path) {
            Ok(_) => panic!("{label}: expected error on truncated header"),
            Err(err) => err,
        };
        assert!(
            matches!(err, netcdf_writer::Error::InvalidDefinition(_)),
            "{label}: expected InvalidDefinition, got {err:?}"
        );
    }
}

#[test]
fn classic_streaming_numrecs_preserves_records_across_append_and_redef() {
    let dir = tempfile::tempdir().unwrap();
    for (label, fmt, sentinel) in [
        ("cdf1_stream", NcWriteFormat::Classic, u32::MAX as u64),
        ("cdf2_stream", NcWriteFormat::Offset64, u32::MAX as u64),
        ("cdf5_stream", NcWriteFormat::Cdf5, u64::MAX),
    ] {
        // Build a file with 3 records and minimal slack (forces rewrite fallback on large attr).
        let mut bytes = build_classic_with_hints(fmt, LayoutHints::default(), 3);
        match fmt {
            NcWriteFormat::Cdf5 => {
                bytes[4..12].copy_from_slice(&sentinel.to_be_bytes());
            }
            NcWriteFormat::Classic | NcWriteFormat::Offset64 => {
                bytes[4..8].copy_from_slice(&(sentinel as u32).to_be_bytes());
            }
            _ => unreachable!(),
        }

        // 1. append_records preserves the 3 existing records and advances to 5.
        let append_path = dir.path().join(format!("{label}_append.nc"));
        std::fs::write(&append_path, &bytes).unwrap();
        let mut ed_app = ClassicFileEditor::open_path(&append_path).expect(label);
        assert_eq!(
            ed_app.num_records(),
            3,
            "{label}: inferred numrecs mismatch"
        );
        let extra_recs: Vec<u8> = (48..80usize)
            .flat_map(|i| (250.0 + i as f32 * 0.25).to_be_bytes())
            .collect();
        let slices = [ClassicRecordSlice::from_be_bytes(
            "temp",
            netcdf_core::NcType::Float,
            &extra_recs,
        )];
        assert_eq!(ed_app.append_records(2, &slices).unwrap(), 5);
        ed_app.finish().unwrap();

        let r_app = NcFile::open(&append_path).unwrap();
        let vals_app = r_app.read_variable::<f32>("temp").unwrap();
        assert_eq!(vals_app.shape(), &[5, 16]);
        for i in 0..80usize {
            assert_eq!(vals_app.as_slice().unwrap()[i], 250.0 + i as f32 * 0.25);
        }

        // 2. redef + large attr + enddef rewrite preserves the 3 existing records.
        let redef_path = dir.path().join(format!("{label}_redef.nc"));
        std::fs::write(&redef_path, &bytes).unwrap();
        let mut ed_redef = ClassicFileEditor::open_path(&redef_path).expect(label);
        assert_eq!(ed_redef.num_records(), 3);
        ed_redef.redef().unwrap();
        ed_redef
            .set_attribute(
                None,
                NcAttribute {
                    name: "history_rewrite".into(),
                    value: NcAttrValue::Chars("R".repeat(2048)),
                },
            )
            .unwrap();
        let outcome = ed_redef.enddef(ClassicEnddefParams::default()).unwrap();
        assert!(!outcome.in_place);
        assert_eq!(ed_redef.num_records(), 3);
        ed_redef.finish().unwrap();

        let r_redef = NcFile::open(&redef_path).unwrap();
        assert_eq!(r_redef.as_classic().unwrap().numrecs(), 3);
        let vals_redef = r_redef.read_variable::<f32>("temp").unwrap();
        assert_eq!(vals_redef.shape(), &[3, 16]);
        for i in 0..48usize {
            assert_eq!(vals_redef.as_slice().unwrap()[i], 250.0 + i as f32 * 0.25);
        }
    }
}

#[test]
fn classic_editor_preserves_latin1_names_and_char_attributes() {
    // Build a raw CDF-1 file with Latin-1 (non-UTF-8) dim, global attr, var, and var attr bytes.
    let mut raw_cdf = Vec::new();
    raw_cdf.extend_from_slice(b"CDF\x01");
    raw_cdf.extend_from_slice(&0_u32.to_be_bytes()); // numrecs = 0

    let push_raw_name = |out: &mut Vec<u8>, bytes: &[u8]| {
        out.extend_from_slice(&(bytes.len() as u32).to_be_bytes());
        out.extend_from_slice(bytes);
        while out.len() % 4 != 0 {
            out.push(0);
        }
    };

    // Dim: b"d\xe9m!" (len 4)
    raw_cdf.extend_from_slice(&10_u32.to_be_bytes()); // NC_DIMENSION
    raw_cdf.extend_from_slice(&1_u32.to_be_bytes());
    push_raw_name(&mut raw_cdf, b"d\xe9m!");
    raw_cdf.extend_from_slice(&2_u32.to_be_bytes());

    // Global attr: name b"g\xe4t", NC_CHAR, value b"caf\xe9\0"
    raw_cdf.extend_from_slice(&12_u32.to_be_bytes()); // NC_ATTRIBUTE
    raw_cdf.extend_from_slice(&1_u32.to_be_bytes());
    push_raw_name(&mut raw_cdf, b"g\xe4t");
    raw_cdf.extend_from_slice(&2_u32.to_be_bytes()); // NC_CHAR
    push_raw_name(&mut raw_cdf, b"caf\xe9\0");

    // Var: b"v\xe0r", shape [dim 0], 1 attr b"u\xf1it" = b"\xb0C", int32
    raw_cdf.extend_from_slice(&11_u32.to_be_bytes()); // NC_VARIABLE
    raw_cdf.extend_from_slice(&1_u32.to_be_bytes());
    push_raw_name(&mut raw_cdf, b"v\xe0r");
    raw_cdf.extend_from_slice(&1_u32.to_be_bytes()); // ndims
    raw_cdf.extend_from_slice(&0_u32.to_be_bytes()); // dim 0
    raw_cdf.extend_from_slice(&12_u32.to_be_bytes()); // NC_ATTRIBUTE
    raw_cdf.extend_from_slice(&1_u32.to_be_bytes());
    push_raw_name(&mut raw_cdf, b"u\xf1it");
    raw_cdf.extend_from_slice(&2_u32.to_be_bytes()); // NC_CHAR
    push_raw_name(&mut raw_cdf, b"\xb0C");
    raw_cdf.extend_from_slice(&4_u32.to_be_bytes()); // NC_INT
    raw_cdf.extend_from_slice(&8_u32.to_be_bytes()); // vsize = 8
    let begin_pos = raw_cdf.len();
    raw_cdf.extend_from_slice(&0_u32.to_be_bytes()); // placeholder begin
    let data_start = raw_cdf.len() as u32;
    raw_cdf[begin_pos..begin_pos + 4].copy_from_slice(&data_start.to_be_bytes());
    raw_cdf.extend_from_slice(&42_i32.to_be_bytes());
    raw_cdf.extend_from_slice(&43_i32.to_be_bytes());

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("latin1_classic.nc");
    std::fs::write(&path, &raw_cdf).unwrap();

    let expected_reader = NcFile::open(&path).unwrap();
    let expected_dim = expected_reader.dimensions().unwrap()[0].name.clone();
    let expected_var = expected_reader.variables().unwrap()[0].name.clone();
    let expected_gatt = expected_reader.global_attributes().unwrap()[0].clone();
    let expected_vatt = expected_reader.variables().unwrap()[0].attributes[0].clone();
    drop(expected_reader);
    assert_eq!(expected_dim, "d\u{00e9}m!");
    assert_eq!(expected_var, "v\u{00e0}r");
    assert_eq!(expected_gatt.name, "g\u{00e4}t");
    assert_eq!(
        expected_gatt.value,
        NcAttrValue::Chars("caf\u{00e9}".into())
    );
    assert_eq!(expected_vatt.name, "u\u{00f1}it");
    assert_eq!(expected_vatt.value, NcAttrValue::Chars("\u{00b0}C".into()));

    let mut editor = ClassicFileEditor::open_path(&path).unwrap();
    assert_eq!(editor.dimension_names(), vec![expected_dim.as_str()]);
    assert_eq!(editor.global_attributes()[0], &expected_gatt);
    assert_eq!(
        editor.variable(&expected_var).unwrap().attributes[0],
        expected_vatt
    );

    // Edit an unrelated global attribute triggering full header rewrite fallback;
    // untouched Latin-1 names & char attrs must survive byte-for-byte.
    editor.redef().unwrap();
    editor
        .set_attribute(
            None,
            NcAttribute {
                name: "added_history".into(),
                value: NcAttrValue::Chars("H".repeat(256)),
            },
        )
        .unwrap();
    let outcome = editor.enddef(ClassicEnddefParams::default()).unwrap();
    assert!(!outcome.in_place);
    editor.finish().unwrap();

    let reopened = NcFile::open(&path).unwrap();
    assert_eq!(reopened.dimensions().unwrap()[0].name, expected_dim);
    assert_eq!(reopened.variables().unwrap()[0].name, expected_var);
    assert_eq!(reopened.global_attributes().unwrap()[0], expected_gatt);
    assert_eq!(
        reopened.variables().unwrap()[0].attributes[0],
        expected_vatt
    );
    assert_eq!(
        reopened
            .read_variable::<i32>(&expected_var)
            .unwrap()
            .as_slice_memory_order()
            .unwrap(),
        &[42, 43]
    );
}
