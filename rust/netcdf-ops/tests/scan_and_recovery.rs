use std::fs;
use std::path::Path;

use hdf5_reader::Hdf5File;
use netcdf_ops::recovery::scan_bytes;
use netcdf_ops::{recover_file, scan_file, DamageKind, RecoveryOptions, ScanOptions};
use netcdf_reader::NcFile;
use netcdf_writer::{NcFileBuilder, NcWriteFormat, NcWriteOptions};
use tempfile::TempDir;

fn write_fletcher_nc4(path: &Path) -> Vec<f32> {
    let mut b = NcFileBuilder::new();
    let t = b.add_dimension("time", 4).unwrap();
    let x = b.add_dimension("x", 8).unwrap();
    let v = b.add_variable::<f32>("temp", &[t, x]).unwrap();
    b.set_variable_chunking(v, vec![1, 8]).unwrap();
    b.set_variable_fletcher32(v, true).unwrap();
    b.set_variable_fill_value(v, -999.0_f32).unwrap();
    let data: Vec<f32> = (0..32).map(|i| i as f32 * 1.5).collect();
    b.write_variable(v, &data).unwrap();
    b.write(
        fs::File::create(path).unwrap(),
        NcWriteOptions {
            format: NcWriteFormat::Nc4,
        },
    )
    .unwrap();
    data
}

fn write_classic_records(path: &Path) -> Vec<f32> {
    let mut b = NcFileBuilder::new();
    let t = b.add_unlimited_dimension("time").unwrap();
    let x = b.add_dimension("x", 4).unwrap();
    let v = b.add_variable::<f32>("obs", &[t, x]).unwrap();
    b.set_variable_fill_value(v, -123.0_f32).unwrap();
    let data: Vec<f32> = (0..20).map(|i| i as f32 + 10.0).collect();
    b.write_variable(v, &data).unwrap();
    b.write(
        fs::File::create(path).unwrap(),
        NcWriteOptions {
            format: NcWriteFormat::Classic,
        },
    )
    .unwrap();
    data
}

#[test]
fn scan_and_recover_flipped_fletcher32_chunk() {
    let dir = TempDir::new().unwrap();
    let clean = dir.path().join("clean.nc");
    let damaged = dir.path().join("damaged.nc");
    let recovered = dir.path().join("recovered.nc");
    let manifest_json = dir.path().join("damage.json");
    let src_data = write_fletcher_nc4(&clean);

    let ok_rep = scan_file(&clean, &ScanOptions::default());
    assert_eq!(ok_rep.exit_code, 0);
    assert!(ok_rep.events.is_empty());
    assert!(
        ok_rep
            .variables
            .iter()
            .any(|v| v.name == "temp" && v.intact == 4),
        "expected intact temp variable in clean scan: {}",
        ok_rep.to_text()
    );

    // Flip 1 byte inside chunk [2, 0].
    let h5 = Hdf5File::open(&clean).unwrap();
    let ds = h5.dataset("/temp").unwrap();
    let manifest = ds.chunk_manifest().unwrap();
    let target = manifest
        .chunks
        .iter()
        .find(|c| c.chunk_coords == vec![2, 0])
        .unwrap();
    let mut bytes = fs::read(&clean).unwrap();
    bytes[target.offset as usize] ^= 0x55;
    fs::write(&damaged, &bytes).unwrap();

    // Default strict read must still fail.
    let strict_err = NcFile::open(&damaged).and_then(|f| f.read_variable::<f32>("temp"));
    assert!(strict_err.is_err());

    let rep = scan_file(&damaged, &ScanOptions::default());
    assert_eq!(rep.exit_code, 1);
    assert!(rep
        .events
        .iter()
        .any(|e| e.kind == DamageKind::ChunkChecksumMismatch
            && e.variable.as_deref() == Some("temp")
            && e.chunk_coords.as_deref() == Some(&[2, 0][..])));
    let json = rep.to_json();
    assert!(json.contains("\"chunk_checksum_mismatch\""));

    let rec = recover_file(
        &damaged,
        &recovered,
        &RecoveryOptions {
            report_path: Some(manifest_json.clone()),
            ..RecoveryOptions::default()
        },
    )
    .unwrap();
    assert_eq!(rec.intact_chunks_copied_raw, 3);
    assert_eq!(rec.filled_chunks, 1);
    assert!(manifest_json.exists());

    // Undamaged rows stay bit-identical; damaged chunk [2, 0] is filled with -999.0.
    let rec_nc = NcFile::open(&recovered).unwrap();
    let arr = rec_nc.read_variable::<f32>("temp").unwrap();
    for r in 0..4usize {
        for c in 0..8usize {
            let expected = if r == 2 {
                -999.0_f32
            } else {
                src_data[r * 8 + c]
            };
            assert_eq!(arr[[r, c]], expected);
        }
    }
}

#[test]
fn scan_and_recover_truncated_classic_records() {
    let dir = TempDir::new().unwrap();
    let clean = dir.path().join("classic_clean.nc");
    let trunc = dir.path().join("classic_trunc.nc");
    let rec_fill = dir.path().join("classic_filled.nc");
    let rec_cut = dir.path().join("classic_cut.nc");
    let src_data = write_classic_records(&clean);

    // Chop last 2 records (2 * 4 * 4 = 32 bytes) plus 3 bytes into the 3rd from end.
    let mut bytes = fs::read(&clean).unwrap();
    bytes.truncate(bytes.len() - 32);
    fs::write(&trunc, &bytes).unwrap();

    assert!(NcFile::open(&trunc).is_err());

    let rep = scan_file(&trunc, &ScanOptions::default());
    assert_eq!(rep.exit_code, 1);
    assert!(rep
        .events
        .iter()
        .any(|e| e.kind == DamageKind::ClassicRecordTruncated && e.record_index == Some(3)));

    let r1 = recover_file(&trunc, &rec_fill, &RecoveryOptions::default()).unwrap();
    assert_eq!(r1.recovered_records, 3);
    assert_eq!(r1.total_declared_records, 5);
    assert_eq!(r1.filled_chunks, 2);
    let nc1 = NcFile::open(&rec_fill).unwrap();
    let arr1 = nc1.read_variable::<f32>("obs").unwrap();
    assert_eq!(arr1.shape(), &[5, 4]);
    for r in 0..5usize {
        for c in 0..4usize {
            let exp = if r < 3 {
                src_data[r * 4 + c]
            } else {
                -123.0_f32
            };
            assert_eq!(arr1[[r, c]], exp);
        }
    }

    let r2 = recover_file(
        &trunc,
        &rec_cut,
        &RecoveryOptions {
            truncate_to_complete_records: true,
            ..RecoveryOptions::default()
        },
    )
    .unwrap();
    assert_eq!(r2.recovered_records, 3);
    let nc2 = NcFile::open(&rec_cut).unwrap();
    let arr2 = nc2.read_variable::<f32>("obs").unwrap();
    assert_eq!(arr2.shape(), &[3, 4]);
}

#[test]
fn scan_detects_eof_mismatch_and_never_panics_on_garbage() {
    let dir = TempDir::new().unwrap();
    let clean = dir.path().join("clean_eof.nc");
    let bad_eof = dir.path().join("bad_eof.nc");
    write_fletcher_nc4(&clean);

    let mut bytes = fs::read(&clean).unwrap();
    // Grow eof_address (v2 superblock offset 28..36) past physical file size.
    let fake_eof = (bytes.len() as u64) + 4096;
    bytes[28..36].copy_from_slice(&fake_eof.to_le_bytes());
    let new_sum = hdf5_core::jenkins_lookup3(&bytes[..44]);
    bytes[44..48].copy_from_slice(&new_sum.to_le_bytes());
    fs::write(&bad_eof, &bytes).unwrap();

    let rep = scan_file(&bad_eof, &ScanOptions::default());
    assert_eq!(rep.exit_code, 1);
    assert!(rep
        .events
        .iter()
        .any(|e| e.kind == DamageKind::EofAddressMismatch));

    // Arbitrary truncated/corrupted inputs never panic.
    let garbage_cases: [&[u8]; 5] = [
        b"",
        b"CDF",
        b"CDF\x09xxxx",
        b"\x89HDF\r\n\x1a\n\x02\x08\x08\x00",
        b"not a netcdf file at all",
    ];
    for buf in garbage_cases {
        let g = scan_bytes(buf, &ScanOptions::default());
        assert_eq!(g.exit_code, 2);
        assert!(!g.recoverable);
    }
}

#[test]
fn clean_v0_and_v1_superblock_offsets_and_flags() {
    // Minimal synthetic v0 and v1 superblocks with non-zero K values at 16..20,
    // zero consistency flags at 20..24, and valid EOF equal to buffer length.
    for ver in [0u8, 1u8] {
        let mut buf = vec![0u8; 256];
        buf[0..8].copy_from_slice(b"\x89HDF\r\n\x1a\n");
        buf[8] = ver;
        buf[13] = 8; // offset size
        buf[14] = 8; // length size
        buf[16..18].copy_from_slice(&4u16.to_le_bytes()); // group leaf K (non-zero!)
        buf[18..20].copy_from_slice(&16u16.to_le_bytes()); // group internal K (non-zero!)
        buf[20..24].copy_from_slice(&0u32.to_le_bytes()); // consistency flags = clean
        let base_pos = if ver == 1 { 28usize } else { 24usize };
        let eof_pos = base_pos + 16;
        let eof_val = buf.len() as u64;
        buf[eof_pos..eof_pos + 8].copy_from_slice(&eof_val.to_le_bytes());
        let sym_start = base_pos + 32;
        buf[sym_start + 8..sym_start + 16].copy_from_slice(&u64::MAX.to_le_bytes());

        let rep = scan_bytes(&buf, &ScanOptions::default());
        assert_eq!(rep.consistency_flags, Some(0));
        assert_eq!(rep.declared_eof, Some(eof_val));
        assert!(
            !rep.events
                .iter()
                .any(|e| e.kind == DamageKind::DirtyConsistencyFlags
                    || e.kind == DamageKind::EofAddressMismatch),
            "unexpected flags/EOF error on clean v{ver} superblock: {:?}",
            rep.events
        );
    }
}

#[test]
fn nested_group_ancestor_dim_recovers_cleanly() {
    let dir = TempDir::new().unwrap();
    let src = dir.path().join("nested_rec_src.nc");
    let dst = dir.path().join("nested_rec_dst.nc");
    let mut b = NcFileBuilder::new();
    let t = b.add_dimension("time", 4).unwrap();
    let x = b.add_dimension_path("sub/x", 4).unwrap();
    let v = b.add_variable_path::<f32>("sub/temp", &[t, x]).unwrap();
    b.set_variable_chunking(v, vec![2, 4]).unwrap();
    let data: Vec<f32> = (0..16).map(|i| i as f32).collect();
    b.write_variable(v, &data).unwrap();
    b.write(
        fs::File::create(&src).unwrap(),
        NcWriteOptions {
            format: NcWriteFormat::Nc4,
        },
    )
    .unwrap();

    let rec = recover_file(&src, &dst, &RecoveryOptions::default()).unwrap();
    assert_eq!(rec.intact_chunks_copied_raw, 2);
    let nc = NcFile::open(&dst).unwrap();
    assert_eq!(
        nc.read_variable::<f32>("sub/temp")
            .unwrap()
            .as_slice()
            .unwrap(),
        data.as_slice()
    );
}

#[test]
fn fixed_array_or_btree_v2_index_corruption_is_detected() {
    let dir = TempDir::new().unwrap();
    let clean = dir.path().join("modern_clean.nc");
    write_fletcher_nc4(&clean);
    let orig = fs::read(&clean).unwrap();
    let mut corrupted = orig.clone();
    // Flip a byte inside whichever modern chunk index header is present.
    let mut flipped = false;
    for sig in [b"FAHD", b"EAHD", b"BTHD"] {
        if let Some(pos) = orig.windows(4).position(|w| w == sig) {
            corrupted[pos + 5] ^= 0xFF;
            flipped = true;
            break;
        }
    }
    if flipped {
        let rep = scan_bytes(&corrupted, &ScanOptions::default());
        assert_eq!(rep.exit_code, 1);
        assert!(
            rep.events
                .iter()
                .any(|e| e.kind == DamageKind::IndexChecksumMismatch),
            "expected IndexChecksumMismatch, got {:?}",
            rep.events
        );
    }
}

#[test]
fn scan_file_passes_on_valid_dense_link_hdf5_file() {
    use hdf5_writer::{
        DatasetBuilder as H5Ds, DenseStorageConfig, Hdf5Builder, Hdf5Writer, WriteOptions,
    };
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("dense_links.h5");
    let dense_cfg = DenseStorageConfig {
        max_compact_links: 2,
        min_dense_links: 1,
        ..DenseStorageConfig::default()
    };
    let mut b = Hdf5Builder::new();
    for i in 0..4usize {
        b = b.dataset(H5Ds::typed_data(format!("v{i}"), vec![4], &[i as i32; 4]).unwrap());
    }
    let bytes = Hdf5Writer::new(
        std::io::Cursor::new(Vec::new()),
        WriteOptions::default().with_dense_storage(Some(dense_cfg)),
    )
    .finish(b.into_plan().unwrap())
    .unwrap()
    .into_inner();
    assert!(bytes.windows(4).any(|w| w == b"FRHP"));
    assert!(bytes.windows(4).any(|w| w == b"BTHD"));
    fs::write(&path, &bytes).unwrap();
    let rep = scan_file(&path, &ScanOptions::default());
    assert_eq!(rep.exit_code, 0, "unexpected scan events: {:?}", rep.events);
    assert!(
        rep.events.is_empty(),
        "unexpected scan events: {:?}",
        rep.events
    );
}

#[test]
fn frhp_checksum_check_handles_nonzero_io_filters_len() {
    // Construct a minimal superblock v2 + root OHDR with MSG_LINK_INFO pointing at
    // an FRHP header with io_filters_len = 6 (146 + 8 + 4 + 6 = 164 bytes).
    let len_sz = 8usize;
    let io_filters = [1u8, 2, 3, 4, 5, 6];
    let mut frhp = Vec::with_capacity(164);
    frhp.extend_from_slice(b"FRHP");
    frhp.push(0); // version
    frhp.extend_from_slice(&8u16.to_le_bytes()); // heap_id_len
    frhp.extend_from_slice(&(io_filters.len() as u16).to_le_bytes());
    frhp.push(0); // flags
    frhp.extend_from_slice(&1024u32.to_le_bytes()); // max_managed_obj
    for _ in 0..12 {
        frhp.extend_from_slice(&0u64.to_le_bytes());
    }
    for _ in 0..3 {
        frhp.extend_from_slice(&u64::MAX.to_le_bytes());
    }
    frhp.extend_from_slice(&[0u8; 8]); // table_width, max_heap_size, starting_row, current_rows
    assert_eq!(frhp.len(), 142);
    frhp.extend_from_slice(&128u64.to_le_bytes()); // filtered root direct block size
    frhp.extend_from_slice(&0u32.to_le_bytes()); // io_filter_mask
    frhp.extend_from_slice(&io_filters);
    let csum = hdf5_core::jenkins_lookup3(&frhp);
    frhp.extend_from_slice(&csum.to_le_bytes());
    assert_eq!(frhp.len(), 146 + len_sz + 4 + io_filters.len());

    // Build root OHDR containing MSG_LINK_INFO pointing to FRHP at offset 128.
    let frhp_addr = 128u64;
    let mut link_info = vec![0u8; 18];
    link_info[0] = 0; // version
    link_info[1] = 0; // flags
    link_info[2..10].copy_from_slice(&frhp_addr.to_le_bytes());
    link_info[10..18].copy_from_slice(&u64::MAX.to_le_bytes());
    let mut ohdr = vec![0u8; 0];
    ohdr.extend_from_slice(b"OHDR");
    ohdr.push(2); // version
    ohdr.push(0); // flags (1-byte chunk0 size)
    ohdr.push((4 + link_info.len()) as u8);
    ohdr.push(0x02); // MSG_LINK_INFO
    ohdr.extend_from_slice(&(link_info.len() as u16).to_le_bytes());
    ohdr.push(0); // msg flags
    ohdr.extend_from_slice(&link_info);
    let ohdr_sum = hdf5_core::jenkins_lookup3(&ohdr);
    ohdr.extend_from_slice(&ohdr_sum.to_le_bytes());

    let eof = frhp_addr + frhp.len() as u64;
    let mut file = vec![0u8; eof as usize];
    // Superblock v2
    file[..8].copy_from_slice(b"\x89HDF\r\n\x1a\n");
    file[8] = 2;
    file[9] = 8;
    file[10] = 8;
    file[20..28].copy_from_slice(&u64::MAX.to_le_bytes());
    file[28..36].copy_from_slice(&eof.to_le_bytes());
    file[36..44].copy_from_slice(&48u64.to_le_bytes());
    let sb_sum = hdf5_core::jenkins_lookup3(&file[..44]);
    file[44..48].copy_from_slice(&sb_sum.to_le_bytes());
    file[48..48 + ohdr.len()].copy_from_slice(&ohdr);
    file[frhp_addr as usize..].copy_from_slice(&frhp);

    let rep = scan_bytes(&file, &ScanOptions::default());
    assert!(
        !rep.events
            .iter()
            .any(|e| e.kind == DamageKind::HeapChecksumMismatch),
        "valid filtered FRHP falsely flagged: {:?}",
        rep.events
    );
}
