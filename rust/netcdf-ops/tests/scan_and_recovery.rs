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
