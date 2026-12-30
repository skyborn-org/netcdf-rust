use netcdf_core::NcFormat;
use netcdf_ops::ops::{
    convert_netcdf_kind, subset_netcdf, ConvertOptions, SlabSpec, SubsetOptions,
};
use netcdf_ops::recovery::scan_bytes;
use netcdf_ops::{DamageKind, ScanOptions};
use netcdf_reader::NcFile;
use tempfile::TempDir;

fn make_minimal_hdf4_ndg(var_name: &str, rows: u32, cols: u32) -> Vec<u8> {
    let mut payloads: Vec<(u16, u16, Vec<u8>)> = Vec::with_capacity(5);
    payloads.push((106, 1, vec![0, 5, 32, 1])); // DFNT_FLOAT32 BE
    let mut sdd = Vec::new();
    sdd.extend_from_slice(&2u16.to_be_bytes());
    sdd.extend_from_slice(&rows.to_be_bytes());
    sdd.extend_from_slice(&cols.to_be_bytes());
    sdd.extend_from_slice(&106u16.to_be_bytes());
    sdd.extend_from_slice(&1u16.to_be_bytes());
    for _ in 0..2 {
        sdd.extend_from_slice(&106u16.to_be_bytes());
        sdd.extend_from_slice(&0u16.to_be_bytes());
    }
    payloads.push((701, 1, sdd));
    let mut raw = Vec::new();
    for idx in 0..(rows * cols) {
        let v = 100.0_f32 + (idx as f32) * 2.5;
        raw.extend_from_slice(&v.to_be_bytes());
    }
    payloads.push((702, 1, raw));
    payloads.push((704, 1, format!("{var_name}\0lat\0lon\0").into_bytes()));
    let mut ndg = Vec::new();
    for (t, r) in [(701u16, 1u16), (106, 1), (702, 1), (704, 1)] {
        ndg.extend_from_slice(&t.to_be_bytes());
        ndg.extend_from_slice(&r.to_be_bytes());
    }
    payloads.push((720, 1, ndg));

    let mut out = Vec::new();
    out.extend_from_slice(&[0x0E, 0x03, 0x13, 0x01]);
    out.extend_from_slice(&(payloads.len() as u16).to_be_bytes());
    out.extend_from_slice(&0u32.to_be_bytes());
    let dd_start = out.len();
    out.resize(dd_start + payloads.len() * 12, 0);
    for (i, (t, r, data)) in payloads.into_iter().enumerate() {
        let off = out.len() as u32;
        let len = data.len() as u32;
        out.extend_from_slice(&data);
        let slot = dd_start + i * 12;
        out[slot..slot + 2].copy_from_slice(&t.to_be_bytes());
        out[slot + 2..slot + 4].copy_from_slice(&r.to_be_bytes());
        out[slot + 4..slot + 8].copy_from_slice(&off.to_be_bytes());
        out[slot + 8..slot + 12].copy_from_slice(&len.to_be_bytes());
    }
    out
}

#[test]
fn hdf4_scan_and_convert_subset_to_netcdf4() {
    let raw = make_minimal_hdf4_ndg("toa_lw", 4, 6);
    let rep_ok = scan_bytes(&raw, &ScanOptions::default());
    assert_eq!(rep_ok.format, Some(NcFormat::Hdf4));
    assert_eq!(rep_ok.exit_code, 0);
    assert!(rep_ok.events.is_empty());

    // Empty HDF4 DDH table (zero SDS) still reports NcFormat::Hdf4, never InvalidMagic
    let empty_hdf4 = [0x0E, 0x03, 0x13, 0x01, 0, 0, 0, 0, 0, 0];
    let rep_non = scan_bytes(&empty_hdf4, &ScanOptions::default());
    assert_eq!(rep_non.format, Some(NcFormat::Hdf4));
    assert!(!rep_non
        .events
        .iter()
        .any(|e| e.kind == DamageKind::InvalidMagic));

    // Truncated HDF4 reports ChunkTruncated rather than InvalidMagic
    let truncated = &raw[..raw.len() / 2];
    let rep_trunc = scan_bytes(truncated, &ScanOptions::default());
    assert_eq!(rep_trunc.format, Some(NcFormat::Hdf4));
    assert!(rep_trunc.exit_code > 0);
    assert!(!rep_trunc
        .events
        .iter()
        .any(|e| e.kind == DamageKind::InvalidMagic));

    let tmp = TempDir::new().unwrap();
    let in_path = tmp.path().join("ceres.hdf");
    let conv_path = tmp.path().join("ceres.nc4");
    let sub_path = tmp.path().join("ceres_sub.nc");
    std::fs::write(&in_path, &raw).unwrap();

    convert_netcdf_kind(
        &in_path,
        &conv_path,
        &ConvertOptions::new(netcdf_ops::writer::NcWriteFormat::Nc4),
    )
    .unwrap();
    let nc4 = NcFile::open(&conv_path).unwrap();
    assert_eq!(nc4.format(), NcFormat::Nc4);
    let toa = nc4.read_variable::<f32>("toa_lw").unwrap();
    assert_eq!(toa[[0, 1]], 102.5);

    let mut sub_opts = SubsetOptions::default();
    sub_opts.variables = Some(vec!["toa_lw".to_string()]);
    sub_opts.hyperslab.insert(
        "lat".to_string(),
        SlabSpec {
            start: Some(1),
            stop: Some(3),
            stride: 1,
        },
    );
    subset_netcdf(&in_path, &sub_path, &sub_opts).unwrap();
    let sub = NcFile::open(&sub_path).unwrap();
    let sub_toa = sub.read_variable::<f32>("toa_lw").unwrap();
    assert_eq!(sub_toa.shape(), &[2, 6]);
    assert_eq!(sub_toa[[0, 0]], 100.0 + 6.0 * 2.5);
}
