use std::collections::HashMap;
use std::path::PathBuf;

use netcdf_reader::catalog::{expand_catalog_paths, scan_catalog, CatalogOptions};

fn build_cf_cdf1(
    source_id: &str,
    experiment_id: &str,
    time_vals: &[f64],
    lats: &[f32],
    lons: &[f32],
) -> Vec<u8> {
    let mut b = Vec::new();
    let pad = |buf: &mut Vec<u8>| {
        while buf.len() % 4 != 0 {
            buf.push(0);
        }
    };
    let push_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u32).to_be_bytes());
        buf.extend_from_slice(s.as_bytes());
        pad(buf);
    };
    let push_text_attr = |buf: &mut Vec<u8>, name: &str, val: &str| {
        push_str(buf, name);
        buf.extend_from_slice(&2u32.to_be_bytes()); // NC_CHAR
        buf.extend_from_slice(&(val.len() as u32).to_be_bytes());
        buf.extend_from_slice(val.as_bytes());
        pad(buf);
    };

    b.extend_from_slice(b"CDF\x01");
    b.extend_from_slice(&0u32.to_be_bytes()); // numrecs

    // dims: time, lat, lon
    b.extend_from_slice(&10u32.to_be_bytes());
    b.extend_from_slice(&3u32.to_be_bytes());
    push_str(&mut b, "time");
    b.extend_from_slice(&(time_vals.len() as u32).to_be_bytes());
    push_str(&mut b, "lat");
    b.extend_from_slice(&(lats.len() as u32).to_be_bytes());
    push_str(&mut b, "lon");
    b.extend_from_slice(&(lons.len() as u32).to_be_bytes());

    // global attrs
    b.extend_from_slice(&12u32.to_be_bytes());
    b.extend_from_slice(&3u32.to_be_bytes());
    push_text_attr(&mut b, "source_id", source_id);
    push_text_attr(&mut b, "experiment_id", experiment_id);
    push_text_attr(&mut b, "custom_tag", "alpha");

    // vars: time (f64), lat (f32), lon (f32), tas (f32)
    b.extend_from_slice(&11u32.to_be_bytes());
    b.extend_from_slice(&4u32.to_be_bytes());
    let mut begin_slots = Vec::new();

    // time
    push_str(&mut b, "time");
    b.extend_from_slice(&1u32.to_be_bytes());
    b.extend_from_slice(&0u32.to_be_bytes());
    b.extend_from_slice(&12u32.to_be_bytes());
    b.extend_from_slice(&2u32.to_be_bytes());
    push_text_attr(&mut b, "units", "days since 2000-01-01");
    push_text_attr(&mut b, "calendar", "standard");
    b.extend_from_slice(&6u32.to_be_bytes()); // NC_DOUBLE
    b.extend_from_slice(&((time_vals.len() * 8) as u32).to_be_bytes());
    begin_slots.push(b.len());
    b.extend_from_slice(&0u32.to_be_bytes());

    // lat
    push_str(&mut b, "lat");
    b.extend_from_slice(&1u32.to_be_bytes());
    b.extend_from_slice(&1u32.to_be_bytes());
    b.extend_from_slice(&12u32.to_be_bytes());
    b.extend_from_slice(&1u32.to_be_bytes());
    push_text_attr(&mut b, "units", "degrees_north");
    b.extend_from_slice(&5u32.to_be_bytes()); // NC_FLOAT
    b.extend_from_slice(&((lats.len() * 4) as u32).to_be_bytes());
    begin_slots.push(b.len());
    b.extend_from_slice(&0u32.to_be_bytes());

    // lon
    push_str(&mut b, "lon");
    b.extend_from_slice(&1u32.to_be_bytes());
    b.extend_from_slice(&2u32.to_be_bytes());
    b.extend_from_slice(&12u32.to_be_bytes());
    b.extend_from_slice(&1u32.to_be_bytes());
    push_text_attr(&mut b, "units", "degrees_east");
    b.extend_from_slice(&5u32.to_be_bytes()); // NC_FLOAT
    b.extend_from_slice(&((lons.len() * 4) as u32).to_be_bytes());
    begin_slots.push(b.len());
    b.extend_from_slice(&0u32.to_be_bytes());

    // tas
    push_str(&mut b, "tas");
    b.extend_from_slice(&3u32.to_be_bytes());
    b.extend_from_slice(&0u32.to_be_bytes());
    b.extend_from_slice(&1u32.to_be_bytes());
    b.extend_from_slice(&2u32.to_be_bytes());
    b.extend_from_slice(&12u32.to_be_bytes());
    b.extend_from_slice(&2u32.to_be_bytes());
    push_text_attr(&mut b, "standard_name", "air_temperature");
    push_text_attr(&mut b, "units", "K");
    let n_tas = time_vals.len() * lats.len() * lons.len();
    b.extend_from_slice(&5u32.to_be_bytes()); // NC_FLOAT
    b.extend_from_slice(&((n_tas * 4) as u32).to_be_bytes());
    begin_slots.push(b.len());
    b.extend_from_slice(&0u32.to_be_bytes());

    let t_off = b.len() as u32;
    for &t in time_vals {
        b.extend_from_slice(&t.to_be_bytes());
    }
    let lat_off = b.len() as u32;
    for &v in lats {
        b.extend_from_slice(&v.to_be_bytes());
    }
    let lon_off = b.len() as u32;
    for &v in lons {
        b.extend_from_slice(&v.to_be_bytes());
    }
    let tas_off = b.len() as u32;
    for i in 0..n_tas {
        b.extend_from_slice(&(280.0f32 + i as f32).to_be_bytes());
    }

    for (slot, off) in begin_slots
        .into_iter()
        .zip([t_off, lat_off, lon_off, tas_off])
    {
        b[slot..slot + 4].copy_from_slice(&off.to_be_bytes());
    }
    b
}

#[test]
fn scan_extracts_metadata_cf_bounds_and_skips_unchanged() {
    let tmp = tempfile::tempdir().unwrap();
    let sub = tmp.path().join("cmip");
    std::fs::create_dir_all(&sub).unwrap();
    let f1 = sub.join("a.nc");
    let f2 = sub.join("b.nc");
    let bad = sub.join("corrupt.nc");

    std::fs::write(
        &f1,
        build_cf_cdf1(
            "CESM2",
            "historical",
            &[0.0, 10.0],
            &[-30.0, 30.0],
            &[0.0, 180.0],
        ),
    )
    .unwrap();
    std::fs::write(
        &f2,
        build_cf_cdf1(
            "IPSL",
            "ssp585",
            &[100.0, 120.0],
            &[10.0, 50.0],
            &[100.0, 220.0],
        ),
    )
    .unwrap();
    std::fs::write(&bad, b"not a netcdf file").unwrap();

    // Glob expansion matches only [ab].nc.
    let glob_pat = sub.join("[ab].nc");
    let expanded = expand_catalog_paths(&[glob_pat], false, true).unwrap();
    assert_eq!(expanded.len(), 2);

    // ignore_errors=false must reject corrupt.nc.
    let strict_res = scan_catalog(&[tmp.path().to_path_buf()], &CatalogOptions::default());
    assert!(strict_res.is_err());

    let opts = CatalogOptions {
        recursive: true,
        include_archives: true,
        attr_keys: Some(vec!["*".to_string()]),
        num_threads: Some(2),
        ignore_errors: true,
        skip_unchanged: HashMap::new(),
        max_archive_bytes: None,
    };
    let res = scan_catalog(&[tmp.path().to_path_buf()], &opts).unwrap();
    assert_eq!(res.records.len(), 2);
    assert_eq!(res.errors.len(), 1);
    assert_eq!(res.skipped, 0);

    let r1 = res
        .records
        .iter()
        .find(|r| r.path.ends_with("a.nc"))
        .unwrap();
    assert_eq!(r1.format, "CLASSIC");
    #[cfg(feature = "cf")]
    {
        assert_eq!(r1.lat_min, Some(-30.0));
        assert_eq!(r1.lat_max, Some(30.0));
        assert_eq!(r1.lon_min, Some(0.0));
        assert_eq!(r1.lon_max, Some(180.0));
        assert_eq!(r1.time_start.as_deref(), Some("2000-01-01T00:00:00"));
        assert_eq!(r1.time_end.as_deref(), Some("2000-01-11T00:00:00"));
    }
    assert!(r1
        .global_attrs
        .iter()
        .any(|(k, v)| k == "source_id" && v == "CESM2"));
    assert!(r1
        .global_attrs
        .iter()
        .any(|(k, v)| k == "custom_tag" && v == "alpha"));

    // Incremental skip_unchanged skips both valid files without reopening them.
    let mut skip = HashMap::new();
    for rec in &res.records {
        skip.insert(rec.path.clone(), (rec.mtime_ns, rec.size));
    }
    let inc_opts = CatalogOptions {
        skip_unchanged: skip,
        ignore_errors: true,
        ..opts
    };
    let inc = scan_catalog(&[tmp.path().to_path_buf()], &inc_opts).unwrap();
    assert_eq!(inc.skipped, 2);
    assert_eq!(inc.records.len(), 0);
    assert_eq!(inc.errors.len(), 1);

    // Ensure NetCDF-4 group fixture scans nested groups cleanly.
    let groups_fixture =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata/netcdf4/nc4_groups.nc");
    let grp_res = scan_catalog(&[groups_fixture], &CatalogOptions::default()).unwrap();
    assert_eq!(grp_res.records.len(), 1);
    assert!(grp_res.records[0].groups.len() >= 2);
}
