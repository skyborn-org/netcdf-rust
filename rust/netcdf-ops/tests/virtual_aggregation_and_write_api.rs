//! Integration tests for zero-copy VDS aggregation and unified `write_dataset`
//! (`append_dim`, `region`, paged cloud-optimized layout, and planner streaming).

use std::collections::{BTreeMap, BTreeSet};

use netcdf_core::{NcAttrValue, NcType};
use netcdf_ops::{
    aggregate_netcdf_virtual, create_virtual_variable_file, write_dataset, FileSpaceStrategy,
    RegionSliceSpec, VirtualAggOptions, VirtualSourceInput, WriteDatasetMode, WriteDatasetOptions,
    WriteVarInput,
};
use netcdf_reader::NcFile;
use netcdf_writer::{NcFileBuilder, NcWriteFormat, NcWriteOptions};

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn write_monthly_source(path: &std::path::Path, month: usize, nx: u64) -> Vec<f32> {
    let mut b = NcFileBuilder::new();
    let t = b.add_dimension("time", 1).unwrap();
    let x = b.add_dimension("x", nx).unwrap();
    let tv = b.add_variable::<f64>("time", &[t]).unwrap();
    let xv = b.add_variable::<f32>("x", &[x]).unwrap();
    let v = b.add_variable::<f32>("temp", &[t, x]).unwrap();
    b.add_variable_attribute(v, "units", NcAttrValue::Chars("K".into()))
        .unwrap();
    b.set_variable_fill_value(v, -999.0_f32).unwrap();
    b.write_variable_native(tv, &[month as f64]).unwrap();
    let xs: Vec<f32> = (0..nx).map(|i| i as f32).collect();
    b.write_variable_native(xv, &xs).unwrap();
    let data: Vec<f32> = (0..nx).map(|i| (month * 1000) as f32 + i as f32).collect();
    b.write_variable_native(v, &data).unwrap();
    let (_, bytes) = b
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();
    std::fs::write(path, bytes).unwrap();
    data
}

#[test]
fn virtual_aggregation_thousand_sources_stays_compact_and_preserves_attrs() {
    let dir = tempfile::tempdir().unwrap();
    let mut paths = Vec::with_capacity(1000);
    for m in 0..1000usize {
        let p = dir.path().join(format!("m_{m:04}.nc"));
        let _ = write_monthly_source(&p, m, 2);
        paths.push(p);
    }

    let out = dir.path().join("all_1000.nc");
    let rep = aggregate_netcdf_virtual(
        &paths,
        &out,
        &VirtualAggOptions {
            dim: "time".into(),
            relative_paths: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(rep.sources, 1000);
    assert_eq!(rep.concat_extent, 1000);
    assert!(
        rep.file_size_bytes < 10 * 1024 * 1024,
        "1000-source VDS exceeded 10 MiB: {} bytes",
        rep.file_size_bytes
    );

    let nc = NcFile::open(&out).unwrap();
    assert_eq!(nc.dimension("time").unwrap().size, 1000);
    let temp_var = nc.variable("temp").unwrap();
    assert!(temp_var.attributes.iter().any(|a| a.name == "units"));
    let got = nc.read_variable::<f32>("temp").unwrap();
    assert_eq!(got.shape(), &[1000, 2]);
    assert_eq!(got[[0, 1]], 1.0);
    assert_eq!(got[[500, 0]], 500_000.0);
    assert_eq!(got[[999, 1]], 999_001.0);

    // Verify single-variable API + missing source fallback to fill_value.
    let single_out = dir.path().join("single_vds.nc");
    let src_inputs = vec![
        VirtualSourceInput {
            path: paths[0].to_string_lossy().into_owned(),
            var_name: "temp".into(),
            shape: vec![1, 2],
        },
        VirtualSourceInput {
            path: dir.path().join("missing.nc").to_string_lossy().into_owned(),
            var_name: "temp".into(),
            shape: vec![1, 2],
        },
    ];
    let srep = create_virtual_variable_file(
        &single_out,
        "temp",
        &src_inputs,
        &VirtualAggOptions::default(),
    )
    .unwrap();
    assert_eq!(srep.concat_extent, 2);
    let snc = NcFile::open(&single_out).unwrap();
    let sgot = snc.read_variable::<f32>("temp").unwrap();
    assert_eq!(sgot[[0, 0]], 0.0);
    assert_eq!(sgot[[1, 0]], -999.0);
}

#[test]
fn write_dataset_paged_append_dim_and_region_preserve_existing_chunks() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("series.nc");

    let first_six: Vec<f32> = (0..(6 * 4)).map(|i| i as f32 + 1.0).collect();
    let next_six: Vec<f32> = (0..(6 * 4)).map(|i| i as f32 + 101.0).collect();
    let base_vars = vec![WriteVarInput {
        name: "t".into(),
        dim_names: vec!["time".into(), "x".into()],
        dtype: NcType::Float,
        shape: vec![6, 4],
        data_le: f32_bytes(&first_six),
        chunk_shape: Some(vec![2, 4]),
        deflate_level: Some(3),
        shuffle: true,
        fletcher32: false,
        fill_value_le: Some((-999.0_f32).to_le_bytes().to_vec()),
        attributes: Vec::new(),
        packing: None,
    }];

    let wopts = WriteDatasetOptions {
        mode: WriteDatasetMode::Overwrite,
        format: NcWriteFormat::Nc4,
        unlimited_dims: BTreeSet::from(["time".to_string()]),
        file_space: FileSpaceStrategy::page(65_536).unwrap(),
        max_mem_bytes: Some(256 * 1024),
        ..Default::default()
    };
    let wrep = write_dataset(
        &path,
        &[("time".into(), 6), ("x".into(), 4)],
        &base_vars,
        &wopts,
    )
    .unwrap();
    assert_eq!(wrep.file_space_page_size, Some(65_536));

    // Snapshot raw chunk byte ranges for months 0..6 before appending.
    let before_bytes = std::fs::read(&path).unwrap();
    let h5_before = hdf5_reader::Hdf5File::from_bytes(&before_bytes).unwrap();
    let before_manifest = h5_before.chunk_manifest("/t").unwrap();
    assert_eq!(before_manifest.chunks.len(), 3);
    let before_payloads: Vec<(Vec<u64>, Vec<u8>)> = before_manifest
        .chunks
        .iter()
        .map(|c| {
            let s = c.offset as usize;
            let e = s + c.length as usize;
            (c.chunk_coords.clone(), before_bytes[s..e].to_vec())
        })
        .collect();

    // Append months 6..12.
    let append_vars = vec![WriteVarInput {
        name: "t".into(),
        dim_names: vec!["time".into(), "x".into()],
        dtype: NcType::Float,
        shape: vec![6, 4],
        data_le: f32_bytes(&next_six),
        chunk_shape: None,
        deflate_level: None,
        shuffle: false,
        fletcher32: false,
        fill_value_le: None,
        attributes: Vec::new(),
        packing: None,
    }];
    let aopts = WriteDatasetOptions {
        mode: WriteDatasetMode::Append,
        append_dim: Some("time".into()),
        ..Default::default()
    };
    let arep = write_dataset(
        &path,
        &[("time".into(), 6), ("x".into(), 4)],
        &append_vars,
        &aopts,
    )
    .unwrap();
    assert_eq!(arep.appended_count, 6);

    // Existing months 0..6 chunks must remain byte-for-byte identical at the same offsets.
    let after_bytes = std::fs::read(&path).unwrap();
    let h5_after = hdf5_reader::Hdf5File::from_bytes(&after_bytes).unwrap();
    let after_manifest = h5_after.chunk_manifest("/t").unwrap();
    assert_eq!(after_manifest.chunks.len(), 6);
    for (coords, payload) in &before_payloads {
        let found = after_manifest
            .chunks
            .iter()
            .find(|c| &c.chunk_coords == coords)
            .expect("existing chunk preserved");
        let s = found.offset as usize;
        let e = s + found.length as usize;
        assert_eq!(&after_bytes[s..e], payload.as_slice());
    }

    // Update region [2, 4) along time.
    let patch: Vec<f32> = (0..8).map(|i| 700.0 + i as f32).collect();
    let rvars = vec![WriteVarInput {
        name: "t".into(),
        dim_names: vec!["time".into(), "x".into()],
        dtype: NcType::Float,
        shape: vec![2, 4],
        data_le: f32_bytes(&patch),
        chunk_shape: None,
        deflate_level: None,
        shuffle: false,
        fletcher32: false,
        fill_value_le: None,
        attributes: Vec::new(),
        packing: None,
    }];
    let ropts = WriteDatasetOptions {
        mode: WriteDatasetMode::Append,
        region: Some(BTreeMap::from([(
            "time".into(),
            RegionSliceSpec { start: 2, stop: 4 },
        )])),
        ..Default::default()
    };
    write_dataset(
        &path,
        &[("time".into(), 2), ("x".into(), 4)],
        &rvars,
        &ropts,
    )
    .unwrap();

    let nc = NcFile::open(&path).unwrap();
    assert_eq!(nc.dimension("time").unwrap().size, 12);
    let got = nc.read_variable::<f32>("t").unwrap();
    assert_eq!(got.shape(), &[12, 4]);
    let slice = got.as_slice_memory_order().unwrap();
    assert_eq!(&slice[0..8], &first_six[0..8]);
    assert_eq!(&slice[8..16], patch.as_slice());
    assert_eq!(&slice[16..24], &first_six[16..24]);
    assert_eq!(&slice[24..48], next_six.as_slice());
}

#[test]
fn write_dataset_rejects_invalid_append_and_region_combinations() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("invalid.nc");
    let bad_both = WriteDatasetOptions {
        mode: WriteDatasetMode::Append,
        append_dim: Some("time".into()),
        region: Some(BTreeMap::from([(
            "time".into(),
            RegionSliceSpec { start: 0, stop: 1 },
        )])),
        ..Default::default()
    };
    assert!(write_dataset(&path, &[], &[], &bad_both).is_err());

    let bad_overwrite = WriteDatasetOptions {
        mode: WriteDatasetMode::Overwrite,
        append_dim: Some("time".into()),
        ..Default::default()
    };
    assert!(write_dataset(&path, &[], &[], &bad_overwrite).is_err());

    // Short data_le must error cleanly instead of slicing out of bounds.
    let short_var = vec![WriteVarInput {
        name: "t".into(),
        dim_names: vec!["time".into()],
        dtype: NcType::Float,
        shape: vec![4],
        data_le: f32_bytes(&[1.0, 2.0]),
        chunk_shape: Some(vec![2]),
        deflate_level: None,
        shuffle: false,
        fletcher32: false,
        fill_value_le: None,
        attributes: Vec::new(),
        packing: None,
    }];
    assert!(write_dataset(
        &path,
        &[("time".into(), 4)],
        &short_var,
        &WriteDatasetOptions::default(),
    )
    .is_err());

    // Zero-length axis with non-empty payload must error instead of panicking in clamp(1, 0).
    let zero_dim_var = vec![WriteVarInput {
        name: "t".into(),
        dim_names: vec!["time".into()],
        dtype: NcType::Float,
        shape: vec![0],
        data_le: f32_bytes(&[1.0]),
        chunk_shape: Some(vec![1]),
        deflate_level: None,
        shuffle: false,
        fletcher32: false,
        fill_value_le: None,
        attributes: Vec::new(),
        packing: None,
    }];
    assert!(write_dataset(
        &path,
        &[("time".into(), 0)],
        &zero_dim_var,
        &WriteDatasetOptions::default(),
    )
    .is_err());

    // mode='a' on classic format must reject cleanly.
    let bad_classic_append = WriteDatasetOptions {
        mode: WriteDatasetMode::Append,
        format: NcWriteFormat::Classic,
        ..Default::default()
    };
    assert!(write_dataset(&path, &[], &[], &bad_classic_append).is_err());

    // Region update rejecting a variable that spans none of the region dimensions.
    let base_vars = vec![WriteVarInput {
        name: "t".into(),
        dim_names: vec!["time".into(), "x".into()],
        dtype: NcType::Float,
        shape: vec![2, 2],
        data_le: f32_bytes(&[1.0, 2.0, 3.0, 4.0]),
        chunk_shape: Some(vec![2, 2]),
        deflate_level: None,
        shuffle: false,
        fletcher32: false,
        fill_value_le: None,
        attributes: Vec::new(),
        packing: None,
    }];
    let reg_path = dir.path().join("region_check.nc");
    write_dataset(
        &reg_path,
        &[("time".into(), 2), ("x".into(), 2)],
        &base_vars,
        &WriteDatasetOptions::default(),
    )
    .unwrap();
    let bad_region_opts = WriteDatasetOptions {
        mode: WriteDatasetMode::Append,
        region: Some(BTreeMap::from([(
            "other".into(),
            RegionSliceSpec { start: 0, stop: 1 },
        )])),
        ..Default::default()
    };
    assert!(write_dataset(
        &reg_path,
        &[("time".into(), 2), ("x".into(), 2)],
        &base_vars,
        &bad_region_opts,
    )
    .is_err());
}

#[test]
fn write_dataset_append_handles_packing_and_szip_validation() {
    use netcdf_ops::filters::{
        parse_compression_spec, write_netcdf_with_encoding, VariableWriteSpec,
    };
    use netcdf_ops::write_api::CfPackingInput;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("packed_append.nc");
    let base_vars = vec![WriteVarInput {
        name: "base".into(),
        dim_names: vec!["time".into(), "x".into()],
        dtype: NcType::Float,
        shape: vec![2, 4],
        data_le: f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
        chunk_shape: Some(vec![1, 4]),
        deflate_level: None,
        shuffle: false,
        fletcher32: false,
        fill_value_le: None,
        attributes: Vec::new(),
        packing: None,
    }];
    write_dataset(
        &path,
        &[("time".into(), 2), ("x".into(), 4)],
        &base_vars,
        &WriteDatasetOptions {
            unlimited_dims: BTreeSet::from(["time".into()]),
            ..Default::default()
        },
    )
    .unwrap();

    // Adding a new variable with packing in Append mode applies CF packing.
    let packed_new = vec![WriteVarInput {
        name: "packed".into(),
        dim_names: vec!["time".into(), "x".into()],
        dtype: NcType::Float,
        shape: vec![2, 4],
        data_le: f32_bytes(&[270.0, 271.0, 272.0, 273.0, 274.0, 275.0, 276.0, 277.0]),
        chunk_shape: Some(vec![1, 4]),
        deflate_level: None,
        shuffle: false,
        fletcher32: false,
        fill_value_le: None,
        attributes: Vec::new(),
        packing: Some(CfPackingInput {
            target_dtype: NcType::Short,
            scale_factor: Some(0.01),
            add_offset: Some(273.0),
            fill_value: Some(-32767),
            auto_pack: false,
            allow_saturate: false,
        }),
    }];
    write_dataset(
        &path,
        &[("time".into(), 2), ("x".into(), 4)],
        &packed_new,
        &WriteDatasetOptions {
            mode: WriteDatasetMode::Append,
            ..Default::default()
        },
    )
    .unwrap();
    let nc = NcFile::open(&path).unwrap();
    assert_eq!(nc.variable("packed").unwrap().dtype(), &NcType::Short);

    // append_dim and region updates explicitly reject var.packing instead of ignoring it.
    let app_opts = WriteDatasetOptions {
        mode: WriteDatasetMode::Append,
        append_dim: Some("time".into()),
        ..Default::default()
    };
    assert!(write_dataset(
        &path,
        &[("time".into(), 2), ("x".into(), 4)],
        &packed_new,
        &app_opts,
    )
    .is_err());
    let reg_opts = WriteDatasetOptions {
        mode: WriteDatasetMode::Append,
        region: Some(BTreeMap::from([(
            "time".into(),
            RegionSliceSpec { start: 0, stop: 2 },
        )])),
        ..Default::default()
    };
    assert!(write_dataset(
        &path,
        &[("time".into(), 2), ("x".into(), 4)],
        &packed_new,
        &reg_opts,
    )
    .is_err());

    // SZIP rejects odd or out-of-range pixels_per_block and keeps scanline distinct.
    assert!(parse_compression_spec("szip", None, None, Some(15), 4).is_err());
    assert!(parse_compression_spec("szip", None, None, Some(0), 4).is_err());
    assert!(parse_compression_spec("szip", None, None, Some(34), 4).is_err());
    let sz = parse_compression_spec("szip", None, None, Some(16), 4).unwrap();
    assert_eq!(sz[0].client_data[1], 16);
    assert_ne!(sz[0].client_data[3], sz[0].client_data[1]);

    // Overwriting an existing file via write_netcdf_with_encoding succeeds atomically.
    let sz_path = dir.path().join("szip_overwrite.nc");
    let spec = VariableWriteSpec {
        name: "s".into(),
        dims: vec!["n".into()],
        dtype: NcType::Float,
        data_le: f32_bytes(&(0..64).map(|i| i as f32).collect::<Vec<_>>()),
        chunks: Some(vec![64]),
        compression: Some("szip".into()),
        complevel: None,
        shuffle: None,
        blosc_shuffle: None,
        blocksize: Some(16),
        fletcher32: None,
        deflate_profile: None,
        attrs: Vec::new(),
    };
    write_netcdf_with_encoding(
        &sz_path,
        &[("n".into(), 64, false)],
        std::slice::from_ref(&spec),
        &[],
        NcWriteFormat::Nc4,
    )
    .unwrap();
    write_netcdf_with_encoding(
        &sz_path,
        &[("n".into(), 64, false)],
        &[spec],
        &[],
        NcWriteFormat::Nc4,
    )
    .unwrap();
    let h5 = hdf5_reader::Hdf5File::open(&sz_path).unwrap();
    assert_eq!(h5.dataset("/s").unwrap().filters()[0].client_data[3], 64);
}

#[test]
fn region_update_extended_big_endian_honors_deflate_profile() {
    use netcdf_ops::write_api::{write_dataset_ext, ByteOrder, ExtendedVarOptions};
    use netcdf_ops::VarEncodingOptions;
    use netcdf_writer::DeflateProfile;

    let dir = tempfile::tempdir().unwrap();
    let dims = vec![("y".to_string(), 8u64), ("x".to_string(), 48u64)];
    let init_vals: Vec<f32> = (0..(8 * 48)).map(|i| 280.0 + (i as f32) * 0.01).collect();
    let patch_vals: Vec<f32> = (0..(4 * 48))
        .map(|i| 285.0 + ((i % 24) as f32) * 0.25 + ((i / 24) as f32) * 0.05)
        .collect();

    let mut ext = BTreeMap::new();
    ext.insert(
        "t_be".to_string(),
        ExtendedVarOptions {
            byte_order: ByteOrder::BigEndian,
            ..Default::default()
        },
    );

    let mut sizes = Vec::new();
    for (tag, profile) in [
        ("fast", DeflateProfile::Fast),
        ("compact", DeflateProfile::Compact),
    ] {
        let p = dir.path().join(format!("region_be_{tag}.nc"));
        let mut init_opts = WriteDatasetOptions::default();
        init_opts.var_encodings.insert(
            "t_be".into(),
            VarEncodingOptions {
                deflate_profile: Some(profile),
                ..Default::default()
            },
        );
        let init_var = WriteVarInput {
            name: "t_be".into(),
            dim_names: vec!["y".into(), "x".into()],
            dtype: NcType::Float,
            shape: vec![8, 48],
            data_le: f32_bytes(&init_vals),
            chunk_shape: Some(vec![4, 48]),
            deflate_level: Some(1),
            shuffle: true,
            fletcher32: false,
            fill_value_le: None,
            attributes: Vec::new(),
            packing: None,
        };
        let _ = write_dataset_ext(&p, &dims, &[init_var], &ext, &init_opts).unwrap();

        let mut region = BTreeMap::new();
        region.insert("y".to_string(), RegionSliceSpec { start: 4, stop: 8 });
        let mut reg_opts = WriteDatasetOptions::default();
        reg_opts.mode = WriteDatasetMode::Append;
        reg_opts.region = Some(region);
        reg_opts.var_encodings.insert(
            "t_be".into(),
            VarEncodingOptions {
                deflate_profile: Some(profile),
                ..Default::default()
            },
        );
        let patch_var = WriteVarInput {
            name: "t_be".into(),
            dim_names: vec!["y".into(), "x".into()],
            dtype: NcType::Float,
            shape: vec![4, 48],
            data_le: f32_bytes(&patch_vals),
            chunk_shape: None,
            deflate_level: Some(1),
            shuffle: true,
            fletcher32: false,
            fill_value_le: None,
            attributes: Vec::new(),
            packing: None,
        };
        let _ = write_dataset_ext(&p, &dims, &[patch_var], &ext, &reg_opts).unwrap();

        let h5 = hdf5_reader::Hdf5File::open(&p).unwrap();
        let ds = h5.dataset("/t_be").unwrap();
        let deflate_flt = ds
            .filters()
            .iter()
            .find(|f| f.id == netcdf_writer::H5_FILTER_DEFLATE)
            .unwrap();
        assert_eq!(deflate_flt.client_data, vec![1]);
        let got: Vec<f32> = ds
            .read_raw_bytes()
            .unwrap()
            .chunks_exact(4)
            .map(|c| f32::from_be_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(&got[..4 * 48], &init_vals[..4 * 48]);
        assert_eq!(&got[4 * 48..], &patch_vals[..]);
        drop(h5);
        sizes.push(std::fs::metadata(&p).unwrap().len());
    }
    assert!(
        sizes[1] <= sizes[0],
        "expected compact ({}) <= fast ({})",
        sizes[1],
        sizes[0]
    );
}

#[test]
fn write_dataset_exclusive_non_atomic_rejects_existing_on_streaming_and_sink_paths() {
    use netcdf_ops::{OpsError, VarEncodingOptions};

    let dir = tempfile::tempdir().unwrap();
    let dims = vec![("x".to_string(), 4u64)];
    let data = f32_bytes(&[1.0, 2.0, 3.0, 4.0]);

    for (label, custom_comp) in [("default_stream", None), ("custom_sink", Some("zstd"))] {
        let existing = dir.path().join(format!("existing_{label}.nc"));
        std::fs::write(&existing, b"preserve-sentinel").unwrap();

        let mut opts = WriteDatasetOptions::default();
        opts.mode = WriteDatasetMode::Exclusive;
        opts.atomic = false;
        if let Some(comp) = custom_comp {
            opts.var_encodings.insert(
                "v".to_string(),
                VarEncodingOptions {
                    compression: Some(comp.to_string()),
                    ..Default::default()
                },
            );
        }
        let var = WriteVarInput {
            name: "v".to_string(),
            dim_names: vec!["x".to_string()],
            dtype: NcType::Float,
            shape: vec![4],
            data_le: data.clone(),
            chunk_shape: custom_comp.map(|_| vec![4]),
            deflate_level: None,
            shuffle: false,
            fletcher32: false,
            fill_value_le: None,
            attributes: Vec::new(),
            packing: None,
        };
        let err = write_dataset(&existing, &dims, std::slice::from_ref(&var), &opts).unwrap_err();
        assert!(
            matches!(
                err,
                OpsError::Io(ref io_err)
                    | OpsError::Writer(netcdf_writer::Error::Guard(netcdf_writer::GuardError::Io(
                        ref io_err
                    )))
                    if io_err.kind() == std::io::ErrorKind::AlreadyExists
            ),
            "{label}: expected AlreadyExists, got {err:?}"
        );
        assert_eq!(std::fs::read(&existing).unwrap(), b"preserve-sentinel");

        let fresh = dir.path().join(format!("fresh_{label}.nc"));
        write_dataset(&fresh, &dims, &[var], &opts).unwrap();
        let nc = NcFile::open(&fresh).unwrap();
        assert_eq!(
            nc.read_variable::<f32>("v").unwrap().as_slice().unwrap(),
            &[1.0, 2.0, 3.0, 4.0]
        );
    }
}
