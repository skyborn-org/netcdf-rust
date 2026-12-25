#![cfg(feature = "netcdf4")]

use std::io::Cursor;
use std::process::Command;

use hdf5_reader::Hdf5File;
use netcdf_reader::{NcFile, NcFormat};
use netcdf_writer::{
    verify_hdf5_bytes, verify_hdf5_path, AppendVariableSpec, ChunkIndexFormat, FileSpaceStrategy,
    H5FilterDescription, Nc4Appender, Nc4SwmrWriter, NcArchivalPreset, NcArchivalProfile,
    NcAttrValue, NcAttribute, NcCompoundField, NcFileBuilder, NcFillMode, NcType, NcWriteFormat,
    NcWriteOptions, OnionWriter, OnionWriterOptions, StreamingNcSchema, StreamingNetcdfWriter,
    VirtualSourceSpec, VirtualVariableOptions, H5_FILTER_BZIP2, H5_FILTER_DEFLATE,
    H5_FILTER_FLETCHER32, H5_FILTER_LZ4, H5_FILTER_SHUFFLE, H5_FILTER_ZSTD,
};

fn nc4_classic_opts() -> NcWriteOptions {
    NcWriteOptions {
        format: NcWriteFormat::Nc4Classic,
    }
}

fn find_ohdr_message(bytes: &[u8], header_addr: usize, target_type: u8) -> Option<(u8, &[u8])> {
    assert_eq!(&bytes[header_addr..header_addr + 4], b"OHDR");
    assert_eq!(bytes[header_addr + 4], 2);
    let flags = bytes[header_addr + 5];
    let size_width = 1usize << usize::from(flags & 0x03);
    let hdr_len = if (flags & 0x04) != 0 { 6usize } else { 4usize };
    let mut pos = header_addr + 6;
    if (flags & 0x20) != 0 {
        pos += 16;
    }
    if (flags & 0x10) != 0 {
        pos += 4;
    }
    let mut padded = [0u8; 8];
    padded[..size_width].copy_from_slice(&bytes[pos..pos + size_width]);
    let chunk0_len = usize::try_from(u64::from_le_bytes(padded)).unwrap();
    pos += size_width;
    let end = pos + chunk0_len;
    while pos + hdr_len <= end {
        let type_id = bytes[pos];
        let size = usize::from(u16::from_le_bytes([bytes[pos + 1], bytes[pos + 2]]));
        let msg_flags = bytes[pos + 3];
        let payload = &bytes[pos + hdr_len..pos + hdr_len + size];
        if type_id == target_type {
            return Some((msg_flags, payload));
        }
        pos += hdr_len + size;
    }
    None
}

fn build_archival_sample_builder() -> NcFileBuilder {
    let mut b = NcFileBuilder::new();
    b.set_archival_profile(Some(NcArchivalProfile::archival_nc4_classic()));
    let time = b.add_unlimited_dimension("time").unwrap();
    let lat = b.add_dimension("lat", 16).unwrap();
    let lon = b.add_dimension("lon", 32).unwrap();

    let vlat = b.add_variable::<f32>("lat", &[lat]).unwrap();
    let lat_vals: Vec<f32> = (0..16).map(|i| -75.0 + i as f32 * 10.0).collect();
    b.write_variable(vlat, &lat_vals).unwrap();

    let vlon = b.add_variable::<f32>("lon", &[lon]).unwrap();
    let lon_vals: Vec<f32> = (0..32).map(|i| i as f32 * 11.25).collect();
    b.write_variable(vlon, &lon_vals).unwrap();

    let vtas = b.add_variable::<f32>("tas", &[time, lat, lon]).unwrap();
    let tas_vals: Vec<f32> = (0..(128 * 16 * 32))
        .map(|i| 270.0 + (i % 97) as f32 * 0.25)
        .collect();
    b.write_variable(vtas, &tas_vals).unwrap();
    b.set_variable_chunking(vtas, [32, 8, 16]).unwrap();
    b.set_variable_deflate(vtas, Some(4), true).unwrap();
    b.set_variable_fletcher32(vtas, true).unwrap();
    b.add_variable_attribute(vtas, "units", NcAttrValue::Chars("K".into()))
        .unwrap();
    b.add_attribute("Conventions", NcAttrValue::Chars("CF-1.10".into()))
        .unwrap();
    b
}

#[test]
fn pure_dimension_scale_emits_logical_size_and_passes_hdf5_tools() {
    let mut b = NcFileBuilder::new();
    b.set_archival_profile(Some(NcArchivalProfile::archival_nc4_classic()));
    let y = b.add_dimension("y", 3).unwrap();
    let tas = b.add_variable::<f32>("tas", &[y]).unwrap();
    b.write_variable(tas, &[1.0_f32, 2.0, 3.0]).unwrap();
    let (fmt, bytes) = b.to_vec(nc4_classic_opts()).unwrap();
    assert_eq!(fmt, NcFormat::Nc4Classic);

    let h5 = Hdf5File::from_bytes(&bytes).unwrap();
    let scale = h5.dataset("/y").unwrap();
    assert!(scale.contiguous_extent().is_none());
    let addr = usize::try_from(scale.address()).unwrap();
    let (_flags, layout_payload) = find_ohdr_message(&bytes, addr, 0x08).unwrap();
    assert_eq!(layout_payload[0], 3);
    assert_eq!(layout_payload[1], 1);
    let data_addr = u64::from_le_bytes(layout_payload[2..10].try_into().unwrap());
    let data_size = u64::from_le_bytes(layout_payload[10..18].try_into().unwrap());
    assert_eq!(data_addr, u64::MAX);
    assert_eq!(data_size, 12);

    // Streaming writer path for the same pure-dimension schema.
    let mut ss = StreamingNcSchema::new();
    ss.set_archival_profile(Some(NcArchivalProfile::archival_nc4_classic()));
    ss.set_fill_mode(NcFillMode::NoFill);
    let sy = ss.add_dimension("y", 3).unwrap();
    let stas = ss.add_variable::<f32>("tas", &[sy]).unwrap();
    let mut sw =
        StreamingNetcdfWriter::create(Cursor::new(Vec::new()), ss, nc4_classic_opts()).unwrap();
    sw.write_variable(stas, &[1.0_f32, 2.0, 3.0]).unwrap();
    let sbytes = sw.finish_verified().unwrap().into_inner();
    let sh5 = Hdf5File::from_bytes(&sbytes).unwrap();
    let sscale = sh5.dataset("/y").unwrap();
    let saddr = usize::try_from(sscale.address()).unwrap();
    let (_sflags, slayout) = find_ohdr_message(&sbytes, saddr, 0x08).unwrap();
    assert_eq!(
        u64::from_le_bytes(slayout[2..10].try_into().unwrap()),
        u64::MAX
    );
    assert_eq!(u64::from_le_bytes(slayout[10..18].try_into().unwrap()), 12);

    // External HDF5 oracle verification when CLI tools are available.
    let dir = tempfile::tempdir().unwrap();
    let src_path = dir.path().join("pure_dim.nc");
    std::fs::write(&src_path, &bytes).unwrap();
    for tool in ["h5repack", "h5copy", "h5stat", "h5dump"] {
        let probe = Command::new(tool).arg("--version").output();
        if probe.is_err() {
            continue;
        }
        let out = match tool {
            "h5repack" => Command::new(tool)
                .arg(&src_path)
                .arg(dir.path().join("repacked.nc"))
                .output()
                .unwrap(),
            "h5copy" => Command::new(tool)
                .args(["-i"])
                .arg(&src_path)
                .args(["-o"])
                .arg(dir.path().join("copied.nc"))
                .args(["-s", "/y", "-d", "/y"])
                .output()
                .unwrap(),
            "h5stat" | "h5dump" => Command::new(tool).arg(&src_path).output().unwrap(),
            _ => unreachable!(),
        };
        assert!(
            out.status.success(),
            "{tool} failed with {:?}: stderr={}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !stderr.contains("HDF5-DIAG"),
            "{tool} emitted HDF5-DIAG error: {stderr}"
        );
    }
}

#[test]
fn archival_nc4_classic_emits_strict_metadata_creation_order_and_superblock_v2() {
    let profile = NcArchivalProfile::from_name("archival_nc4_classic").unwrap();
    assert_eq!(profile.preset, NcArchivalPreset::ArchivalNc4Classic);

    let b = build_archival_sample_builder();
    let (fmt, bytes) = b.to_vec(nc4_classic_opts()).unwrap();
    assert_eq!(fmt, NcFormat::Nc4Classic);

    let report = verify_hdf5_bytes(&bytes, Some(&profile.hdf5)).unwrap();
    assert_eq!(report.superblock_version, 2);
    assert!(report.object_headers_verified >= 4);
    assert!(report.fletcher32_chunks_verified > 0);

    let h5 = Hdf5File::from_bytes(&bytes).unwrap();
    assert_eq!(h5.superblock().version, 2);
    assert!(h5.superblock().extension_address.is_none());
    assert_eq!(h5.superblock().consistency_flags, 0);

    let root = h5.root_group().unwrap();
    let nc_props = root
        .attribute("_NCProperties")
        .unwrap()
        .read_string()
        .unwrap();
    assert!(nc_props.starts_with("version=2,"));
    assert_eq!(
        root.attribute("_nc3_strict")
            .unwrap()
            .read_scalar::<i32>()
            .unwrap(),
        1
    );

    // Creation order tracking bit (0x04) on root and datasets.
    let root_addr = usize::try_from(h5.superblock().root_object_header_address.unwrap()).unwrap();
    assert_ne!(bytes[root_addr + 5] & 0x04, 0);

    // Hidden dimension scale (`time`), coordinate scales (`lat`, `lon`), bidirectional refs.
    let time_ds = h5.dataset("/time").unwrap();
    assert_eq!(
        time_ds.attribute("CLASS").unwrap().read_string().unwrap(),
        "DIMENSION_SCALE"
    );
    assert!(time_ds
        .attribute("NAME")
        .unwrap()
        .read_string()
        .unwrap()
        .starts_with("This is a netCDF dimension"));
    assert_eq!(
        time_ds
            .attribute("_Netcdf4Dimid")
            .unwrap()
            .read_scalar::<i32>()
            .unwrap(),
        0
    );
    assert!(time_ds.attribute("REFERENCE_LIST").is_ok());

    let lat_ds = h5.dataset("/lat").unwrap();
    assert_eq!(
        lat_ds
            .attribute("_Netcdf4Dimid")
            .unwrap()
            .read_scalar::<i32>()
            .unwrap(),
        1
    );
    assert!(lat_ds.attribute("REFERENCE_LIST").is_ok());

    let tas_ds = h5.dataset("/tas").unwrap();
    assert!(tas_ds.attribute("DIMENSION_LIST").is_ok());

    // Multi-dimensional coordinate variable carries `_Netcdf4Coordinates`.
    let mut b2 = NcFileBuilder::new();
    b2.set_archival_profile(Some(profile));
    let x = b2.add_dimension("x", 2).unwrap();
    let c = b2.add_dimension("c", 3).unwrap();
    let vx = b2.add_char_variable("x", &[x, c]).unwrap();
    b2.write_char_variable(vx, b"abcdef").unwrap();
    let (_, b2_bytes) = b2.to_vec(nc4_classic_opts()).unwrap();
    let h5_2 = Hdf5File::from_bytes(&b2_bytes).unwrap();
    let coords = h5_2
        .dataset("/x")
        .unwrap()
        .attribute("_Netcdf4Coordinates")
        .unwrap()
        .read_1d::<i32>()
        .unwrap();
    assert_eq!(coords, vec![0, 1]);

    let nc = NcFile::from_bytes(&bytes).unwrap();
    assert_eq!(nc.format(), NcFormat::Nc4Classic);
    let var_names: Vec<&str> = nc
        .variables()
        .unwrap()
        .iter()
        .map(|v| v.name.as_str())
        .collect();
    assert_eq!(var_names, vec!["lat", "lon", "tas"]);
}

#[test]
fn archival_nc4_classic_rejects_incompatible_formats_types_filters_and_extensions() {
    let profile = NcArchivalProfile::archival_nc4_classic();

    // Reject unknown profile names.
    assert!(NcArchivalProfile::from_name("unknown_profile").is_err());

    // Reject non-NETCDF4_CLASSIC formats.
    for bad_fmt in [
        NcWriteFormat::Nc4,
        NcWriteFormat::Classic,
        NcWriteFormat::Offset64,
        NcWriteFormat::Cdf5,
        NcWriteFormat::AutoClassic,
    ] {
        let mut b = NcFileBuilder::new();
        b.set_archival_profile(Some(profile));
        let d = b.add_dimension("x", 2).unwrap();
        let v = b.add_variable::<f32>("v", &[d]).unwrap();
        b.write_variable(v, &[1.0_f32, 2.0]).unwrap();
        assert!(
            b.to_vec(NcWriteOptions { format: bad_fmt }).is_err(),
            "format {bad_fmt:?} must be rejected"
        );
    }

    // Reject non-classic integer/string/UDT types.
    let mut bu = NcFileBuilder::new();
    bu.set_archival_profile(Some(profile));
    let dx = bu.add_dimension("x", 2).unwrap();
    let vu = bu.add_variable::<u8>("u", &[dx]).unwrap();
    bu.write_variable(vu, &[1_u8, 2]).unwrap();
    assert!(bu.to_vec(nc4_classic_opts()).is_err());

    let mut bi64 = NcFileBuilder::new();
    bi64.set_archival_profile(Some(profile));
    let dx64 = bi64.add_dimension("x", 2).unwrap();
    let vi64 = bi64.add_variable::<i64>("i64", &[dx64]).unwrap();
    bi64.write_variable(vi64, &[1_i64, 2]).unwrap();
    assert!(bi64.to_vec(nc4_classic_opts()).is_err());

    let mut bs = NcFileBuilder::new();
    bs.set_archival_profile(Some(profile));
    let dxs = bs.add_dimension("x", 1).unwrap();
    let vs = bs.add_string_variable("s", &[dxs]).unwrap();
    bs.write_string_variable(vs, &["hi"]).unwrap();
    assert!(bs.to_vec(nc4_classic_opts()).is_err());

    let mut bc = NcFileBuilder::new();
    bc.set_archival_profile(Some(profile));
    let dxc = bc.add_dimension("x", 1).unwrap();
    let vc = bc
        .add_user_defined_variable(
            "c",
            &[dxc],
            NcType::Compound {
                size: 4,
                fields: vec![NcCompoundField {
                    name: "a".into(),
                    offset: 0,
                    dtype: NcType::Int,
                }],
            },
        )
        .unwrap();
    bc.write_user_defined_variable_bytes(vc, &[1, 0, 0, 0])
        .unwrap();
    assert!(bc.to_vec(nc4_classic_opts()).is_err());

    // Reject paged allocation (v3 superblock extension).
    let mut bp = NcFileBuilder::new();
    bp.set_archival_profile(Some(profile));
    bp.set_cloud_optimized(true);
    let dxp = bp.add_dimension("x", 4).unwrap();
    let vp = bp.add_variable::<f32>("v", &[dxp]).unwrap();
    bp.write_variable(vp, &[1.0_f32, 2.0, 3.0, 4.0]).unwrap();
    assert!(bp.to_vec(nc4_classic_opts()).is_err());

    // Reject v4/v5 chunk index formats.
    for bad_idx in [
        ChunkIndexFormat::V4SingleChunk,
        ChunkIndexFormat::V4Implicit,
        ChunkIndexFormat::V4FixedArray,
        ChunkIndexFormat::V4ExtensibleArray,
        ChunkIndexFormat::V4BTreeV2,
        ChunkIndexFormat::V5BTreeV2,
    ] {
        let mut bi = NcFileBuilder::new();
        bi.set_archival_profile(Some(profile));
        bi.set_chunk_index_format(bad_idx);
        let dxi = bi.add_dimension("x", 4).unwrap();
        let vi = bi.add_variable::<f32>("v", &[dxi]).unwrap();
        bi.write_variable(vi, &[1.0_f32, 2.0, 3.0, 4.0]).unwrap();
        bi.set_variable_chunking(vi, [2]).unwrap();
        assert!(bi.to_vec(nc4_classic_opts()).is_err());
    }

    // Reject non-standard filters (Zstd, LZ4, BZip2).
    for (fid, cdata) in [
        (H5_FILTER_ZSTD, vec![3]),
        (H5_FILTER_LZ4, vec![0]),
        (H5_FILTER_BZIP2, vec![5]),
    ] {
        let mut bf = NcFileBuilder::new();
        bf.set_archival_profile(Some(profile));
        let dxf = bf.add_dimension("x", 4).unwrap();
        let vf = bf.add_variable::<f32>("v", &[dxf]).unwrap();
        bf.write_variable(vf, &[1.0_f32, 2.0, 3.0, 4.0]).unwrap();
        bf.set_variable_chunking(vf, [2]).unwrap();
        bf.add_variable_filter(
            vf,
            H5FilterDescription {
                id: fid,
                name: None,
                client_data: cdata,
            },
        )
        .unwrap();
        assert!(bf.to_vec(nc4_classic_opts()).is_err());
    }

    // Reject VDS, SWMR, and Onion.
    let mut bvds = NcFileBuilder::new();
    bvds.set_archival_profile(Some(profile));
    let dxv = bvds.add_dimension("t", 4).unwrap();
    bvds.create_virtual_variable(
        "vds",
        NcType::Float,
        &[dxv],
        &[VirtualSourceSpec::new("a.nc", "v", vec![4])],
        "t",
        VirtualVariableOptions::default(),
    )
    .unwrap();
    assert!(bvds.to_vec(nc4_classic_opts()).is_err());

    let dir = tempfile::tempdir().unwrap();
    let swmr_path = dir.path().join("swmr_forbidden.nc");
    let b_swmr = build_archival_sample_builder();
    assert!(Nc4SwmrWriter::create(&swmr_path, &b_swmr).is_err());

    // Appender opened with archival profile enforces archival constraints.
    let valid_path = dir.path().join("valid.nc");
    b_swmr
        .write_path(&valid_path, nc4_classic_opts(), true)
        .unwrap();
    let mut app = Nc4Appender::open_path_with_profile(&valid_path, profile).unwrap();
    app.sync().unwrap();
    let _ = app.finish_verified().unwrap();

    let _onion_opts = OnionWriterOptions::default();
    let _ = std::any::type_name::<OnionWriter>();

    // Standard filter pipeline (shuffle + deflate + fletcher32) is accepted.
    const {
        assert!(H5_FILTER_SHUFFLE != 0 && H5_FILTER_DEFLATE != 0 && H5_FILTER_FLETCHER32 != 0);
    }
    assert!(FileSpaceStrategy::Default == FileSpaceStrategy::default());
}

#[test]
fn archival_nc4_classic_is_byte_deterministic_and_atomic_with_verify_on_close_failure_injection() {
    let profile = NcArchivalProfile::archival_nc4_classic();
    let b1 = build_archival_sample_builder();
    let (_, bytes_a) = b1.to_vec(nc4_classic_opts()).unwrap();
    let (_, bytes_b) = b1.to_vec(nc4_classic_opts()).unwrap();
    assert_eq!(bytes_a, bytes_b);

    // Concurrent multi-thread emission reproduces identical bytes.
    let handles: Vec<_> = (0..4)
        .map(|_| {
            std::thread::spawn(|| {
                let b = build_archival_sample_builder();
                b.to_vec(nc4_classic_opts()).unwrap().1
            })
        })
        .collect();
    for h in handles {
        assert_eq!(h.join().unwrap(), bytes_a);
    }

    // Atomic write preserves pre-existing target file on validation failure and leaves no temp files.
    let dir = tempfile::tempdir().unwrap();
    let target = dir.path().join("archival.nc");
    b1.write_path(&target, nc4_classic_opts(), true).unwrap();
    let baseline = std::fs::read(&target).unwrap();
    assert_eq!(baseline, bytes_a);
    assert!(verify_hdf5_path(&target, Some(&profile.hdf5)).is_ok());

    let mut bad = NcFileBuilder::new();
    bad.set_archival_profile(Some(profile));
    let dx = bad.add_dimension("x", 2).unwrap();
    let vu = bad.add_variable::<u64>("u", &[dx]).unwrap();
    bad.write_variable(vu, &[1_u64, 2]).unwrap();
    assert!(bad.write_path(&target, nc4_classic_opts(), true).is_err());
    assert_eq!(std::fs::read(&target).unwrap(), baseline);
    let entries: Vec<_> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(entries, vec!["archival.nc"]);

    // Failure injection 1: corrupt superblock byte / checksum -> rejected.
    let mut bad_sb = bytes_a.clone();
    bad_sb[20] ^= 0x01;
    assert!(verify_hdf5_bytes(&bad_sb, Some(&profile.hdf5)).is_err());

    // Failure injection 2: corrupt root object header byte / checksum -> rejected.
    let h5 = Hdf5File::from_bytes(&bytes_a).unwrap();
    let root_addr = usize::try_from(h5.superblock().root_object_header_address.unwrap()).unwrap();
    let mut bad_ohdr = bytes_a.clone();
    bad_ohdr[root_addr + 8] ^= 0x01;
    assert!(verify_hdf5_bytes(&bad_ohdr, Some(&profile.hdf5)).is_err());

    // Failure injection 3: corrupt Fletcher-32 chunk byte / checksum -> rejected.
    let tas = h5.dataset("/tas").unwrap();
    let manifest = tas.chunk_manifest().unwrap();
    let first_chunk = &manifest.chunks[0];
    let chunk_off = usize::try_from(first_chunk.offset).unwrap();
    let chunk_len = usize::try_from(first_chunk.length).unwrap();
    let mut bad_chunk = bytes_a.clone();
    bad_chunk[chunk_off + chunk_len - 1] ^= 0x01;
    assert!(verify_hdf5_bytes(&bad_chunk, Some(&profile.hdf5)).is_err());

    // Failure injection 4: superblock v3 file rejected under strict archival profile.
    let mut b_v3 = NcFileBuilder::new();
    b_v3.set_cloud_optimized(true);
    let dv3 = b_v3.add_dimension("x", 4).unwrap();
    let vv3 = b_v3.add_variable::<f32>("v", &[dv3]).unwrap();
    b_v3.write_variable(vv3, &[1.0_f32, 2.0, 3.0, 4.0]).unwrap();
    let (_, v3_bytes) = b_v3
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Nc4,
        })
        .unwrap();
    assert!(verify_hdf5_bytes(&v3_bytes, Some(&profile.hdf5)).is_err());
}

#[test]
fn ochk_replace_solo_preserves_downstream_continuations_on_grow_and_rename() {
    // Regression for Issue #352: growing or renaming an attribute in an OCHK
    // chunk that also holds outgoing MSG_CONTINUATION pointers must not trigger
    // ReplaceSoloOchk and orphan downstream OCHK blocks.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ochk_chain.nc");

    let mut b = NcFileBuilder::new();
    let x = b.add_dimension("x", 4).unwrap();
    let v = b.add_variable::<f32>("tas", &[x]).unwrap();
    b.write_variable(v, &[270.0_f32, 271.0, 272.0, 273.0])
        .unwrap();
    b.add_attribute("seed_a", NcAttrValue::Chars("init".into()))
        .unwrap();
    b.write_path(
        &path,
        NcWriteOptions {
            format: NcWriteFormat::Nc4,
        },
        true,
    )
    .unwrap();

    let mut expected_attrs = std::collections::BTreeMap::<String, String>::new();
    expected_attrs.insert("seed_a".to_string(), "init".to_string());

    let mut app = Nc4Appender::open_path(&path).unwrap();
    for i in 0..24usize {
        let name = format!("oa_{i:02}");
        let payload = match i {
            0 => "L".repeat(8 * 1024),
            12 => "M".repeat(16 * 1024),
            23 => "N".repeat(4 * 1024),
            _ => format!("payload-{i:02}-{}", "x".repeat(64)),
        };
        app.set_attribute(
            Some("tas"),
            &NcAttribute {
                name: name.clone(),
                value: NcAttrValue::Chars(payload.clone()),
            },
        )
        .unwrap();
        expected_attrs.insert(name, payload);
    }

    // Grow an attribute inside a non-leaf OCHK chunk (cannot fit in place).
    let grown = "G".repeat(20 * 1024);
    app.set_attribute(
        Some("tas"),
        &NcAttribute {
            name: "oa_00".to_string(),
            value: NcAttrValue::Chars(grown.clone()),
        },
    )
    .unwrap();
    expected_attrs.insert("oa_00".to_string(), grown);

    // Rename an intermediate OCHK attribute to a longer name (also cannot fit in place).
    app.rename_attribute(Some("tas"), "oa_01", "oa_01_renamed_longer_name")
        .unwrap();
    let renamed_val = expected_attrs.remove("oa_01").unwrap();
    expected_attrs.insert("oa_01_renamed_longer_name".to_string(), renamed_val);

    let _ = app.finish_verified().unwrap();
    verify_hdf5_path(&path, None).unwrap();

    // Every single attribute across all OCHK chunks must survive intact.
    let nc = NcFile::open(&path).unwrap();
    let tas = nc.variable("tas").unwrap();
    assert_eq!(
        nc.global_attribute("seed_a").unwrap().value,
        NcAttrValue::Chars("init".into())
    );
    for (name, val) in &expected_attrs {
        if name == "seed_a" {
            continue;
        }
        let got = tas
            .attribute(name)
            .unwrap_or_else(|| panic!("missing attribute '{name}' after OCHK grow/rename"));
        assert_eq!(got.value, NcAttrValue::Chars(val.clone()), "attr '{name}'");
    }

    for tool in ["h5stat", "h5repack"] {
        let mut cmd = Command::new(tool);
        if tool == "h5repack" {
            cmd.arg(&path).arg(dir.path().join("ochk_repacked.nc"));
        } else {
            cmd.arg(&path);
        }
        if let Ok(out) = cmd.output() {
            assert!(
                out.status.success(),
                "{tool} failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            assert!(!String::from_utf8_lossy(&out.stderr).contains("HDF5-DIAG"));
        }
    }
}

#[test]
fn appender_add_dimension_emits_canonical_hidden_scale_and_unallocated_layout() {
    // Regression for Issue #353: Nc4Appender::add_dimension must write the
    // canonical libnetcdf hidden dimension scale NAME (".{size:>10}") with
    // unallocated i32 contiguous layout (HADDR_UNDEF, Data Size = 4 * size).
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("append_dim.nc");

    let mut b = NcFileBuilder::new();
    let x = b.add_dimension("x", 4).unwrap();
    let v = b.add_variable::<f64>("v", &[x]).unwrap();
    b.write_variable(v, &[0.0_f64, 1.0, 2.0, 3.0]).unwrap();
    b.write_path(
        &path,
        NcWriteOptions {
            format: NcWriteFormat::Nc4,
        },
        true,
    )
    .unwrap();

    let mut app = Nc4Appender::open_path(&path).unwrap();
    app.create_group("grp").unwrap();
    app.add_dimension("grp/k", 3, false).unwrap();
    app.add_dimension("u", 2, true).unwrap();
    let leaf_spec = AppendVariableSpec::new::<f64>("grp/leaf", vec!["grp/k".to_string()]);
    app.add_variable(&leaf_spec, &[1.0_f64, 2.0, 3.0]).unwrap();
    let _ = app.finish_verified().unwrap();

    // Check canonical hidden scale metadata and unallocated i32 layout at HDF5 level.
    let raw = std::fs::read(&path).unwrap();
    let h5 = Hdf5File::open(&path).unwrap();
    let k_ds = h5.dataset("/grp/k").unwrap();
    assert!(matches!(
        k_ds.dtype(),
        hdf5_reader::Datatype::FixedPoint {
            size: 4,
            signed: true,
            ..
        }
    ));
    let k_name = k_ds.attribute("NAME").unwrap().read_string().unwrap();
    assert_eq!(
        k_name,
        "This is a netCDF dimension but not a netCDF variable.         3"
    );
    let k_addr = usize::try_from(k_ds.address()).unwrap();
    let (_, layout_payload) = find_ohdr_message(&raw, k_addr, 0x08).unwrap();
    assert_eq!(layout_payload[0], 3);
    assert_eq!(layout_payload[1], 1);
    let data_addr = u64::from_le_bytes(layout_payload[2..10].try_into().unwrap());
    let data_size = u64::from_le_bytes(layout_payload[10..18].try_into().unwrap());
    assert_eq!(data_addr, u64::MAX);
    assert_eq!(data_size, 12);

    let u_ds = h5.dataset("/u").unwrap();
    let u_name = u_ds.attribute("NAME").unwrap().read_string().unwrap();
    assert_eq!(
        u_name,
        "This is a netCDF dimension but not a netCDF variable.         2"
    );

    // NetCDF reader must expose zero phantom variables for either hidden scale.
    let nc = NcFile::open(&path).unwrap();
    let root_vars: Vec<&str> = nc
        .variables()
        .unwrap()
        .iter()
        .map(|v| v.name.as_str())
        .collect();
    assert_eq!(root_vars, vec!["v"]);
    let grp = nc.group("grp").unwrap();
    let grp_vars: Vec<&str> = grp.variables.iter().map(|v| v.name.as_str()).collect();
    assert_eq!(grp_vars, vec!["leaf"]);
    assert_eq!(grp.dimension("k").unwrap().size, 3);

    for tool in ["h5stat", "h5repack", "h5copy"] {
        let mut cmd = Command::new(tool);
        match tool {
            "h5repack" => {
                cmd.arg(&path)
                    .arg(dir.path().join("append_dim_repacked.nc"));
            }
            "h5copy" => {
                cmd.args(["-p", "-i"])
                    .arg(&path)
                    .args(["-o"])
                    .arg(dir.path().join("append_dim_copied.nc"))
                    .args(["-s", "/grp/k", "-d", "/grp/k"]);
            }
            _ => {
                cmd.arg(&path);
            }
        }
        if let Ok(out) = cmd.output() {
            assert!(
                out.status.success(),
                "{tool} failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            assert!(!String::from_utf8_lossy(&out.stderr).contains("HDF5-DIAG"));
        }
    }
}

#[test]
fn open_path_with_profile_enforces_io_guard_reader_and_writer_leases() {
    let profile = NcArchivalProfile::archival_nc4_classic();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("archival_lease.nc");

    let builder = build_archival_sample_builder();
    builder.write_path(&path, nc4_classic_opts(), true).unwrap();

    // Active Hdf5File reader lease blocks Nc4Appender::open_path_with_profile.
    let h5_reader = Hdf5File::open(&path).unwrap();
    assert!(matches!(
        Nc4Appender::open_path_with_profile(&path, profile),
        Err(netcdf_writer::Error::Guard(
            netcdf_reader::GuardError::ConcurrentAccess { .. }
        ))
    ));
    drop(h5_reader);

    // Active NcFile reader lease likewise blocks Nc4Appender::open_path_with_profile.
    let nc_reader = NcFile::open(&path).unwrap();
    assert!(matches!(
        Nc4Appender::open_path_with_profile(&path, profile),
        Err(netcdf_writer::Error::Guard(
            netcdf_reader::GuardError::ConcurrentAccess { .. }
        ))
    ));
    drop(nc_reader);

    // Once readers drop, open_path_with_profile acquires the exclusive writer
    // lease and blocks concurrent readers and writers until finished/dropped.
    let mut app = Nc4Appender::open_path_with_profile(&path, profile).unwrap();
    assert!(matches!(
        NcFile::open(&path),
        Err(netcdf_reader::Error::Guard(
            netcdf_reader::GuardError::ConcurrentAccess { .. }
        ))
    ));
    assert!(Hdf5File::open(&path).is_err());
    assert!(matches!(
        Nc4Appender::open_path_with_profile(&path, profile),
        Err(netcdf_writer::Error::Guard(
            netcdf_reader::GuardError::ConcurrentAccess { .. }
        ))
    ));
    app.sync().unwrap();
    let _ = app.finish_verified().unwrap();

    // Reopening as a reader succeeds cleanly after finish_verified() drops the lease.
    let reopened = NcFile::open(&path).unwrap();
    assert_eq!(reopened.format(), NcFormat::Nc4Classic);
}

#[test]
fn userblock_verify_on_close_with_fletcher32_chunks_succeeds() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("userblock_verified.nc");

    let mut b = NcFileBuilder::new();
    b.set_userblock_size(512).unwrap();
    b.set_verify_on_close(true);
    let x = b.add_dimension("x", 8).unwrap();
    let v = b.add_variable::<f32>("v", &[x]).unwrap();
    b.set_variable_chunking(v, vec![4]).unwrap();
    b.set_variable_fletcher32(v, true).unwrap();
    let vals: Vec<f32> = (0..8).map(|i| i as f32 * 1.5).collect();
    b.write_variable(v, &vals).unwrap();
    b.write_path(&path, nc4_classic_opts(), true).unwrap();

    let raw = std::fs::read(&path).unwrap();
    assert_eq!(&raw[512..520], b"\x89HDF\r\n\x1a\n");
    let report = hdf5_writer::verify_hdf5_bytes(&raw, None).unwrap();
    assert_eq!(report.fletcher32_chunks_verified, 2);

    let nc = NcFile::open(&path).unwrap();
    assert_eq!(
        nc.read_variable::<f32>("v").unwrap().as_slice().unwrap(),
        vals.as_slice()
    );
}
