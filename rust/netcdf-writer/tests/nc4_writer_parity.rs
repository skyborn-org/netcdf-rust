use std::io::Cursor;

use hdf5_reader::Hdf5File;
use netcdf_core::{NcAttrValue, NcFormat};
use netcdf_reader::NcFile;
use netcdf_writer::{
    chunking::{
        choose_chunk_shape, ChunkPolicy, ChunkingConfig, NcoChunkMap, NcoChunkPolicy, StorageClass,
    },
    AppendVariableSpec, LayoutHints, NcFileBuilder, NcFillMode, NcWriteFormat, NcWriteOptions,
    QuantizeConfig, QuantizeMode, StreamingNcSchema, StreamingNetcdfWriter,
};

fn nc4_opts() -> NcWriteOptions {
    NcWriteOptions {
        format: NcWriteFormat::Nc4,
    }
}

#[test]
fn nc4_quantize_emits_metadata_cf_container_and_improves_compression() {
    let n = 4096usize;
    let data: Vec<f32> = (0..n)
        .map(|i| 250.0 + (i as f32 * 0.017).sin() * 25.0 + (i as f32) * 1.234_567e-4)
        .collect();

    let mut plain = NcFileBuilder::new();
    let x = plain.add_dimension("x", n as u64).unwrap();
    let v = plain.add_variable::<f32>("t", &[x]).unwrap();
    plain.set_variable_deflate(v, Some(4), true).unwrap();
    plain.write_variable_native(v, &data).unwrap();
    let (_, plain_bytes) = plain.to_vec(nc4_opts()).unwrap();

    let mut quant = NcFileBuilder::new();
    let qx = quant.add_dimension("x", n as u64).unwrap();
    let qbg = quant.add_variable::<f32>("t_bg", &[qx]).unwrap();
    let qgbr = quant.add_variable::<f32>("t_gbr", &[qx]).unwrap();
    let qbr = quant.add_variable::<f32>("t_br", &[qx]).unwrap();
    for id in [qbg, qgbr, qbr] {
        quant.set_variable_deflate(id, Some(4), true).unwrap();
    }
    quant
        .set_variable_quantize(
            qbg,
            QuantizeConfig::new(QuantizeMode::BitGroom, 3).with_cf_metadata(true),
        )
        .unwrap();
    quant
        .set_variable_quantize(
            qgbr,
            QuantizeConfig::new(QuantizeMode::GranularBitRound, 3).with_cf_metadata(true),
        )
        .unwrap();
    quant
        .set_variable_quantize(
            qbr,
            QuantizeConfig::new(QuantizeMode::BitRound, 9).with_cf_metadata(true),
        )
        .unwrap();
    for id in [qbg, qgbr, qbr] {
        quant.write_variable_native(id, &data).unwrap();
    }
    let (_, quant_bytes) = quant.to_vec(nc4_opts()).unwrap();

    // Check single-variable quantized vs plain compression size.
    let mut single_q = NcFileBuilder::new();
    let sx = single_q.add_dimension("x", n as u64).unwrap();
    let sv = single_q.add_variable::<f32>("t", &[sx]).unwrap();
    single_q.set_variable_deflate(sv, Some(4), true).unwrap();
    single_q
        .set_variable_quantize(sv, QuantizeConfig::new(QuantizeMode::BitRound, 9))
        .unwrap();
    single_q.write_variable_native(sv, &data).unwrap();
    let (_, single_q_bytes) = single_q.to_vec(nc4_opts()).unwrap();
    assert!(
        single_q_bytes.len() < plain_bytes.len(),
        "quantized size {} should be smaller than plain {}",
        single_q_bytes.len(),
        plain_bytes.len()
    );

    let file = NcFile::from_bytes(&quant_bytes).unwrap();
    for (name, nc_attr, cf_algo, cf_param, cf_val) in [
        (
            "t_bg",
            "_QuantizeBitGroomNumberOfSignificantDigits",
            "bitgroom",
            "quantization_nsd",
            3_i32,
        ),
        (
            "t_gbr",
            "_QuantizeGranularBitRoundNumberOfSignificantDigits",
            "granular_bitround",
            "quantization_nsd",
            3_i32,
        ),
        (
            "t_br",
            "_QuantizeBitRoundNumberOfSignificantBits",
            "bitround",
            "quantization_nsb",
            9_i32,
        ),
    ] {
        let var = file.variable(name).unwrap();
        assert_eq!(
            var.attribute(nc_attr).unwrap().value,
            NcAttrValue::Ints(vec![cf_val])
        );
        let container_name = var
            .attribute("quantization")
            .unwrap()
            .value
            .as_string()
            .unwrap();
        assert_eq!(
            var.attribute(cf_param).unwrap().value,
            NcAttrValue::Ints(vec![cf_val])
        );
        let container = file.variable(&container_name).unwrap();
        assert_eq!(
            container
                .attribute("algorithm")
                .unwrap()
                .value
                .as_string()
                .unwrap(),
            cf_algo
        );
        assert!(container
            .attribute("implementation")
            .unwrap()
            .value
            .as_string()
            .unwrap()
            .starts_with("netcdf-rust "));
    }

    let gbr = file.read_variable::<f32>("t_gbr").unwrap();
    let max_rel = gbr
        .as_slice_memory_order()
        .unwrap()
        .iter()
        .zip(&data)
        .map(|(&q, &orig)| ((q - orig) / orig).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_rel <= 0.5 * 10_f32.powi(-2),
        "unexpected GBR rel error {max_rel}"
    );

    // Integer dtype and Classic format must reject quantization.
    let mut bad = NcFileBuilder::new();
    let bx = bad.add_dimension("x", 4).unwrap();
    let bi = bad.add_variable::<i32>("iv", &[bx]).unwrap();
    assert!(bad
        .set_variable_quantize(bi, QuantizeConfig::new(QuantizeMode::BitGroom, 3))
        .is_err());
    let bf = bad.add_variable::<f32>("fv", &[bx]).unwrap();
    bad.set_variable_quantize(bf, QuantizeConfig::new(QuantizeMode::BitRound, 9))
        .unwrap();
    bad.write_variable_native(bf, &[1.0_f32, 2.0, 3.0, 4.0])
        .unwrap();
    assert!(bad
        .to_vec(NcWriteOptions {
            format: NcWriteFormat::Classic,
        })
        .is_err());
}

#[test]
fn chunking_policies_match_netcdf_c_and_nco_rules() {
    let cfg = ChunkingConfig::default();
    assert_eq!(
        choose_chunk_shape(&[0], &[true], &["time"], 4, &cfg).unwrap(),
        vec![1024]
    );
    assert_eq!(
        choose_chunk_shape(&[0], &[true], &["time"], 8, &cfg).unwrap(),
        vec![512]
    );
    assert_eq!(
        choose_chunk_shape(&[0], &[true], &["time"], 1, &cfg).unwrap(),
        vec![4096]
    );
    assert_eq!(
        choose_chunk_shape(
            &[0, 721, 1440],
            &[true, false, false],
            &["t", "lat", "lon"],
            4,
            &cfg
        )
        .unwrap(),
        vec![1, 721, 1440]
    );
    assert_eq!(
        choose_chunk_shape(
            &[100, 721, 1440],
            &[false, false, false],
            &["t", "lat", "lon"],
            4,
            &cfg
        )
        .unwrap(),
        vec![25, 241, 480]
    );
    assert_eq!(
        choose_chunk_shape(
            &[99, 721, 1440],
            &[false, false, false],
            &["t", "lat", "lon"],
            4,
            &cfg
        )
        .unwrap(),
        vec![33, 241, 480]
    );
    assert_eq!(
        choose_chunk_shape(
            &[101, 721, 1440],
            &[false, false, false],
            &["t", "lat", "lon"],
            4,
            &cfg
        )
        .unwrap(),
        vec![34, 241, 480]
    );
    assert_eq!(
        choose_chunk_shape(
            &[100, 721, 1440],
            &[false, false, false],
            &["t", "lat", "lon"],
            8,
            &cfg
        )
        .unwrap(),
        vec![25, 181, 360]
    );
    assert_eq!(
        choose_chunk_shape(
            &[100, 200, 300, 400],
            &[false, false, false, false],
            &["a", "b", "c", "d"],
            4,
            &cfg
        )
        .unwrap(),
        vec![17, 40, 60, 80]
    );
    assert_eq!(
        choose_chunk_shape(&[2047, 2047], &[false, false], &["y", "x"], 4, &cfg).unwrap(),
        vec![2047, 2047]
    );
    assert_eq!(
        choose_chunk_shape(&[2048, 2048], &[false, false], &["y", "x"], 4, &cfg).unwrap(),
        vec![1024, 1024]
    );
    assert_eq!(
        choose_chunk_shape(&[4_194_303], &[false], &["x"], 4, &cfg).unwrap(),
        vec![4_194_303]
    );
    assert_eq!(
        choose_chunk_shape(&[4_194_304], &[false], &["x"], 4, &cfg).unwrap(),
        vec![2_097_152]
    );
    let floor_cfg = ChunkingConfig {
        min_chunk_bytes: 12 * 1024 * 1024,
        ..Default::default()
    };
    let floor_chunks = choose_chunk_shape(
        &[100, 721, 1440],
        &[false, false, false],
        &["t", "lat", "lon"],
        4,
        &floor_cfg,
    )
    .unwrap();
    let floor_bytes: u64 = floor_chunks.iter().product::<u64>() * 4;
    assert!(
        (12 * 1024 * 1024..16 * 1024 * 1024).contains(&floor_bytes),
        "unexpected floored chunk {floor_chunks:?} ({floor_bytes} bytes)"
    );

    let greedy = ChunkingConfig {
        policy: ChunkPolicy::GreedyLastDim,
        ..Default::default()
    };
    assert_eq!(
        choose_chunk_shape(
            &[0, 721, 1440],
            &[true, false, false],
            &["t", "lat", "lon"],
            4,
            &greedy
        )
        .unwrap(),
        vec![1, 182, 1440]
    );

    let g2d = ChunkingConfig {
        policy: ChunkPolicy::Nco(NcoChunkPolicy::G2d),
        ..Default::default()
    };
    assert_eq!(
        choose_chunk_shape(
            &[10, 50, 100],
            &[false, false, false],
            &["z", "y", "x"],
            4,
            &g2d
        )
        .unwrap(),
        vec![1, 50, 100]
    );

    let rd1 = ChunkingConfig {
        policy: ChunkPolicy::Nco(NcoChunkPolicy::Map(NcoChunkMap::Rd1)),
        ..Default::default()
    };
    assert_eq!(
        choose_chunk_shape(
            &[10, 50, 100],
            &[false, false, false],
            &["z", "y", "x"],
            4,
            &rd1
        )
        .unwrap(),
        vec![1, 1, 100]
    );

    let mut ovr = ChunkingConfig::default();
    ovr.dim_overrides.insert("lon".into(), 64);
    ovr.scalar_override = Some(32);
    assert_eq!(
        choose_chunk_shape(&[100, 100], &[false, false], &["lat", "lon"], 4, &ovr).unwrap(),
        vec![32, 64]
    );

    let mut compact_builder = NcFileBuilder::new();
    let compact_cfg = ChunkingConfig {
        compact_threshold_bytes: Some(1024),
        ..Default::default()
    };
    compact_builder.set_chunking_config(compact_cfg);
    let x = compact_builder.add_dimension("x", 4).unwrap();
    let tiny = compact_builder.add_variable::<f32>("tiny", &[x]).unwrap();
    compact_builder
        .write_variable_native(tiny, &[1.0_f32, 2.0, 3.0, 4.0])
        .unwrap();
    let summary = compact_builder.plan_variable_storage(tiny, true).unwrap();
    assert_eq!(summary.storage, StorageClass::Compact);
    let (_, bytes) = compact_builder.to_vec(nc4_opts()).unwrap();
    let h5 = Hdf5File::from_bytes(&bytes).unwrap();
    assert_eq!(
        h5.dataset("tiny").unwrap().layout_kind(),
        hdf5_reader::ManifestLayout::Compact
    );
}

#[test]
fn classic_alignment_hints_align_offsets_and_preserve_default_bytes() {
    let mut base = NcFileBuilder::new();
    let n = base.add_dimension("n", 3).unwrap();
    let t = base.add_unlimited_dimension("time").unwrap();
    let a = base.add_variable::<f32>("a", &[n]).unwrap();
    let b = base.add_variable::<f32>("b", &[n]).unwrap();
    let r = base.add_variable::<f32>("r", &[t]).unwrap();
    base.write_variable(a, &[1.0_f32, 2.0, 3.0]).unwrap();
    base.write_variable(b, &[4.0_f32, 5.0, 6.0]).unwrap();
    base.write_variable(r, &[7.0_f32, 8.0]).unwrap();

    let (_, default_bytes) = base.to_vec(NcWriteOptions::classic()).unwrap();
    let mut explicit_default = base.clone();
    explicit_default.set_layout_hints(LayoutHints::default());
    let (_, explicit_bytes) = explicit_default.to_vec(NcWriteOptions::classic()).unwrap();
    assert_eq!(default_bytes, explicit_bytes);

    let align = 4096u64;
    let mut aligned = base.clone();
    aligned.set_layout_hints(
        LayoutHints::default()
            .nc_header_align_size(align)
            .nc_var_align_size(align)
            .nc_record_align_size(align),
    );
    let report = aligned.classic_padding_report(NcFormat::Classic).unwrap();
    assert!(report.total_padding_bytes > 0);
    let (_, aligned_bytes) = aligned.to_vec(NcWriteOptions::classic()).unwrap();
    let file = NcFile::from_bytes(&aligned_bytes).unwrap();
    assert_eq!(
        file.read_variable::<f32>("a")
            .unwrap()
            .as_slice_memory_order()
            .unwrap(),
        &[1.0, 2.0, 3.0]
    );
    assert_eq!(
        file.read_variable::<f32>("b")
            .unwrap()
            .as_slice_memory_order()
            .unwrap(),
        &[4.0, 5.0, 6.0]
    );
    assert_eq!(
        file.read_variable::<f32>("r")
            .unwrap()
            .as_slice_memory_order()
            .unwrap(),
        &[7.0, 8.0]
    );

    // Verify Classic header begin offsets directly (CDF-1: big-endian u32 after vsize).
    let begins = parse_cdf1_var_begins(&aligned_bytes);
    for (name, begin) in &begins {
        assert_eq!(
            begin % align,
            0,
            "variable '{name}' begin offset {begin} not aligned to {align}"
        );
    }
    assert_eq!(begins.len(), 3);
}

fn parse_cdf1_var_begins(bytes: &[u8]) -> Vec<(String, u64)> {
    assert_eq!(&bytes[..4], b"CDF\x01");
    let read_u32 = |pos: usize| -> u32 {
        u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
    };
    let pad4 = |n: usize| (n + 3) & !3;
    let skip_attrs = |pos: &mut usize| {
        let tag = read_u32(*pos);
        let cnt = read_u32(*pos + 4) as usize;
        *pos += 8;
        if tag != 0 {
            for _ in 0..cnt {
                let nlen = read_u32(*pos) as usize;
                *pos += 4 + pad4(nlen);
                let nc_type = read_u32(*pos);
                let count = read_u32(*pos + 4) as usize;
                *pos += 8;
                let width = match nc_type {
                    1 | 2 => 1,
                    3 => 2,
                    4 | 5 => 4,
                    6 => 8,
                    _ => panic!("unexpected classic attr type {nc_type}"),
                };
                *pos += pad4(count * width);
            }
        }
    };
    let mut pos = 8usize;
    let dim_tag = read_u32(pos);
    let dim_cnt = read_u32(pos + 4) as usize;
    pos += 8;
    if dim_tag != 0 {
        for _ in 0..dim_cnt {
            let nlen = read_u32(pos) as usize;
            pos += 4 + pad4(nlen) + 4;
        }
    }
    skip_attrs(&mut pos);
    let var_tag = read_u32(pos);
    let var_cnt = read_u32(pos + 4) as usize;
    pos += 8;
    let mut out = Vec::new();
    if var_tag != 0 {
        for _ in 0..var_cnt {
            let nlen = read_u32(pos) as usize;
            let name = std::str::from_utf8(&bytes[pos + 4..pos + 4 + nlen])
                .unwrap()
                .to_string();
            pos += 4 + pad4(nlen);
            let ndims = read_u32(pos) as usize;
            pos += 4 + ndims * 4;
            skip_attrs(&mut pos);
            pos += 8; // nc_type + vsize
            let begin = u64::from(read_u32(pos));
            pos += 4;
            out.push((name, begin));
        }
    }
    out
}

#[test]
fn nc4_non_coord_prefix_roundtrips_across_monolithic_streaming_and_appender() {
    let mut builder = NcFileBuilder::new();
    let y = builder.add_dimension("y", 2).unwrap();
    let x = builder.add_dimension("x", 3).unwrap();
    let xv = builder.add_variable::<f32>("x", &[y, x]).unwrap();
    builder
        .write_variable_native(xv, &[0.0_f32, 1.0, 2.0, 3.0, 4.0, 5.0])
        .unwrap();
    let (_, mono_bytes) = builder.to_vec(nc4_opts()).unwrap();
    let h5 = Hdf5File::from_bytes(&mono_bytes).unwrap();
    assert!(h5.dataset("x").is_ok());
    assert!(h5.dataset("_nc4_non_coord_x").is_ok());
    let file = NcFile::from_bytes(&mono_bytes).unwrap();
    assert_eq!(file.variable("x").unwrap().shape(), vec![2, 3]);
    assert_eq!(
        file.read_variable::<f32>("x")
            .unwrap()
            .as_slice_memory_order()
            .unwrap(),
        &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    );

    // Streaming writer with non-coord variable in subgroup.
    let mut schema = StreamingNcSchema::new();
    let sy = schema.add_dimension_path("sub/y", 2).unwrap();
    let sx = schema.add_dimension_path("sub/x", 2).unwrap();
    let sv = schema.add_variable_path::<f32>("sub/x", &[sy, sx]).unwrap();
    let mut sw =
        StreamingNetcdfWriter::create(Cursor::new(Vec::new()), schema, nc4_opts()).unwrap();
    sw.write_variable(sv, &[10.0_f32, 11.0, 12.0, 13.0])
        .unwrap();
    let stream_bytes = sw.finish().unwrap().into_inner();
    let sh5 = Hdf5File::from_bytes(&stream_bytes).unwrap();
    assert!(sh5.dataset("sub/_nc4_non_coord_x").is_ok());
    let sfile = NcFile::from_bytes(&stream_bytes).unwrap();
    assert_eq!(
        sfile
            .read_variable::<f32>("sub/x")
            .unwrap()
            .as_slice_memory_order()
            .unwrap(),
        &[10.0, 11.0, 12.0, 13.0]
    );

    // Appender adding non-coord variable sharing existing hidden scale name.
    let mut base = NcFileBuilder::new();
    let by = base.add_dimension("y", 2).unwrap();
    let bx = base.add_dimension("x", 3).unwrap();
    let bv = base.add_variable::<f32>("data", &[by, bx]).unwrap();
    base.write_variable_native(bv, &[1.0_f32; 6]).unwrap();
    let (_, base_bytes) = base.to_vec(nc4_opts()).unwrap();
    let mut appender = netcdf_writer::Nc4Appender::open(Cursor::new(base_bytes)).unwrap();
    let spec = AppendVariableSpec::new::<f32>("x", vec!["y".into(), "x".into()]);
    appender
        .add_variable(&spec, &[2.0_f32, 3.0, 4.0, 5.0, 6.0, 7.0])
        .unwrap();
    let appended = appender.finish().unwrap().into_inner();
    let afile = NcFile::from_bytes(&appended).unwrap();
    assert_eq!(
        afile
            .read_variable::<f32>("x")
            .unwrap()
            .as_slice_memory_order()
            .unwrap(),
        &[2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    );
}

#[test]
fn nc4_emits_ncproperties_preserves_creation_order_and_keeps_hidden_scale_unallocated() {
    let mut schema = StreamingNcSchema::new();
    schema.set_fill_mode(NcFillMode::NoFill);
    let z = schema.add_dimension("z", 2).unwrap();
    let a = schema.add_unlimited_dimension("a").unwrap();
    let m = schema.add_dimension("m", 3).unwrap();
    let vz = schema.add_variable::<f32>("z_var", &[z]).unwrap();
    let va = schema.add_variable::<f32>("a_var", &[a]).unwrap();
    let vm = schema.add_variable::<f32>("m_var", &[m]).unwrap();
    let mut writer =
        StreamingNetcdfWriter::create(Cursor::new(Vec::new()), schema, nc4_opts()).unwrap();
    writer.write_variable(vz, &[1.0_f32, 2.0]).unwrap();
    writer.write_variable(vm, &[3.0_f32, 4.0, 5.0]).unwrap();
    writer
        .write_slab(va, &[99_999], &[2], &[1.0_f32, 2.0])
        .unwrap();
    let bytes = writer.finish().unwrap().into_inner();

    assert!(
        bytes.len() < 16 * 1024,
        "hidden unlimited scale under NoFill bloated file to {} bytes",
        bytes.len()
    );
    let file = NcFile::from_bytes(&bytes).unwrap();
    let var_names: Vec<&str> = file
        .variables()
        .unwrap()
        .iter()
        .map(|v| v.name.as_str())
        .collect();
    assert_eq!(var_names, vec!["z_var", "a_var", "m_var"]);

    let h5 = Hdf5File::from_bytes(&bytes).unwrap();
    let nc_props = h5
        .root_group()
        .unwrap()
        .attribute("_NCProperties")
        .unwrap()
        .read_string()
        .unwrap();
    assert!(
        nc_props.starts_with("version=2,"),
        "unexpected _NCProperties value: {nc_props}"
    );
    let name_attr = h5
        .dataset("z")
        .unwrap()
        .attribute("NAME")
        .unwrap()
        .read_string()
        .unwrap();
    assert_eq!(
        name_attr,
        "This is a netCDF dimension but not a netCDF variable.         2"
    );
}

#[test]
fn nc4_alignment_hints_align_chunks_and_distinct_cf_containers_do_not_collide() {
    let align = 64 * 1024u64;
    let mut builder = NcFileBuilder::new();
    builder.set_layout_hints(
        LayoutHints::default()
            .nc_set_alignment(4096, align)
            .unwrap()
            .meta_block_size(16 * 1024),
    );
    let n = builder.add_dimension("n", 2048).unwrap();
    let v1 = builder.add_variable::<f32>("v1", &[n]).unwrap();
    let v2 = builder.add_variable::<f32>("v2", &[n]).unwrap();
    builder.set_variable_chunking(v1, [1024]).unwrap();
    builder.set_variable_chunking(v2, [1024]).unwrap();
    builder
        .set_variable_quantize(
            v1,
            QuantizeConfig::new(QuantizeMode::GranularBitRound, 1)
                .with_cf_metadata(true)
                .with_cf_container_name("q_one"),
        )
        .unwrap();
    builder
        .set_variable_quantize(
            v2,
            QuantizeConfig::new(QuantizeMode::GranularBitRound, 1)
                .with_cf_metadata(true)
                .with_cf_container_name("q_two"),
        )
        .unwrap();
    let mut sample: Vec<f32> = (0..2048).map(|i| 1.0 + i as f32 * 0.25).collect();
    sample[0] = 10.0;
    sample[1] = 100.0;
    sample[2] = 1.3125;
    sample[3] = 12_345.678;
    builder.write_variable_native(v1, &sample).unwrap();
    builder.write_variable_native(v2, &sample).unwrap();

    let (_, bytes) = builder.to_vec(nc4_opts()).unwrap();
    let h5 = Hdf5File::from_bytes(&bytes).unwrap();
    for chunk in h5.chunk_manifest("v1").unwrap().chunks {
        assert_eq!(chunk.offset % align, 0);
    }
    let file = NcFile::from_bytes(&bytes).unwrap();
    assert_eq!(
        file.variable("v1")
            .unwrap()
            .attribute("quantization")
            .unwrap()
            .value
            .as_string()
            .unwrap(),
        "q_one"
    );
    assert_eq!(
        file.variable("v2")
            .unwrap()
            .attribute("quantization")
            .unwrap()
            .value
            .as_string()
            .unwrap(),
        "q_two"
    );
    // Exact bit parity with libnetcdf 4.10.0 GranularBitRound(nsd=1).
    let qv = file.read_variable::<f32>("v1").unwrap();
    let qslice = qv.as_slice_memory_order().unwrap();
    assert_eq!(qslice[0].to_bits(), 0x4120_0000);
    assert_eq!(qslice[1].to_bits(), 0x42d0_0000);
    assert_eq!(qslice[2].to_bits(), 0x3f80_0000);
    assert_eq!(qslice[3].to_bits(), 0x4680_0000);

    // Genuine collision between `x(y, x)` (mapped to `_nc4_non_coord_x`) and an
    // explicit dataset named `_nc4_non_coord_x` must fail cleanly.
    let mut clash = NcFileBuilder::new();
    let cy = clash.add_dimension("y", 2).unwrap();
    let cx = clash.add_dimension("x", 2).unwrap();
    let cv1 = clash.add_variable::<f32>("x", &[cy, cx]).unwrap();
    let cv2 = clash
        .add_variable::<f32>("_nc4_non_coord_x", &[cy, cx])
        .unwrap();
    clash.write_variable_native(cv1, &[1.0_f32; 4]).unwrap();
    clash.write_variable_native(cv2, &[2.0_f32; 4]).unwrap();
    assert!(clash.to_vec(nc4_opts()).is_err());

    // Invalid CF container name with path separator must fail cleanly.
    let mut bad_cf = NcFileBuilder::new();
    let bn = bad_cf.add_dimension("n", 4).unwrap();
    let bv = bad_cf.add_variable_path::<f32>("grp/temp", &[bn]).unwrap();
    let bad_cfg = QuantizeConfig::new(QuantizeMode::BitRound, 10)
        .with_cf_metadata(true)
        .with_cf_container_name("sub/qi");
    assert!(bad_cf.set_variable_quantize(bv, bad_cfg).is_err());

    // Explicit chunk overrides must still enforce max_chunk_count.
    let limited = ChunkingConfig {
        max_chunk_count: Some(2),
        ..Default::default()
    };
    assert!(netcdf_writer::chunking::plan_storage(
        &[10],
        &[false],
        &["x"],
        4,
        false,
        Some(&[2]),
        false,
        &limited,
    )
    .is_err());
}

#[test]
fn streaming_quantized_chunks_and_slabs_match_monolithic_and_validate_bounds() {
    let values: Vec<f32> = (0..10).map(|i| 10.5 + (i as f32) * 1.123_456_7).collect();
    let qcfg = QuantizeConfig::new(QuantizeMode::BitGroom, 3);

    // Monolithic reference.
    let mut mono = NcFileBuilder::new();
    let mx = mono.add_dimension("x", 10).unwrap();
    let mv = mono.add_variable::<f32>("v", &[mx]).unwrap();
    mono.set_variable_chunking(mv, [5]).unwrap();
    mono.set_variable_quantize(mv, qcfg.clone()).unwrap();
    mono.write_variable_native(mv, &values).unwrap();
    let (_, mono_bytes) = mono.to_vec(nc4_opts()).unwrap();
    let expected: Vec<f32> = NcFile::from_bytes(&mono_bytes)
        .unwrap()
        .read_variable::<f32>("v")
        .unwrap()
        .as_slice_memory_order()
        .unwrap()
        .to_vec();

    let chunk_bytes =
        |slice: &[f32]| -> Vec<u8> { slice.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let chunks = vec![
        (vec![0u64], chunk_bytes(&values[0..5])),
        (vec![1u64], chunk_bytes(&values[5..10])),
    ];

    // 1. Single-chunk API (odd-sized chunk parity at offset 5).
    let make_schema = || {
        let mut s = StreamingNcSchema::new();
        let x = s.add_dimension("x", 10).unwrap();
        let v = s.add_variable::<f32>("v", &[x]).unwrap();
        s.set_variable_chunking(v, [5]).unwrap();
        s.set_variable_quantize(v, qcfg.clone()).unwrap();
        (s, v)
    };
    let (s1, v1) = make_schema();
    let mut w1 = StreamingNetcdfWriter::create(Cursor::new(Vec::new()), s1, nc4_opts()).unwrap();
    w1.write_chunk_bytes(v1, &chunks[0].0, &chunks[0].1)
        .unwrap();
    w1.write_chunk_bytes(v1, &chunks[1].0, &chunks[1].1)
        .unwrap();
    let b1 = w1.finish().unwrap().into_inner();
    let g1: Vec<f32> = NcFile::from_bytes(&b1)
        .unwrap()
        .read_variable::<f32>("v")
        .unwrap()
        .as_slice_memory_order()
        .unwrap()
        .to_vec();
    assert_eq!(
        g1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );

    // 2. Batch API (`write_chunks_bytes`).
    let (s2, v2) = make_schema();
    let mut w2 = StreamingNetcdfWriter::create(Cursor::new(Vec::new()), s2, nc4_opts()).unwrap();
    w2.write_chunks_bytes(v2, &chunks).unwrap();
    let b2 = w2.finish().unwrap().into_inner();
    let g2: Vec<f32> = NcFile::from_bytes(&b2)
        .unwrap()
        .read_variable::<f32>("v")
        .unwrap()
        .as_slice_memory_order()
        .unwrap()
        .to_vec();
    assert_eq!(
        g2.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );

    // 3. Bounded batch API (`write_chunks_bytes_bounded`).
    let (s3, v3) = make_schema();
    let mut w3 = StreamingNetcdfWriter::create(Cursor::new(Vec::new()), s3, nc4_opts()).unwrap();
    let flushed = w3.write_chunks_bytes_bounded(v3, &chunks, 20).unwrap();
    assert_eq!(flushed, 2);
    let b3 = w3.finish().unwrap().into_inner();
    let g3: Vec<f32> = NcFile::from_bytes(&b3)
        .unwrap()
        .read_variable::<f32>("v")
        .unwrap()
        .as_slice_memory_order()
        .unwrap()
        .to_vec();
    assert_eq!(
        g3.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );

    // 4. Short slice / rank mismatch on quantized 2-D slab returns Err instead of panicking.
    let mut s4 = StreamingNcSchema::new();
    let y4 = s4.add_dimension("y", 2).unwrap();
    let x4 = s4.add_dimension("x", 3).unwrap();
    let v4 = s4.add_variable::<f32>("v", &[y4, x4]).unwrap();
    s4.set_variable_quantize(v4, qcfg.clone()).unwrap();
    let mut w4 = StreamingNetcdfWriter::create(Cursor::new(Vec::new()), s4, nc4_opts()).unwrap();
    assert!(w4.write_slab(v4, &[0, 0], &[2, 2], &[1.0_f32]).is_err());
    assert!(w4.write_slab(v4, &[0], &[2, 2], &[1.0_f32; 4]).is_err());
    w4.write_variable(v4, &[1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0])
        .unwrap();
    let _ = w4.finish().unwrap();

    // 5. Non-leading unlimited BitGroom must be rejected explicitly on streaming create.
    let mut s5 = StreamingNcSchema::new();
    let y5 = s5.add_dimension("y", 2).unwrap();
    let x5 = s5.add_unlimited_dimension("x").unwrap();
    let v5 = s5.add_variable::<f32>("v", &[y5, x5]).unwrap();
    s5.set_variable_quantize(v5, qcfg).unwrap();
    assert!(StreamingNetcdfWriter::create(Cursor::new(Vec::new()), s5, nc4_opts()).is_err());
}

#[test]
fn nc4_write_slab_rejects_rank_mismatch_and_inner_oob_without_panic_or_overwrite() {
    // Non-quantized contiguous + chunked (with fixed inner axis) + classic non-record OOB.
    for is_chunked in [false, true] {
        let mut s = StreamingNcSchema::new();
        let y = if is_chunked {
            s.add_unlimited_dimension("y").unwrap()
        } else {
            s.add_dimension("y", 4).unwrap()
        };
        let x = s.add_dimension("x", 4).unwrap();
        let v = s.add_variable::<f32>("field", &[y, x]).unwrap();
        if is_chunked {
            s.set_variable_chunking(v, vec![2, 2]).unwrap();
        }
        let mut w = StreamingNetcdfWriter::create(Cursor::new(Vec::new()), s, nc4_opts()).unwrap();
        let init: Vec<f32> = (0..16).map(|i| i as f32 + 10.0).collect();
        w.write_slab(v, &[0, 0], &[4, 4], &init).unwrap();

        // Rank mismatches must return Err without panicking.
        assert!(w.write_slab(v, &[0], &[2, 2], &[1.0_f32; 4]).is_err());
        assert!(w.write_slab(v, &[0, 0], &[4], &[1.0_f32; 4]).is_err());
        assert!(w.write_slab(v, &[0, 0, 0], &[2, 2], &[1.0_f32; 4]).is_err());

        // Inner-axis OOB (both non-empty and zero-element) must return Err without overwriting.
        assert!(w.write_slab(v, &[0, 2], &[2, 3], &[999.0_f32; 6]).is_err());
        assert!(w.write_slab::<f32>(v, &[0, 5], &[0, 1], &[]).is_err());

        let bytes = w.finish().unwrap().into_inner();
        let got = NcFile::from_bytes(&bytes)
            .unwrap()
            .read_variable::<f32>("field")
            .unwrap();
        assert_eq!(got.as_slice_memory_order().unwrap(), init.as_slice());
    }

    // Classic streaming non-record zero-element OOB must also return Err.
    let mut cs = StreamingNcSchema::new();
    let cy = cs.add_dimension("y", 4).unwrap();
    let cx = cs.add_dimension("x", 4).unwrap();
    let cv = cs.add_variable::<f32>("cfield", &[cy, cx]).unwrap();
    let mut cw = StreamingNetcdfWriter::create(
        Cursor::new(Vec::new()),
        cs,
        NcWriteOptions {
            format: NcWriteFormat::Classic,
        },
    )
    .unwrap();
    assert!(cw.write_slab::<f32>(cv, &[0, 5], &[0, 1], &[]).is_err());
}

#[test]
fn nc4_vds_non_concat_unlimited_dim_infers_extent_and_rejects_mismatch() {
    use netcdf_writer::{VirtualSourceSpec, VirtualVariableOptions};

    let dir = tempfile::tempdir().unwrap();
    let src0_path = dir.path().join("src0.nc");
    let src1_path = dir.path().join("src1.nc");

    let write_src = |path: &std::path::Path, rows: u64, cols: u64, offset: f32| {
        let mut b = NcFileBuilder::new();
        let t = b.add_dimension("t", rows).unwrap();
        let y = b.add_dimension("y", cols).unwrap();
        let v = b.add_variable::<f32>("data", &[t, y]).unwrap();
        let vals: Vec<f32> = (0..(rows * cols)).map(|i| offset + i as f32).collect();
        b.write_variable_native(v, &vals).unwrap();
        let (_, bytes) = b.to_vec(nc4_opts()).unwrap();
        std::fs::write(path, bytes).unwrap();
    };
    write_src(&src0_path, 2, 3, 0.0);
    write_src(&src1_path, 3, 3, 100.0);

    let mut vb = NcFileBuilder::new();
    let vt = vb.add_dimension("t", 5).unwrap();
    let vy = vb.add_unlimited_dimension("y").unwrap();
    let sources = vec![
        VirtualSourceSpec::new("src0.nc", "/data", vec![2, 3]),
        VirtualSourceSpec::new("src1.nc", "/data", vec![3, 3]),
    ];
    vb.create_virtual_variable(
        "data",
        netcdf_core::NcType::Float,
        &[vt, vy],
        &sources,
        "t",
        VirtualVariableOptions::default(),
    )
    .unwrap();
    let (_, vbytes) = vb.to_vec(nc4_opts()).unwrap();
    let vds_path = dir.path().join("vds.nc");
    std::fs::write(&vds_path, vbytes).unwrap();

    let file = NcFile::open(&vds_path).unwrap();
    assert_eq!(file.dimension("y").unwrap().size, 3);
    let arr = file.read_variable::<f32>("data").unwrap();
    assert_eq!(arr.shape(), &[5, 3]);
    assert_eq!(
        arr.as_slice().unwrap(),
        &[
            0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0,
            108.0
        ]
    );

    // Mismatched extent on non-concat unlimited dimension must be rejected.
    let mut bad = NcFileBuilder::new();
    let bt = bad.add_dimension("t", 5).unwrap();
    let by = bad.add_unlimited_dimension("y").unwrap();
    let bad_sources = vec![
        VirtualSourceSpec::new("a.nc", "data", vec![2, 3]),
        VirtualSourceSpec::new("b.nc", "data", vec![3, 4]),
    ];
    assert!(bad
        .create_virtual_variable(
            "data",
            netcdf_core::NcType::Float,
            &[bt, by],
            &bad_sources,
            "t",
            VirtualVariableOptions::default(),
        )
        .is_err());
}

#[test]
fn nc4_custom_string_fill_value_preserved_on_partial_slice_and_unlimited_growth() {
    use netcdf_writer::{NcSliceInfo, NcSliceInfoElem};

    let mut b = NcFileBuilder::new();
    let t = b.add_unlimited_dimension("t").unwrap();
    let x = b.add_dimension("x", 3).unwrap();
    let v = b.add_string_variable("labels", &[t, x]).unwrap();
    b.set_variable_fill_value_string(v, "MISSING").unwrap();

    b.write_string_variable_slice(
        v,
        &NcSliceInfo {
            selections: vec![NcSliceInfoElem::Index(0), NcSliceInfoElem::Index(0)],
        },
        &["alpha"],
    )
    .unwrap();
    b.write_string_variable_slice(
        v,
        &NcSliceInfo {
            selections: vec![NcSliceInfoElem::Index(2), NcSliceInfoElem::Index(1)],
        },
        &["omega"],
    )
    .unwrap();

    let (_, bytes) = b.to_vec(nc4_opts()).unwrap();
    let file = NcFile::from_bytes(&bytes).unwrap();
    let var = file.variable("labels").unwrap();
    assert_eq!(var.shape(), vec![3, 3]);
    assert_eq!(
        var.attribute("_FillValue").unwrap().value,
        NcAttrValue::Strings(vec!["MISSING".to_string()])
    );
    assert_eq!(
        file.read_variable_as_strings("labels").unwrap(),
        vec![
            "alpha", "MISSING", "MISSING", "MISSING", "MISSING", "MISSING", "MISSING", "omega",
            "MISSING",
        ]
        .into_iter()
        .map(String::from)
        .collect::<Vec<_>>()
    );
}
