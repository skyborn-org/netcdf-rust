use std::io::Cursor;

use hdf5_reader::Hdf5File;
use hdf5_writer::alignment::parse_alignment_spec;
use hdf5_writer::quantize::{
    quantize_f32_le_in_place, quantize_f64_le_in_place, QuantizeConfig, QuantizeMode,
};
use hdf5_writer::{
    AlignmentHint, DatasetBuilder, FilterDescription, Hdf5Appender, Hdf5Builder, Hdf5Writer,
    StreamingDatasetDef, StreamingHdf5Writer, WriteOptions, FILTER_DEFLATE,
};

#[test]
fn alignment_spec_parser_handles_suffixes_and_thresholds() {
    assert_eq!(
        parse_alignment_spec("1M"),
        Some(AlignmentHint {
            threshold: 0,
            alignment: 1024 * 1024,
        })
    );
    assert_eq!(
        parse_alignment_spec("64K,1M"),
        Some(AlignmentHint {
            threshold: 64 * 1024,
            alignment: 1024 * 1024,
        })
    );
    assert_eq!(parse_alignment_spec("0"), None);
    assert_eq!(parse_alignment_spec(""), None);
}

#[test]
fn default_options_match_compact_unaligned_output_and_active_alignment_aligns_chunks() {
    let f32_vals: Vec<f32> = (0..4096).map(|i| i as f32 * 0.25).collect();
    let plan = Hdf5Builder::new()
        .dataset(
            DatasetBuilder::typed_data("field", vec![4, 1024], &f32_vals)
                .unwrap()
                .chunked(vec![1, 1024]),
        )
        .into_plan()
        .unwrap();

    let default_bytes = plan.encode(WriteOptions::default()).unwrap();
    let second_bytes = plan.encode(WriteOptions::default()).unwrap();
    assert_eq!(default_bytes, second_bytes);

    let align = 64 * 1024;
    let aligned_opts = WriteOptions::default()
        .with_alignment(Some(AlignmentHint::new(4096, align).unwrap()))
        .with_meta_block_size(Some(16 * 1024));
    let aligned_bytes = Hdf5Writer::new(Cursor::new(Vec::new()), aligned_opts)
        .finish(plan)
        .unwrap()
        .into_inner();
    assert!(aligned_bytes.len() > default_bytes.len());

    let h5 = Hdf5File::from_bytes(&aligned_bytes).unwrap();
    let manifest = h5.chunk_manifest("field").unwrap();
    assert_eq!(manifest.chunks.len(), 4);
    for chunk in &manifest.chunks {
        assert_eq!(
            chunk.offset % align,
            0,
            "chunk offset {} not aligned to {align}",
            chunk.offset
        );
    }
    let decoded = h5.dataset("field").unwrap().read_array::<f32>().unwrap();
    assert_eq!(
        decoded.as_slice_memory_order().unwrap(),
        f32_vals.as_slice()
    );
}

#[test]
fn streaming_writer_aligns_chunks_above_threshold_only() {
    let align = 32 * 1024;
    let opts =
        WriteOptions::default().with_alignment(Some(AlignmentHint::new(4096, align).unwrap()));
    let big_def = StreamingDatasetDef::typed::<f32>("big", vec![2, 1024]).chunked(vec![1, 1024]);
    let small_def = StreamingDatasetDef::typed::<f32>("small", vec![2, 16]).chunked(vec![1, 16]);
    let mut writer = StreamingHdf5Writer::create(
        Cursor::new(Vec::new()),
        vec![big_def, small_def],
        vec![],
        vec![],
        opts,
    )
    .unwrap();
    let big_id = writer.dataset_id("big").unwrap();
    let small_id = writer.dataset_id("small").unwrap();
    let big_chunk: Vec<u8> = (0..1024u32)
        .flat_map(|i| (i as f32).to_le_bytes())
        .collect();
    let small_chunk: Vec<u8> = (0..16u32).flat_map(|i| (i as f32).to_le_bytes()).collect();
    writer.write_chunk(big_id, &[0, 0], &big_chunk).unwrap();
    writer.write_chunk(small_id, &[0, 0], &small_chunk).unwrap();
    writer.write_chunk(big_id, &[1, 0], &big_chunk).unwrap();
    writer.write_chunk(small_id, &[1, 0], &small_chunk).unwrap();
    let bytes = writer.finish().unwrap().into_inner();

    let h5 = Hdf5File::from_bytes(&bytes).unwrap();
    let big_manifest = h5.chunk_manifest("big").unwrap();
    assert_eq!(big_manifest.chunks.len(), 2);
    for chunk in &big_manifest.chunks {
        assert_eq!(chunk.offset % align, 0);
    }
    let small_manifest = h5.chunk_manifest("small").unwrap();
    assert_eq!(small_manifest.chunks.len(), 2);
    assert!(small_manifest.chunks.iter().any(|c| c.offset % align != 0));
}

#[test]
fn creation_order_tracking_survives_append() {
    let plan = Hdf5Builder::new()
        .dataset(DatasetBuilder::typed_data("z_var", vec![2], &[1_i32, 2]).unwrap())
        .dataset(DatasetBuilder::typed_data("a_var", vec![2], &[3_i32, 4]).unwrap())
        .dataset(DatasetBuilder::typed_data("m_var", vec![2], &[5_i32, 6]).unwrap())
        .into_plan()
        .unwrap();
    let opts = WriteOptions::default().with_creation_order(true);
    let bytes = plan.encode(opts).unwrap();
    let h5 = Hdf5File::from_bytes(&bytes).unwrap();
    let names: Vec<String> = h5
        .root_group()
        .unwrap()
        .datasets()
        .unwrap()
        .into_iter()
        .map(|d| d.name().to_string())
        .collect();
    assert_eq!(names, vec!["z_var", "a_var", "m_var"]);

    let mut appender = Hdf5Appender::open(Cursor::new(bytes)).unwrap();
    let b_def = StreamingDatasetDef::typed::<i32>("b_var", vec![2]);
    let b_bytes: Vec<u8> = [7_i32, 8].iter().flat_map(|v| v.to_le_bytes()).collect();
    appender
        .add_dataset(&b_def, Some(&b_bytes), &Default::default())
        .unwrap();
    let updated = appender.finish().unwrap().into_inner();
    let h5_after = Hdf5File::from_bytes(&updated).unwrap();
    let names_after: Vec<String> = h5_after
        .root_group()
        .unwrap()
        .datasets()
        .unwrap()
        .into_iter()
        .map(|d| d.name().to_string())
        .collect();
    assert_eq!(names_after, vec!["z_var", "a_var", "m_var", "b_var"]);
}

#[test]
fn quantization_preserves_specials_exempt_values_and_parallel_determinism() {
    let fill = -999.0_f32;
    let missing = -888.0_f32;
    let specials = [
        0.0_f32,
        -0.0_f32,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        fill,
        missing,
        1.0e-40_f32,
        std::f32::consts::PI,
        -9.876_543_f32,
    ];
    for mode in [
        QuantizeMode::BitGroom,
        QuantizeMode::GranularBitRound,
        QuantizeMode::BitRound,
    ] {
        let precision = if mode == QuantizeMode::BitRound { 9 } else { 3 };
        let cfg = QuantizeConfig::new(mode, precision);
        let mut buf: Vec<u8> = specials.iter().flat_map(|v| v.to_le_bytes()).collect();
        quantize_f32_le_in_place(&mut buf, &cfg, 0, &[fill.to_bits(), missing.to_bits()]).unwrap();
        let out: Vec<f32> = buf
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(out[0].to_bits(), 0.0_f32.to_bits());
        assert_eq!(out[1].to_bits(), (-0.0_f32).to_bits());
        assert!(out[2].is_nan());
        assert_eq!(out[3], f32::INFINITY);
        assert_eq!(out[4], f32::NEG_INFINITY);
        assert_eq!(out[5].to_bits(), fill.to_bits());
        assert_eq!(out[6].to_bits(), missing.to_bits());
        assert!(out[7] > 0.0 && out[7].is_finite());
    }

    // Full-precision BitGroom nsd=7 on f32 must clamp cleanly without wiping exponent bits.
    let mut one = 1.0_f32.to_le_bytes().to_vec();
    quantize_f32_le_in_place(
        &mut one,
        &QuantizeConfig::new(QuantizeMode::BitGroom, 7),
        0,
        &[],
    )
    .unwrap();
    assert_eq!(
        f32::from_le_bytes(one.try_into().unwrap()).to_bits(),
        1.0_f32.to_bits()
    );

    // Large buffer triggers parallel Rayon chunks while matching chunked sequential offset parity.
    let n = 20_000usize;
    let vals: Vec<f64> = (0..n)
        .map(|i| (i as f64 + 1.0) * 1.234_567_890_123_45)
        .collect();
    let cfg64 = QuantizeConfig::new(QuantizeMode::BitGroom, 4);
    let mut full: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    quantize_f64_le_in_place(&mut full, &cfg64, 0, &[]).unwrap();
    let mut chunked: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    for (ci, slice) in chunked.chunks_mut(1000 * 8).enumerate() {
        quantize_f64_le_in_place(slice, &cfg64, (ci * 1000) as u64, &[]).unwrap();
    }
    assert_eq!(full, chunked);

    // Finite maximum magnitudes must clamp cleanly instead of overflowing to +/-Inf.
    for (val, expected_sign) in [(f32::MAX, 1.0_f32), (-f32::MAX, -1.0_f32)] {
        let mut buf = val.to_le_bytes().to_vec();
        quantize_f32_le_in_place(
            &mut buf,
            &QuantizeConfig::new(QuantizeMode::BitRound, 8),
            0,
            &[],
        )
        .unwrap();
        let got = f32::from_le_bytes(buf.try_into().unwrap());
        assert!(got.is_finite());
        assert_eq!(got.signum(), expected_sign);
    }
    for (val, expected_sign) in [(f64::MAX, 1.0_f64), (-f64::MAX, -1.0_f64)] {
        let mut buf = val.to_le_bytes().to_vec();
        quantize_f64_le_in_place(
            &mut buf,
            &QuantizeConfig::new(QuantizeMode::BitRound, 12),
            0,
            &[],
        )
        .unwrap();
        let got = f64::from_le_bytes(buf.try_into().unwrap());
        assert!(got.is_finite());
        assert_eq!(got.signum(), expected_sign);
    }

    // Invalid CF container names must be rejected during validation.
    for bad_name in ["", " ", ".", "..", "sub/qi", "qi ", "qi\0x"] {
        let cfg = QuantizeConfig::new(QuantizeMode::BitRound, 8)
            .with_cf_metadata(true)
            .with_cf_container_name(bad_name);
        assert!(
            cfg.validate(hdf5_writer::quantize::QuantizeFloatType::F32)
                .is_err(),
            "expected invalid cf_container_name {bad_name:?} to fail"
        );
    }
}

#[test]
fn aligned_compressed_vlen_dataset_stabilizes_without_overlap() {
    let strings: Vec<String> = (0..128)
        .map(|i| format!("record-{i:04}-payload-{}", "x".repeat(i % 17)))
        .collect();
    let plan = Hdf5Builder::new()
        .dataset(
            DatasetBuilder::vlen_string_data("labels", vec![128], &strings)
                .unwrap()
                .chunked(vec![16])
                .filter(FilterDescription {
                    id: FILTER_DEFLATE,
                    name: None,
                    client_data: vec![6],
                }),
        )
        .into_plan()
        .unwrap();
    let align = 4096u64;
    let opts = WriteOptions::default()
        .with_alignment(Some(AlignmentHint::new(16, align).unwrap()))
        .with_meta_block_size(Some(4096));
    let bytes = Hdf5Writer::new(Cursor::new(Vec::new()), opts)
        .finish(plan)
        .unwrap()
        .into_inner();
    let h5 = Hdf5File::from_bytes(&bytes).unwrap();
    let manifest = h5.chunk_manifest("labels").unwrap();
    assert_eq!(manifest.chunks.len(), 8);
    let mut prev_end = 0u64;
    for chunk in &manifest.chunks {
        assert_eq!(chunk.offset % align, 0);
        assert!(chunk.offset >= prev_end);
        prev_end = chunk.offset + chunk.length;
    }
    let decoded = h5.dataset("labels").unwrap().read_strings().unwrap();
    assert_eq!(decoded, strings);
}

#[test]
fn table_granular_bitround_matches_libm_reference_across_decades_and_subnormals() {
    let f64_vals = [
        5e-324_f64,
        1e-323,
        1e-320,
        1e-310,
        1e-308,
        1e-100,
        1e-6,
        0.001,
        0.01,
        0.1,
        0.999_999_999_999,
        1.0,
        1.000_000_000_001,
        1.3125,
        9.999_999,
        10.0,
        100.0,
        1000.0,
        12_345.678_901_234_5,
        1e6,
        1e10,
        1e100,
        -10.0,
        -0.1,
        -1e-308,
        f64::MIN_POSITIVE,
        f64::MAX,
    ];
    for nsd in [1u8, 2, 3, 5, 7, 10, 14, 15] {
        let cfg = QuantizeConfig::new(QuantizeMode::GranularBitRound, nsd);
        let mut buf: Vec<u8> = f64_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        quantize_f64_le_in_place(&mut buf, &cfg, 0, &[]).unwrap();
        for (idx, (&orig, chunk)) in f64_vals.iter().zip(buf.chunks_exact(8)).enumerate() {
            let got = u64::from_le_bytes(chunk.try_into().unwrap());
            let bits = orig.to_bits();
            let av = orig.abs();
            let eb = av.log2().floor();
            let ed = if av > 1.0 {
                av.log10().ceil() - 1.0
            } else {
                av.log10().floor()
            };
            let kp = (((f64::from(nsd) - ed - 1.0) * std::f64::consts::LOG2_10 + eb).ceil() as i32)
                .clamp(0, 52) as u32;
            let clear = 52 - kp;
            let expected = if clear == 0 {
                bits
            } else {
                let mask = (1u64 << clear) - 1;
                let r = bits.wrapping_add(1u64 << (clear - 1)) & !mask;
                if (r & 0x7ff0_0000_0000_0000) == 0x7ff0_0000_0000_0000 {
                    (bits & 0x8000_0000_0000_0000) | 0x7fef_ffff_ffff_ffff
                } else {
                    r
                }
            };
            assert_eq!(
                got, expected,
                "f64 GBR mismatch at nsd={nsd} idx={idx} val={orig:e}: got={got:#x} exp={expected:#x}"
            );
        }
    }
    let f32_vals = [
        f32::from_bits(1),
        1e-43_f32,
        1e-40,
        1.175_494_4e-38,
        0.001,
        0.01,
        0.1,
        1.0,
        1.3125,
        10.0,
        100.0,
        12_345.678,
        1e6,
        f32::MAX,
    ];
    for nsd in [1u8, 2, 3, 4, 5, 6, 7] {
        let cfg = QuantizeConfig::new(QuantizeMode::GranularBitRound, nsd);
        let mut buf: Vec<u8> = f32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        quantize_f32_le_in_place(&mut buf, &cfg, 0, &[]).unwrap();
        for (idx, (&orig, chunk)) in f32_vals.iter().zip(buf.chunks_exact(4)).enumerate() {
            let got = u32::from_le_bytes(chunk.try_into().unwrap());
            let bits = orig.to_bits();
            let av = f64::from(orig.abs());
            let eb = av.log2().floor();
            let ed = if av > 1.0 {
                av.log10().ceil() - 1.0
            } else {
                av.log10().floor()
            };
            let kp = (((f64::from(nsd) - ed - 1.0) * std::f64::consts::LOG2_10 + eb).ceil() as i32)
                .clamp(0, 23) as u32;
            let clear = 23 - kp;
            let expected = if clear == 0 {
                bits
            } else {
                let mask = (1u32 << clear) - 1;
                let r = bits.wrapping_add(1u32 << (clear - 1)) & !mask;
                if (r & 0x7f80_0000) == 0x7f80_0000 {
                    (bits & 0x8000_0000) | 0x7f7f_ffff
                } else {
                    r
                }
            };
            assert_eq!(
                got, expected,
                "f32 GBR mismatch at nsd={nsd} idx={idx} val={orig:e}: got={got:#x} exp={expected:#x}"
            );
        }
    }
}
