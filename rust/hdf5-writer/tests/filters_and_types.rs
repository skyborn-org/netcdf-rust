use hdf5_reader::filters::FilterRegistry;
use hdf5_reader::Hdf5File;
use hdf5_writer::{
    AttributeBuilder, ByteOrder, DatasetBuilder, Datatype, FilterDescription, Hdf5Builder,
    WriteOptions, FILTER_BITSHUFFLE, FILTER_BLOSC, FILTER_BLOSC2, FILTER_BZIP2, FILTER_FCIDECOMP,
    FILTER_LZ4, FILTER_LZF, FILTER_NBIT, FILTER_SCALEOFFSET, FILTER_SHUFFLE, FILTER_SZ, FILTER_SZ3,
    FILTER_SZIP, FILTER_ZFP, FILTER_ZSTD,
};

fn make_filter(id: u16, name: Option<&str>, client_data: Vec<u32>) -> FilterDescription {
    FilterDescription {
        id,
        name: name.map(str::to_string),
        client_data,
    }
}

fn roundtrip_i32_filter(label: &str, filter: FilterDescription) {
    let shape = vec![13u64, 17u64];
    let chunks = vec![5u64, 6u64];
    let values: Vec<i32> = (0..(13 * 17)).map(|i| (i * 37) % 1000 - 200).collect();
    let plan = Hdf5Builder::new()
        .dataset(
            DatasetBuilder::typed_data(label, shape.clone(), &values)
                .unwrap()
                .chunked(chunks)
                .filter(filter),
        )
        .into_plan()
        .unwrap_or_else(|e| panic!("{label}: plan failed: {e}"));
    let bytes = plan
        .encode(WriteOptions::default())
        .unwrap_or_else(|e| panic!("{label}: encode failed: {e}"));
    let file = Hdf5File::from_bytes(&bytes).unwrap();
    let ds = file.dataset(&format!("/{label}")).unwrap();
    let out = ds
        .read_array::<i32>()
        .unwrap_or_else(|e| panic!("{label}: read failed: {e}"));
    assert_eq!(out.shape(), &[13, 17], "{label}: shape mismatch");
    assert_eq!(
        out.as_slice().unwrap(),
        values.as_slice(),
        "{label}: value mismatch"
    );
}

#[test]
fn roundtrip_zstd_bzip2_lz4_and_bitshuffle_with_edge_chunks() {
    roundtrip_i32_filter("zstd", make_filter(FILTER_ZSTD, Some("zstd"), vec![3]));
    roundtrip_i32_filter("bzip2", make_filter(FILTER_BZIP2, Some("bzip2"), vec![5]));
    roundtrip_i32_filter("lzf", make_filter(FILTER_LZF, Some("lzf"), vec![]));
    #[cfg(feature = "lz4")]
    roundtrip_i32_filter("lz4", make_filter(FILTER_LZ4, Some("lz4"), vec![]));
    for comp in [0u32, 2, 3] {
        roundtrip_i32_filter(
            &format!("bitshuffle_{comp}"),
            make_filter(
                FILTER_BITSHUFFLE,
                Some("bitshuffle"),
                vec![0, 0, 4, 0, comp],
            ),
        );
    }
}

#[test]
fn roundtrip_blosc1_and_blosc2_all_codecs_and_shuffles() {
    for (filter_id, prefix) in [(FILTER_BLOSC, "blosc1"), (FILTER_BLOSC2, "blosc2")] {
        for (comp_code, cname) in [
            (0u32, "blosclz"),
            (1, "lz4"),
            (2, "lz4hc"),
            (4, "zlib"),
            (5, "zstd"),
        ] {
            for shuffle in [0u32, 1, 2] {
                let label = format!("{prefix}_{cname}_s{shuffle}");
                let filter = make_filter(
                    filter_id,
                    Some(prefix),
                    vec![2, 1, 4, 0, 5, shuffle, comp_code],
                );
                roundtrip_i32_filter(&label, filter);
            }
        }
    }
}

#[test]
fn roundtrip_szip_nbit_and_scaleoffset_int_and_float_dscale() {
    // SZIP: nearest-neighbor + LSB, 16 pixels/block, 32-bit pixels (interleaved planes).
    roundtrip_i32_filter(
        "szip_nn",
        make_filter(FILTER_SZIP, None, vec![32 | 8, 16, 32, 16]),
    );
    // SZIP: constant high-range unsigned bytes exercising midpoint prediction mapping.
    let raw_bytes: Vec<u8> = vec![240u8; 64];
    let szip_plan = Hdf5Builder::new()
        .dataset(
            DatasetBuilder::typed_data("szip_const", vec![64], &raw_bytes)
                .unwrap()
                .chunked(vec![32])
                .filter(make_filter(FILTER_SZIP, None, vec![32 | 8, 16, 8, 32])),
        )
        .into_plan()
        .unwrap();
    let szip_bytes = szip_plan.encode(WriteOptions::default()).unwrap();
    let szip_file = Hdf5File::from_bytes(&szip_bytes).unwrap();
    assert_eq!(
        szip_file
            .dataset("/szip_const")
            .unwrap()
            .read_array::<u8>()
            .unwrap()
            .as_slice()
            .unwrap(),
        raw_bytes.as_slice()
    );

    // N-Bit: 12-bit precision at bit offset 0 inside 4-byte LE integers.
    let nbit_values: Vec<u32> = (0..32).map(|i| (i * 123) & 0x0FFF).collect();
    let nbit_cd = vec![8, 0, 16, 1, 4, 0, 12, 0];
    let nbit_plan = Hdf5Builder::new()
        .dataset(
            DatasetBuilder::typed_data("nbit", vec![32], &nbit_values)
                .unwrap()
                .chunked(vec![16])
                .filter(make_filter(FILTER_NBIT, None, nbit_cd)),
        )
        .into_plan()
        .unwrap();
    let nbit_bytes = nbit_plan.encode(WriteOptions::default()).unwrap();
    let nbit_file = Hdf5File::from_bytes(&nbit_bytes).unwrap();
    assert_eq!(
        nbit_file
            .dataset("/nbit")
            .unwrap()
            .read_array::<u32>()
            .unwrap()
            .as_slice()
            .unwrap(),
        nbit_values.as_slice()
    );

    // ScaleOffset INT (signed i32) and FLOAT_DSCALE (f64, 2 decimal digits).
    let mut so_int_cd = vec![2u32, 0, 16, 0, 4, 1, 0, 0];
    so_int_cd.resize(20, 0);
    let int_vals: Vec<i32> = (-16..16).map(|v| v * 5 + 1000).collect();
    let so_int_plan = Hdf5Builder::new()
        .dataset(
            DatasetBuilder::typed_data("so_int", vec![32], &int_vals)
                .unwrap()
                .chunked(vec![16])
                .filter(make_filter(FILTER_SCALEOFFSET, None, so_int_cd)),
        )
        .into_plan()
        .unwrap();
    let so_int_bytes = so_int_plan.encode(WriteOptions::default()).unwrap();
    let so_int_file = Hdf5File::from_bytes(&so_int_bytes).unwrap();
    assert_eq!(
        so_int_file
            .dataset("/so_int")
            .unwrap()
            .read_array::<i32>()
            .unwrap()
            .as_slice()
            .unwrap(),
        int_vals.as_slice()
    );

    let mut so_flt_cd = vec![0u32, 2, 16, 1, 8, 0, 0, 0];
    so_flt_cd.resize(20, 0);
    let flt_vals: Vec<f64> = (0..32).map(|i| -10.0 + (i as f64) * 0.25).collect();
    let so_flt_plan = Hdf5Builder::new()
        .dataset(
            DatasetBuilder::typed_data("so_flt", vec![32], &flt_vals)
                .unwrap()
                .chunked(vec![16])
                .filter(make_filter(FILTER_SCALEOFFSET, None, so_flt_cd)),
        )
        .into_plan()
        .unwrap();
    let so_flt_bytes = so_flt_plan.encode(WriteOptions::default()).unwrap();
    let so_flt_file = Hdf5File::from_bytes(&so_flt_bytes).unwrap();
    let got_flt = so_flt_file
        .dataset("/so_flt")
        .unwrap()
        .read_array::<f64>()
        .unwrap();
    for (&got, &exp) in got_flt.iter().zip(flt_vals.iter()) {
        assert!((got - exp).abs() < 1e-2, "got={got}, exp={exp}");
    }

    // ScaleOffset FLOAT_ESCALE remains unsupported with a plain message (no C source paths).
    let mut escale_cd = vec![1u32, 2, 16, 1, 8, 0, 0, 0];
    escale_cd.resize(20, 0);
    let err = Hdf5Builder::new()
        .dataset(
            DatasetBuilder::typed_data("so_escale", vec![16], &flt_vals[..16])
                .unwrap()
                .chunked(vec![16])
                .filter(make_filter(FILTER_SCALEOFFSET, None, escale_cd)),
        )
        .into_plan()
        .unwrap()
        .encode(WriteOptions::default())
        .unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("scaleoffset float E-scale") && !msg.contains("H5Zscaleoffset.c"),
        "unexpected FLOAT_ESCALE error: {msg}"
    );
}

#[test]
fn unwritable_filters_and_oversized_headers_fail_cleanly() {
    let registry = FilterRegistry::new();
    for (id, name) in [(FILTER_SZ, "sz")] {
        let err = Hdf5Builder::new()
            .dataset(
                DatasetBuilder::typed_data("bad", vec![4], &[1_i32, 2, 3, 4])
                    .unwrap()
                    .chunked(vec![4])
                    .filter(make_filter(id, Some(name), vec![])),
            )
            .into_plan()
            .unwrap()
            .encode(WriteOptions::default())
            .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains(&id.to_string()) && msg.contains(name), "{msg}");

        let rd_err = registry
            .apply_with_limit(&make_filter(id, Some(name), vec![]), &[0u8; 8], 4, Some(64))
            .unwrap_err();
        let rd_msg = rd_err.to_string();
        assert!(
            rd_msg.contains(&id.to_string()) && rd_msg.contains(name),
            "{rd_msg}"
        );
    }

    // Shuffle + LZF roundtrip with edge chunks.
    let shape = vec![11u64, 15u64];
    let chunks = vec![4u64, 6u64];
    let values: Vec<i32> = (0..(11 * 15)).map(|i| (i * 19) % 500 - 100).collect();
    let lzf_shuf_bytes = Hdf5Builder::new()
        .dataset(
            DatasetBuilder::typed_data("shuf_lzf", shape, &values)
                .unwrap()
                .chunked(chunks)
                .filter(make_filter(FILTER_SHUFFLE, None, vec![]))
                .filter(make_filter(FILTER_LZF, Some("lzf"), vec![])),
        )
        .into_plan()
        .unwrap()
        .encode(WriteOptions::default())
        .unwrap();
    let lzf_shuf_file = Hdf5File::from_bytes(&lzf_shuf_bytes).unwrap();
    assert_eq!(
        lzf_shuf_file
            .dataset("/shuf_lzf")
            .unwrap()
            .read_array::<i32>()
            .unwrap()
            .as_slice()
            .unwrap(),
        values.as_slice()
    );

    // Blosc1 header claiming 1 GiB output must be rejected before allocation.
    let mut blosc_bomb = vec![0u8; 16];
    blosc_bomb[0] = 2;
    blosc_bomb[1] = 1;
    blosc_bomb[3] = 4;
    blosc_bomb[4..8].copy_from_slice(&(1024u32 * 1024 * 1024).to_le_bytes());
    blosc_bomb[8..12].copy_from_slice(&4096u32.to_le_bytes());
    blosc_bomb[12..16].copy_from_slice(&16u32.to_le_bytes());
    let err = registry
        .apply_with_limit(
            &make_filter(FILTER_BLOSC, Some("blosc"), vec![2, 1, 4, 0, 5, 0, 1]),
            &blosc_bomb,
            4,
            Some(1024),
        )
        .unwrap_err();
    assert!(
        err.to_string().contains("exceed") || err.to_string().contains("limit"),
        "{err}"
    );

    // Bitshuffle header claiming 1 GiB output must be rejected before allocation.
    let mut bs_bomb = vec![0u8; 16];
    bs_bomb[0..8].copy_from_slice(&(1024u64 * 1024 * 1024).to_be_bytes());
    bs_bomb[8..12].copy_from_slice(&4096u32.to_be_bytes());
    let err = registry
        .apply_with_limit(
            &make_filter(FILTER_BITSHUFFLE, Some("bitshuffle"), vec![0, 0, 4, 0, 2]),
            &bs_bomb,
            4,
            Some(1024),
        )
        .unwrap_err();
    assert!(
        err.to_string().contains("exceed") || err.to_string().contains("limit"),
        "{err}"
    );

    // Truncated BZip2 stream must fail cleanly.
    assert!(registry
        .apply_with_limit(
            &make_filter(FILTER_BZIP2, Some("bzip2"), vec![5]),
            b"BZh5",
            4,
            Some(1024),
        )
        .is_err());

    // Zstd frame declaring 16 MiB content size with 64-byte chunk limit must fail.
    let zstd_bomb = [0x28u8, 0xB5, 0x2F, 0xFD, 0xA0, 0x00, 0x00, 0x00, 0x01];
    assert!(registry
        .apply_with_limit(
            &make_filter(FILTER_ZSTD, Some("zstd"), vec![3]),
            &zstd_bomb,
            4,
            Some(64),
        )
        .is_err());
}

#[test]
fn writes_and_reads_object_header_continuation_above_64kib() {
    let mut ds = DatasetBuilder::typed_data("big_hdr", vec![4], &[1_i32, 2, 3, 4]).unwrap();
    let payload = "x".repeat(380);
    for i in 0..210 {
        ds = ds.attribute(AttributeBuilder::fixed_string(
            format!("attr_{i:03}"),
            &payload,
        ));
    }
    let bytes = Hdf5Builder::new()
        .dataset(ds)
        .into_plan()
        .unwrap()
        .encode(WriteOptions::default())
        .unwrap();
    assert!(
        bytes.windows(4).any(|w| w == b"OCHK"),
        "expected OCHK continuation chunk"
    );
    let file = Hdf5File::from_bytes(&bytes).unwrap();
    let reader_ds = file.dataset("/big_hdr").unwrap();
    assert_eq!(reader_ds.attributes().len(), 210);
    assert_eq!(
        reader_ds.read_array::<i32>().unwrap().as_slice().unwrap(),
        &[1, 2, 3, 4]
    );
}

#[test]
fn roundtrip_complex_and_bfloat16_and_float16_types() {
    let c64_vals: Vec<[f32; 2]> = vec![[1.5, -2.5], [0.0, 3.25], [-4.0, 0.5], [7.0, -8.0]];
    let c64_bytes: Vec<u8> = c64_vals
        .iter()
        .flat_map(|pair| {
            pair[0]
                .to_le_bytes()
                .into_iter()
                .chain(pair[1].to_le_bytes())
        })
        .collect();
    let bf16_bits: [u16; 6] = [
        0x0000, // +0.0
        0x8000, // -0.0
        0x3F80, // +1.0
        0x0001, // smallest positive subnormal
        0x7F80, // +inf
        0x7FC1, // quiet NaN
    ];
    let bf16_bytes: Vec<u8> = bf16_bits.iter().flat_map(|b| b.to_le_bytes()).collect();
    let f16_bits: [u16; 4] = [0x3C00, 0xC000, 0x0001, 0x7C00]; // 1.0, -2.0, min subnormal, +inf
    let f16_bytes: Vec<u8> = f16_bits.iter().flat_map(|b| b.to_le_bytes()).collect();

    let bytes = Hdf5Builder::new()
        .dataset(
            DatasetBuilder::new(
                "c64",
                Datatype::Complex {
                    component_size: 4,
                    byte_order: ByteOrder::LittleEndian,
                },
                vec![4],
            )
            .raw_data(c64_bytes.clone()),
        )
        .dataset(
            DatasetBuilder::new(
                "bf16",
                Datatype::BFloat16 {
                    byte_order: ByteOrder::LittleEndian,
                },
                vec![6],
            )
            .raw_data(bf16_bytes),
        )
        .dataset(
            DatasetBuilder::new(
                "f16",
                Datatype::FloatingPoint {
                    size: 2,
                    byte_order: ByteOrder::LittleEndian,
                },
                vec![4],
            )
            .raw_data(f16_bytes),
        )
        .into_plan()
        .unwrap()
        .encode(WriteOptions::default())
        .unwrap();

    let file = Hdf5File::from_bytes(&bytes).unwrap();
    assert_eq!(
        file.dataset("/c64").unwrap().read_native_bytes().unwrap(),
        c64_bytes
    );
    let bf_out = file.dataset("/bf16").unwrap().read_array::<f32>().unwrap();
    assert_eq!(bf_out[0], 0.0);
    assert!(bf_out[1].is_sign_negative() && bf_out[1] == 0.0);
    assert_eq!(bf_out[2], 1.0);
    assert_eq!(bf_out[3].to_bits(), 0x0001_0000);
    assert!(bf_out[4].is_infinite() && bf_out[4].is_sign_positive());
    assert!(bf_out[5].is_nan());

    let f16_out = file.dataset("/f16").unwrap().read_array::<f32>().unwrap();
    assert_eq!(f16_out[0], 1.0);
    assert_eq!(f16_out[1], -2.0);
    assert_eq!(f16_out[2], f32::from_bits(0x3380_0000));
    assert!(f16_out[3].is_infinite() && f16_out[3].is_sign_positive());
}

#[test]
fn supported_filters_table_matches_reader_and_writer() {
    let rd = hdf5_reader::filters::supported_filters();
    let wr = hdf5_writer::supported_filters();
    assert_eq!(rd, wr);
    for (id, expect_read, expect_write) in [
        (FILTER_ZSTD, true, true),
        (FILTER_BZIP2, true, true),
        (FILTER_LZF, true, true),
        (FILTER_FCIDECOMP, true, false),
        (FILTER_BLOSC, true, true),
        (FILTER_BLOSC2, true, true),
        (FILTER_BITSHUFFLE, true, true),
        (FILTER_SZIP, true, true),
        (FILTER_NBIT, true, true),
        (FILTER_SCALEOFFSET, true, true),
        (FILTER_ZFP, true, true),
        (FILTER_SZ3, true, true),
    ] {
        let cap = rd
            .iter()
            .find(|c| c.id == id)
            .unwrap_or_else(|| panic!("missing filter {id}"));
        assert_eq!(cap.can_read, expect_read, "filter {id} can_read");
        assert_eq!(cap.can_write, expect_write, "filter {id} can_write");
    }
    for (id, name) in [(FILTER_SZ, "sz")] {
        assert!(
            !rd.iter().any(|c| c.id == id),
            "unsupported filter {id} should not appear in supported_filters"
        );
        assert_eq!(hdf5_writer::registered_filter_name(id), Some(name));
    }
}
