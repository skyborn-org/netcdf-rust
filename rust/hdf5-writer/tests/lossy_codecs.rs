use hdf5_core::sz3::{self, Sz3Config, Sz3ErrorBoundMode, SZ3_DEFAULT_QUANT_BINS};
use hdf5_core::zfp::{self, ZfpConfig, ZfpMode};
use hdf5_core::{FilterDescription, FloatElemKind, SecurityLimits, FILTER_SZ3, FILTER_ZFP};
use hdf5_reader::filters::{apply_pipeline_into_with_security, FilterRegistry};
use hdf5_reader::Hdf5File;
use hdf5_writer::{DatasetBuilder, Hdf5Builder, WriteOptions};
use proptest::prelude::*;

fn to_le_f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn to_le_f64_bytes(vals: &[f64]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn from_le_f32_bytes(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn from_le_f64_bytes(bytes: &[u8]) -> Vec<f64> {
    bytes
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect()
}

#[test]
fn hdf5_roundtrip_zfp_and_sz3_builtin_filters() {
    let shape = vec![6u64, 10];
    let n = 60usize;
    let data_f32: Vec<f32> = (0..n)
        .map(|i| (i as f32 * 0.17).sin() * 20.0 + 280.0)
        .collect();
    let data_f64: Vec<f64> = (0..n)
        .map(|i| (i as f64 * 0.13).cos() * 50.0 - 10.0)
        .collect();

    let zfp_cd = ZfpConfig {
        mode: ZfpMode::Accuracy(1e-2),
    }
    .to_cd_values(FloatElemKind::F32, &[6, 10])
    .unwrap();
    let sz3_cd = Sz3Config {
        eb_mode: Sz3ErrorBoundMode::AbsAndRel,
        abs_bound: 5e-3,
        rel_bound: 1e-3,
        quant_bin_count: SZ3_DEFAULT_QUANT_BINS,
    }
    .to_cd_values(FloatElemKind::F64, &[6, 10])
    .unwrap();

    let h5_bytes = Hdf5Builder::new()
        .dataset(
            DatasetBuilder::typed_data("zfp_var", shape.clone(), &data_f32)
                .unwrap()
                .chunked(shape.clone())
                .filter(FilterDescription {
                    id: FILTER_ZFP,
                    name: Some("zfp".into()),
                    client_data: zfp_cd,
                }),
        )
        .dataset(
            DatasetBuilder::typed_data("sz3_var", shape.clone(), &data_f64)
                .unwrap()
                .chunked(shape)
                .filter(FilterDescription {
                    id: FILTER_SZ3,
                    name: Some("sz3".into()),
                    client_data: sz3_cd,
                }),
        )
        .into_plan()
        .unwrap()
        .encode(WriteOptions::default())
        .unwrap();

    let reader = Hdf5File::from_bytes(&h5_bytes).unwrap();
    let got_f32 = reader
        .dataset("/zfp_var")
        .unwrap()
        .read_array::<f32>()
        .unwrap();
    let max_zfp = got_f32
        .as_slice()
        .unwrap()
        .iter()
        .zip(&data_f32)
        .map(|(a, b)| (f64::from(*a) - f64::from(*b)).abs())
        .fold(0.0f64, f64::max);
    assert!(max_zfp <= 1e-2, "zfp err {max_zfp}");

    let min_v = data_f64.iter().copied().fold(f64::INFINITY, f64::min);
    let max_v = data_f64.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let bound = (5e-3f64).min(1e-3 * (max_v - min_v));
    let got_f64 = reader
        .dataset("/sz3_var")
        .unwrap()
        .read_array::<f64>()
        .unwrap();
    let max_sz3 = got_f64
        .as_slice()
        .unwrap()
        .iter()
        .zip(&data_f64)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(max_sz3 <= bound, "sz3 err {max_sz3} > {bound}");
}

#[test]
fn security_limits_and_malformed_headers_rejected_before_alloc() {
    let reg = FilterRegistry::new();
    let limits = SecurityLimits::untrusted().with_max_filter_expansion_ratio(4);

    // Craft a ZFP1 header claiming 10000x10000 f64 output (~800 MB) in a 21-byte payload.
    let mut zfp_bomb = Vec::new();
    zfp_bomb.extend_from_slice(b"ZFP1");
    zfp_bomb.push(1);
    zfp_bomb.push(0x55); // f64 (1), ndim=2 (2<<1=4), mode=reversible (5<<4=0x50)
    zfp_bomb.extend_from_slice(&0u16.to_le_bytes());
    zfp_bomb.extend_from_slice(&u16::MAX.to_le_bytes());
    zfp_bomb.push(64);
    zfp_bomb.extend_from_slice(&(-1074i16).to_le_bytes());
    zfp_bomb.extend_from_slice(&10_000u32.to_le_bytes());
    zfp_bomb.extend_from_slice(&10_000u32.to_le_bytes());
    let zfp_cd = ZfpConfig::default()
        .to_cd_values(FloatElemKind::F64, &[10_000, 10_000])
        .unwrap();
    let mut out = Vec::new();
    let err = apply_pipeline_into_with_security(
        &zfp_bomb,
        &[FilterDescription {
            id: FILTER_ZFP,
            name: Some("zfp".into()),
            client_data: zfp_cd.clone(),
        }],
        0,
        8,
        Some(&reg),
        Some(1024),
        Some(&limits),
        &mut out,
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("exceeds") || err.to_string().contains("limit"),
        "{err}"
    );

    // Craft an SZ3R header claiming 10000x10000 f64 output in a tiny payload.
    let mut sz3_bomb = Vec::new();
    sz3_bomb.extend_from_slice(b"SZ3R");
    sz3_bomb.push(1);
    sz3_bomb.push(0x0b); // f64 (1) | lossless (2) | ndim=2 (2<<2=8)
    sz3_bomb.push(0);
    sz3_bomb.push(0);
    sz3_bomb.extend_from_slice(&0u32.to_le_bytes());
    sz3_bomb.extend_from_slice(&0.0f64.to_le_bytes());
    sz3_bomb.extend_from_slice(&10_000u32.to_le_bytes());
    sz3_bomb.extend_from_slice(&10_000u32.to_le_bytes());
    sz3_bomb.extend_from_slice(&0u32.to_le_bytes());
    let sz3_cd = Sz3Config::default()
        .to_cd_values(FloatElemKind::F64, &[10_000, 10_000])
        .unwrap();
    let err = apply_pipeline_into_with_security(
        &sz3_bomb,
        &[FilterDescription {
            id: FILTER_SZ3,
            name: Some("sz3".into()),
            client_data: sz3_cd,
        }],
        0,
        8,
        Some(&reg),
        Some(1024),
        Some(&limits),
        &mut out,
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("exceeds") || err.to_string().contains("limit"),
        "{err}"
    );

    // Truncated headers, wrong magic, bad mode, bad cd_values length, mismatched elem width.
    assert!(zfp::decompress(b"BAD!", 64).is_err());
    assert!(zfp::decompress(b"ZFP1\x01", 64).is_err());
    assert!(sz3::decompress(b"BAD!", 64).is_err());
    assert!(sz3::decompress(b"SZ3R\x01\x00", 64).is_err());
    assert!(zfp::compress_filter(&[0u8; 16], &zfp_cd, 4).is_err());
    assert!(ZfpConfig::from_cd_values(&[1, 3, 0, 0]).is_err());
    assert!(ZfpConfig::from_cd_values(&[3, 3, 0, 0, 1, 0, 4, 0, 0, 0]).is_err());
    assert!(Sz3Config::from_cd_values(&[0, 0, 0, 0]).is_err());
    assert!(Sz3Config::from_cd_values(&[0, 0, 0, 0, 0, 0, 0, 0, 0, 0]).is_err());
    assert!(Sz3Config::from_cd_values(&[0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 17]).is_err());

    // Corrupted trailing garbage & invalid version in SZ3R and ZFP1.
    let raw = to_le_f32_bytes(&[1.0, 2.0, 3.0, 4.0]);
    let cd = ZfpConfig::default()
        .to_cd_values(FloatElemKind::F32, &[4])
        .unwrap();
    let enc = zfp::compress_filter(&raw, &cd, 4).unwrap();
    let mut bad_ver = enc.clone();
    bad_ver[4] = 9;
    assert!(zfp::decompress_filter(&bad_ver, &cd, 4, raw.len()).is_err());

    let sz3_cd_small = Sz3Config::default()
        .to_cd_values(FloatElemKind::F32, &[4])
        .unwrap();
    let mut sz3_enc = sz3::compress_filter(&raw, &sz3_cd_small, 4).unwrap();
    sz3_enc.push(0xff); // trailing byte must be rejected
    assert!(sz3::decompress_filter(&sz3_enc, &sz3_cd_small, 4, raw.len()).is_err());

    // ZFP1 trailing byte and non-zero padding bits must be rejected.
    let mut zfp_trailing = enc.clone();
    zfp_trailing.push(0x00);
    assert!(zfp::decompress_filter(&zfp_trailing, &cd, 4, raw.len()).is_err());
    let zfp_pad_raw = to_le_f32_bytes(&[0.0, 0.0, 0.0, 0.0]);
    let mut zfp_pad_enc = zfp::compress_filter(&zfp_pad_raw, &cd, 4).unwrap();
    // 1 all-zero block uses 2 bits (`0b00`), so the final 6 bits are padding.
    if let Some(last) = zfp_pad_enc.last_mut() {
        *last |= 0x01;
    }
    assert!(zfp::decompress_filter(&zfp_pad_enc, &cd, 4, zfp_pad_raw.len()).is_err());

    // Conflicting/extra codec parameters must be rejected.
    assert!(ZfpConfig::from_spec("zfp:mode=reversible,tolerance=1e-3", None).is_err());
    assert!(ZfpConfig::from_spec("zfp:mode=rate,rate=8,tolerance=1e-3", None).is_err());
    assert!(ZfpConfig::from_spec("zfp:mode=reversible", Some(16)).is_err());
    assert!(ZfpConfig::from_spec("zfp:mode=precision,precision=12", Some(16)).is_err());
    assert!(Sz3Config::from_spec("sz3:mode=abs,rel=1e-4").is_err());
    assert!(Sz3Config::from_spec("sz3:mode=rel,abs=1e-3,rel=1e-4").is_err());

    // Writer must reject mismatched cd_dims, non-float 4-byte types, and big-endian floats.
    let zfp_bad_dims = ZfpConfig::default()
        .to_cd_values(FloatElemKind::F32, &[2, 8])
        .unwrap();
    let sz3_bad_dims = Sz3Config::default()
        .to_cd_values(FloatElemKind::F32, &[2, 8])
        .unwrap();
    let data16 = vec![1.0f32; 16];
    let int16 = vec![1i32; 16];
    let be_bytes: Vec<u8> = data16.iter().flat_map(|v| v.to_be_bytes()).collect();
    let opaque_bytes = vec![0u8; 64];
    for (id, name, bad_cd, good_cd) in [
        (
            FILTER_ZFP,
            "zfp",
            zfp_bad_dims,
            ZfpConfig::default()
                .to_cd_values(FloatElemKind::F32, &[4, 4])
                .unwrap(),
        ),
        (
            FILTER_SZ3,
            "sz3",
            sz3_bad_dims,
            Sz3Config::default()
                .to_cd_values(FloatElemKind::F32, &[4, 4])
                .unwrap(),
        ),
    ] {
        // Mismatched cd_dims = [2, 8] on chunked([4, 4])
        assert!(Hdf5Builder::new()
            .dataset(
                DatasetBuilder::typed_data("bad_dims", vec![4, 4], &data16)
                    .unwrap()
                    .chunked(vec![4, 4])
                    .filter(FilterDescription {
                        id,
                        name: Some(name.into()),
                        client_data: bad_cd,
                    }),
            )
            .into_plan()
            .unwrap()
            .encode(WriteOptions::default())
            .is_err());
        // Non-float i32 (4-byte)
        assert!(Hdf5Builder::new()
            .dataset(
                DatasetBuilder::typed_data("bad_i32", vec![4, 4], &int16)
                    .unwrap()
                    .chunked(vec![4, 4])
                    .filter(FilterDescription {
                        id,
                        name: Some(name.into()),
                        client_data: good_cd.clone(),
                    }),
            )
            .into_plan()
            .unwrap()
            .encode(WriteOptions::default())
            .is_err());
        // Opaque(4)
        assert!(Hdf5Builder::new()
            .dataset(
                DatasetBuilder::new(
                    "bad_opaque",
                    hdf5_core::Datatype::Opaque {
                        size: 4,
                        tag: "test".into(),
                    },
                    vec![4, 4],
                )
                .raw_data(opaque_bytes.clone())
                .chunked(vec![4, 4])
                .filter(FilterDescription {
                    id,
                    name: Some(name.into()),
                    client_data: good_cd.clone(),
                }),
            )
            .into_plan()
            .unwrap()
            .encode(WriteOptions::default())
            .is_err());
        // Big-endian f32
        assert!(Hdf5Builder::new()
            .dataset(
                DatasetBuilder::new(
                    "bad_be",
                    hdf5_core::Datatype::FloatingPoint {
                        size: 4,
                        byte_order: hdf5_core::ByteOrder::BigEndian,
                    },
                    vec![4, 4],
                )
                .raw_data(be_bytes.clone())
                .chunked(vec![4, 4])
                .filter(FilterDescription {
                    id,
                    name: Some(name.into()),
                    client_data: good_cd,
                }),
            )
            .into_plan()
            .unwrap()
            .encode(WriteOptions::default())
            .is_err());
    }
}

proptest! {
    #![proptest_config(ProptestConfig {
        failure_persistence: None,
        ..ProptestConfig::default()
    })]

    #[test]
    fn zfp_accuracy_and_reversible_hold_for_random_f32(
        vals in prop::collection::vec(-1e6f32..1e6f32, 1..=70),
        tol in 1e-4f64..10.0f64,
    ) {
        let len = vals.len() as u32;
        let raw = to_le_f32_bytes(&vals);

        let rev_cd = ZfpConfig { mode: ZfpMode::Reversible }
            .to_cd_values(FloatElemKind::F32, &[len])
            .unwrap();
        let rev_enc = zfp::compress_filter(&raw, &rev_cd, 4).unwrap();
        let rev_dec = zfp::decompress_filter(&rev_enc, &rev_cd, 4, raw.len()).unwrap();
        prop_assert_eq!(&rev_dec, &raw);

        let acc_cd = ZfpConfig { mode: ZfpMode::Accuracy(tol) }
            .to_cd_values(FloatElemKind::F32, &[len])
            .unwrap();
        let acc_enc = zfp::compress_filter(&raw, &acc_cd, 4).unwrap();
        let acc_dec = zfp::decompress_filter(&acc_enc, &acc_cd, 4, raw.len()).unwrap();
        let got = from_le_f32_bytes(&acc_dec);
        for (a, b) in vals.iter().zip(&got) {
            prop_assert!((f64::from(*a) - f64::from(*b)).abs() <= tol);
        }
    }

    #[test]
    fn sz3_abs_rel_and_lossless_hold_for_random_f64(
        vals in prop::collection::vec(-1e5f64..1e5f64, 1..=65),
        abs_eb in 1e-6f64..10.0f64,
        rel_eb in 1e-6f64..1e-1f64,
    ) {
        let len = vals.len() as u32;
        let raw = to_le_f64_bytes(&vals);
        let min_v = vals.iter().copied().fold(f64::INFINITY, f64::min);
        let max_v = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let range = max_v - min_v;

        let loss_cd = Sz3Config::default()
            .to_cd_values(FloatElemKind::F64, &[len])
            .unwrap();
        let loss_enc = sz3::compress_filter(&raw, &loss_cd, 8).unwrap();
        let loss_dec = sz3::decompress_filter(&loss_enc, &loss_cd, 8, raw.len()).unwrap();
        prop_assert_eq!(&loss_dec, &raw);

        let abs_cd = Sz3Config {
            eb_mode: Sz3ErrorBoundMode::Abs,
            abs_bound: abs_eb,
            rel_bound: 0.0,
            quant_bin_count: SZ3_DEFAULT_QUANT_BINS,
        }
        .to_cd_values(FloatElemKind::F64, &[len])
        .unwrap();
        let abs_enc = sz3::compress_filter(&raw, &abs_cd, 8).unwrap();
        let abs_dec = sz3::decompress_filter(&abs_enc, &abs_cd, 8, raw.len()).unwrap();
        for (a, b) in vals.iter().zip(from_le_f64_bytes(&abs_dec)) {
            prop_assert!((a - b).abs() <= abs_eb);
        }

        let rel_cd = Sz3Config {
            eb_mode: Sz3ErrorBoundMode::Rel,
            abs_bound: 0.0,
            rel_bound: rel_eb,
            quant_bin_count: SZ3_DEFAULT_QUANT_BINS,
        }
        .to_cd_values(FloatElemKind::F64, &[len])
        .unwrap();
        let rel_enc = sz3::compress_filter(&raw, &rel_cd, 8).unwrap();
        let rel_dec = sz3::decompress_filter(&rel_enc, &rel_cd, 8, raw.len()).unwrap();
        let bound = rel_eb * range;
        for (a, b) in vals.iter().zip(from_le_f64_bytes(&rel_dec)) {
            prop_assert!((a - b).abs() <= bound);
        }
    }
}
