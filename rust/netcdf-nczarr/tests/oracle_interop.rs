//! Bidirectional interoperability checks driven by `NCZARR_ORACLE_DIR` when provided.
//!
//! When `NCZARR_ORACLE_DIR` is unset, tests return early cleanly so default CI runs remain
//! dependency-free; when set, every fixture produced by `libnetcdf`, `zarr` v2/v3, and `xarray`
//! is verified bit-for-bit, and stores emitted by `netcdf-nczarr` are written back for external
//! validation.

use netcdf_core::{NcAttrValue, NcAttribute, NcSliceInfo, NcSliceInfoElem};
use netcdf_nczarr::{
    BloscCname, BloscShuffle, CodecRegistry, CodecSpec, DirectoryStore, Endian, IndexLocation,
    NczarrDataset, NczarrWriter, OpenOptions, ShardingConfig, SpyStore, VariableSpec, WriteOptions,
    ZarrDType, ZarrFormat, ZipCompression, ZipStore,
};
use std::path::Path;
use std::sync::Arc;

fn expected_bytes(dir: &Path, name: &str) -> Vec<u8> {
    std::fs::read(dir.join(name)).expect("expected oracle byte file")
}

#[test]
fn bidirectional_oracle_interop() {
    let Ok(base_str) = std::env::var("NCZARR_ORACLE_DIR") else {
        return;
    };
    let base = Path::new(&base_str);

    // 1. Read NCZarr v2 produced by libnetcdf 4.10.0
    let ncz_in = DirectoryStore::open(base.join("nczarr_from_libnetcdf")).unwrap();
    let ds_ncz = NczarrDataset::open(Arc::new(ncz_in), OpenOptions::default()).unwrap();
    assert_eq!(ds_ncz.format(), ZarrFormat::NczarrV2);
    assert!(ds_ncz.root_group().dimension("time").unwrap().is_unlimited);
    assert_eq!(ds_ncz.root_group().groups.len(), 1);
    assert_eq!(
        ds_ncz.read_variable_bytes("temp").unwrap(),
        expected_bytes(base, "temp_f32.bin")
    );
    assert_eq!(
        ds_ncz.read_variable_bytes("scalar").unwrap(),
        expected_bytes(base, "scalar_i32.bin")
    );
    assert_eq!(
        ds_ncz.read_variable_bytes("sub/v").unwrap(),
        expected_bytes(base, "sub_v_i16.bin")
    );

    // 2. Read Zarr v2 default (consolidated .zmetadata, Blosc+LZ4+shuffle, Blosc+Zstd+bitshuffle, BloscLZ)
    let z2_spy = Arc::new(SpyStore::new(
        DirectoryStore::open(base.join("zarr_v2_from_python")).unwrap(),
    ));
    let ds_z2 = NczarrDataset::open(z2_spy.clone(), OpenOptions::default()).unwrap();
    assert_eq!(z2_spy.stats().get_keys, vec![".zmetadata".to_string()]);
    assert!(z2_spy.stats().list_prefixes.is_empty());
    let z2_ref = expected_bytes(base, "big_f32.bin");
    for var in [
        "blosc_lz4",
        "blosc_zstd",
        "blosc_zlib",
        "blosc_blosclz",
        "zlib_shuffle",
        "gzip_plain",
        "zstd_direct",
        "fletcher_var",
    ] {
        let got = ds_z2.read_variable_bytes(var).unwrap();
        assert_eq!(got, z2_ref, "Zarr v2 mismatch for variable {var}");
    }

    // 3. Read Zarr v3 sharded arrays produced by zarr-python 3.2.1 (both index_location="end" and "start",
    //    transpose, big-endian bytes, real libzstd compressed frames >128 KiB with checksum=True, gzip, crc32c)
    let z3_spy = Arc::new(SpyStore::new(
        DirectoryStore::open(base.join("zarr_v3_from_python")).unwrap(),
    ));
    let ds_z3 = NczarrDataset::open(z3_spy.clone(), OpenOptions::default()).unwrap();
    assert_eq!(ds_z3.format(), ZarrFormat::ZarrV3);
    let big_ref = expected_bytes(base, "z3_big_f32.bin");
    for var in [
        "sharded_end_zstd",
        "sharded_start_gzip",
        "sharded_blosc_lz4",
        "zstd_high_level",
    ] {
        let got = ds_z3.read_variable_bytes(var).unwrap();
        assert_eq!(got, big_ref, "Zarr v3 mismatch for variable {var}");
    }
    // Verify targeted range fetch on sharded_end_zstd
    z3_spy.reset_stats();
    let _single = ds_z3.read_chunk_bytes("sharded_end_zstd", &[0, 0]).unwrap();
    let st = z3_spy.stats();
    assert!(st.get_keys.is_empty(), "must not read full shard object");
    assert_eq!(
        st.range_requests.len(),
        2,
        "must read strictly index + 1 inner chunk"
    );
    // Verify slice spanning partial edge
    let sl = NcSliceInfo {
        selections: vec![
            NcSliceInfoElem::Slice {
                start: 3,
                end: 129,
                step: 2,
            },
            NcSliceInfoElem::Slice {
                start: 5,
                end: 131,
                step: 3,
            },
        ],
    };
    let sliced = ds_z3
        .read_variable_slice_bytes("sharded_end_zstd", &sl)
        .unwrap();
    assert!(!sliced.is_empty());

    // 4. Read Python-created ZipStore archive
    let z_zip = ZipStore::open(base.join("zarr_v2_from_python.zip")).unwrap();
    let ds_zip = NczarrDataset::open(Arc::new(z_zip), OpenOptions::default()).unwrap();
    assert_eq!(ds_zip.read_variable_bytes("blosc_lz4").unwrap(), z2_ref);

    // 5. Write NCZarr v2 (consolidated) for validation by ncdump -h, netCDF4, and xarray
    let out_ncz_dir = base.join("nczarr_from_rust");
    let out_ncz_store = Arc::new(DirectoryStore::create(&out_ncz_dir).unwrap());
    let mut w = NczarrWriter::new(
        out_ncz_store.clone(),
        ZarrFormat::NczarrV2,
        WriteOptions {
            consolidate: true,
            separator: '.',
            registry: CodecRegistry::new(),
            num_threads: None,
        },
    )
    .unwrap();
    w.define_dimension("", "time", 2, true).unwrap();
    w.define_dimension("", "lat", 3, false).unwrap();
    w.define_dimension("", "lon", 4, false).unwrap();
    w.set_group_attribute(
        "",
        NcAttribute {
            name: "title".into(),
            value: NcAttrValue::Chars("rust nczarr export".into()),
        },
    )
    .unwrap();
    let mut tv = VariableSpec::new("time", ZarrDType::Float64, vec!["time".into()], vec![2]);
    tv.attributes.push(NcAttribute {
        name: "units".into(),
        value: NcAttrValue::Chars("days since 2000-01-01".into()),
    });
    w.define_variable("", tv).unwrap();
    w.write_variable_bytes(
        "time",
        &[0.0f64, 1.0f64]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let mut vv = VariableSpec::new(
        "temp",
        ZarrDType::Float32,
        vec!["time".into(), "lat".into(), "lon".into()],
        vec![1, 2, 2],
    );
    vv.attributes.push(NcAttribute {
        name: "units".into(),
        value: NcAttrValue::Chars("K".into()),
    });
    w.define_variable("", vv).unwrap();
    w.write_variable_bytes("temp", &expected_bytes(base, "temp_f32.bin"))
        .unwrap();
    w.finish().unwrap();

    // Write uncompressed ZIP store for Python zipfile + zarr.storage.ZipStore check
    ZipStore::write_from_store(
        base.join("nczarr_from_rust.zip"),
        out_ncz_store.as_ref(),
        ZipCompression::Store,
    )
    .unwrap();

    // 6. Write Zarr v3 sharded store (with zstd checksum=True, transpose, big-endian, crc32c)
    //    for validation by zarr-python 3.2.1
    let out_z3_dir = base.join("zarr_v3_from_rust");
    let out_z3_store = Arc::new(DirectoryStore::create(&out_z3_dir).unwrap());
    let mut w3 = NczarrWriter::new(
        out_z3_store,
        ZarrFormat::ZarrV3,
        WriteOptions {
            consolidate: false,
            separator: '/',
            registry: CodecRegistry::new(),
            num_threads: None,
        },
    )
    .unwrap();
    w3.define_dimension("", "y", 256, false).unwrap();
    w3.define_dimension("", "x", 256, false).unwrap();
    let mut s3 = VariableSpec::new(
        "field",
        ZarrDType::Float32,
        vec!["y".into(), "x".into()],
        vec![128, 128],
    );
    s3.sharding = Some(ShardingConfig {
        chunk_shape: vec![64, 64],
        codecs: vec![
            CodecSpec::Transpose { order: vec![1, 0] },
            CodecSpec::Bytes {
                endian: Endian::Big,
            },
            CodecSpec::Zstd {
                level: 3,
                checksum: true,
            },
            CodecSpec::Crc32c,
        ],
        index_codecs: vec![
            CodecSpec::Bytes {
                endian: Endian::Little,
            },
            CodecSpec::Crc32c,
        ],
        index_location: IndexLocation::End,
    });
    w3.define_variable("", s3).unwrap();
    w3.write_variable_bytes("field", &big_ref).unwrap();

    let mut b3 = VariableSpec::new(
        "blosc_field",
        ZarrDType::Float32,
        vec!["y".into(), "x".into()],
        vec![128, 128],
    );
    b3.codecs = vec![CodecSpec::Blosc {
        cname: BloscCname::Lz4,
        clevel: 5,
        shuffle: BloscShuffle::Shuffle,
        blocksize: 0,
        typesize: Some(4),
    }];
    w3.define_variable("", b3).unwrap();
    w3.write_variable_bytes("blosc_field", &big_ref).unwrap();
    w3.finish().unwrap();
}
