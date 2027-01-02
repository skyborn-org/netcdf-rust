//! Comprehensive tests for NCZarr v2, Zarr v2/v3 metadata, codecs, sharding, and stores.

use netcdf_core::{NcAttrValue, NcAttribute, NcSliceInfo, NcSliceInfoElem};
use netcdf_nczarr::checksum::{crc32_ieee, crc32c, fletcher32, xxh64};
use netcdf_nczarr::codec::blosc::{self, BloscCname, BloscShuffle};
use netcdf_nczarr::codec::zstd;
use netcdf_nczarr::codec::{decode_pipeline, encode_pipeline, transpose_bytes};
use netcdf_nczarr::{
    parse_nczarr_uri, validate_store_key, ArrayOrder, ByteRange, CodecLimits, CodecRegistry,
    CodecSpec, CustomCodec, DirectoryStore, Endian, Error, IndexLocation, MemoryStore,
    NczarrDataset, NczarrWriter, ObjectStore, ObjectStoreAdapter, OpenOptions, ShardingConfig,
    SpyStore, StoreKind, VariableSpec, WriteOptions, ZarrDType, ZarrFormat, ZarrStore,
    ZipCompression, ZipStore, ZipStoreWriter,
};
use proptest::prelude::*;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};

struct XorCodec;

impl CustomCodec for XorCodec {
    fn id(&self) -> &str {
        "xor_mask"
    }

    fn encode(&self, input: &[u8], config: &Value) -> netcdf_nczarr::Result<Vec<u8>> {
        let mask = config.get("mask").and_then(Value::as_u64).unwrap_or(0x5a) as u8;
        Ok(input.iter().map(|b| b ^ mask).collect())
    }

    fn decode(
        &self,
        input: &[u8],
        config: &Value,
        _expected_len: Option<usize>,
        limits: &CodecLimits,
    ) -> netcdf_nczarr::Result<Vec<u8>> {
        if input.len() > limits.max_chunk_bytes {
            return Err(Error::Codec("exceeds limit".into()));
        }
        self.encode(input, config)
    }
}

struct MapObjectAdapter {
    data: RwLock<BTreeMap<String, Vec<u8>>>,
}

impl ObjectStoreAdapter for MapObjectAdapter {
    fn head(&self, key: &str) -> netcdf_nczarr::Result<Option<u64>> {
        Ok(self.data.read().unwrap().get(key).map(|v| v.len() as u64))
    }

    fn get_range(&self, key: &str, range: ByteRange) -> netcdf_nczarr::Result<Option<Vec<u8>>> {
        let guard = self.data.read().unwrap();
        let Some(buf) = guard.get(key) else {
            return Ok(None);
        };
        let (s, e) = range.resolve(buf.len() as u64)?;
        Ok(Some(buf[s as usize..e as usize].to_vec()))
    }

    fn put(&self, _key: &str, _value: &[u8]) -> netcdf_nczarr::Result<()> {
        Err(Error::ReadOnlyStore("read-only adapter".into()))
    }

    fn delete(&self, _key: &str) -> netcdf_nczarr::Result<()> {
        Err(Error::ReadOnlyStore("read-only adapter".into()))
    }

    fn list_prefix(&self, prefix: &str) -> netcdf_nczarr::Result<Vec<String>> {
        Ok(self
            .data
            .read()
            .unwrap()
            .keys()
            .filter(|k| prefix.is_empty() || k.starts_with(prefix))
            .cloned()
            .collect())
    }
}

fn f32_to_le(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn le_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[test]
fn uri_parsing_and_key_traversal_rejection() {
    let f = parse_nczarr_uri("file:///data/sample%20store#mode=nczarr,file").unwrap();
    assert_eq!(f.store_kind, StoreKind::File);
    assert!(f.is_nczarr);
    assert_eq!(f.target, "/data/sample store");

    let z = parse_nczarr_uri("file:///archive/out.zip#mode=nczarr,zip").unwrap();
    assert_eq!(z.store_kind, StoreKind::Zip);
    assert!(z.is_nczarr);

    let s = parse_nczarr_uri("s3://bucket/prefix#mode=nczarr,s3").unwrap();
    assert_eq!(s.store_kind, StoreKind::S3);
    assert_eq!(s.scheme, "s3");

    let b = parse_nczarr_uri("https://example.org/ds#mode=nczarr,bytes").unwrap();
    assert_eq!(b.store_kind, StoreKind::Bytes);

    assert!(parse_nczarr_uri("ftp://example.org/ds").is_err());
    assert!(parse_nczarr_uri("file:///a#mode=nczarr,bogus").is_err());

    for bad in [
        "",
        "../secret",
        "a/../b",
        "a/./b",
        "/abs",
        "trailing/",
        "a//b",
        "a\\b",
        "bad\0key",
        "C:/win",
    ] {
        assert!(
            matches!(validate_store_key(bad), Err(Error::InvalidKey(_))),
            "expected InvalidKey for {bad:?}"
        );
    }
    assert_eq!(
        validate_store_key("group/var/0.1").unwrap(),
        "group/var/0.1"
    );
}

#[test]
fn checksum_known_vectors() {
    assert_eq!(crc32c(b"123456789"), 0xe306_9283);
    assert_eq!(crc32_ieee(b"123456789"), 0xcbf4_3926);
    assert_eq!(xxh64(b"", 0), 0xef46_db37_51d8_e999);
    assert_eq!(fletcher32(b"abcdef"), fletcher32(b"abcdef"));
}

#[test]
fn consolidated_zmetadata_single_request_open() {
    let mem = Arc::new(MemoryStore::new());
    let mut writer =
        NczarrWriter::new(mem.clone(), ZarrFormat::NczarrV2, WriteOptions::default()).unwrap();
    writer.define_dimension("", "time", 2, true).unwrap();
    writer.define_dimension("", "lat", 3, false).unwrap();
    writer.define_dimension("", "lon", 4, false).unwrap();
    writer
        .set_group_attribute(
            "",
            NcAttribute {
                name: "title".into(),
                value: NcAttrValue::Chars("nczarr demo".into()),
            },
        )
        .unwrap();
    writer.create_group("sub").unwrap();
    writer.define_dimension("sub", "k", 2, false).unwrap();

    let mut temp_spec = VariableSpec::new(
        "temp",
        ZarrDType::Float32,
        vec!["time".into(), "lat".into(), "lon".into()],
        vec![1, 2, 2],
    );
    temp_spec.codecs = vec![
        CodecSpec::Shuffle { elementsize: 4 },
        CodecSpec::Zlib { level: 3 },
    ];
    temp_spec.attributes.push(NcAttribute {
        name: "units".into(),
        value: NcAttrValue::Chars("K".into()),
    });
    writer.define_variable("", temp_spec).unwrap();
    let temp_vals: Vec<f32> = (0..24).map(|i| i as f32 * 0.5).collect();
    writer
        .write_variable_bytes("temp", &f32_to_le(&temp_vals))
        .unwrap();

    let mut scalar_spec = VariableSpec::new("scalar", ZarrDType::Int32, vec![], vec![1]);
    scalar_spec.is_scalar = true;
    writer.define_variable("", scalar_spec).unwrap();
    writer
        .write_variable_bytes("scalar", &42i32.to_le_bytes())
        .unwrap();

    let sub_spec = VariableSpec::new(
        "v",
        ZarrDType::Int16,
        vec!["time".into(), "k".into()],
        vec![1, 2],
    );
    writer.define_variable("sub", sub_spec).unwrap();
    let sub_bytes: Vec<u8> = [1i16, 2, 3, 4]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    writer.write_variable_bytes("sub/v", &sub_bytes).unwrap();
    writer.finish().unwrap();

    let spy = Arc::new(SpyStore::new(
        MemoryStore::from_map(
            mem.list_prefix("")
                .unwrap()
                .into_iter()
                .map(|k| (k.clone(), mem.get(&k).unwrap().unwrap()))
                .collect(),
        )
        .unwrap(),
    ));
    let ds = NczarrDataset::open(spy.clone(), OpenOptions::default()).unwrap();
    let stats = spy.stats();
    assert_eq!(stats.get_keys, vec![".zmetadata".to_string()]);
    assert!(stats.list_prefixes.is_empty());
    assert!(stats.range_requests.is_empty());
    assert_eq!(ds.format(), ZarrFormat::NczarrV2);
    assert_eq!(ds.root_group().groups.len(), 1);
    assert!(ds.root_group().dimension("time").unwrap().is_unlimited);
    assert_eq!(
        le_to_f32(&ds.read_variable_bytes("temp").unwrap()),
        temp_vals
    );
    assert_eq!(
        i32::from_le_bytes(
            ds.read_variable_bytes("scalar")
                .unwrap()
                .try_into()
                .unwrap()
        ),
        42
    );
    assert_eq!(ds.read_variable_bytes("sub/v").unwrap(), sub_bytes);
}

#[test]
fn legacy_uppercase_nczarr_and_pure_zarr_v2_fallback() {
    let store = Arc::new(MemoryStore::new());
    store.put(".zgroup", br#"{"zarr_format":2}"#).unwrap();
    store
        .put(
            ".zattrs",
            br#"{
                "_NCZARR_SUPERBLOCK": {"version": "2.0.0"},
                "_NCZARR_GROUP": {"dims": {"x": 4}, "vars": ["a"], "groups": []},
                "_NCZARR_ATTR": {"types": {"tag": ">S1"}},
                "tag": "legacy"
            }"#,
        )
        .unwrap();
    store
        .put(
            "a/.zarray",
            br#"{"zarr_format":2,"shape":[4],"chunks":[4],"dtype":">i4","fill_value":-9,"order":"C","compressor":null,"filters":null}"#,
        )
        .unwrap();
    store
        .put(
            "a/.zattrs",
            br#"{"_NCZARR_ARRAY":{"dimrefs":["/x"],"storage":"chunked"},"_ARRAY_DIMENSIONS":["x"]}"#,
        )
        .unwrap();
    let be_chunk: Vec<u8> = [10i32, 20, 30, 40]
        .iter()
        .flat_map(|v| v.to_be_bytes())
        .collect();
    store.put("a/0", &be_chunk).unwrap();

    let ds = NczarrDataset::open(store, OpenOptions::default()).unwrap();
    assert_eq!(ds.format(), ZarrFormat::NczarrV2);
    let raw = ds.read_variable_bytes("a").unwrap();
    let vals: Vec<i32> = raw
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(vals, vec![10, 20, 30, 40]);

    // Pure Zarr v2 with only _ARRAY_DIMENSIONS and missing chunk fill value
    let pure = Arc::new(MemoryStore::new());
    pure.put(".zgroup", br#"{"zarr_format":2}"#).unwrap();
    pure.put(
        "y/.zarray",
        br#"{"zarr_format":2,"shape":[4],"chunks":[2],"dtype":"<f4","fill_value":"NaN","order":"C","compressor":null,"filters":null,"dimension_separator":"/"}"#,
    )
    .unwrap();
    pure.put("y/.zattrs", br#"{"_ARRAY_DIMENSIONS":["x"]}"#)
        .unwrap();
    pure.put("y/0", &f32_to_le(&[1.0, 2.0])).unwrap();
    let ds2 = NczarrDataset::open(pure, OpenOptions::default()).unwrap();
    assert_eq!(ds2.format(), ZarrFormat::ZarrV2);
    assert_eq!(ds2.root_group().dimension("x").unwrap().size, 4);
    let y = le_to_f32(&ds2.read_variable_bytes("y").unwrap());
    assert_eq!(y[0], 1.0);
    assert_eq!(y[1], 2.0);
    assert!(y[2].is_nan());
    assert!(y[3].is_nan());
}

#[test]
fn zarr_v3_sharding_targeted_range_fetches_start_and_end() {
    for loc in [IndexLocation::End, IndexLocation::Start] {
        let mem = Arc::new(MemoryStore::new());
        let mut writer = NczarrWriter::new(
            mem.clone(),
            ZarrFormat::ZarrV3,
            WriteOptions {
                consolidate: false,
                separator: '/',
                registry: CodecRegistry::new(),
                num_threads: None,
            },
        )
        .unwrap();
        writer.define_dimension("", "y", 8, false).unwrap();
        writer.define_dimension("", "x", 8, false).unwrap();

        let mut spec = VariableSpec::new(
            "grid",
            ZarrDType::Float32,
            vec!["y".into(), "x".into()],
            vec![4, 4],
        );
        spec.sharding = Some(ShardingConfig {
            chunk_shape: vec![2, 2],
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
            index_location: loc,
        });
        writer.define_variable("", spec).unwrap();
        let vals: Vec<f32> = (0..64).map(|i| i as f32).collect();
        writer
            .write_variable_bytes("grid", &f32_to_le(&vals))
            .unwrap();
        writer.finish().unwrap();

        let spy = Arc::new(SpyStore::new(
            MemoryStore::from_map(
                mem.list_prefix("")
                    .unwrap()
                    .into_iter()
                    .map(|k| (k.clone(), mem.get(&k).unwrap().unwrap()))
                    .collect(),
            )
            .unwrap(),
        ));
        let ds = NczarrDataset::open(spy.clone(), OpenOptions::default()).unwrap();
        spy.reset_stats();

        // Single inner chunk read must issue strictly 2 range requests (index + inner chunk).
        let chunk = le_to_f32(&ds.read_chunk_bytes("grid", &[1, 1]).unwrap());
        assert_eq!(chunk, vec![18.0, 19.0, 26.0, 27.0]);
        let st = spy.stats();
        assert!(st.get_keys.is_empty(), "must not fetch full shard");
        assert_eq!(st.range_requests.len(), 2);
        assert_eq!(st.range_requests[0].0, "grid/c/0/0");
        match loc {
            IndexLocation::End => assert_eq!(st.range_requests[0].1, ByteRange::Suffix(68)),
            IndexLocation::Start => assert_eq!(st.range_requests[0].1, ByteRange::new(0, 68)),
        }

        // Slice covering 2 inner chunks inside the same shard fetches index once + 2 ranges.
        spy.reset_stats();
        let sl = NcSliceInfo {
            selections: vec![
                NcSliceInfoElem::Slice {
                    start: 0,
                    end: 4,
                    step: 1,
                },
                NcSliceInfoElem::Slice {
                    start: 0,
                    end: 2,
                    step: 1,
                },
            ],
        };
        let sub = le_to_f32(&ds.read_variable_slice_bytes("grid", &sl).unwrap());
        assert_eq!(sub, vec![0.0, 1.0, 8.0, 9.0, 16.0, 17.0, 24.0, 25.0]);
        let st2 = spy.stats();
        assert!(st2.get_keys.is_empty());
        assert_eq!(st2.range_requests.len(), 3);

        // Full read round-trip parity.
        assert_eq!(le_to_f32(&ds.read_variable_bytes("grid").unwrap()), vals);
    }
}

#[test]
fn directory_and_zip_store_round_trips_and_object_adapter() {
    let tmp = tempfile::tempdir().unwrap();
    let dir_path = tmp.path().join("store.zarr");
    let dir_store = Arc::new(DirectoryStore::create(&dir_path).unwrap());

    let mut writer = NczarrWriter::new(
        dir_store.clone(),
        ZarrFormat::ZarrV3,
        WriteOptions {
            consolidate: false,
            separator: '/',
            registry: CodecRegistry::new(),
            num_threads: None,
        },
    )
    .unwrap();
    writer.define_dimension("", "x", 6, false).unwrap();
    let mut spec = VariableSpec::new("sh", ZarrDType::Float32, vec!["x".into()], vec![4]);
    spec.sharding = Some(ShardingConfig {
        chunk_shape: vec![2],
        codecs: vec![CodecSpec::Bytes {
            endian: Endian::Little,
        }],
        index_codecs: vec![
            CodecSpec::Bytes {
                endian: Endian::Little,
            },
            CodecSpec::Crc32c,
        ],
        index_location: IndexLocation::End,
    });
    writer.define_variable("", spec).unwrap();
    let vals: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    writer
        .write_variable_bytes("sh", &f32_to_le(&vals))
        .unwrap();
    writer.finish().unwrap();

    // DirectoryStore URI open
    let uri = format!("file://{}#mode=zarr,file", dir_path.display());
    let ds_dir = NczarrDataset::open_uri(&uri, OpenOptions::default()).unwrap();
    assert_eq!(le_to_f32(&ds_dir.read_variable_bytes("sh").unwrap()), vals);

    // STORE zip archive supports targeted byte ranges on shard files
    let zip_store_path = tmp.path().join("store_uncompressed.zip");
    ZipStore::write_from_store(&zip_store_path, dir_store.as_ref(), ZipCompression::Store).unwrap();
    let zspy = Arc::new(SpyStore::new(ZipStore::open(&zip_store_path).unwrap()));
    assert!(matches!(zspy.put("a", b"b"), Err(Error::ReadOnlyStore(_))));
    let ds_zip = NczarrDataset::open(zspy.clone(), OpenOptions::default()).unwrap();
    zspy.reset_stats();
    assert_eq!(
        le_to_f32(&ds_zip.read_chunk_bytes("sh", &[1]).unwrap()),
        vec![3.0, 4.0]
    );
    assert_eq!(zspy.stats().range_requests.len(), 2);

    // DEFLATE zip writer round-trip
    let zip_deflate_path = tmp.path().join("store_deflate.zip");
    let mut zw = ZipStoreWriter::create(&zip_deflate_path, ZipCompression::Deflate(6)).unwrap();
    for key in dir_store.list_prefix("").unwrap() {
        zw.put(&key, &dir_store.get(&key).unwrap().unwrap())
            .unwrap();
    }
    zw.finish().unwrap();
    let ds_def = NczarrDataset::open_uri(
        &format!("file://{}#mode=nczarr,zip", zip_deflate_path.display()),
        OpenOptions::default(),
    )
    .unwrap();
    assert_eq!(le_to_f32(&ds_def.read_variable_bytes("sh").unwrap()), vals);

    // ObjectStoreAdapter hook
    let mut map = BTreeMap::new();
    for key in dir_store.list_prefix("").unwrap() {
        map.insert(key.clone(), dir_store.get(&key).unwrap().unwrap());
    }
    let obj_store = Arc::new(ObjectStore::new(MapObjectAdapter {
        data: RwLock::new(map),
    }));
    let ds_obj = NczarrDataset::open(obj_store, OpenOptions::default()).unwrap();
    assert_eq!(le_to_f32(&ds_obj.read_variable_bytes("sh").unwrap()), vals);
}

#[test]
fn codecs_errors_bombs_bad_crc_and_custom_registry() {
    let mut reg = CodecRegistry::new();
    reg.register(Arc::new(XorCodec));
    let raw = b"scientific payload 0123456789".repeat(16);
    let custom_cfg = json!({"id": "xor_mask", "mask": 0x33});
    let pipeline = vec![
        CodecSpec::from_v2_json(&custom_cfg, &reg).unwrap(),
        CodecSpec::Fletcher32,
        CodecSpec::Blosc {
            cname: BloscCname::Zstd,
            clevel: 3,
            shuffle: BloscShuffle::BitShuffle,
            blocksize: 0,
            typesize: Some(4),
        },
        CodecSpec::Gzip { level: 5 },
        CodecSpec::Crc32c,
    ];
    let enc = encode_pipeline(raw.clone(), &pipeline, &[raw.len() / 4], 4, &reg).unwrap();
    let limits = CodecLimits::default();
    let dec = decode_pipeline(
        enc.clone(),
        &pipeline,
        &[raw.len() / 4],
        4,
        None,
        &limits,
        &reg,
    )
    .unwrap();
    assert_eq!(dec, raw);

    // Corrupted CRC32C returns ChecksumMismatch
    let mut bad_crc = enc.clone();
    let last = bad_crc.len() - 1;
    bad_crc[last] ^= 0xff;
    assert!(matches!(
        decode_pipeline(bad_crc, &pipeline, &[raw.len() / 4], 4, None, &limits, &reg),
        Err(Error::ChecksumMismatch { .. })
    ));

    // Oversized decompressed chunk returns typed Codec error
    let tiny_limits = CodecLimits {
        max_chunk_bytes: 32,
        ..CodecLimits::default()
    };
    let z = zstd::compress(&vec![7u8; 4096], true).unwrap();
    assert!(matches!(
        zstd::decompress(&z, tiny_limits.max_chunk_bytes),
        Err(Error::Codec(_))
    ));
    let b = blosc::compress(
        &vec![3u8; 4096],
        BloscCname::Lz4,
        5,
        BloscShuffle::Shuffle,
        4,
        0,
    )
    .unwrap();
    assert!(matches!(
        blosc::decompress(&b, tiny_limits.max_chunk_bytes),
        Err(Error::Codec(_))
    ));

    // Bad Zstd content checksum rejected
    let mut bad_zstd = zstd::compress(b"hello world", true).unwrap();
    let tail = bad_zstd.len() - 1;
    bad_zstd[tail] ^= 0x01;
    assert!(matches!(
        zstd::decompress(&bad_zstd, 1024),
        Err(Error::ChecksumMismatch { .. })
    ));

    // Malformed JSON metadata rejected cleanly
    let bad_store = Arc::new(MemoryStore::new());
    bad_store.put(".zmetadata", b"{not valid json").unwrap();
    assert!(matches!(
        NczarrDataset::open(bad_store, OpenOptions::default()),
        Err(Error::InvalidMetadata(_))
    ));

    // Fortran-order Zarr v2 round-trip
    let fmem = Arc::new(MemoryStore::new());
    let mut fw =
        NczarrWriter::new(fmem.clone(), ZarrFormat::ZarrV2, WriteOptions::default()).unwrap();
    fw.define_dimension("", "r", 3, false).unwrap();
    fw.define_dimension("", "c", 4, false).unwrap();
    let mut fspec = VariableSpec::new(
        "mat",
        ZarrDType::Float32,
        vec!["r".into(), "c".into()],
        vec![3, 4],
    );
    fspec.order = ArrayOrder::F;
    fspec.codecs = vec![CodecSpec::Lz4 { acceleration: 1 }];
    fw.define_variable("", fspec).unwrap();
    let mat: Vec<f32> = (0..12).map(|i| i as f32).collect();
    fw.write_variable_bytes("mat", &f32_to_le(&mat)).unwrap();
    fw.finish().unwrap();
    let fds = NczarrDataset::open(fmem, OpenOptions::default()).unwrap();
    assert_eq!(le_to_f32(&fds.read_variable_bytes("mat").unwrap()), mat);
}

proptest! {
    #[test]
    fn shuffle_transpose_and_zstd_round_trip(data in proptest::collection::vec(any::<u8>(), 0..512)) {
        let s = blosc::byte_shuffle(&data, 4);
        prop_assert_eq!(blosc::byte_unshuffle(&s, 4), data.clone());
        let bs = blosc::bit_shuffle(&data, 4);
        prop_assert_eq!(blosc::bit_unshuffle(&bs, 4), data.clone());
        let z = zstd::compress(&data, true).unwrap();
        prop_assert_eq!(zstd::decompress(&z, 4096).unwrap(), data);
    }

    #[test]
    fn transpose_round_trip_3d(vals in proptest::collection::vec(any::<u8>(), 24..=24)) {
        let fwd = transpose_bytes(&vals, &[2, 3, 4], 1, &[2, 0, 1]).unwrap();
        let inv = transpose_bytes(&fwd, &[4, 2, 3], 1, &[1, 2, 0]).unwrap();
        prop_assert_eq!(inv, vals);
    }
}

#[test]
fn fixed_string_utf32_width_and_fill_value_roundtrip() {
    let (dtype, endian) = ZarrDType::parse_v2("|U8").unwrap();
    assert_eq!(endian, Endian::NotApplicable);
    assert_eq!(dtype.byte_size(), 32);
    assert_eq!(dtype.default_nc_fill_bytes().len(), 32);

    let encoded = dtype.decode_fill_value(&json!("aé中😀")).unwrap();
    assert_eq!(encoded.len(), 32);
    assert_eq!(&encoded[0..4], &(b'a' as u32).to_le_bytes());
    assert_eq!(&encoded[4..8], &('é' as u32).to_le_bytes());
    assert_eq!(&encoded[8..12], &('中' as u32).to_le_bytes());
    assert_eq!(&encoded[12..16], &('😀' as u32).to_le_bytes());
    assert!(encoded[16..].iter().all(|&b| b == 0));
    assert_eq!(dtype.encode_fill_value(&encoded), json!("aé中😀"));

    assert!(matches!(
        ZarrDType::parse_v2(&format!("|U{}", usize::MAX)),
        Err(Error::UnsupportedType(_))
    ));
    assert!(matches!(
        dtype.decode_fill_value(&json!(123)),
        Err(Error::InvalidMetadata(_))
    ));

    // Big-endian >U<n> rejected rather than silently reversing the full string buffer.
    let be_store = Arc::new(MemoryStore::new());
    be_store.put(".zgroup", br#"{"zarr_format":2}"#).unwrap();
    be_store
        .put(
            "s/.zarray",
            br#"{"zarr_format":2,"shape":[2],"chunks":[2],"dtype":">U4","fill_value":null,"order":"C","compressor":null,"filters":null}"#,
        )
        .unwrap();
    assert!(matches!(
        NczarrDataset::open(be_store, OpenOptions::default()),
        Err(Error::UnsupportedType(_))
    ));
}

#[test]
fn zip_store_rejects_oversized_entry_lengths_and_sets_utf8_flag() {
    // Craft a tiny valid ZIP32 on disk declaring compressed_size = u32::MAX (DEFLATE)
    // and uncompressed_size = u32::MAX (STORE), verifying EOF checks run before allocation.
    let make_crafted_zip = |method: u16, comp_size: u32, uncomp_size: u32| -> Vec<u8> {
        let name = b"k";
        let mut buf = Vec::new();
        // Local File Header
        buf.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        buf.extend_from_slice(&20u16.to_le_bytes());
        buf.extend_from_slice(&0x0800u16.to_le_bytes());
        buf.extend_from_slice(&method.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&comp_size.to_le_bytes());
        buf.extend_from_slice(&uncomp_size.to_le_bytes());
        buf.extend_from_slice(&(name.len() as u16).to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(name);
        let cd_off = buf.len() as u32;
        // Central Directory Header
        buf.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        buf.extend_from_slice(&20u16.to_le_bytes());
        buf.extend_from_slice(&20u16.to_le_bytes());
        buf.extend_from_slice(&0x0800u16.to_le_bytes());
        buf.extend_from_slice(&method.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&comp_size.to_le_bytes());
        buf.extend_from_slice(&uncomp_size.to_le_bytes());
        buf.extend_from_slice(&(name.len() as u16).to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(name);
        let cd_size = (buf.len() as u32) - cd_off;
        // EOCD
        buf.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&cd_size.to_le_bytes());
        buf.extend_from_slice(&cd_off.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf
    };

    let tmp = tempfile::tempdir().unwrap();
    let bad_deflate = tmp.path().join("bad_deflate.zip");
    std::fs::write(&bad_deflate, make_crafted_zip(8, u32::MAX, 10)).unwrap();
    let zs = ZipStore::open(&bad_deflate).unwrap();
    assert!(matches!(zs.get("k"), Err(Error::InvalidArchive(_))));

    let bad_store = tmp.path().join("bad_store.zip");
    std::fs::write(&bad_store, make_crafted_zip(0, u32::MAX, u32::MAX)).unwrap();
    let zs2 = ZipStore::open(&bad_store).unwrap();
    assert!(matches!(
        zs2.get_range("k", ByteRange::new(0, 16)),
        Err(Error::InvalidArchive(_))
    ));

    // Verify ZipStoreWriter sets UTF-8 bit 11 (0x0800) in LFH and CD headers.
    let mut raw = Vec::new();
    {
        let mut zw = ZipStoreWriter::new(&mut raw, ZipCompression::Store);
        zw.put("sub/café/0", b"hello").unwrap();
        zw.finish().unwrap();
    }
    let lfh_flags = u16::from_le_bytes([raw[6], raw[7]]);
    assert_eq!(lfh_flags & 0x0800, 0x0800);
    let cd_pos = raw
        .windows(4)
        .position(|w| w == 0x0201_4b50u32.to_le_bytes())
        .unwrap();
    let cd_flags = u16::from_le_bytes([raw[cd_pos + 8], raw[cd_pos + 9]]);
    assert_eq!(cd_flags & 0x0800, 0x0800);
}

#[test]
fn zarr_v3_sharding_outer_codecs_roundtrip_and_ordering_validation() {
    // 1. sharding_indexed + crc32c outer codec
    let mem = Arc::new(MemoryStore::new());
    let mut w = NczarrWriter::new(
        mem.clone(),
        ZarrFormat::ZarrV3,
        WriteOptions {
            consolidate: false,
            separator: '/',
            registry: CodecRegistry::new(),
            num_threads: None,
        },
    )
    .unwrap();
    w.define_dimension("", "y", 4, false).unwrap();
    w.define_dimension("", "x", 6, false).unwrap();
    let mut spec = VariableSpec::new(
        "crc_sharded",
        ZarrDType::Float32,
        vec!["y".into(), "x".into()],
        vec![4, 6],
    );
    spec.codecs = vec![CodecSpec::Crc32c];
    spec.sharding = Some(ShardingConfig {
        chunk_shape: vec![2, 3],
        codecs: vec![CodecSpec::Bytes {
            endian: Endian::Little,
        }],
        index_codecs: vec![
            CodecSpec::Bytes {
                endian: Endian::Little,
            },
            CodecSpec::Crc32c,
        ],
        index_location: IndexLocation::End,
    });
    w.define_variable("", spec).unwrap();
    let vals: Vec<f32> = (0..24).map(|i| i as f32).collect();
    w.write_variable_bytes("crc_sharded", &f32_to_le(&vals))
        .unwrap();

    // 2. Non-square transpose + sharding_indexed + gzip + crc32c
    let mut tspec = VariableSpec::new(
        "tr_sharded",
        ZarrDType::Float32,
        vec!["y".into(), "x".into()],
        vec![4, 6],
    );
    tspec.codecs = vec![
        CodecSpec::Transpose { order: vec![1, 0] },
        CodecSpec::Gzip { level: 3 },
        CodecSpec::Crc32c,
    ];
    tspec.sharding = Some(ShardingConfig {
        chunk_shape: vec![3, 2],
        codecs: vec![CodecSpec::Bytes {
            endian: Endian::Little,
        }],
        index_codecs: vec![
            CodecSpec::Bytes {
                endian: Endian::Little,
            },
            CodecSpec::Crc32c,
        ],
        index_location: IndexLocation::Start,
    });
    w.define_variable("", tspec).unwrap();
    w.write_variable_bytes("tr_sharded", &f32_to_le(&vals))
        .unwrap();
    w.finish().unwrap();

    // Verify zarr.json preserves [transpose, sharding_indexed, gzip, crc32c] order.
    let meta_json: Value =
        serde_json::from_slice(&mem.get("tr_sharded/zarr.json").unwrap().unwrap()).unwrap();
    let names: Vec<&str> = meta_json["codecs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["name"].as_str().unwrap())
        .collect();
    assert_eq!(
        names,
        vec!["transpose", "sharding_indexed", "gzip", "crc32c"]
    );

    let ds = NczarrDataset::open(mem.clone(), OpenOptions::default()).unwrap();
    assert_eq!(
        le_to_f32(&ds.read_variable_bytes("crc_sharded").unwrap()),
        vals
    );
    assert_eq!(
        le_to_f32(&ds.read_chunk_bytes("crc_sharded", &[1, 1]).unwrap()),
        vec![15.0, 16.0, 17.0, 21.0, 22.0, 23.0]
    );
    assert_eq!(
        le_to_f32(&ds.read_variable_bytes("tr_sharded").unwrap()),
        vals
    );
    assert_eq!(
        le_to_f32(&ds.read_chunk_bytes("tr_sharded", &[1, 1]).unwrap()),
        vec![15.0, 16.0, 17.0, 21.0, 22.0, 23.0]
    );

    // Corrupting the outer crc32c trailer fails cleanly.
    let mut corrupt = mem.get("crc_sharded/c/0/0").unwrap().unwrap();
    let last = corrupt.len() - 1;
    corrupt[last] ^= 0xff;
    mem.put("crc_sharded/c/0/0", &corrupt).unwrap();
    assert!(matches!(
        ds.read_chunk_bytes("crc_sharded", &[0, 0]),
        Err(Error::ChecksumMismatch { .. })
    ));

    // Invalid codec orderings around sharding_indexed are rejected.
    for bad_codecs in [
        json!([
            {"name": "crc32c"},
            {"name": "sharding_indexed", "configuration": {"chunk_shape": [2], "codecs": [{"name": "bytes"}]}}
        ]),
        json!([
            {"name": "sharding_indexed", "configuration": {"chunk_shape": [2], "codecs": [{"name": "bytes"}]}},
            {"name": "transpose", "configuration": {"order": [0]}}
        ]),
        json!([
            {"name": "sharding_indexed", "configuration": {"chunk_shape": [2], "codecs": [{"name": "bytes"}]}},
            {"name": "bytes", "configuration": {"endian": "little"}}
        ]),
    ] {
        let bad_store = Arc::new(MemoryStore::new());
        bad_store
            .put(
                "zarr.json",
                serde_json::to_vec(&json!({
                    "zarr_format": 3,
                    "node_type": "array",
                    "shape": [4],
                    "data_type": "float32",
                    "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4]}},
                    "fill_value": 0.0,
                    "codecs": bad_codecs
                }))
                .unwrap()
                .as_slice(),
            )
            .unwrap();
        assert!(matches!(
            NczarrDataset::open(bad_store, OpenOptions::default()),
            Err(Error::InvalidMetadata(_))
        ));
    }
}

#[test]
fn blosc_split_block_follows_nosplit_flag_and_raw_blocks() {
    let make_frame = |flags: u8, typesize: u8, streams: &[&[u8]]| -> Vec<u8> {
        let nbytes: u32 = streams.iter().map(|s| s.len() as u32).sum();
        let body_bytes: usize = streams.iter().map(|s| 4 + s.len()).sum();
        let bstart = 20u32;
        let cbytes = bstart as usize + body_bytes;
        let mut frame = Vec::with_capacity(cbytes);
        frame.push(2);
        frame.push(1);
        frame.push(flags);
        frame.push(typesize);
        frame.extend_from_slice(&nbytes.to_le_bytes());
        frame.extend_from_slice(&nbytes.to_le_bytes());
        frame.extend_from_slice(&(cbytes as u32).to_le_bytes());
        frame.extend_from_slice(&bstart.to_le_bytes());
        for stream in streams {
            // csize == stream len denotes raw uncompressed stream in c-blosc
            frame.extend_from_slice(&(stream.len() as u32).to_le_bytes());
            frame.extend_from_slice(stream);
        }
        frame
    };

    let raw256: Vec<u8> = (0..256).map(|i| (i & 0xff) as u8).collect();
    let shuffled256 = blosc::byte_shuffle(&raw256, 4);

    // Single-stream raw frames must set BLOSC_NOSPLIT (0x10) per c-blosc/c-blosc2 blosc_d.
    let frame_noshuffle = make_frame((1 << 5) | 0x10, 4, &[&raw256]);
    assert_eq!(blosc::decompress(&frame_noshuffle, 1024).unwrap(), raw256);

    let frame_shuffle_nosplit = make_frame((1 << 5) | 0x10 | 0x01, 4, &[&shuffled256]);
    assert_eq!(
        blosc::decompress(&frame_shuffle_nosplit, 1024).unwrap(),
        raw256
    );

    // With BLOSC_NOSPLIT unset (0x10 == 0), c-blosc/c-blosc2 blosc_d splits into `typesize` streams
    // even when blocksize / typesize < 128 (256 / 4 == 64).
    let raw_streams: Vec<&[u8]> = raw256.chunks_exact(64).collect();
    let frame_noshuffle_split = make_frame(1 << 5, 4, &raw_streams);
    assert_eq!(
        blosc::decompress(&frame_noshuffle_split, 1024).unwrap(),
        raw256
    );

    let shuffled_streams: Vec<&[u8]> = shuffled256.chunks_exact(64).collect();
    let frame_shuffle_split = make_frame((1 << 5) | 0x01, 4, &shuffled_streams);
    assert_eq!(
        blosc::decompress(&frame_shuffle_split, 1024).unwrap(),
        raw256
    );
}

#[test]
fn fill_value_strict_validation_and_u64_attr_preservation() {
    for (dtype, bad_val) in [
        (ZarrDType::Bool, json!(1)),
        (ZarrDType::Int8, json!(200)),
        (ZarrDType::UInt8, json!(-1)),
        (ZarrDType::UInt8, json!(300)),
        (ZarrDType::Int16, json!(40000)),
        (ZarrDType::Int32, json!("abc")),
        (ZarrDType::UInt64, json!(-5)),
        (ZarrDType::FixedBytes(4), json!(42)),
    ] {
        assert!(
            matches!(
                dtype.decode_fill_value(&bad_val),
                Err(Error::InvalidMetadata(_))
            ),
            "expected InvalidMetadata for {dtype:?} with {bad_val}"
        );
    }

    let mid_str = "1.0000000596046447753906250000000000000000000001";
    let f_bytes = ZarrDType::Float32
        .decode_fill_value(&json!(mid_str))
        .unwrap();
    let f_val = f32::from_le_bytes([f_bytes[0], f_bytes[1], f_bytes[2], f_bytes[3]]);
    assert_eq!(f_val.to_bits(), mid_str.parse::<f32>().unwrap().to_bits());

    assert_eq!(
        netcdf_nczarr::dtype::json_to_nc_attr(&json!([0, u64::MAX]), None),
        NcAttrValue::UInt64s(vec![0, u64::MAX])
    );
    assert_eq!(
        netcdf_nczarr::dtype::json_to_nc_attr(&json!([-1, u64::MAX]), None),
        NcAttrValue::Doubles(vec![-1.0, u64::MAX as f64])
    );
}

#[test]
fn be_write_v2_and_v3_without_explicit_bytes_codec() {
    let values = [1i32, 2i32, -3i32, 0x0102_0304i32];
    let mut raw_le = Vec::with_capacity(values.len() * 4);
    for v in values {
        raw_le.extend_from_slice(&v.to_le_bytes());
    }

    // Zarr v2 / NCZarr v2: Big-Endian with no codecs, with Zlib, and with explicit Bytes(Big).
    for (name, codecs) in [
        ("be_bare", vec![]),
        ("be_zlib", vec![CodecSpec::Zlib { level: 1 }]),
        (
            "be_explicit",
            vec![CodecSpec::Bytes {
                endian: Endian::Big,
            }],
        ),
    ] {
        let mem = Arc::new(MemoryStore::new());
        let mut w =
            NczarrWriter::new(mem.clone(), ZarrFormat::NczarrV2, WriteOptions::default()).unwrap();
        w.define_dimension("", "n", values.len() as u64, false)
            .unwrap();
        let mut spec = VariableSpec::new(name, ZarrDType::Int32, vec!["n".into()], vec![2]);
        spec.endian = Endian::Big;
        spec.codecs = codecs;
        w.define_variable("", spec).unwrap();
        w.write_variable_bytes(name, &raw_le).unwrap();
        w.finish().unwrap();

        let zarray: Value =
            serde_json::from_slice(&mem.get(&format!("{name}/.zarray")).unwrap().unwrap()).unwrap();
        assert_eq!(zarray["dtype"], ">i4");

        let ds = NczarrDataset::open(mem, OpenOptions::default()).unwrap();
        let got = ds.read_variable_bytes(name).unwrap();
        assert_eq!(got, raw_le, "v2 BE round-trip mismatch for {name}");
    }

    // Zarr v3: Big-Endian with no codecs, with Gzip, with Transpose + Gzip, and explicit Bytes(Big).
    for (name, shape, chunk, codecs, expect_names) in [
        ("be_v3_bare", vec![4u64], vec![2u64], vec![], vec!["bytes"]),
        (
            "be_v3_gzip",
            vec![4u64],
            vec![2u64],
            vec![CodecSpec::Gzip { level: 1 }],
            vec!["bytes", "gzip"],
        ),
        (
            "be_v3_transpose_gzip",
            vec![2u64, 2u64],
            vec![2u64, 2u64],
            vec![
                CodecSpec::Transpose { order: vec![1, 0] },
                CodecSpec::Gzip { level: 1 },
            ],
            vec!["transpose", "bytes", "gzip"],
        ),
        (
            "be_v3_explicit",
            vec![4u64],
            vec![2u64],
            vec![CodecSpec::Bytes {
                endian: Endian::Big,
            }],
            vec!["bytes"],
        ),
    ] {
        let mem = Arc::new(MemoryStore::new());
        let mut w =
            NczarrWriter::new(mem.clone(), ZarrFormat::ZarrV3, WriteOptions::default()).unwrap();
        let dim_names: Vec<String> = shape
            .iter()
            .enumerate()
            .map(|(i, &sz)| {
                let d = format!("d{i}");
                w.define_dimension("", &d, sz, false).unwrap();
                d
            })
            .collect();
        let mut spec = VariableSpec::new(name, ZarrDType::Int32, dim_names, chunk);
        spec.endian = Endian::Big;
        spec.codecs = codecs;
        w.define_variable("", spec).unwrap();
        w.write_variable_bytes(name, &raw_le).unwrap();
        w.finish().unwrap();

        let zjson: Value =
            serde_json::from_slice(&mem.get(&format!("{name}/zarr.json")).unwrap().unwrap())
                .unwrap();
        let names: Vec<&str> = zjson["codecs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c["name"].as_str().unwrap())
            .collect();
        assert_eq!(names, expect_names, "v3 codec order mismatch for {name}");
        let bytes_codec = zjson["codecs"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["name"] == "bytes")
            .unwrap();
        assert_eq!(bytes_codec["configuration"]["endian"], "big");

        let ds = NczarrDataset::open(mem, OpenOptions::default()).unwrap();
        let got = ds.read_variable_bytes(name).unwrap();
        assert_eq!(got, raw_le, "v3 BE round-trip mismatch for {name}");
    }

    // Direct encode_array_json must also place Transpose before auto-inserted Bytes.
    let meta = netcdf_nczarr::ArrayMetadata {
        path: "t".into(),
        format: ZarrFormat::ZarrV3,
        shape: vec![2, 2],
        chunk_shape: vec![2, 2],
        dtype: ZarrDType::Int32,
        endian: Endian::Big,
        order: netcdf_nczarr::ArrayOrder::C,
        fill_value: 0i32.to_le_bytes().to_vec(),
        key_encoding: netcdf_nczarr::ChunkKeyEncoding::V3Default { separator: '/' },
        codecs: vec![CodecSpec::Transpose { order: vec![1, 0] }],
        sharding: None,
        dim_names: vec!["y".into(), "x".into()],
        is_scalar: false,
        attributes: vec![],
        raw_attributes: BTreeMap::new(),
    };
    let doc = netcdf_nczarr::metadata::v3::encode_array_json(&meta).unwrap();
    let names: Vec<&str> = doc["codecs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, vec!["transpose", "bytes"]);
}

#[test]
fn v2_custom_filter_and_duplicate_compressor_guard() {
    let mut reg = CodecRegistry::new();
    reg.register(Arc::new(XorCodec));

    let mem = Arc::new(MemoryStore::new());
    let write_opts = WriteOptions {
        registry: reg.clone(),
        ..WriteOptions::default()
    };
    let mut w = NczarrWriter::new(mem.clone(), ZarrFormat::NczarrV2, write_opts).unwrap();
    w.define_dimension("", "n", 4, false).unwrap();
    let mut spec = VariableSpec::new("filtered", ZarrDType::Int32, vec!["n".into()], vec![4]);
    spec.codecs = vec![
        CodecSpec::Custom {
            id: "xor_mask".into(),
            config: json!({ "id": "xor_mask", "mask": 0x33 }),
        },
        CodecSpec::Zlib { level: 1 },
    ];
    w.define_variable("", spec).unwrap();
    let raw: Vec<u8> = [10i32, 20, 30, 40]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    w.write_variable_bytes("filtered", &raw).unwrap();
    w.finish().unwrap();

    let zarray: Value =
        serde_json::from_slice(&mem.get("filtered/.zarray").unwrap().unwrap()).unwrap();
    assert_eq!(zarray["compressor"]["id"], "zlib");
    let filters = zarray["filters"]
        .as_array()
        .expect("filters must not be null");
    assert_eq!(filters.len(), 1);
    assert_eq!(filters[0]["id"], "xor_mask");

    let ds = NczarrDataset::open(
        mem,
        OpenOptions {
            registry: reg,
            ..OpenOptions::default()
        },
    )
    .unwrap();
    assert_eq!(ds.read_variable_bytes("filtered").unwrap(), raw);

    let make_meta = |codecs: Vec<CodecSpec>| netcdf_nczarr::ArrayMetadata {
        path: "v".into(),
        format: ZarrFormat::ZarrV2,
        shape: vec![4],
        chunk_shape: vec![4],
        dtype: ZarrDType::Int32,
        endian: Endian::Little,
        order: netcdf_nczarr::ArrayOrder::C,
        fill_value: 0i32.to_le_bytes().to_vec(),
        key_encoding: netcdf_nczarr::ChunkKeyEncoding::V2 { separator: '.' },
        codecs,
        sharding: None,
        dim_names: vec!["n".into()],
        is_scalar: false,
        attributes: vec![],
        raw_attributes: BTreeMap::new(),
    };
    assert!(matches!(
        netcdf_nczarr::metadata::v2::encode_zarray(&make_meta(vec![
            CodecSpec::Zlib { level: 1 },
            CodecSpec::Gzip { level: 1 },
        ])),
        Err(Error::UnsupportedCodec(_))
    ));
    assert!(matches!(
        netcdf_nczarr::metadata::v2::encode_zarray(&make_meta(vec![
            CodecSpec::Zlib { level: 1 },
            CodecSpec::Custom {
                id: "xor_mask".into(),
                config: json!({ "id": "xor_mask" }),
            },
        ])),
        Err(Error::UnsupportedCodec(_))
    ));
}

#[test]
fn special_float_attrs_roundtrip() {
    use netcdf_nczarr::dtype::{json_to_nc_attr, nc_attr_to_json};

    let (j_nan, hint_nan) = nc_attr_to_json(&NcAttrValue::Floats(vec![f32::NAN]));
    match json_to_nc_attr(&j_nan, Some(hint_nan)) {
        NcAttrValue::Floats(v) => assert!(v.len() == 1 && v[0].is_nan()),
        other => panic!("expected Floats([NaN]), got {other:?}"),
    }

    let (j_inf, hint_inf) = nc_attr_to_json(&NcAttrValue::Doubles(vec![f64::INFINITY]));
    assert_eq!(
        json_to_nc_attr(&j_inf, Some(hint_inf)),
        NcAttrValue::Doubles(vec![f64::INFINITY])
    );

    let (j_ninf, _) = nc_attr_to_json(&NcAttrValue::Doubles(vec![f64::NEG_INFINITY]));
    assert_eq!(
        json_to_nc_attr(&j_ninf, Some(">f8")),
        NcAttrValue::Doubles(vec![f64::NEG_INFINITY])
    );

    let (j_arr, hint_arr) = nc_attr_to_json(&NcAttrValue::Floats(vec![
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ]));
    match json_to_nc_attr(&j_arr, Some(hint_arr)) {
        NcAttrValue::Floats(v) => {
            assert_eq!(v.len(), 3);
            assert!(v[0].is_nan());
            assert_eq!(v[1], f32::INFINITY);
            assert_eq!(v[2], f32::NEG_INFINITY);
        }
        other => panic!("expected Floats array, got {other:?}"),
    }

    // Without float hint, string literals stay Chars/Strings.
    assert_eq!(
        json_to_nc_attr(&json!("NaN"), None),
        NcAttrValue::Chars("NaN".into())
    );
    assert_eq!(
        json_to_nc_attr(&json!(["NaN", "Infinity"]), None),
        NcAttrValue::Strings(vec!["NaN".into(), "Infinity".into()])
    );
}

#[test]
fn zstd_untrusted_fcs_bounds_and_dimension_shadowing_resize_and_threaded_read() {
    // Crafted Zstd frame header declaring 200 MiB FCS with truncated tiny payload.
    let mut bad_zstd = vec![0x28, 0xb5, 0x2f, 0xfd, 0xE0];
    bad_zstd.extend_from_slice(&(200u64 * 1024 * 1024).to_le_bytes());
    bad_zstd.extend_from_slice(&[0x01, 0x00, 0x00]); // truncated block
    assert!(matches!(
        zstd::decompress(&bad_zstd, 256 * 1024 * 1024),
        Err(Error::Codec(_))
    ));

    // resize_dimension must not clobber child variable using a shadowed dimension of the same name.
    let mem = Arc::new(MemoryStore::new());
    let mut w =
        NczarrWriter::new(mem.clone(), ZarrFormat::NczarrV2, WriteOptions::default()).unwrap();
    w.define_dimension("", "time", 2, true).unwrap();
    w.create_group("sub").unwrap();
    w.define_dimension("sub", "time", 3, true).unwrap();
    w.define_variable(
        "",
        VariableSpec::new("root_v", ZarrDType::Int32, vec!["time".into()], vec![2]),
    )
    .unwrap();
    w.define_variable(
        "sub",
        VariableSpec::new("sub_v", ZarrDType::Int32, vec!["time".into()], vec![3]),
    )
    .unwrap();
    w.resize_dimension("", "time", 5).unwrap();
    w.write_variable_bytes("root_v", &[0u8; 5 * 4]).unwrap();
    w.write_variable_bytes("sub/sub_v", &[0u8; 3 * 4]).unwrap();
    w.finish().unwrap();

    let ds = NczarrDataset::open(mem, OpenOptions::default()).unwrap();
    assert_eq!(ds.array_metadata("root_v").unwrap().shape, vec![5]);
    assert_eq!(ds.array_metadata("sub/sub_v").unwrap().shape, vec![3]);

    // Multi-chunk unsharded read with explicit num_threads succeeds.
    let pmem = Arc::new(MemoryStore::new());
    let mut pw =
        NczarrWriter::new(pmem.clone(), ZarrFormat::ZarrV2, WriteOptions::default()).unwrap();
    pw.define_dimension("", "x", 16, false).unwrap();
    pw.define_variable(
        "",
        VariableSpec::new("arr", ZarrDType::Float32, vec!["x".into()], vec![2]),
    )
    .unwrap();
    let pvals: Vec<f32> = (0..16).map(|i| i as f32).collect();
    pw.write_variable_bytes("arr", &f32_to_le(&pvals)).unwrap();
    pw.finish().unwrap();
    let pds = NczarrDataset::open(
        pmem,
        OpenOptions {
            num_threads: Some(2),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(le_to_f32(&pds.read_variable_bytes("arr").unwrap()), pvals);
}

#[test]
fn directory_store_put_overwrites_existing_key_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let store = netcdf_nczarr::store::DirectoryStore::create(dir.path()).unwrap();
    store.put("group/.zgroup", b"first").unwrap();
    store.put("group/.zgroup", b"second").unwrap();
    assert_eq!(
        store.get("group/.zgroup").unwrap().as_deref(),
        Some(b"second".as_slice())
    );
    let entries: Vec<String> = std::fs::read_dir(dir.path().join("group"))
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(entries, vec![".zgroup"]);
}

#[test]
fn scalars_expose_rank0_across_nczarr_v2_zarr_v2_and_zarr_v3() {
    for (fmt, expected_on_disk_shape) in [
        (ZarrFormat::NczarrV2, vec![1u64]),
        (ZarrFormat::ZarrV2, Vec::<u64>::new()),
        (ZarrFormat::ZarrV3, Vec::<u64>::new()),
    ] {
        let mem = Arc::new(MemoryStore::new());
        let mut w = NczarrWriter::new(mem.clone(), fmt, WriteOptions::default()).unwrap();
        let mut spec = VariableSpec::new("scalar", ZarrDType::Int32, vec![], vec![1]);
        spec.is_scalar = true;
        w.define_variable("", spec).unwrap();
        w.write_variable_bytes("scalar", &42_i32.to_le_bytes())
            .unwrap();
        w.finish().unwrap();

        let ds = NczarrDataset::open(mem.clone(), OpenOptions::default()).unwrap();
        let meta = ds.array_metadata("scalar").unwrap();
        assert!(meta.is_scalar, "{fmt:?}: expected is_scalar=true");
        assert_eq!(meta.shape, expected_on_disk_shape, "{fmt:?}: on-disk shape");
        assert_eq!(
            meta.chunk_shape, expected_on_disk_shape,
            "{fmt:?}: on-disk chunk_shape"
        );

        let var = ds.root_group().variable("scalar").unwrap();
        assert_eq!(var.ndim(), 0, "{fmt:?}: expected logical ndim() == 0");
        assert!(
            var.dimensions().is_empty(),
            "{fmt:?}: expected empty dimensions"
        );
        assert_eq!(
            var.chunk_shape(),
            None,
            "{fmt:?}: expected chunk_shape == None"
        );

        assert_eq!(
            ds.read_variable_bytes("scalar").unwrap(),
            42_i32.to_le_bytes()
        );
        assert_eq!(
            ds.read_variable_slice_bytes("scalar", &NcSliceInfo::all(0))
                .unwrap(),
            42_i32.to_le_bytes()
        );
        let bad_slice = NcSliceInfo {
            selections: vec![NcSliceInfoElem::Index(0)],
        };
        assert!(
            matches!(
                ds.read_variable_slice_bytes("scalar", &bad_slice),
                Err(netcdf_nczarr::Error::InvalidShape(_))
            ),
            "{fmt:?}: expected InvalidShape for non-empty scalar slice"
        );
    }
}

fn build_tampered_shard_object(inner0: &[u8], inner1: &[u8]) -> Vec<u8> {
    let mut shard = Vec::new();
    let off0 = shard.len() as u64;
    shard.extend_from_slice(inner0);
    let len0 = inner0.len() as u64;
    let off1 = shard.len() as u64;
    shard.extend_from_slice(inner1);
    let len1 = inner1.len() as u64;
    for v in [off0, len0, off1, len1] {
        shard.extend_from_slice(&v.to_le_bytes());
    }
    shard
}

#[test]
fn inner_shard_truncated_or_oversized_payload_returns_codec_error() {
    let write_sharded = |codecs: Vec<CodecSpec>| -> (Arc<MemoryStore>, Vec<u8>) {
        let mem = Arc::new(MemoryStore::new());
        let mut writer = NczarrWriter::new(
            mem.clone(),
            ZarrFormat::ZarrV3,
            WriteOptions {
                consolidate: false,
                separator: '/',
                registry: CodecRegistry::new(),
                num_threads: None,
            },
        )
        .unwrap();
        writer.define_dimension("", "x", 4, false).unwrap();
        let mut spec = VariableSpec::new("arr", ZarrDType::Float32, vec!["x".into()], vec![4]);
        spec.sharding = Some(ShardingConfig {
            chunk_shape: vec![2],
            codecs,
            index_codecs: vec![CodecSpec::Bytes {
                endian: Endian::Little,
            }],
            index_location: IndexLocation::End,
        });
        writer.define_variable("", spec).unwrap();
        let raw = f32_to_le(&[1.0, 2.0, 3.0, 4.0]);
        writer.write_variable_bytes("arr", &raw).unwrap();
        writer.finish().unwrap();
        (mem, raw)
    };

    // 1. Uncompressed `bytes` codec: truncated (4 bytes) and oversized (12 bytes) inner chunks.
    let (mem_bytes, raw) = write_sharded(vec![CodecSpec::Bytes {
        endian: Endian::Little,
    }]);
    for bad_inner in [vec![0u8; 4], vec![0u8; 12]] {
        let tampered = build_tampered_shard_object(&raw[..8], &bad_inner);
        mem_bytes.put("arr/c/0", &tampered).unwrap();
        let ds = NczarrDataset::open(mem_bytes.clone(), OpenOptions::default()).unwrap();
        assert!(
            matches!(ds.read_chunk_bytes("arr", &[1]), Err(Error::Codec(_))),
            "expected Codec error on range read for len {}",
            bad_inner.len()
        );
        assert!(
            matches!(
                ds.read_variable_slice_bytes("arr", &NcSliceInfo::all(1)),
                Err(Error::Codec(_))
            ),
            "expected Codec error on slice read for len {}",
            bad_inner.len()
        );
        assert!(
            matches!(ds.read_variable_bytes("arr"), Err(Error::Codec(_))),
            "expected Codec error on full read for len {}",
            bad_inner.len()
        );
    }

    // 2. Compressed codec (`bytes` + `zstd`): truncated (4 bytes) and oversized (12 bytes) decompressed payloads.
    let (mem_zstd, raw_z) = write_sharded(vec![
        CodecSpec::Bytes {
            endian: Endian::Little,
        },
        CodecSpec::Zstd {
            level: 1,
            checksum: false,
        },
    ]);
    let valid0 = zstd::compress(&raw_z[..8], false).unwrap();
    for bad_plain in [vec![0u8; 4], vec![0u8; 12]] {
        let bad_comp = zstd::compress(&bad_plain, false).unwrap();
        let tampered = build_tampered_shard_object(&valid0, &bad_comp);
        mem_zstd.put("arr/c/0", &tampered).unwrap();
        let ds = NczarrDataset::open(mem_zstd.clone(), OpenOptions::default()).unwrap();
        assert!(
            matches!(ds.read_chunk_bytes("arr", &[1]), Err(Error::Codec(_))),
            "expected Codec error on zstd range read for len {}",
            bad_plain.len()
        );
        assert!(
            matches!(
                ds.read_variable_slice_bytes("arr", &NcSliceInfo::all(1)),
                Err(Error::Codec(_))
            ),
            "expected Codec error on zstd slice read for len {}",
            bad_plain.len()
        );
        assert!(
            matches!(ds.read_variable_bytes("arr"), Err(Error::Codec(_))),
            "expected Codec error on zstd full read for len {}",
            bad_plain.len()
        );
    }
}

#[test]
fn zarr_v3_fortran_order_roundtrips_via_transpose_codec() {
    let mem = Arc::new(MemoryStore::new());
    let mut w =
        NczarrWriter::new(mem.clone(), ZarrFormat::ZarrV3, WriteOptions::default()).unwrap();
    w.define_dimension("", "z", 2, false).unwrap();
    w.define_dimension("", "y", 3, false).unwrap();
    w.define_dimension("", "x", 4, false).unwrap();

    // 1D F-order (trivial, no transpose needed)
    let mut s1 = VariableSpec::new("v1_f", ZarrDType::Int32, vec!["x".into()], vec![4]);
    s1.order = ArrayOrder::F;
    w.define_variable("", s1).unwrap();
    let d1: Vec<u8> = [10i32, 20, 30, 40]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    w.write_variable_bytes("v1_f", &d1).unwrap();

    // 2D F-order (non-square, uncompressed)
    let mut s2 = VariableSpec::new(
        "v2_f",
        ZarrDType::Int32,
        vec!["y".into(), "x".into()],
        vec![3, 4],
    );
    s2.order = ArrayOrder::F;
    w.define_variable("", s2).unwrap();
    let d2: Vec<u8> = (1i32..=12).flat_map(|v| v.to_le_bytes()).collect();
    w.write_variable_bytes("v2_f", &d2).unwrap();

    // 3D F-order (compressed with gzip, big-endian)
    let mut s3 = VariableSpec::new(
        "v3_f_gzip",
        ZarrDType::Int32,
        vec!["z".into(), "y".into(), "x".into()],
        vec![2, 3, 4],
    );
    s3.order = ArrayOrder::F;
    s3.endian = Endian::Big;
    s3.codecs = vec![CodecSpec::Gzip { level: 3 }];
    w.define_variable("", s3).unwrap();
    let d3: Vec<u8> = (100i32..124).flat_map(|v| v.to_le_bytes()).collect();
    w.write_variable_bytes("v3_f_gzip", &d3).unwrap();

    // 2D C-order for contrast
    let mut s2_c = VariableSpec::new(
        "v2_c",
        ZarrDType::Int32,
        vec!["y".into(), "x".into()],
        vec![3, 4],
    );
    s2_c.order = ArrayOrder::C;
    w.define_variable("", s2_c).unwrap();
    w.write_variable_bytes("v2_c", &d2).unwrap();

    // 2D F-order with sharding_indexed
    let mut s2_shard = VariableSpec::new(
        "v2_f_sharded",
        ZarrDType::Int32,
        vec!["y".into(), "x".into()],
        vec![2, 4],
    );
    s2_shard.order = ArrayOrder::F;
    s2_shard.sharding = Some(ShardingConfig {
        chunk_shape: vec![2, 2],
        codecs: vec![CodecSpec::Bytes {
            endian: Endian::Little,
        }],
        index_codecs: vec![
            CodecSpec::Bytes {
                endian: Endian::Little,
            },
            CodecSpec::Crc32c,
        ],
        index_location: IndexLocation::End,
    });
    w.define_variable("", s2_shard).unwrap();
    w.write_variable_bytes("v2_f_sharded", &d2).unwrap();

    w.finish().unwrap();

    // Verify emitted zarr.json contains transpose codec in expected order.
    let v2_json: Value =
        serde_json::from_slice(&mem.get("v2_f/zarr.json").unwrap().unwrap()).unwrap();
    assert_eq!(v2_json["codecs"][0]["name"], "transpose");
    assert_eq!(
        v2_json["codecs"][0]["configuration"]["order"],
        json!([1, 0])
    );

    let v3_json: Value =
        serde_json::from_slice(&mem.get("v3_f_gzip/zarr.json").unwrap().unwrap()).unwrap();
    let v3_names: Vec<&str> = v3_json["codecs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["name"].as_str().unwrap())
        .collect();
    assert_eq!(v3_names, vec!["transpose", "bytes", "gzip"]);
    assert_eq!(
        v3_json["codecs"][0]["configuration"]["order"],
        json!([2, 1, 0])
    );

    let shard_json: Value =
        serde_json::from_slice(&mem.get("v2_f_sharded/zarr.json").unwrap().unwrap()).unwrap();
    assert_eq!(shard_json["codecs"][0]["name"], "transpose");
    assert_eq!(shard_json["codecs"][1]["name"], "sharding_indexed");

    // Verify raw on-disk chunk bytes for v2_f are actually Fortran-ordered!
    let raw_v2_chunk = mem.get("v2_f/c/0/0").unwrap().unwrap();
    let raw_v2_ints: Vec<i32> = raw_v2_chunk
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(raw_v2_ints, vec![1, 5, 9, 2, 6, 10, 3, 7, 11, 4, 8, 12]);

    // Read back via NczarrDataset and verify exact C-order logical values.
    let ds = NczarrDataset::open(mem.clone(), OpenOptions::default()).unwrap();
    assert_eq!(ds.array_metadata("v2_f").unwrap().order, ArrayOrder::F);
    assert_eq!(ds.array_metadata("v3_f_gzip").unwrap().order, ArrayOrder::F);
    assert_eq!(ds.array_metadata("v2_c").unwrap().order, ArrayOrder::C);

    assert_eq!(ds.read_variable_bytes("v1_f").unwrap(), d1);
    assert_eq!(ds.read_variable_bytes("v2_f").unwrap(), d2);
    assert_eq!(ds.read_variable_bytes("v3_f_gzip").unwrap(), d3);
    assert_eq!(ds.read_variable_bytes("v2_c").unwrap(), d2);
    assert_eq!(ds.read_variable_bytes("v2_f_sharded").unwrap(), d2);

    // Verify Zarr v3 string-form `"order": "F"` in zarr.json parses and decodes identically.
    let mut zjson_f_str = v2_json.clone();
    zjson_f_str["codecs"][0]["configuration"]["order"] = json!("F");
    mem.put("v2_f/zarr.json", &serde_json::to_vec(&zjson_f_str).unwrap())
        .unwrap();
    let ds_str = NczarrDataset::open(mem, OpenOptions::default()).unwrap();
    assert_eq!(ds_str.array_metadata("v2_f").unwrap().order, ArrayOrder::F);
    assert_eq!(ds_str.read_variable_bytes("v2_f").unwrap(), d2);
}

#[test]
fn zarr_v3_fortran_order_with_explicit_transpose_codec_is_not_inverted() {
    let mem = Arc::new(MemoryStore::new());
    let mut w =
        NczarrWriter::new(mem.clone(), ZarrFormat::ZarrV3, WriteOptions::default()).unwrap();
    w.define_dimension("", "z", 2, false).unwrap();
    w.define_dimension("", "y", 3, false).unwrap();
    w.define_dimension("", "x", 4, false).unwrap();

    // Explicit F-order Transpose alongside ArrayOrder::F must stay `[2, 1, 0]` (not inverted to `[0, 1, 2]`).
    let mut s_explicit = VariableSpec::new(
        "v3_explicit_f",
        ZarrDType::Int32,
        vec!["z".into(), "y".into(), "x".into()],
        vec![2, 3, 4],
    );
    s_explicit.order = ArrayOrder::F;
    s_explicit.codecs = vec![CodecSpec::Transpose {
        order: vec![2, 1, 0],
    }];
    w.define_variable("", s_explicit).unwrap();
    let d3: Vec<u8> = (1i32..=24).flat_map(|v| v.to_le_bytes()).collect();
    w.write_variable_bytes("v3_explicit_f", &d3).unwrap();

    // Identity Transpose `[0, 1]` with ArrayOrder::F must compose into `[1, 0]`.
    let mut s_ident = VariableSpec::new(
        "v2_ident_f",
        ZarrDType::Int32,
        vec!["y".into(), "x".into()],
        vec![3, 4],
    );
    s_ident.order = ArrayOrder::F;
    s_ident.codecs = vec![CodecSpec::Transpose { order: vec![0, 1] }];
    w.define_variable("", s_ident).unwrap();
    let d2: Vec<u8> = (1i32..=12).flat_map(|v| v.to_le_bytes()).collect();
    w.write_variable_bytes("v2_ident_f", &d2).unwrap();

    w.finish().unwrap();

    let v3_json: Value =
        serde_json::from_slice(&mem.get("v3_explicit_f/zarr.json").unwrap().unwrap()).unwrap();
    assert_eq!(v3_json["codecs"][0]["name"], "transpose");
    assert_eq!(
        v3_json["codecs"][0]["configuration"]["order"],
        json!([2, 1, 0])
    );

    let v2_json: Value =
        serde_json::from_slice(&mem.get("v2_ident_f/zarr.json").unwrap().unwrap()).unwrap();
    assert_eq!(v2_json["codecs"][0]["name"], "transpose");
    assert_eq!(
        v2_json["codecs"][0]["configuration"]["order"],
        json!([1, 0])
    );

    let ds = NczarrDataset::open(mem, OpenOptions::default()).unwrap();
    assert_eq!(
        ds.array_metadata("v3_explicit_f").unwrap().order,
        ArrayOrder::F
    );
    assert_eq!(
        ds.array_metadata("v2_ident_f").unwrap().order,
        ArrayOrder::F
    );
    assert_eq!(ds.read_variable_bytes("v3_explicit_f").unwrap(), d3);
    assert_eq!(ds.read_variable_bytes("v2_ident_f").unwrap(), d2);
}

#[test]
fn chained_non_cubic_transpose_pipeline_and_empty_typed_attrs() {
    use netcdf_nczarr::dtype::json_to_nc_attr;

    let reg = CodecRegistry::new();
    let limits = CodecLimits::default();
    let shape = [2usize, 3, 4];
    let elem_size = 4usize;
    let raw: Vec<u8> = (0i32..24).flat_map(|v| v.to_le_bytes()).collect();

    // [1, 2, 0] followed by [2, 0, 1] is the mathematical identity permutation on [2, 3, 4],
    // so encoded wire bytes must match the original little-endian bytes verbatim.
    let identity_chain = [
        CodecSpec::Transpose {
            order: vec![1, 2, 0],
        },
        CodecSpec::Transpose {
            order: vec![2, 0, 1],
        },
        CodecSpec::Bytes {
            endian: Endian::Little,
        },
    ];
    let wire_ident =
        encode_pipeline(raw.clone(), &identity_chain, &shape, elem_size, &reg).unwrap();
    assert_eq!(wire_ident, raw);
    let dec_ident = decode_pipeline(
        wire_ident,
        &identity_chain,
        &shape,
        elem_size,
        Some(raw.len()),
        &limits,
        &reg,
    )
    .unwrap();
    assert_eq!(dec_ident, raw);

    // Non-identity composition: [1, 2, 0] followed by [0, 2, 1] == single Transpose([1, 0, 2]).
    let composed_chain = [
        CodecSpec::Transpose {
            order: vec![1, 2, 0],
        },
        CodecSpec::Transpose {
            order: vec![0, 2, 1],
        },
        CodecSpec::Bytes {
            endian: Endian::Little,
        },
    ];
    let single_equiv = [
        CodecSpec::Transpose {
            order: vec![1, 0, 2],
        },
        CodecSpec::Bytes {
            endian: Endian::Little,
        },
    ];
    let wire_composed =
        encode_pipeline(raw.clone(), &composed_chain, &shape, elem_size, &reg).unwrap();
    let wire_single = encode_pipeline(raw.clone(), &single_equiv, &shape, elem_size, &reg).unwrap();
    assert_eq!(wire_composed, wire_single);
    let dec_composed = decode_pipeline(
        wire_composed,
        &composed_chain,
        &shape,
        elem_size,
        Some(raw.len()),
        &limits,
        &reg,
    )
    .unwrap();
    assert_eq!(dec_composed, raw);

    // Empty JSON arrays with numeric `_nczarr_attr.types` hints must preserve typed empty vectors.
    assert_eq!(
        json_to_nc_attr(&json!([]), Some("<i1")),
        NcAttrValue::Bytes(vec![])
    );
    assert_eq!(
        json_to_nc_attr(&json!([]), Some("<u1")),
        NcAttrValue::UBytes(vec![])
    );
    assert_eq!(
        json_to_nc_attr(&json!([]), Some("<i2")),
        NcAttrValue::Shorts(vec![])
    );
    assert_eq!(
        json_to_nc_attr(&json!([]), Some("<u2")),
        NcAttrValue::UShorts(vec![])
    );
    assert_eq!(
        json_to_nc_attr(&json!([]), Some("<i4")),
        NcAttrValue::Ints(vec![])
    );
    assert_eq!(
        json_to_nc_attr(&json!([]), Some(">i4")),
        NcAttrValue::Ints(vec![])
    );
    assert_eq!(
        json_to_nc_attr(&json!([]), Some("<u4")),
        NcAttrValue::UInts(vec![])
    );
    assert_eq!(
        json_to_nc_attr(&json!([]), Some("<i8")),
        NcAttrValue::Int64s(vec![])
    );
    assert_eq!(
        json_to_nc_attr(&json!([]), Some("<u8")),
        NcAttrValue::UInt64s(vec![])
    );
    assert_eq!(
        json_to_nc_attr(&json!([]), Some("<f4")),
        NcAttrValue::Floats(vec![])
    );
    assert_eq!(
        json_to_nc_attr(&json!([]), Some("<f8")),
        NcAttrValue::Doubles(vec![])
    );
    assert_eq!(
        json_to_nc_attr(&json!([]), Some("|S128")),
        NcAttrValue::Strings(vec![])
    );
    assert_eq!(
        json_to_nc_attr(&json!([]), None),
        NcAttrValue::Strings(vec![])
    );

    // End-to-end NCZarr v2 roundtrip of empty typed attributes.
    let mem = Arc::new(MemoryStore::new());
    let mut w =
        NczarrWriter::new(mem.clone(), ZarrFormat::NczarrV2, WriteOptions::default()).unwrap();
    w.set_group_attribute(
        "",
        NcAttribute {
            name: "empty_i32".into(),
            value: NcAttrValue::Ints(vec![]),
        },
    )
    .unwrap();
    w.set_group_attribute(
        "",
        NcAttribute {
            name: "empty_strs".into(),
            value: NcAttrValue::Strings(vec![]),
        },
    )
    .unwrap();
    w.finish().unwrap();

    let ds = NczarrDataset::open(mem, OpenOptions::default()).unwrap();
    let attrs = &ds.root_group().attributes;
    assert_eq!(
        attrs.iter().find(|a| a.name == "empty_i32").unwrap().value,
        NcAttrValue::Ints(vec![])
    );
    assert_eq!(
        attrs.iter().find(|a| a.name == "empty_strs").unwrap().value,
        NcAttrValue::Strings(vec![])
    );
}

#[test]
fn vlen_string_roundtrip_across_v2_nczarr_and_v3() {
    let values: Vec<String> = vec![
        "alpha".into(),
        "".into(),
        "气候模型-UTF8".into(),
        "delta".into(),
        "epsilon".into(),
        "ζ".into(),
        "eta".into(),
        "theta".into(),
        "iota".into(),
        "kappa".into(),
        "lambda".into(),
        "mu".into(),
    ];

    for (fmt, compress) in [
        (ZarrFormat::NczarrV2, vec![CodecSpec::Zlib { level: 3 }]),
        (
            ZarrFormat::ZarrV2,
            vec![CodecSpec::Zstd {
                level: 1,
                checksum: false,
            }],
        ),
        (
            ZarrFormat::ZarrV3,
            vec![CodecSpec::Zstd {
                level: 1,
                checksum: false,
            }],
        ),
    ] {
        let mem = Arc::new(MemoryStore::new());
        let mut w = NczarrWriter::new(mem.clone(), fmt, WriteOptions::default()).unwrap();
        w.define_dimension("", "y", 3, false).unwrap();
        w.define_dimension("", "x", 4, false).unwrap();

        let mut spec = VariableSpec::new(
            "labels",
            ZarrDType::VLenString,
            vec!["y".into(), "x".into()],
            vec![2, 2],
        );
        spec.fill_value = Some(b"N/A".to_vec());
        spec.codecs = compress;
        w.define_variable("", spec).unwrap();
        w.write_variable_strings("labels", &values).unwrap();

        // Also define an unwritten variable to verify custom fill_value decoding on missing chunks.
        let mut empty_spec = VariableSpec::new(
            "missing_labels",
            ZarrDType::VLenString,
            vec!["y".into()],
            vec![2],
        );
        empty_spec.fill_value = Some(b"unset".to_vec());
        w.define_variable("", empty_spec).unwrap();
        w.finish().unwrap();

        let ds = NczarrDataset::open(mem, OpenOptions::default()).unwrap();
        assert_eq!(ds.read_variable_strings("labels").unwrap(), values);

        let chunk_1_0 = ds.read_chunk_strings("labels", &[1, 0]).unwrap();
        assert_eq!(
            chunk_1_0,
            vec![
                "iota".to_string(),
                "kappa".to_string(),
                "N/A".to_string(),
                "N/A".to_string()
            ]
        );

        let slice = NcSliceInfo {
            selections: vec![
                NcSliceInfoElem::Slice {
                    start: 0,
                    end: 3,
                    step: 2,
                },
                NcSliceInfoElem::Slice {
                    start: 1,
                    end: 4,
                    step: 2,
                },
            ],
        };
        assert_eq!(
            ds.read_variable_slice_strings("labels", &slice).unwrap(),
            vec![
                "".to_string(),
                "delta".to_string(),
                "kappa".to_string(),
                "mu".to_string()
            ]
        );

        assert_eq!(
            ds.read_variable_strings("missing_labels").unwrap(),
            vec![
                "unset".to_string(),
                "unset".to_string(),
                "unset".to_string()
            ]
        );
    }

    // F-order 2-D VLenString chunk roundtrip.
    let mem_f = Arc::new(MemoryStore::new());
    let mut wf =
        NczarrWriter::new(mem_f.clone(), ZarrFormat::ZarrV2, WriteOptions::default()).unwrap();
    wf.define_dimension("", "r", 2, false).unwrap();
    wf.define_dimension("", "c", 3, false).unwrap();
    let mut fspec = VariableSpec::new(
        "grid_str",
        ZarrDType::VLenString,
        vec!["r".into(), "c".into()],
        vec![2, 3],
    );
    fspec.order = ArrayOrder::F;
    wf.define_variable("", fspec).unwrap();
    let fvals: Vec<String> = (0..6).map(|i| format!("s{i}")).collect();
    wf.write_variable_strings("grid_str", &fvals).unwrap();
    wf.finish().unwrap();
    let dsf = NczarrDataset::open(mem_f, OpenOptions::default()).unwrap();
    assert_eq!(dsf.read_variable_strings("grid_str").unwrap(), fvals);

    // Malformed wire payloads must be rejected cleanly (including huge count with 4-byte buffer).
    assert!(netcdf_nczarr::decode_vlen_utf8_chunk(&[1, 0], 1, 1024).is_err());
    assert!(netcdf_nczarr::decode_vlen_utf8_chunk(
        &1_000_000_000u32.to_le_bytes(),
        1_000_000_000,
        1024
    )
    .is_err());
    assert!(
        netcdf_nczarr::decode_vlen_utf8_chunk(&[2, 0, 0, 0, 1, 0, 0, 0, b'a'], 2, 1024).is_err()
    );
    assert!(
        netcdf_nczarr::decode_vlen_utf8_chunk(&[1, 0, 0, 0, 1, 0, 0, 0, 0xFF], 1, 1024).is_err()
    );

    // Wrong chunk coordinate rank must return InvalidShape.
    assert!(matches!(
        dsf.read_chunk_strings("grid_str", &[0]),
        Err(netcdf_nczarr::Error::InvalidShape(_))
    ));

    // Invalid Transpose permutation on VLenString must return InvalidMetadata, never panic.
    let mem_bad = Arc::new(MemoryStore::new());
    let mut wb =
        NczarrWriter::new(mem_bad.clone(), ZarrFormat::ZarrV3, WriteOptions::default()).unwrap();
    wb.define_dimension("", "r", 2, false).unwrap();
    wb.define_dimension("", "c", 2, false).unwrap();
    let mut bad_spec = VariableSpec::new(
        "bad_perm",
        ZarrDType::VLenString,
        vec!["r".into(), "c".into()],
        vec![2, 2],
    );
    bad_spec.codecs = vec![CodecSpec::Transpose { order: vec![0, 0] }];
    wb.define_variable("", bad_spec).unwrap();
    let bad_vals: Vec<String> = (0..4).map(|i| format!("x{i}")).collect();
    assert!(matches!(
        wb.write_variable_strings("bad_perm", &bad_vals),
        Err(netcdf_nczarr::Error::InvalidMetadata(_))
    ));
}

#[test]
fn zarr_store_get_ranges_spy_and_object_store_validation() {
    let mem = MemoryStore::new();
    mem.put("a/0", b"0123456789").unwrap();
    mem.put("a/1", b"abcdefghij").unwrap();

    // Default ZarrStore::get_ranges on MemoryStore.
    let reqs = [
        ("a/0", ByteRange::new(2, 6)),
        ("a/1", ByteRange::Suffix(4)),
        ("a/missing", ByteRange::new(0, 4)),
        (
            "a/0",
            ByteRange::Range {
                start: 7,
                end: None,
            },
        ),
    ];
    let res = mem.get_ranges(&reqs).unwrap();
    assert_eq!(
        res,
        vec![
            Some(b"2345".to_vec()),
            Some(b"ghij".to_vec()),
            None,
            Some(b"789".to_vec()),
        ]
    );

    // SpyStore::get_ranges records every range request in order and forwards to inner.
    let spy = SpyStore::new(mem);
    let spy_res = spy.get_ranges(&reqs).unwrap();
    assert_eq!(spy_res, res);
    let stats = spy.stats();
    assert!(stats.get_keys.is_empty());
    assert_eq!(
        stats.range_requests,
        reqs.iter()
            .map(|&(k, r)| (k.to_string(), r))
            .collect::<Vec<_>>()
    );

    // ObjectStore::get_ranges validates every key before dispatching to adapter.
    let mut map = BTreeMap::new();
    map.insert("a/0".to_string(), b"0123456789".to_vec());
    map.insert("a/1".to_string(), b"abcdefghij".to_vec());
    let obj = ObjectStore::new(MapObjectAdapter {
        data: RwLock::new(map),
    });
    assert_eq!(obj.get_ranges(&reqs).unwrap(), res);
    let bad_reqs = [
        ("a/0", ByteRange::new(0, 2)),
        ("../escape", ByteRange::new(0, 2)),
    ];
    assert!(matches!(
        obj.get_ranges(&bad_reqs),
        Err(Error::InvalidKey(_))
    ));
}

struct SimulatedLatencyStore {
    inner: MemoryStore,
    delay: std::time::Duration,
    in_flight: std::sync::atomic::AtomicUsize,
    max_in_flight: std::sync::atomic::AtomicUsize,
    range_calls: std::sync::atomic::AtomicUsize,
}

impl SimulatedLatencyStore {
    fn new(inner: MemoryStore, delay: std::time::Duration) -> Self {
        Self {
            inner,
            delay,
            in_flight: std::sync::atomic::AtomicUsize::new(0),
            max_in_flight: std::sync::atomic::AtomicUsize::new(0),
            range_calls: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    fn reset_metrics(&self) {
        self.in_flight.store(0, std::sync::atomic::Ordering::SeqCst);
        self.max_in_flight
            .store(0, std::sync::atomic::Ordering::SeqCst);
        self.range_calls
            .store(0, std::sync::atomic::Ordering::SeqCst);
    }

    fn max_in_flight(&self) -> usize {
        self.max_in_flight.load(std::sync::atomic::Ordering::SeqCst)
    }

    fn range_calls(&self) -> usize {
        self.range_calls.load(std::sync::atomic::Ordering::SeqCst)
    }
}

impl ZarrStore for SimulatedLatencyStore {
    fn get(&self, key: &str) -> netcdf_nczarr::Result<Option<Vec<u8>>> {
        self.inner.get(key)
    }

    fn get_range(&self, key: &str, range: ByteRange) -> netcdf_nczarr::Result<Option<Vec<u8>>> {
        use std::sync::atomic::Ordering;
        self.range_calls.fetch_add(1, Ordering::SeqCst);
        let current = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.max_in_flight.fetch_max(current, Ordering::SeqCst);
        std::thread::sleep(self.delay);
        let res = self.inner.get_range(key, range);
        self.in_flight.fetch_sub(1, Ordering::SeqCst);
        res
    }

    fn put(&self, key: &str, value: &[u8]) -> netcdf_nczarr::Result<()> {
        self.inner.put(key, value)
    }

    fn delete(&self, key: &str) -> netcdf_nczarr::Result<()> {
        self.inner.delete(key)
    }

    fn list_prefix(&self, prefix: &str) -> netcdf_nczarr::Result<Vec<String>> {
        self.inner.list_prefix(prefix)
    }
}

#[test]
fn zarr_v3_sharding_concurrent_range_fetches_overlap_latency() {
    let mem = Arc::new(MemoryStore::new());
    let mut writer = NczarrWriter::new(
        mem.clone(),
        ZarrFormat::ZarrV3,
        WriteOptions {
            consolidate: false,
            separator: '/',
            registry: CodecRegistry::new(),
            num_threads: None,
        },
    )
    .unwrap();
    writer.define_dimension("", "y", 16, false).unwrap();
    writer.define_dimension("", "x", 16, false).unwrap();

    // 2x2 shards of [8, 8], each holding 2x2 inner chunks of [4, 4] = 4 shards, 16 inner chunks.
    let mut spec = VariableSpec::new(
        "field",
        ZarrDType::Float32,
        vec!["y".into(), "x".into()],
        vec![8, 8],
    );
    spec.sharding = Some(ShardingConfig {
        chunk_shape: vec![4, 4],
        codecs: vec![
            CodecSpec::Bytes {
                endian: Endian::Little,
            },
            CodecSpec::Zstd {
                level: 1,
                checksum: false,
            },
        ],
        index_codecs: vec![
            CodecSpec::Bytes {
                endian: Endian::Little,
            },
            CodecSpec::Crc32c,
        ],
        index_location: IndexLocation::End,
    });
    writer.define_variable("", spec).unwrap();
    let vals: Vec<f32> = (0..256).map(|i| i as f32 * 0.25).collect();
    writer
        .write_variable_bytes("field", &f32_to_le(&vals))
        .unwrap();
    writer.finish().unwrap();

    let snapshot = MemoryStore::from_map(
        mem.list_prefix("")
            .unwrap()
            .into_iter()
            .map(|k| (k.clone(), mem.get(&k).unwrap().unwrap()))
            .collect(),
    )
    .unwrap();
    let latency_store = Arc::new(SimulatedLatencyStore::new(
        snapshot,
        std::time::Duration::from_millis(20),
    ));

    let serial_ds = NczarrDataset::open(
        latency_store.clone(),
        OpenOptions {
            num_threads: Some(1),
            ..OpenOptions::default()
        },
    )
    .unwrap();
    let parallel_ds = NczarrDataset::open(
        latency_store.clone(),
        OpenOptions {
            num_threads: Some(8),
            ..OpenOptions::default()
        },
    )
    .unwrap();

    latency_store.reset_metrics();
    let t0 = std::time::Instant::now();
    let serial_bytes = serial_ds.read_variable_bytes("field").unwrap();
    let serial_elapsed = t0.elapsed();
    assert_eq!(le_to_f32(&serial_bytes), vals);
    assert_eq!(latency_store.range_calls(), 20);
    assert_eq!(latency_store.max_in_flight(), 1);

    latency_store.reset_metrics();
    let t1 = std::time::Instant::now();
    let parallel_bytes = parallel_ds.read_variable_bytes("field").unwrap();
    let parallel_elapsed = t1.elapsed();
    assert_eq!(parallel_bytes, serial_bytes);
    assert_eq!(latency_store.range_calls(), 20);

    #[cfg(feature = "rayon")]
    {
        println!(
            "sharded slice (4 shards, 16 inner chunks, 20ms RTT): serial={:.1}ms (max_in_flight=1), parallel_8t={:.1}ms (max_in_flight={}, speedup={:.2}x)",
            serial_elapsed.as_secs_f64() * 1e3,
            parallel_elapsed.as_secs_f64() * 1e3,
            latency_store.max_in_flight(),
            serial_elapsed.as_secs_f64() / parallel_elapsed.as_secs_f64().max(1e-9),
        );
        assert!(
            latency_store.max_in_flight() >= 2,
            "expected overlapping concurrent range fetches, got max_in_flight={}",
            latency_store.max_in_flight()
        );
        assert!(
            parallel_elapsed < serial_elapsed / 2,
            "expected concurrent sharded read ({parallel_elapsed:?}) to be >2x faster than serial ({serial_elapsed:?})"
        );
    }
    #[cfg(not(feature = "rayon"))]
    let _ = (serial_elapsed, parallel_elapsed);
}

#[test]
fn zarr_v3_sharding_parallel_decode_parity_across_layouts_and_codecs() {
    let fill = -999.0f32;
    let fill_bytes = fill.to_le_bytes().to_vec();

    // 1. Primary path (no outer bytes codecs): both IndexLocation::Start and IndexLocation::End,
    //    with a missing shard and an empty inner-chunk slot inside a present shard.
    for loc in [IndexLocation::Start, IndexLocation::End] {
        let mem = Arc::new(MemoryStore::new());
        let mut writer = NczarrWriter::new(
            mem.clone(),
            ZarrFormat::ZarrV3,
            WriteOptions {
                consolidate: false,
                separator: '/',
                registry: CodecRegistry::new(),
                num_threads: None,
            },
        )
        .unwrap();
        writer.define_dimension("", "y", 16, false).unwrap();
        writer.define_dimension("", "x", 16, false).unwrap();

        let sharding = ShardingConfig {
            chunk_shape: vec![4, 4],
            codecs: vec![
                CodecSpec::Bytes {
                    endian: Endian::Big,
                },
                CodecSpec::Zstd {
                    level: 2,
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
            index_location: loc,
        };
        let mut spec = VariableSpec::new(
            "sparse",
            ZarrDType::Float32,
            vec!["y".into(), "x".into()],
            vec![8, 8],
        );
        spec.fill_value = Some(fill_bytes.clone());
        spec.sharding = Some(sharding.clone());
        writer.define_variable("", spec).unwrap();

        let mut expected: Vec<f32> = (0..256).map(|i| i as f32 + 1.0).collect();
        writer
            .write_variable_bytes("sparse", &f32_to_le(&expected))
            .unwrap();
        writer.finish().unwrap();

        // Remove shard (0, 1) -> rows 0..8, cols 8..16 must become fill.
        mem.delete("sparse/c/0/1").unwrap();
        for y in 0..8 {
            for x in 8..16 {
                expected[y * 16 + x] = fill;
            }
        }

        // Rewrite shard (1, 0) (rows 8..16, cols 0..8) with inner chunk (0, 1) (rows 8..12, cols 4..8) empty.
        let mut inner_slots: Vec<Option<Vec<u8>>> = Vec::with_capacity(4);
        for iy in 0..2 {
            for ix in 0..2 {
                if iy == 0 && ix == 1 {
                    inner_slots.push(None);
                    for dy in 0..4 {
                        for dx in 0..4 {
                            expected[(8 + iy * 4 + dy) * 16 + (ix * 4 + dx)] = fill;
                        }
                    }
                } else {
                    let mut tile = Vec::with_capacity(16);
                    for dy in 0..4 {
                        for dx in 0..4 {
                            tile.push(expected[(8 + iy * 4 + dy) * 16 + (ix * 4 + dx)]);
                        }
                    }
                    inner_slots.push(Some(f32_to_le(&tile)));
                }
            }
        }
        let sparse_shard = sharding
            .encode_shard(&[8, 8], &inner_slots, 4, &CodecRegistry::new())
            .unwrap();
        mem.put("sparse/c/1/0", &sparse_shard).unwrap();

        let ds1 = NczarrDataset::open(
            mem.clone(),
            OpenOptions {
                num_threads: Some(1),
                ..OpenOptions::default()
            },
        )
        .unwrap();
        let ds4 = NczarrDataset::open(
            mem.clone(),
            OpenOptions {
                num_threads: Some(4),
                ..OpenOptions::default()
            },
        )
        .unwrap();

        let full1 = ds1.read_variable_bytes("sparse").unwrap();
        let full4 = ds4.read_variable_bytes("sparse").unwrap();
        assert_eq!(full1, full4);
        assert_eq!(le_to_f32(&full4), expected);

        let sub_slice = NcSliceInfo {
            selections: vec![
                NcSliceInfoElem::Slice {
                    start: 2,
                    end: 15,
                    step: 2,
                },
                NcSliceInfoElem::Slice {
                    start: 1,
                    end: 14,
                    step: 3,
                },
            ],
        };
        let sub1 = ds1.read_variable_slice_bytes("sparse", &sub_slice).unwrap();
        let sub4 = ds4.read_variable_slice_bytes("sparse", &sub_slice).unwrap();
        assert_eq!(sub1, sub4);
    }

    // 2. Outer bytes codecs (gzip + crc32c) and outer array transform (transpose + gzip + crc32c)
    //    spanning 2x2 shards with a missing shard.
    let mem = Arc::new(MemoryStore::new());
    let mut writer = NczarrWriter::new(
        mem.clone(),
        ZarrFormat::ZarrV3,
        WriteOptions {
            consolidate: false,
            separator: '/',
            registry: CodecRegistry::new(),
            num_threads: None,
        },
    )
    .unwrap();
    writer.define_dimension("", "y", 16, false).unwrap();
    writer.define_dimension("", "x", 16, false).unwrap();

    let mut outer_bytes_spec = VariableSpec::new(
        "outer_gzip",
        ZarrDType::Float32,
        vec!["y".into(), "x".into()],
        vec![8, 8],
    );
    outer_bytes_spec.fill_value = Some(fill_bytes.clone());
    outer_bytes_spec.codecs = vec![CodecSpec::Gzip { level: 3 }, CodecSpec::Crc32c];
    outer_bytes_spec.sharding = Some(ShardingConfig {
        chunk_shape: vec![4, 4],
        codecs: vec![CodecSpec::Bytes {
            endian: Endian::Little,
        }],
        index_codecs: vec![
            CodecSpec::Bytes {
                endian: Endian::Little,
            },
            CodecSpec::Crc32c,
        ],
        index_location: IndexLocation::End,
    });
    writer.define_variable("", outer_bytes_spec).unwrap();

    let mut outer_tr_spec = VariableSpec::new(
        "outer_transpose",
        ZarrDType::Float32,
        vec!["y".into(), "x".into()],
        vec![8, 8],
    );
    outer_tr_spec.fill_value = Some(fill_bytes);
    outer_tr_spec.codecs = vec![
        CodecSpec::Transpose { order: vec![1, 0] },
        CodecSpec::Gzip { level: 3 },
        CodecSpec::Crc32c,
    ];
    outer_tr_spec.sharding = Some(ShardingConfig {
        chunk_shape: vec![4, 4],
        codecs: vec![CodecSpec::Bytes {
            endian: Endian::Little,
        }],
        index_codecs: vec![
            CodecSpec::Bytes {
                endian: Endian::Little,
            },
            CodecSpec::Crc32c,
        ],
        index_location: IndexLocation::Start,
    });
    writer.define_variable("", outer_tr_spec).unwrap();

    let mut expected: Vec<f32> = (0..256).map(|i| i as f32 * -1.5).collect();
    writer
        .write_variable_bytes("outer_gzip", &f32_to_le(&expected))
        .unwrap();
    writer
        .write_variable_bytes("outer_transpose", &f32_to_le(&expected))
        .unwrap();
    writer.finish().unwrap();

    // Remove shard (1, 1) from both variables -> rows 8..16, cols 8..16 must become fill.
    mem.delete("outer_gzip/c/1/1").unwrap();
    mem.delete("outer_transpose/c/1/1").unwrap();
    for y in 8..16 {
        for x in 8..16 {
            expected[y * 16 + x] = fill;
        }
    }

    let ds1 = NczarrDataset::open(
        mem.clone(),
        OpenOptions {
            num_threads: Some(1),
            ..OpenOptions::default()
        },
    )
    .unwrap();
    let ds4 = NczarrDataset::open(
        mem,
        OpenOptions {
            num_threads: Some(4),
            ..OpenOptions::default()
        },
    )
    .unwrap();

    let sub_slice = NcSliceInfo {
        selections: vec![
            NcSliceInfoElem::Slice {
                start: 1,
                end: 16,
                step: 2,
            },
            NcSliceInfoElem::Slice {
                start: 2,
                end: 15,
                step: 2,
            },
        ],
    };

    for name in ["outer_gzip", "outer_transpose"] {
        let full1 = ds1.read_variable_bytes(name).unwrap();
        let full4 = ds4.read_variable_bytes(name).unwrap();
        assert_eq!(full1, full4, "full parity mismatch for {name}");
        assert_eq!(le_to_f32(&full4), expected, "value mismatch for {name}");

        let sub1 = ds1.read_variable_slice_bytes(name, &sub_slice).unwrap();
        let sub4 = ds4.read_variable_slice_bytes(name, &sub_slice).unwrap();
        assert_eq!(sub1, sub4, "slice parity mismatch for {name}");
    }
}

struct ThreadRecordingStore {
    inner: MemoryStore,
    tids: std::sync::Mutex<Vec<std::thread::ThreadId>>,
}

impl ThreadRecordingStore {
    fn new(inner: MemoryStore) -> Self {
        Self {
            inner,
            tids: std::sync::Mutex::new(Vec::new()),
        }
    }

    fn take_tids(&self) -> Vec<std::thread::ThreadId> {
        let mut guard = self.tids.lock().unwrap();
        std::mem::take(&mut *guard)
    }

    fn record_current_tid(&self) {
        self.tids.lock().unwrap().push(std::thread::current().id());
    }
}

impl ZarrStore for ThreadRecordingStore {
    fn get(&self, key: &str) -> netcdf_nczarr::Result<Option<Vec<u8>>> {
        self.record_current_tid();
        self.inner.get(key)
    }

    fn get_range(&self, key: &str, range: ByteRange) -> netcdf_nczarr::Result<Option<Vec<u8>>> {
        self.record_current_tid();
        self.inner.get_range(key, range)
    }

    fn put(&self, key: &str, value: &[u8]) -> netcdf_nczarr::Result<()> {
        self.inner.put(key, value)
    }

    fn delete(&self, key: &str) -> netcdf_nczarr::Result<()> {
        self.inner.delete(key)
    }

    fn list_prefix(&self, prefix: &str) -> netcdf_nczarr::Result<Vec<String>> {
        self.inner.list_prefix(prefix)
    }
}

#[test]
fn single_shard_and_multi_shard_reads_inline_guard_and_thread_parity() {
    let mem = Arc::new(MemoryStore::new());
    let mut writer = NczarrWriter::new(
        mem.clone(),
        ZarrFormat::ZarrV3,
        WriteOptions {
            consolidate: false,
            separator: '/',
            registry: CodecRegistry::new(),
            num_threads: None,
        },
    )
    .unwrap();
    writer.define_dimension("", "y", 16, false).unwrap();
    writer.define_dimension("", "x", 16, false).unwrap();

    // Primary sharded array: 2x2 shards of [8, 8], each holding 2x2 inner chunks of [4, 4].
    let mut primary_spec = VariableSpec::new(
        "sharded_primary",
        ZarrDType::Float32,
        vec!["y".into(), "x".into()],
        vec![8, 8],
    );
    primary_spec.sharding = Some(ShardingConfig {
        chunk_shape: vec![4, 4],
        codecs: vec![
            CodecSpec::Bytes {
                endian: Endian::Little,
            },
            CodecSpec::Zstd {
                level: 1,
                checksum: false,
            },
        ],
        index_codecs: vec![
            CodecSpec::Bytes {
                endian: Endian::Little,
            },
            CodecSpec::Crc32c,
        ],
        index_location: IndexLocation::End,
    });
    writer.define_variable("", primary_spec).unwrap();

    // Outer bytes-codec sharded array: 2x2 shards of [8, 8], 2x2 inner chunks of [4, 4].
    let mut outer_bytes_spec = VariableSpec::new(
        "sharded_outer_bytes",
        ZarrDType::Float32,
        vec!["y".into(), "x".into()],
        vec![8, 8],
    );
    outer_bytes_spec.codecs = vec![CodecSpec::Gzip { level: 1 }];
    outer_bytes_spec.sharding = Some(ShardingConfig {
        chunk_shape: vec![4, 4],
        codecs: vec![CodecSpec::Bytes {
            endian: Endian::Little,
        }],
        index_codecs: vec![
            CodecSpec::Bytes {
                endian: Endian::Little,
            },
            CodecSpec::Crc32c,
        ],
        index_location: IndexLocation::End,
    });
    writer.define_variable("", outer_bytes_spec).unwrap();

    // Outer transpose sharded array with 1 inner chunk per shard so a 1-shard read stays inline.
    let mut outer_tr_single_spec = VariableSpec::new(
        "sharded_transpose_single_inner",
        ZarrDType::Float32,
        vec!["y".into(), "x".into()],
        vec![8, 8],
    );
    outer_tr_single_spec.codecs = vec![
        CodecSpec::Transpose { order: vec![1, 0] },
        CodecSpec::Gzip { level: 1 },
    ];
    outer_tr_single_spec.sharding = Some(ShardingConfig {
        chunk_shape: vec![8, 8],
        codecs: vec![CodecSpec::Bytes {
            endian: Endian::Little,
        }],
        index_codecs: vec![
            CodecSpec::Bytes {
                endian: Endian::Little,
            },
            CodecSpec::Crc32c,
        ],
        index_location: IndexLocation::Start,
    });
    writer.define_variable("", outer_tr_single_spec).unwrap();

    // Unsharded array: 4x4 chunks of [4, 4].
    let mut unsharded_spec = VariableSpec::new(
        "unsharded",
        ZarrDType::Float32,
        vec!["y".into(), "x".into()],
        vec![4, 4],
    );
    unsharded_spec.codecs = vec![
        CodecSpec::Bytes {
            endian: Endian::Little,
        },
        CodecSpec::Zstd {
            level: 1,
            checksum: false,
        },
    ];
    writer.define_variable("", unsharded_spec).unwrap();

    let vals: Vec<f32> = (0..256).map(|i| i as f32 * 0.5 - 12.0).collect();
    let raw_vals = f32_to_le(&vals);
    for name in [
        "sharded_primary",
        "sharded_outer_bytes",
        "sharded_transpose_single_inner",
        "unsharded",
    ] {
        writer.write_variable_bytes(name, &raw_vals).unwrap();
    }
    writer.finish().unwrap();

    let snapshot = MemoryStore::from_map(
        mem.list_prefix("")
            .unwrap()
            .into_iter()
            .map(|k| (k.clone(), mem.get(&k).unwrap().unwrap()))
            .collect(),
    )
    .unwrap();
    let rec_store = Arc::new(ThreadRecordingStore::new(snapshot));

    let ds_none = NczarrDataset::open(
        rec_store.clone(),
        OpenOptions {
            num_threads: None,
            ..OpenOptions::default()
        },
    )
    .unwrap();
    let ds_one = NczarrDataset::open(
        rec_store.clone(),
        OpenOptions {
            num_threads: Some(1),
            ..OpenOptions::default()
        },
    )
    .unwrap();
    let ds_three = NczarrDataset::open(
        rec_store.clone(),
        OpenOptions {
            num_threads: Some(3),
            ..OpenOptions::default()
        },
    )
    .unwrap();
    let ds_eight = NczarrDataset::open(
        rec_store.clone(),
        OpenOptions {
            num_threads: Some(8),
            ..OpenOptions::default()
        },
    )
    .unwrap();

    let caller_tid = std::thread::current().id();
    let single_tile_slice = NcSliceInfo {
        selections: vec![
            NcSliceInfoElem::Slice {
                start: 0,
                end: 4,
                step: 1,
            },
            NcSliceInfoElem::Slice {
                start: 0,
                end: 4,
                step: 1,
            },
        ],
    };

    // 1-shard / 1-inner-chunk reads must execute completely inline on the caller thread
    // for every configured thread count (no scoped Rayon pool hop) with bit-exact parity.
    for name in [
        "sharded_primary",
        "sharded_outer_bytes",
        "sharded_transpose_single_inner",
        "unsharded",
    ] {
        let baseline = ds_none
            .read_variable_slice_bytes(name, &single_tile_slice)
            .unwrap();
        let _ = rec_store.take_tids();

        for (label, ds) in [
            ("None", &ds_none),
            ("Some(1)", &ds_one),
            ("Some(3)", &ds_three),
            ("Some(8)", &ds_eight),
        ] {
            let got = ds
                .read_variable_slice_bytes(name, &single_tile_slice)
                .unwrap();
            assert_eq!(
                got, baseline,
                "1-chunk parity mismatch for {name} ({label})"
            );
            let tids = rec_store.take_tids();
            assert!(
                !tids.is_empty(),
                "expected store access for {name} ({label})"
            );
            assert!(
                tids.iter().all(|&tid| tid == caller_tid),
                "expected inline execution on caller thread for 1-chunk read of {name} ({label}), saw {tids:?}"
            );
        }
    }

    // Repeated 1-shard / 1-inner-chunk reads under Some(8) vs None must stay inline and match.
    let mut expected_single = Vec::new();
    let t_none = std::time::Instant::now();
    for _ in 0..500 {
        expected_single = ds_none
            .read_variable_slice_bytes("sharded_primary", &single_tile_slice)
            .unwrap();
    }
    let elapsed_none = t_none.elapsed();
    let _ = rec_store.take_tids();

    let t_eight = std::time::Instant::now();
    for _ in 0..500 {
        let got = ds_eight
            .read_variable_slice_bytes("sharded_primary", &single_tile_slice)
            .unwrap();
        assert_eq!(got, expected_single);
    }
    let elapsed_eight = t_eight.elapsed();
    let repeated_tids = rec_store.take_tids();
    assert_eq!(repeated_tids.len(), 1000);
    assert!(
        repeated_tids.iter().all(|&tid| tid == caller_tid),
        "repeated 1-shard/1-chunk reads with num_threads=Some(8) hopped off caller thread"
    );
    println!(
        "500x 1-shard/1-chunk reads: None={:.2}ms, Some(8)={:.2}ms",
        elapsed_none.as_secs_f64() * 1e3,
        elapsed_eight.as_secs_f64() * 1e3,
    );

    // Multi-shard / multi-chunk reads must produce bit-exact parity across None, Some(1), Some(8),
    // and num_threads=Some(1) must remain strictly serial on the caller thread.
    for name in [
        "sharded_primary",
        "sharded_outer_bytes",
        "sharded_transpose_single_inner",
        "unsharded",
    ] {
        let _ = rec_store.take_tids();
        let full_one = ds_one.read_variable_bytes(name).unwrap();
        let serial_tids = rec_store.take_tids();
        assert!(
            serial_tids.iter().all(|&tid| tid == caller_tid),
            "expected num_threads=Some(1) full read of {name} to stay on caller thread, saw {serial_tids:?}"
        );

        let full_none = ds_none.read_variable_bytes(name).unwrap();
        let full_eight = ds_eight.read_variable_bytes(name).unwrap();
        assert_eq!(full_one, raw_vals, "full value mismatch for {name}");
        assert_eq!(full_none, full_one, "None vs Some(1) mismatch for {name}");
        assert_eq!(
            full_eight, full_one,
            "Some(8) vs Some(1) mismatch for {name}"
        );
    }
}
