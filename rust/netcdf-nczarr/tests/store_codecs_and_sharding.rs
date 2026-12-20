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
    assert_eq!(
        fletcher32(b"abcdef"),
        fletcher32(&[b'a', b'b', b'c', b'd', b'e', b'f'])
    );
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
