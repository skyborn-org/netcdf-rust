//! Integration tests for HDF5 Superblock v0/v1 Driver Info Blocks,
//! Family/Multi/Split/Onion/Subfiling VFDs, and legacy Fletcher-32 fallback.

use std::sync::Arc;

use hdf5_reader::checksum::fletcher32;
use hdf5_reader::error::Error;
use hdf5_reader::filters::{fletcher32 as fletcher32_filter, scaleoffset, FilterRegistry};
use hdf5_reader::messages::filter_pipeline::FilterDescription;
use hdf5_reader::storage::DynStorage;
use hdf5_reader::superblock::{
    DriverInfo, MemoryType, Superblock, DRIVER_NAME_FAMILY, DRIVER_NAME_MULTI, HDF5_MAGIC,
};
use hdf5_reader::vfd::{
    FamilyStorage, MultiStorage, MultiStorageMember, OnionRevision, OnionStorage, SplitStorage,
    SubfilingConfig, SubfilingStorage,
};
use hdf5_reader::{BytesStorage, Hdf5File, OpenOptions, Storage};

fn build_v1_superblock_with_driver_info(driver_info_addr: u64) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(&HDF5_MAGIC);
    buf.push(1); // version 1
    buf.push(0); // free-space version
    buf.push(0); // root group version
    buf.push(0); // reserved
    buf.push(0); // shared header version
    buf.push(8); // offset_size
    buf.push(8); // length_size
    buf.push(0); // reserved
    buf.extend_from_slice(&4u16.to_le_bytes()); // group leaf K
    buf.extend_from_slice(&16u16.to_le_bytes()); // group internal K
    buf.extend_from_slice(&0u32.to_le_bytes()); // consistency flags
    buf.extend_from_slice(&16u16.to_le_bytes()); // indexed storage K
    buf.extend_from_slice(&0u16.to_le_bytes()); // reserved
    buf.extend_from_slice(&0u64.to_le_bytes()); // base_address
    buf.extend_from_slice(&u64::MAX.to_le_bytes()); // free_space_address
    buf.extend_from_slice(&256u64.to_le_bytes()); // eof_address
    buf.extend_from_slice(&driver_info_addr.to_le_bytes());
    // Minimal 40-byte root symbol table entry (all zeros/undefined).
    buf.extend_from_slice(&[0u8; 40]);
    buf
}

fn append_driver_info_block(buf: &mut Vec<u8>, name: &[u8; 8], payload: &[u8]) {
    buf.push(0); // version 0
    buf.extend_from_slice(&[0u8; 3]); // reserved
    buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    buf.extend_from_slice(name);
    buf.extend_from_slice(payload);
}

#[test]
fn driver_info_parses_family_and_multi_and_rejects_unknown_driver() {
    // Unknown driver fails immediately when opening via Hdf5File with clear driver name.
    let mut unknown = build_v1_superblock_with_driver_info(100);
    append_driver_info_block(&mut unknown, b"NCSAcust", &[0u8; 8]);
    let err = match Hdf5File::from_vec(unknown) {
        Ok(_) => panic!("unknown driver must be rejected"),
        Err(err) => err,
    };
    match err {
        Error::UnsupportedEncoding(msg) => assert!(msg.contains("NCSAcust"), "{msg}"),
        other => panic!("expected UnsupportedEncoding, got {other}"),
    }

    // Family driver info block.
    let mut fam = build_v1_superblock_with_driver_info(100);
    append_driver_info_block(&mut fam, DRIVER_NAME_FAMILY, &4096u64.to_le_bytes());
    let fam_storage = BytesStorage::new(fam);
    let sb = Superblock::parse_from_storage(&fam_storage).unwrap();
    let drv = sb.parse_driver_info(&fam_storage).unwrap().unwrap();
    assert_eq!(drv.driver_name, *DRIVER_NAME_FAMILY);
    assert_eq!(drv.info, DriverInfo::Family { member_size: 4096 });

    // Multi (split) driver info block: metadata -> Super (1), raw -> Draw (3).
    let mut payload = vec![1, 1, 3, 1, 1, 1, 0, 0];
    payload.extend_from_slice(&0u64.to_le_bytes()); // Super start
    payload.extend_from_slice(&512u64.to_le_bytes()); // Super eoa
    payload.extend_from_slice(&1024u64.to_le_bytes()); // Draw start
    payload.extend_from_slice(&2048u64.to_le_bytes()); // Draw eoa
    payload.extend_from_slice(b"%s-m.h5\0"); // 8 bytes aligned
    payload.extend_from_slice(b"%s-r.h5\0"); // 8 bytes aligned

    let mut split = build_v1_superblock_with_driver_info(100);
    append_driver_info_block(&mut split, DRIVER_NAME_MULTI, &payload);
    let split_storage = BytesStorage::new(split);
    let sb = Superblock::parse_from_storage(&split_storage).unwrap();
    let drv = sb.parse_driver_info(&split_storage).unwrap().unwrap();
    assert!(drv.info.is_split());
    match drv.info {
        DriverInfo::Multi {
            member_map,
            members,
        } => {
            assert_eq!(member_map[2], MemoryType::Draw);
            assert_eq!(members.len(), 2);
            assert_eq!(members[0].name_template, "%s-m.h5");
            assert_eq!(members[1].name_template, "%s-r.h5");
            assert_eq!(members[1].start_address, 1024);
        }
        other => panic!("expected Multi driver info, got {other:?}"),
    }
}

#[test]
fn driver_info_rejects_zero_family_size_and_bad_multi_map() {
    let mut fam = build_v1_superblock_with_driver_info(100);
    append_driver_info_block(&mut fam, DRIVER_NAME_FAMILY, &0u64.to_le_bytes());
    let storage = BytesStorage::new(fam);
    let sb = Superblock::parse_from_storage(&storage).unwrap();
    assert!(matches!(
        sb.parse_driver_info(&storage),
        Err(Error::InvalidData(_))
    ));

    let mut multi = build_v1_superblock_with_driver_info(100);
    append_driver_info_block(&mut multi, DRIVER_NAME_MULTI, &[9, 1, 1, 1, 1, 1, 0, 0]);
    let storage = BytesStorage::new(multi);
    let sb = Superblock::parse_from_storage(&storage).unwrap();
    assert!(matches!(
        sb.parse_driver_info(&storage),
        Err(Error::InvalidData(_))
    ));
}

#[test]
fn family_storage_spans_members_and_enforces_path_containment() {
    let m0: DynStorage = Arc::new(BytesStorage::new(vec![10, 11, 12, 13]));
    let m1: DynStorage = Arc::new(BytesStorage::new(vec![20, 21])); // sparse tail bytes 2..4
    let m2: DynStorage = Arc::new(BytesStorage::new(vec![30, 31, 32]));
    let fam = FamilyStorage::from_members(vec![m0, m1, m2], 4).unwrap();
    assert_eq!(fam.len(), 11);
    assert_eq!(fam.member_count(), 3);
    assert_eq!(
        fam.read_range(2, 9).unwrap().as_ref(),
        &[12, 13, 20, 21, 0, 0, 30, 31, 32]
    );
    assert!(matches!(
        fam.read_range(10, 2),
        Err(Error::UnexpectedEof { .. })
    ));

    let dir = tempfile::tempdir().unwrap();
    assert!(FamilyStorage::open_with_member_size(dir.path(), "../bad_%02d.h5", 4).is_err());
    assert!(FamilyStorage::open_with_member_size(dir.path(), "/etc/passwd_%02d", 4).is_err());
    assert!(FamilyStorage::open_with_member_size(dir.path(), "bad_%s.h5", 4).is_err());
    assert!(FamilyStorage::open_with_member_size(dir.path(), "bad_%d_%d.h5", 4).is_err());
    assert!(FamilyStorage::open_with_member_size(dir.path(), "no_spec.h5", 4).is_err());
    assert!(FamilyStorage::open_with_member_size(dir.path(), "bad_%02d.h5", 0).is_err());
}

#[test]
fn multi_storage_routes_ranges_and_rejects_cross_member_and_duplicates() {
    let meta: DynStorage = Arc::new(BytesStorage::new(b"METADATA_REGION!".to_vec()));
    let raw: DynStorage = Arc::new(BytesStorage::new(b"RAW_DATA_BYTES!!".to_vec()));
    let multi = MultiStorage::from_parts(vec![
        MultiStorageMember {
            memory_type: MemoryType::Super,
            start_address: 0,
            eoa: 16,
            storage: meta.clone(),
        },
        MultiStorageMember {
            memory_type: MemoryType::Draw,
            start_address: 1000,
            eoa: 1016,
            storage: raw.clone(),
        },
    ])
    .unwrap();
    assert_eq!(multi.len(), 1016);
    assert_eq!(multi.read_range(4, 4).unwrap().as_ref(), b"DATA");
    assert_eq!(multi.read_range(1004, 4).unwrap().as_ref(), b"DATA");
    assert!(multi.read_range(10, 1000).is_err());
    assert!(multi.read_range(100, 4).is_err());

    let dup = MultiStorage::from_parts(vec![
        MultiStorageMember {
            memory_type: MemoryType::Super,
            start_address: 0,
            eoa: 16,
            storage: meta,
        },
        MultiStorageMember {
            memory_type: MemoryType::BTree,
            start_address: 0,
            eoa: 16,
            storage: raw,
        },
    ]);
    assert!(matches!(dup, Err(Error::InvalidData(_))));

    // Crafted template escaping base directory must be rejected.
    let dir = tempfile::tempdir().unwrap();
    let mut split = build_v1_superblock_with_driver_info(100);
    let mut payload = vec![1, 1, 3, 1, 1, 1, 0, 0];
    payload.extend_from_slice(&0u64.to_le_bytes());
    payload.extend_from_slice(&256u64.to_le_bytes());
    payload.extend_from_slice(&1024u64.to_le_bytes());
    payload.extend_from_slice(&2048u64.to_le_bytes());
    payload.extend_from_slice(b"%s-m.h5\0");
    payload.extend_from_slice(b"../escape.h5\0\0\0\0");
    append_driver_info_block(&mut split, DRIVER_NAME_MULTI, &payload);
    std::fs::write(dir.path().join("evil-m.h5"), &split).unwrap();
    assert!(SplitStorage::open(dir.path(), "evil-m.h5").is_err());
}

fn build_synthetic_onion_pair() -> (Vec<u8>, Vec<u8>) {
    let page_size: u32 = 16;
    let origin = (0u8..24).collect::<Vec<u8>>(); // 1.5 pages

    let mut onion = vec![0u8; 40]; // placeholder OHDH header

    // Amended page 0 for rev 1 (replaces bytes 0..16).
    let rev1_p0_addr = onion.len() as u64;
    let rev1_p0: Vec<u8> = (100u8..116).collect();
    onion.extend_from_slice(&rev1_p0);

    // Amended page 0 and new page 2 for rev 2 (expands EOF to 40).
    let rev2_p0_addr = onion.len() as u64;
    let rev2_p0: Vec<u8> = (200u8..216).collect();
    onion.extend_from_slice(&rev2_p0);
    let rev2_p2_addr = onion.len() as u64;
    let rev2_p2: Vec<u8> = (220u8..236).collect();
    onion.extend_from_slice(&rev2_p2);

    let write_record = |buf: &mut Vec<u8>,
                        rev: u64,
                        parent: u64,
                        logical_eof: u64,
                        entries: &[(u64, u64)],
                        comment: &str|
     -> (u64, u64, u32) {
        let addr = buf.len() as u64;
        let mut rec = Vec::new();
        rec.extend_from_slice(b"ORRS");
        rec.push(1);
        rec.extend_from_slice(&[0u8; 3]);
        rec.extend_from_slice(&rev.to_le_bytes());
        rec.extend_from_slice(&parent.to_le_bytes());
        let mut ts = [0u8; 16];
        ts[..15].copy_from_slice(b"20261220T000000");
        rec.extend_from_slice(&ts);
        rec.extend_from_slice(&logical_eof.to_le_bytes());
        rec.extend_from_slice(&page_size.to_le_bytes());
        rec.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        rec.extend_from_slice(&(comment.len() as u32).to_le_bytes());
        for &(logical_addr, phys_addr) in entries {
            let mut e = [0u8; 16];
            e[..8].copy_from_slice(&logical_addr.to_le_bytes());
            e[8..16].copy_from_slice(&phys_addr.to_le_bytes());
            let e_sum = fletcher32(&e);
            rec.extend_from_slice(&e);
            rec.extend_from_slice(&e_sum.to_le_bytes());
        }
        rec.extend_from_slice(comment.as_bytes());
        let sum = fletcher32(&rec);
        rec.extend_from_slice(&sum.to_le_bytes());
        let size = rec.len() as u64;
        buf.extend_from_slice(&rec);
        (addr, size, sum)
    };

    // On-store ORRS revision_num is 0-based (matching H5FDonion.c):
    // stored 0 -> user rev 1, stored 1 -> user rev 2.
    let loc1 = write_record(&mut onion, 0, 0, 24, &[(0, rev1_p0_addr)], "update p0");
    let loc2 = write_record(
        &mut onion,
        1,
        0,
        40,
        &[(0, rev2_p0_addr), (32, rev2_p2_addr)],
        "expand",
    );

    let history_addr = onion.len() as u64;
    let mut hist = Vec::new();
    hist.extend_from_slice(b"OWHS");
    hist.extend_from_slice(&1u32.to_le_bytes());
    hist.extend_from_slice(&2u64.to_le_bytes());
    for (addr, size, _rec_sum) in [loc1, loc2] {
        let mut ptr_bytes = [0u8; 16];
        ptr_bytes[..8].copy_from_slice(&addr.to_le_bytes());
        ptr_bytes[8..16].copy_from_slice(&size.to_le_bytes());
        let ptr_sum = fletcher32(&ptr_bytes);
        hist.extend_from_slice(&ptr_bytes);
        hist.extend_from_slice(&ptr_sum.to_le_bytes());
    }
    let hist_sum = fletcher32(&hist);
    hist.extend_from_slice(&hist_sum.to_le_bytes());
    let history_size = hist.len() as u64;
    onion.extend_from_slice(&hist);

    let mut hdr = Vec::with_capacity(40);
    hdr.extend_from_slice(b"OHDH");
    hdr.push(1);
    hdr.extend_from_slice(&[0u8; 3]); // flags
    hdr.extend_from_slice(&page_size.to_le_bytes());
    hdr.extend_from_slice(&(origin.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&history_addr.to_le_bytes());
    hdr.extend_from_slice(&history_size.to_le_bytes());
    let hdr_sum = fletcher32(&hdr);
    hdr.extend_from_slice(&hdr_sum.to_le_bytes());
    onion[..40].copy_from_slice(&hdr);

    (origin, onion)
}

#[test]
fn onion_storage_reads_all_revisions_diffs_and_rejects_corruption() {
    let (origin, onion) = build_synthetic_onion_pair();
    let origin_s: DynStorage = Arc::new(BytesStorage::new(origin.clone()));
    let onion_s: DynStorage = Arc::new(BytesStorage::new(onion.clone()));

    let r0 =
        OnionStorage::from_storages(origin_s.clone(), onion_s.clone(), OnionRevision::Number(0))
            .unwrap();
    assert_eq!(r0.len(), 24);
    assert_eq!(r0.read_range(0, 24).unwrap().as_ref(), origin.as_slice());

    let r1 =
        OnionStorage::from_storages(origin_s.clone(), onion_s.clone(), OnionRevision::Number(1))
            .unwrap();
    let mut expected_r1 = (100u8..116).collect::<Vec<u8>>();
    expected_r1.extend_from_slice(&origin[16..24]);
    assert_eq!(
        r1.read_range(0, 24).unwrap().as_ref(),
        expected_r1.as_slice()
    );

    let latest =
        OnionStorage::from_storages(origin_s.clone(), onion_s.clone(), OnionRevision::Latest)
            .unwrap();
    assert_eq!(latest.selected_revision().revision_num, 2);
    assert_eq!(latest.len(), 40);
    let mut expected_r2 = (200u8..216).collect::<Vec<u8>>();
    expected_r2.extend_from_slice(&origin[16..24]);
    expected_r2.extend_from_slice(&[0u8; 8]); // zero gap between origin_eof=24 and page 2 (32)
    expected_r2.extend_from_slice(&(220u8..228).collect::<Vec<u8>>());
    assert_eq!(
        latest.read_range(0, 40).unwrap().as_ref(),
        expected_r2.as_slice()
    );

    let revs = latest.list_revisions().unwrap();
    assert_eq!(revs.len(), 2);
    assert_eq!(revs[0].revision_num, 1);
    assert_eq!(revs[0].comment, "update p0");
    assert_eq!(revs[1].revision_num, 2);
    assert_eq!(revs[1].comment, "expand");

    let diff = latest.diff_revisions(1, 2).unwrap();
    assert_eq!(diff.eof_delta, 16);
    assert_eq!(diff.added_pages, vec![2]);
    assert_eq!(diff.modified_pages, vec![0]);
    assert!(diff.removed_pages.is_empty());

    assert!(
        OnionStorage::from_storages(origin_s.clone(), onion_s, OnionRevision::Number(99)).is_err()
    );

    // Flip a byte in the Onion header -> ChecksumMismatch.
    let mut bad_onion = onion;
    bad_onion[10] ^= 0x01;
    let err = match OnionStorage::from_storages(
        origin_s,
        Arc::new(BytesStorage::new(bad_onion)),
        OnionRevision::Latest,
    ) {
        Ok(_) => panic!("corrupted onion header must fail"),
        Err(err) => err,
    };
    assert!(matches!(err, Error::ChecksumMismatch { .. }), "{err}");
}

#[test]
fn subfiling_storage_stripes_reads_and_enforces_validation() {
    let dir = tempfile::tempdir().unwrap();
    let logical: Vec<u8> = (0u8..29).collect();
    let stripe_size = 5usize;
    let n_subfiles = 3usize;
    let mut parts = vec![Vec::new(); n_subfiles];
    for (idx, &byte) in logical.iter().enumerate() {
        let sf = (idx / stripe_size) % n_subfiles;
        parts[sf].push(byte);
    }

    let mut cfg = format!(
        "stripe_size={stripe_size}\naggregator_count={n_subfiles}\nsubfile_count={n_subfiles}\nhdf5_file=demo.h5\nsubfile_dir=.\n"
    );
    for (i, data) in parts.iter().enumerate() {
        let name = format!("demo.h5.subfile_12345_{}_of_{n_subfiles}", i + 1);
        std::fs::write(dir.path().join(&name), data).unwrap();
        cfg.push_str(&name);
        cfg.push('\n');
    }
    let cfg_path = dir.path().join("demo.h5.subfile_12345.config");
    std::fs::write(&cfg_path, &cfg).unwrap();

    let storage = SubfilingStorage::open(&cfg_path).unwrap();
    assert_eq!(storage.len(), logical.len() as u64);
    assert_eq!(
        storage.read_range(0, logical.len()).unwrap().as_ref(),
        logical.as_slice()
    );
    // Cross-stripe slice across subfiles 0 -> 1 -> 2 -> 0.
    assert_eq!(storage.read_range(3, 14).unwrap().as_ref(), &logical[3..17]);

    // Sparse missing trailing subfile zero-fills cleanly.
    let sparse = SubfilingStorage::from_subfiles(
        4,
        vec![
            Some(Arc::new(BytesStorage::new(vec![1, 2, 3, 4, 9, 10]))),
            None,
        ],
    )
    .unwrap();
    assert_eq!(sparse.len(), 10);
    assert_eq!(
        sparse.read_range(0, 10).unwrap().as_ref(),
        &[1, 2, 3, 4, 0, 0, 0, 0, 9, 10]
    );

    // Invalid configs must be rejected.
    assert!(SubfilingConfig::parse("stripe_size=0\nsubfile_count=1\na.subfile\n").is_err());
    assert!(SubfilingConfig::parse("stripe_size=4\nsubfile_count=1\n../escape.subfile\n").is_err());
    assert!(SubfilingConfig::parse("stripe_size=4\nsubfile_count=1\n/etc/passwd\n").is_err());
    assert!(
        SubfilingConfig::parse("stripe_size=18446744073709551615\nsubfile_count=2\na\nb\n")
            .is_err()
    );
    assert!(SubfilingConfig::parse("stripe_size=4\nsubfile_count=2\nonly_one\n").is_err());

    // Absolute subfile_dir escaping config directory must fail.
    let outside = tempfile::tempdir().unwrap();
    let escape_cfg = dir.path().join("escape.config");
    std::fs::write(
        &escape_cfg,
        format!(
            "stripe_size=4\nsubfile_count=1\nsubfile_dir={}\nfoo.subfile\n",
            outside.path().display()
        ),
    )
    .unwrap();
    assert!(SubfilingStorage::open(&escape_cfg).is_err());

    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        let sym_sub = dir.path().join("link.subfile");
        let target = outside.path().join("target.subfile");
        std::fs::write(&target, b"1234").unwrap();
        symlink(&target, &sym_sub).unwrap();
        let sym_cfg = dir.path().join("sym.config");
        std::fs::write(
            &sym_cfg,
            "stripe_size=4\nsubfile_count=1\nsubfile_dir=.\nlink.subfile\n",
        )
        .unwrap();
        assert!(SubfilingStorage::open(&sym_cfg).is_err());
    }
}

#[test]
fn legacy_fletcher32_option_wires_through_filter_registry_and_scaleoffset_reports_upstream() {
    let payload = b"HDF5_LEGACY_FLETCHER_TEST_BYTES!";
    let standard = fletcher32(payload);
    let legacy = fletcher32_filter::legacy_swap_checksum(standard);
    let mut chunk = payload.to_vec();
    chunk.extend_from_slice(&legacy.to_le_bytes());

    let filter = FilterDescription {
        id: hdf5_reader::filters::FILTER_FLETCHER32,
        name: None,
        client_data: Vec::new(),
    };
    let strict = FilterRegistry::new();
    let fallback = FilterRegistry::new().with_legacy_fletcher32_fallback(true);
    assert!(matches!(
        strict.apply(&filter, &chunk, 1),
        Err(Error::ChecksumMismatch { .. })
    ));
    assert_eq!(fallback.apply(&filter, &chunk, 1).unwrap(), payload);

    let mut corrupted = chunk;
    corrupted[0] ^= 0xFF;
    assert!(strict.apply(&filter, &corrupted, 1).is_err());
    assert!(fallback.apply(&filter, &corrupted, 1).is_err());

    assert!(!OpenOptions::default().legacy_fletcher32_fallback);
    assert!(
        OpenOptions::default()
            .with_legacy_fletcher32_fallback(true)
            .legacy_fletcher32_fallback
    );

    // Verify ScaleOffset float E-scale returns a plain UnsupportedFilter error without C source paths.
    let mut params = [0u32; 20];
    params[0] = 1; // SCALE_FLOAT_ESCALE
    params[1] = 12;
    params[2] = 4; // element_count
    params[3] = 1; // CLASS_FLOAT
    params[4] = 4; // f32
    let err = scaleoffset::decompress(&[0u8; 32], &params).unwrap_err();
    match err {
        Error::UnsupportedFilter(msg) => {
            assert!(msg.contains("scaleoffset float E-scale"), "{msg}");
            assert!(!msg.contains("H5Zscaleoffset.c"), "{msg}");
        }
        other => panic!("expected UnsupportedFilter, got {other}"),
    }
}

#[test]
fn real_libhdf5_vfd_fixtures_match_expected_values() {
    let Some(base) = std::env::var_os("HDF5_VFD_ORACLE_DIR") else {
        eprintln!("SKIPPED: HDF5_VFD_ORACLE_DIR not set");
        return;
    };
    let base = std::path::PathBuf::from(base);

    // 1. H5FD_FAMILY (member_size=4096, 2000 f64s spanning multiple members).
    let fam_file = FamilyStorage::open_hdf5(
        &base,
        "fam_%05d.h5",
        OpenOptions::default().with_max_object_header_bytes(1024 * 1024),
    )
    .unwrap();
    let fam_vals = fam_file
        .dataset("/data")
        .unwrap()
        .read_array::<f64>()
        .unwrap();
    assert_eq!(fam_vals.len(), 2000);
    for (i, &v) in fam_vals.iter().enumerate() {
        assert_eq!(v.to_bits(), ((i as f64) * 1.5 - 10.0).to_bits());
    }
    let fam_i32 = fam_file
        .dataset("/ints")
        .unwrap()
        .read_array::<i32>()
        .unwrap();
    assert_eq!(fam_i32.len(), 128);
    assert_eq!(fam_i32[[127]], 127 * 7 - 3);

    // 2. H5FD_SPLIT (contiguous + chunked/deflate datasets).
    let split_file =
        SplitStorage::open_hdf5(&base, "split_demo-m.h5", OpenOptions::default()).unwrap();
    let split_vals = split_file
        .dataset("/data")
        .unwrap()
        .read_array::<f64>()
        .unwrap();
    assert_eq!(split_vals.len(), 1024);
    for (i, &v) in split_vals.iter().enumerate() {
        assert_eq!(v.to_bits(), ((i as f64) * 0.25 + 3.0).to_bits());
    }
    let split_chunked = split_file
        .dataset("/chunked")
        .unwrap()
        .read_array::<i32>()
        .unwrap();
    assert_eq!(split_chunked.shape(), &[16, 16]);
    for r in 0..16 {
        for c in 0..16 {
            assert_eq!(split_chunked[[r, c]], (r * 100 + c) as i32);
        }
    }

    // 3. H5FD_MULTI (6 distinct member files).
    let multi_file =
        MultiStorage::open_hdf5(&base, "multi_demo-s.h5", OpenOptions::default()).unwrap();
    let multi_vals = multi_file
        .dataset("/grp/vals")
        .unwrap()
        .read_array::<f32>()
        .unwrap();
    assert_eq!(multi_vals.len(), 512);
    for (i, &v) in multi_vals.iter().enumerate() {
        assert_eq!(v.to_bits(), ((i as f32) * 0.5 - 4.0).to_bits());
    }

    // 4. H5FD_ONION (canonical origin = 0, committed revisions = 1, 2).
    let onion_path = base.join("onion_demo.h5");
    let onion_r0 = OnionStorage::open(&onion_path, OnionRevision::Number(0)).unwrap();
    let revs = onion_r0.list_revisions().unwrap();
    assert_eq!(revs.len(), 2, "revisions: {revs:?}");
    assert_eq!(revs[0].revision_num, 1);
    assert_eq!(revs[1].revision_num, 2);
    assert_eq!(revs[0].comment, "update temp and add mask");
    assert_eq!(revs[1].comment, "update mask");
    let diff_0_1 = onion_r0.diff_revisions(0, 1).unwrap();
    assert!(diff_0_1.eof_delta > 0);
    assert!(!diff_0_1.added_pages.is_empty() || !diff_0_1.modified_pages.is_empty());

    let f_r0 = OnionStorage::open_hdf5(
        &onion_path,
        OnionRevision::Number(0),
        OpenOptions::default(),
    )
    .unwrap();
    let t0 = f_r0.dataset("/temp").unwrap().read_array::<f64>().unwrap();
    assert_eq!(t0.len(), 1024);
    assert_eq!(t0[[0]].to_bits(), 0.0f64.to_bits());
    assert_eq!(t0[[1023]].to_bits(), 1023.0f64.to_bits());
    assert!(f_r0.dataset("/mask").is_err());

    let f_r1 = OnionStorage::open_hdf5(
        &onion_path,
        OnionRevision::Number(1),
        OpenOptions::default(),
    )
    .unwrap();
    let t1 = f_r1.dataset("/temp").unwrap().read_array::<f64>().unwrap();
    assert_eq!(t1[[0]].to_bits(), 100.0f64.to_bits());
    assert_eq!(t1[[1023]].to_bits(), 1123.0f64.to_bits());
    let m1 = f_r1.dataset("/mask").unwrap().read_array::<i32>().unwrap();
    assert_eq!(m1[[0]], 10);
    assert_eq!(m1[[63]], 73);

    let f_latest =
        OnionStorage::open_hdf5(&onion_path, OnionRevision::Latest, OpenOptions::default())
            .unwrap();
    let m2 = f_latest
        .dataset("/mask")
        .unwrap()
        .read_array::<i32>()
        .unwrap();
    assert_eq!(m2[[0]], 2000);
    assert_eq!(m2[[63]], 2063);

    // 5. Subfiling (.config + striped .subfile_* over real libhdf5 file).
    let sf_cfg = base.join("striped.h5.subfile_999.config");
    let sf_file = SubfilingStorage::open_hdf5(&sf_cfg, OpenOptions::default()).unwrap();
    let sf_contig = sf_file
        .dataset("/contig")
        .unwrap()
        .read_array::<f64>()
        .unwrap();
    assert_eq!(sf_contig.len(), 4096);
    for (i, &v) in sf_contig.iter().enumerate() {
        assert_eq!(v.to_bits(), ((i as f64) * 0.125 + 1.0).to_bits());
    }
    let sf_chunked = sf_file
        .dataset("/chunked")
        .unwrap()
        .read_array::<i32>()
        .unwrap();
    assert_eq!(sf_chunked.shape(), &[64, 64]);
    for r in 0..64 {
        for c in 0..64 {
            assert_eq!(sf_chunked[[r, c]], (r * 64 + c) as i32);
        }
    }

    // 6. Real libhdf5 Fletcher-32 chunked file + swapped legacy checksum.
    let f32_std_path = base.join("fletcher32_std.h5");
    let f32_std_file = Hdf5File::open(&f32_std_path).unwrap();
    let std_vals = f32_std_file
        .dataset("/data")
        .unwrap()
        .read_array::<i32>()
        .unwrap();
    assert_eq!(std_vals.len(), 128);
    assert_eq!(std_vals[[127]], 127 * 13 + 5);

    let f32_legacy_bytes = std::fs::read(base.join("fletcher32_legacy.h5")).unwrap();
    let strict_err = Hdf5File::from_bytes(&f32_legacy_bytes)
        .unwrap()
        .dataset("/data")
        .unwrap()
        .read_array::<i32>();
    assert!(
        strict_err.is_err(),
        "strict mode must reject legacy fletcher32"
    );
    let legacy_vals = Hdf5File::from_bytes_with_options(
        &f32_legacy_bytes,
        OpenOptions::default().with_legacy_fletcher32_fallback(true),
    )
    .unwrap()
    .dataset("/data")
    .unwrap()
    .read_array::<i32>()
    .unwrap();
    assert_eq!(legacy_vals, std_vals);

    let f32_corrupt_bytes = std::fs::read(base.join("fletcher32_corrupt.h5")).unwrap();
    assert!(Hdf5File::from_bytes(&f32_corrupt_bytes)
        .unwrap()
        .dataset("/data")
        .unwrap()
        .read_array::<i32>()
        .is_err());
    assert!(Hdf5File::from_bytes_with_options(
        &f32_corrupt_bytes,
        OpenOptions::default().with_legacy_fletcher32_fallback(true),
    )
    .unwrap()
    .dataset("/data")
    .unwrap()
    .read_array::<i32>()
    .is_err());
}
