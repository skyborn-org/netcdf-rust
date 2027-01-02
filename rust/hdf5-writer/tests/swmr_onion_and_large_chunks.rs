//! Integration tests for Issue #263:
//! 1. SWMR write lifecycle (`Hdf5SwmrWriter` + concurrent `Hdf5File::open_swmr` readers).
//! 2. Onion VFD append-only revision writer (`OnionWriter` -> `OnionStorage::open_hdf5`).
//! 3. HDF5 2.0 `>4 GiB` 64-bit chunk addressing across layout v4 indexes and `SecurityLimits`.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;

use hdf5_core::{
    max_value_for_width, min_chunk_size_len, ChunkIndexing, DataLayout, SecurityLimits,
    SB_CONSISTENCY_DIRTY_MASK, UNLIMITED,
};
use hdf5_reader::error::Error as ReaderError;
use hdf5_reader::io::Cursor as ReaderCursor;
use hdf5_reader::vfd::onion::{OnionRevision, OnionStorage};
use hdf5_reader::{Hdf5File, OpenOptions as ReaderOpenOptions};
use hdf5_writer::layout_v4::{
    encode_btree_v2_chunk_index, encode_chunked_layout_v4_v5, encode_extensible_array_index,
    encode_fixed_array_index, validate_chunk_size_for_width, ChunkIndexFormat, ExtArrayParams,
    IndexedChunk,
};
use hdf5_writer::{
    AttributeBuilder, ChunkIndexFormat as WriterChunkFmt, DatasetBuilder, Datatype,
    FilterDescription, Hdf5Builder, Hdf5SwmrWriter, Hdf5Writer, OnionWriter, OnionWriterOptions,
    StreamingDatasetDef, StreamingHdf5Writer, WriteOptions, FILTER_DEFLATE,
};

fn decode_i32_le(bytes: &[u8]) -> Vec<i32> {
    bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn encode_i32_le(vals: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn fnv1a_256_fingerprint(bytes: &[u8]) -> [u8; 32] {
    // Deterministic multi-lane digest for verifying origin file byte-for-byte immutability
    // without adding any external hashing dependency.
    let mut state = [
        0xcbf2_9ce4_8422_2325u64,
        0x8422_2325_cbf2_9ce4u64,
        0x9e37_79b9_7f4a_7c15u64,
        0xbf58_476d_1ce4_e5b9u64,
    ];
    for (idx, &b) in bytes.iter().enumerate() {
        let lane = idx & 3;
        state[lane] ^= u64::from(b);
        state[lane] = state[lane].wrapping_mul(0x0000_0100_0000_01b3);
        state[(lane + 1) & 3] ^= state[lane].rotate_left(13);
    }
    let mut out = [0u8; 32];
    for (i, word) in state.iter().enumerate() {
        out[i * 8..(i + 1) * 8].copy_from_slice(&word.to_le_bytes());
    }
    out
}

fn build_unlimited_plan(initial: &[i32], chunk_len: u64) -> hdf5_writer::Hdf5WritePlan {
    Hdf5Builder::new()
        .dataset(
            DatasetBuilder::typed_data("series", vec![initial.len() as u64], initial)
                .unwrap()
                .max_shape(vec![UNLIMITED])
                .chunked(vec![chunk_len]),
        )
        .into_plan()
        .unwrap()
}

#[test]
fn swmr_concurrent_writer_and_multi_reader_stress_v3_btree() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("swmr_series.h5");

    let initial: Vec<i32> = (0..16).collect();
    let mut writer = Hdf5SwmrWriter::create_from_plan(
        &path,
        build_unlimited_plan(&initial, 8),
        WriteOptions::default(),
    )
    .unwrap();
    assert_eq!(writer.appender().superblock_version(), 3);
    assert_eq!(writer.consistency_flags(), 0);

    writer.enter_swmr_write().unwrap();
    assert!(writer.is_swmr_active());
    assert_eq!(writer.consistency_flags(), SB_CONSISTENCY_DIRTY_MASK);

    // Check active superblock flags on disk via Hdf5File::open_swmr.
    let probe = Hdf5File::open_swmr(&path).unwrap();
    assert!(probe.is_swmr());
    let status = probe.consistency_status();
    assert!(status.marked_open_for_write);
    assert!(status.swmr_writing);
    drop(probe);

    let done = Arc::new(AtomicBool::new(false));
    let total_reads = Arc::new(AtomicUsize::new(0));
    let mut handles = Vec::new();
    for _ in 0..4 {
        let rpath = path.clone();
        let rdone = Arc::clone(&done);
        let rcount = Arc::clone(&total_reads);
        handles.push(thread::spawn(move || {
            let mut h5 = Hdf5File::open_swmr(&rpath).unwrap();
            let mut last_len = 0usize;
            while !rdone.load(Ordering::Acquire) {
                h5.refresh().unwrap();
                let ds = h5.dataset("series").unwrap();
                let manifest = ds.chunk_manifest().unwrap();
                // Stage 2 persists sb.eof_address BEFORE Stage 3 publishes OHDR, so the live
                // superblock on disk is guaranteed >= every published chunk end.
                let mut sb_buf = [0u8; 48];
                std::io::Read::read_exact(&mut std::fs::File::open(&rpath).unwrap(), &mut sb_buf)
                    .unwrap();
                let live_sb =
                    hdf5_reader::superblock::Superblock::parse(&mut ReaderCursor::new(&sb_buf))
                        .unwrap();
                for ch in &manifest.chunks {
                    assert!(
                        ch.offset + ch.length <= live_sb.eof_address,
                        "SWMR published chunk {}..{} exceeds live sb.eof_address {}",
                        ch.offset,
                        ch.offset + ch.length,
                        live_sb.eof_address
                    );
                }
                let raw = ds.read_raw_bytes().unwrap();
                let vals = decode_i32_le(&raw);
                assert!(
                    vals.len() >= last_len,
                    "SWMR extent regressed from {last_len} to {}",
                    vals.len()
                );
                assert!(vals.len() >= 16);
                for (i, &v) in vals.iter().enumerate() {
                    assert_eq!(v, i as i32, "torn/corrupt SWMR value at index {i}");
                }
                last_len = vals.len();
                rcount.fetch_add(1, Ordering::Relaxed);
            }
            h5.refresh().unwrap();
            let final_vals =
                decode_i32_le(&h5.dataset("series").unwrap().read_raw_bytes().unwrap());
            final_vals.len()
        }));
    }

    let batches = 32usize;
    let batch_len = 8usize;
    for b in 0..batches {
        let start = 16 + b * batch_len;
        let payload: Vec<i32> = (start..start + batch_len).map(|i| i as i32).collect();
        writer
            .write_slab(
                "series",
                &[start as u64],
                &[batch_len as u64],
                &encode_i32_le(&payload),
            )
            .unwrap();
        writer.flush().unwrap();
    }

    let expected_total = 16 + batches * batch_len;
    done.store(true, Ordering::Release);
    for h in handles {
        let observed = h.join().unwrap();
        assert_eq!(observed, expected_total);
    }
    assert!(total_reads.load(Ordering::Relaxed) > 0);

    let _file = writer.close().unwrap();
    let final_h5 = Hdf5File::open(&path).unwrap();
    let final_status = final_h5.consistency_status();
    assert!(!final_status.marked_open_for_write);
    assert!(!final_status.swmr_writing);
    let final_vals = decode_i32_le(
        &final_h5
            .dataset("series")
            .unwrap()
            .read_raw_bytes()
            .unwrap(),
    );
    let expected: Vec<i32> = (0..expected_total as i32).collect();
    assert_eq!(final_vals, expected);
}

#[test]
fn swmr_fixed_array_cow_concurrent_updates_and_v2_rejection() {
    let dir = tempfile::tempdir().unwrap();
    let v2_path = dir.path().join("v2_plain.h5");
    let v2_bytes = Hdf5Writer::new(std::io::Cursor::new(Vec::new()), WriteOptions::default())
        .finish(build_unlimited_plan(&[1, 2, 3, 4], 4))
        .unwrap()
        .into_inner();
    std::fs::write(&v2_path, &v2_bytes).unwrap();
    assert!(Hdf5SwmrWriter::open(&v2_path).is_err());

    let fa_path = dir.path().join("swmr_fa.h5");
    let initial: Vec<i32> = vec![0; 16];
    let plan = Hdf5Builder::new()
        .dataset(
            DatasetBuilder::typed_data("grid", vec![16], &initial)
                .unwrap()
                .chunked(vec![4]),
        )
        .into_plan()
        .unwrap();
    let mut writer = Hdf5SwmrWriter::create_from_plan(
        &fa_path,
        plan,
        WriteOptions::default().with_chunk_index_format(WriterChunkFmt::V4FixedArray),
    )
    .unwrap();
    writer.enter_swmr_write().unwrap();
    let initial_chunk_offset = Hdf5File::open_swmr(&fa_path)
        .unwrap()
        .chunk_manifest("grid")
        .unwrap()
        .chunks[0]
        .offset;

    // Update chunk 0..4 repeatedly; every committed snapshot must be uniform (all equal to `step`).
    let done = Arc::new(AtomicBool::new(false));
    let rpath = fa_path.clone();
    let rdone = Arc::clone(&done);
    let reader_thread = thread::spawn(move || {
        let mut h5 = Hdf5File::open_swmr(&rpath).unwrap();
        while !rdone.load(Ordering::Acquire) {
            h5.refresh().unwrap();
            let vals = decode_i32_le(&h5.dataset("grid").unwrap().read_raw_bytes().unwrap());
            assert_eq!(vals.len(), 16);
            let first = vals[0];
            assert!(
                vals[..4].iter().all(|&v| v == first),
                "torn FixedArray chunk observed: {:?}",
                &vals[..4]
            );
        }
    });

    for step in 1..=16_i32 {
        let chunk = vec![step; 4];
        writer
            .write_slab("grid", &[0], &[4], &encode_i32_le(&chunk))
            .unwrap();
        writer.flush().unwrap();
    }
    done.store(true, Ordering::Release);
    reader_thread.join().unwrap();
    let _ = writer.close().unwrap();

    let h5 = Hdf5File::open(&fa_path).unwrap();
    assert_eq!(h5.consistency_status().raw, 0);
    let updated_chunk_offset = h5.chunk_manifest("grid").unwrap().chunks[0].offset;
    assert_ne!(
        updated_chunk_offset, initial_chunk_offset,
        "SWMR FixedArray update must copy-on-write to a new chunk address"
    );
    let vals = decode_i32_le(&h5.dataset("grid").unwrap().read_raw_bytes().unwrap());
    assert_eq!(&vals[..4], &[16, 16, 16, 16]);
    assert_eq!(&vals[4..], &[0; 12]);
}

#[test]
fn swmr_unclean_drop_leaves_dirty_flags() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("swmr_unclean.h5");
    let mut writer = Hdf5SwmrWriter::create_from_plan(
        &path,
        build_unlimited_plan(&[1, 2, 3, 4], 4),
        WriteOptions::default(),
    )
    .unwrap();
    writer.enter_swmr_write().unwrap();
    drop(writer);

    let h5 = Hdf5File::open_swmr(&path).unwrap();
    let st = h5.consistency_status();
    assert!(st.marked_open_for_write);
    assert!(st.swmr_writing);
}

#[test]
fn onion_revision_writer_round_trip_and_origin_immutability() {
    for page_aligned in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let origin_path = dir.path().join("base.h5");
        let plan = Hdf5Builder::new()
            .attribute(AttributeBuilder::fixed_string("tag", "rev0"))
            .dataset(
                DatasetBuilder::typed_data("temps", vec![4], &[10_i32, 11, 12, 13])
                    .unwrap()
                    .max_shape(vec![UNLIMITED])
                    .chunked(vec![4]),
            )
            .into_plan()
            .unwrap();
        let origin_bytes =
            Hdf5Writer::new(std::io::Cursor::new(Vec::new()), WriteOptions::default())
                .finish(plan)
                .unwrap()
                .into_inner();
        std::fs::write(&origin_path, &origin_bytes).unwrap();
        let origin_digest = fnv1a_256_fingerprint(&origin_bytes);

        let opts = OnionWriterOptions::default()
            .with_page_size(512)
            .with_page_aligned(page_aligned);
        let mut onion = OnionWriter::create(&origin_path, opts).unwrap();
        assert_eq!(onion.current_revision(), 0);
        assert_eq!(onion.origin_eof(), origin_bytes.len() as u64);

        // Revision 1: append 4 elements + update root attribute.
        onion
            .with_appender(|app| {
                app.write_slab("temps", &[4], &[4], &encode_i32_le(&[14, 15, 16, 17]))?;
                app.set_attribute("/", &AttributeBuilder::fixed_string("tag", "rev1"))
            })
            .unwrap();
        let r1 = onion
            .commit_with_timestamp("20261221T010203Z", "append four")
            .unwrap();
        assert_eq!(r1, 1);

        // Uncommitted edit followed by discard() must not leak into Revision 2.
        onion
            .with_appender(|app| {
                app.write_slab("temps", &[0], &[4], &encode_i32_le(&[-1, -2, -3, -4]))
            })
            .unwrap();
        onion.discard();

        // Failing closure inside with_appender must roll back cleanly.
        let err = onion.with_appender(|app| {
            app.write_slab("temps", &[0], &[4], &encode_i32_le(&[99, 99, 99, 99]))?;
            Err::<(), _>(hdf5_writer::Error::InvalidDefinition(
                "simulated failure".into(),
            ))
        });
        assert!(err.is_err());

        // Revision 2: append 4 more elements, then verify a failing *dirty*
        // second with_appender preserves the first uncommitted edit and cursor.
        onion
            .with_appender(|app| {
                app.write_slab("temps", &[8], &[4], &encode_i32_le(&[18, 19, 20, 21]))?;
                app.set_attribute("/", &AttributeBuilder::fixed_string("tag", "rev2"))
            })
            .unwrap();
        let eof_before_fail = onion.logical_eof();
        let err_dirty = onion.with_appender(|app| {
            app.write_slab("temps", &[0], &[4], &encode_i32_le(&[77, 77, 77, 77]))?;
            Err::<(), _>(hdf5_writer::Error::InvalidDefinition(
                "simulated dirty failure".into(),
            ))
        });
        assert!(err_dirty.is_err());
        assert_eq!(onion.logical_eof(), eof_before_fail);
        let r2 = onion
            .commit_with_timestamp("20261221T020304Z", "append eight")
            .unwrap();
        assert_eq!(r2, 2);
        drop(onion.finish().unwrap());

        // Reopen existing .onion file and append Revision 3.
        let mut reopened = OnionWriter::open(&origin_path).unwrap();
        assert_eq!(reopened.current_revision(), 2);
        reopened
            .with_appender(|app| {
                app.write_slab("temps", &[12], &[4], &encode_i32_le(&[22, 23, 24, 25]))?;
                app.set_attribute("/", &AttributeBuilder::fixed_string("tag", "rev3"))
            })
            .unwrap();
        let r3 = reopened.commit("append twelve").unwrap();
        assert_eq!(r3, 3);
        drop(reopened.finish().unwrap());

        // Verify base file stayed byte-for-byte immutable.
        let after_bytes = std::fs::read(&origin_path).unwrap();
        assert_eq!(after_bytes.len(), origin_bytes.len());
        assert_eq!(fnv1a_256_fingerprint(&after_bytes), origin_digest);

        // Verify point-in-time reads via hdf5-reader's existing Onion VFD reader.
        let expected_snaps: [(OnionRevision, Vec<i32>, &str); 5] = [
            (OnionRevision::Number(0), (10..14).collect(), "rev0"),
            (OnionRevision::Number(1), (10..18).collect(), "rev1"),
            (OnionRevision::Number(2), (10..22).collect(), "rev2"),
            (OnionRevision::Number(3), (10..26).collect(), "rev3"),
            (OnionRevision::Latest, (10..26).collect(), "rev3"),
        ];
        for (rev, exp_vals, exp_tag) in expected_snaps {
            let h5 =
                OnionStorage::open_hdf5(&origin_path, rev, ReaderOpenOptions::default()).unwrap();
            let got = decode_i32_le(&h5.dataset("temps").unwrap().read_raw_bytes().unwrap());
            assert_eq!(
                got, exp_vals,
                "mismatch for {rev:?} (page_aligned={page_aligned})"
            );
            let tag = h5
                .root_group()
                .unwrap()
                .attribute("tag")
                .unwrap()
                .read_string()
                .unwrap();
            assert_eq!(tag, exp_tag);
        }

        // Verify revision list and diff metadata.
        let store = OnionStorage::open(&origin_path, OnionRevision::Latest).unwrap();
        let revs = store.list_revisions().unwrap();
        assert_eq!(revs.len(), 3);
        assert_eq!(revs[0].revision_num, 1);
        assert_eq!(revs[0].parent_revision_num, 0);
        assert_eq!(revs[0].comment, "append four");
        assert_eq!(revs[0].time_of_creation, "20261221T010203Z");
        assert_eq!(revs[1].revision_num, 2);
        assert_eq!(revs[1].parent_revision_num, 1);
        assert_eq!(revs[2].revision_num, 3);
        assert_eq!(revs[2].parent_revision_num, 2);

        let diff01 = store.diff_revisions(0, 1).unwrap();
        assert!(!diff01.added_pages.is_empty());
        assert!(diff01.eof_delta > 0);
        let diff12 = store.diff_revisions(1, 2).unwrap();
        assert!(!diff12.modified_pages.is_empty() || !diff12.added_pages.is_empty());
    }
}

#[test]
fn large_64bit_chunk_headers_round_trip_without_allocating_4gib() {
    let over_4g = u64::from(u32::MAX) + 1;
    let over_8g = 8u64 * 1024 * 1024 * 1024 + 123;
    let ext_params = ExtArrayParams::default();

    // Shared width helpers.
    assert_eq!(min_chunk_size_len(0), 1);
    assert_eq!(min_chunk_size_len(255), 1);
    assert_eq!(min_chunk_size_len(256), 2);
    assert_eq!(min_chunk_size_len(u64::from(u32::MAX)), 4);
    assert_eq!(min_chunk_size_len(over_4g), 5);
    assert_eq!(min_chunk_size_len(u64::MAX), 8);
    assert_eq!(max_value_for_width(4).unwrap(), u64::from(u32::MAX));
    assert_eq!(max_value_for_width(8).unwrap(), u64::MAX);
    assert!(max_value_for_width(0).is_err());
    assert!(max_value_for_width(9).is_err());
    assert!(validate_chunk_size_for_width(over_4g, 4).is_err());
    assert!(validate_chunk_size_for_width(over_8g, 5).is_ok());

    // 1. SingleChunk v4 layout message round-trip.
    let single_msg = encode_chunked_layout_v4_v5(
        ChunkIndexFormat::V4SingleChunk,
        &[1024, 1024, 1024],
        0x2000,
        Some(over_8g),
        0,
        true,
        &ext_params,
    )
    .unwrap();
    let mut cur = ReaderCursor::new(&single_msg);
    let parsed = hdf5_reader::messages::layout::parse(&mut cur, 8, 8, single_msg.len()).unwrap();
    match parsed.layout {
        DataLayout::Chunked {
            chunk_indexing:
                Some(ChunkIndexing::SingleChunk {
                    filtered_size,
                    filters,
                }),
            ..
        } => {
            assert_eq!(filtered_size, over_8g);
            assert_eq!(filters, 0);
        }
        other => panic!("unexpected layout: {other:?}"),
    }

    // 2. FixedArray v4 round-trip.
    let chunks = [
        IndexedChunk {
            address: 0x10_0000,
            size: over_4g,
            filter_mask: 0,
            scaled_offsets: vec![0],
        },
        IndexedChunk {
            address: 0x20_0000_0000,
            size: over_8g,
            filter_mask: 1,
            scaled_offsets: vec![1],
        },
    ];
    let fa_bytes = encode_fixed_array_index(&chunks, &[2048], None, &[1024], true, 8, 0).unwrap();
    let fa_entries = hdf5_reader::fixed_array::collect_fixed_array_chunk_entries(
        &fa_bytes,
        0,
        8,
        8,
        &[2048],
        None,
        &[1024],
        None,
    )
    .unwrap();
    assert_eq!(fa_entries.len(), 2);
    assert_eq!(fa_entries[0].size, over_4g);
    assert_eq!(fa_entries[1].size, over_8g);
    assert_eq!(fa_entries[1].filter_mask, 1);

    // 3. ExtensibleArray v4 round-trip.
    let (_, ea_bytes) = encode_extensible_array_index(
        &chunks,
        &[2048],
        Some(&[UNLIMITED]),
        &[1024],
        true,
        8,
        &ext_params,
        0,
    )
    .unwrap();
    let ea_entries = hdf5_reader::extensible_array::collect_extensible_array_chunk_entries(
        &ea_bytes,
        0,
        8,
        8,
        &[2048],
        Some(&[UNLIMITED]),
        &[1024],
        None,
    )
    .unwrap();
    assert_eq!(ea_entries.len(), 2);
    assert_eq!(ea_entries[0].size, over_4g);
    assert_eq!(ea_entries[1].size, over_8g);

    // 4. BTreeV2 Type 11 round-trip.
    let b2_bytes = encode_btree_v2_chunk_index(&chunks, true, 8, 0).unwrap();
    let b2_entries =
        hdf5_reader::chunk_index::collect_v2_chunk_entries(&b2_bytes, 0, 8, 8, 1, &[1024], None)
            .unwrap();
    assert_eq!(b2_entries.len(), 2);
    assert_eq!(b2_entries[0].size, over_4g);
    assert_eq!(b2_entries[1].size, over_8g);

    // 5. SecurityLimits rejects >4 GiB chunks before any allocation, while permitting metadata inspection.
    assert!(encode_chunked_layout_v4_v5(
        ChunkIndexFormat::V4SingleChunk,
        &[1024, 1024, 1024],
        0x2000,
        Some(u64::MAX),
        0,
        true,
        &ext_params,
    )
    .is_ok());

    let strict = SecurityLimits::untrusted();
    assert!(strict.check_chunk_bytes(over_4g, "test").is_err());
    let custom_4g = SecurityLimits::default().with_max_chunk_bytes(u64::from(u32::MAX));
    assert!(custom_4g.check_chunk_bytes(over_4g, "test").is_err());
    let custom_16g = SecurityLimits::default().with_max_chunk_bytes(16u64 * 1024 * 1024 * 1024);
    assert!(custom_16g.check_chunk_bytes(over_8g, "test").is_ok());
}

#[test]
fn large_64bit_single_chunk_file_enforces_security_limits_before_alloc() {
    // Build a valid minimal v4 SingleChunk filtered HDF5 file claiming a tiny 16-byte payload
    // on disk, then patch its 8-byte `filtered_size` to `5 GiB` (recomputing OHDR checksum)
    // to verify `chunk_manifest` preserves 64-bit length and read paths return `ResourceLimit`.
    let plan = Hdf5Builder::new()
        .dataset(
            DatasetBuilder::typed_data("huge", vec![4], &[1_i32, 2, 3, 4])
                .unwrap()
                .chunked(vec![4])
                .filter(FilterDescription {
                    id: FILTER_DEFLATE,
                    name: None,
                    client_data: vec![1],
                }),
        )
        .into_plan()
        .unwrap();
    let mut bytes = Hdf5Writer::new(
        std::io::Cursor::new(Vec::new()),
        WriteOptions::default().with_chunk_index_format(WriterChunkFmt::V4SingleChunk),
    )
    .finish(plan)
    .unwrap()
    .into_inner();

    let h5_before = Hdf5File::from_bytes(&bytes).unwrap();
    let manifest_before = h5_before.chunk_manifest("huge").unwrap();
    let orig_len = manifest_before.chunks[0].length;
    let orig_len_bytes = orig_len.to_le_bytes();

    // Locate the SingleChunk layout message inside the dataset OHDR and patch `filtered_size` to 5 GiB.
    let five_gib: u64 = 5 * 1024 * 1024 * 1024;
    let sb = hdf5_reader::superblock::Superblock::parse(&mut ReaderCursor::new(&bytes)).unwrap();
    let root_off = sb.root_object_header_address().unwrap() as usize;
    let mut ds_ohdr_off = None;
    for pos in root_off..bytes.len().saturating_sub(4) {
        if pos != root_off && &bytes[pos..pos + 4] == b"OHDR" {
            ds_ohdr_off = Some(pos);
            break;
        }
    }
    let ohdr_off = ds_ohdr_off.unwrap();
    // Parse OHDR v2 chunk0 length from its header.
    let flags = bytes[ohdr_off + 5];
    let size_field_len = 1usize << (flags & 0x03);
    let mut hdr_cur = ohdr_off + 6;
    if (flags & 0x20) != 0 {
        hdr_cur += 16;
    }
    if (flags & 0x10) != 0 {
        hdr_cur += 4;
    }
    let mut chunk0_size = 0usize;
    for i in 0..size_field_len {
        chunk0_size |= usize::from(bytes[hdr_cur + i]) << (i * 8);
    }
    let body_end = hdr_cur + size_field_len + chunk0_size;
    let mut patched = false;
    for pos in (hdr_cur + size_field_len)..body_end.saturating_sub(12) {
        if bytes[pos..pos + 8] == orig_len_bytes && bytes[pos + 8..pos + 12] == 0u32.to_le_bytes() {
            bytes[pos..pos + 8].copy_from_slice(&five_gib.to_le_bytes());
            patched = true;
            break;
        }
    }
    assert!(patched, "failed to locate SingleChunk filtered_size field");
    let csum = hdf5_core::jenkins_lookup3(&bytes[ohdr_off..body_end]);
    bytes[body_end..body_end + 4].copy_from_slice(&csum.to_le_bytes());

    let h5 = Hdf5File::from_bytes_with_options(
        &bytes,
        ReaderOpenOptions::default()
            .with_max_chunk_bytes(8 * 1024 * 1024 * 1024)
            .with_security_limits(SecurityLimits::default().with_max_chunk_bytes(1024 * 1024)),
    )
    .unwrap();
    let manifest = h5.chunk_manifest("huge").unwrap();
    assert_eq!(manifest.chunks[0].length, five_gib);
    let err = h5
        .dataset("huge")
        .unwrap()
        .read_raw_chunk(&[0])
        .unwrap_err();
    assert!(
        matches!(err, ReaderError::ResourceLimit(_)),
        "expected ResourceLimit for 5 GiB chunk header, got {err:?}"
    );
}

#[test]
fn streaming_writer_rejects_v3_over_4gib_chunk_but_allows_v4_metadata() {
    let huge_def = StreamingDatasetDef::new(
        "too_big",
        Datatype::FixedPoint {
            size: 8,
            signed: true,
            byte_order: hdf5_writer::ByteOrder::LittleEndian,
        },
        vec![1024, 1024, 1024],
    )
    .chunked(vec![1024, 1024, 1024]); // 8 GiB chunk

    let err_v3 = match StreamingHdf5Writer::create(
        std::io::Cursor::new(Vec::new()),
        vec![huge_def.clone()],
        Vec::new(),
        Vec::new(),
        WriteOptions::default().with_chunk_index_format(WriterChunkFmt::V3BTree),
    ) {
        Ok(_) => panic!("expected V3BTree to reject >4 GiB chunk"),
        Err(err) => err,
    };
    assert!(err_v3.to_string().contains("4-byte"));

    // v4 BTreeV2 accepts the 8 GiB geometry definition without hitting the v3 u32 cap
    // and without allocating the 8 GiB chunk payload.
    let _writer_v4 = StreamingHdf5Writer::create(
        std::io::Cursor::new(Vec::new()),
        vec![huge_def],
        Vec::new(),
        Vec::new(),
        WriteOptions::default().with_chunk_index_format(WriterChunkFmt::V4BTreeV2),
    )
    .unwrap();
}

#[test]
fn onion_rejects_write_locked_header_and_oversized_metadata_limit() {
    let dir = tempfile::tempdir().unwrap();
    let origin_path = dir.path().join("origin.h5");
    let onion_path = dir.path().join("origin.h5.onion");
    let bytes = Hdf5Writer::new(std::io::Cursor::new(Vec::new()), WriteOptions::default())
        .finish(build_unlimited_plan(&[1, 2, 3, 4], 4))
        .unwrap()
        .into_inner();
    std::fs::write(&origin_path, &bytes).unwrap();

    let mut onion = OnionWriter::create(&origin_path, OnionWriterOptions::default()).unwrap();
    onion
        .with_appender(|app| app.write_slab("series", &[4], &[4], &encode_i32_le(&[5, 6, 7, 8])))
        .unwrap();
    let _ = onion.commit("rev1").unwrap();
    drop(onion.finish().unwrap());

    // Enforce metadata ceiling before allocating.
    let err_cap = OnionWriter::open_with_paths_and_limit(&origin_path, &onion_path, 16)
        .err()
        .unwrap();
    assert!(
        err_cap.to_string().contains("limit"),
        "expected metadata limit error, got {err_cap}"
    );

    // Assert ONION_FLAG_WRITE_LOCK and recompute Fletcher32 header checksum.
    let mut raw = std::fs::read(&onion_path).unwrap();
    raw[5] |= hdf5_core::ONION_FLAG_WRITE_LOCK as u8;
    let csum = hdf5_core::fletcher32(&raw[..36]);
    raw[36..40].copy_from_slice(&csum.to_le_bytes());
    std::fs::write(&onion_path, &raw).unwrap();

    let err_lock = OnionWriter::open_with_paths(&origin_path, &onion_path)
        .err()
        .unwrap();
    assert!(
        err_lock.to_string().contains("write lock"),
        "expected write-lock rejection, got {err_lock}"
    );
}

#[test]
fn swmr_rejects_in_place_v4_btree_v2_and_implicit_layouts() {
    for fmt in [WriterChunkFmt::V4BTreeV2, WriterChunkFmt::V4Implicit] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("swmr_reject.h5");
        let plan = Hdf5Builder::new()
            .dataset(
                DatasetBuilder::typed_data("arr", vec![8], &[0_i32; 8])
                    .unwrap()
                    .chunked(vec![4]),
            )
            .into_plan()
            .unwrap();
        let mut writer = Hdf5SwmrWriter::create_from_plan(
            &path,
            plan,
            WriteOptions::default().with_chunk_index_format(fmt),
        )
        .unwrap();
        writer.enter_swmr_write().unwrap();
        let err = writer
            .write_slab("arr", &[0], &[4], &encode_i32_le(&[1, 2, 3, 4]))
            .unwrap_err();
        assert!(
            err.to_string().contains("SWMR write mode"),
            "expected SWMR rejection for {fmt:?}, got {err}"
        );
        let _ = writer.close().unwrap();
    }
}
