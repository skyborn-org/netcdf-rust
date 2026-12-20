use std::sync::{Arc, Mutex};

use netcdf_reader::error::Result as NcResult;
use netcdf_reader::{
    BatchPolicy, BatchValue, ChunkCacheAutoPolicy, NcAttrMeta, NcAttrValue, NcAttribute, NcFile,
    NcManifestLayout, NcOpenOptions, NcSliceInfo, NcSliceInfoElem, NcStringCharset,
    NcStringPadding, NcType, ReadRequest, Storage, StorageBuffer,
};
use netcdf_writer::{nc_attr_to_hdf5_with_meta, NcFileBuilder, NcWriteFormat, NcWriteOptions};

struct SpyStorage {
    inner: netcdf_reader::BytesStorage,
    reads: Mutex<Vec<(u64, usize)>>,
}

impl SpyStorage {
    fn new(data: Vec<u8>) -> Arc<Self> {
        Arc::new(Self {
            inner: netcdf_reader::BytesStorage::new(data),
            reads: Mutex::new(Vec::new()),
        })
    }

    fn reset(&self) {
        self.reads.lock().unwrap().clear();
    }

    fn reads(&self) -> Vec<(u64, usize)> {
        self.reads.lock().unwrap().clone()
    }

    fn reads_overlapping(&self, start: u64, end: u64) -> usize {
        self.reads
            .lock()
            .unwrap()
            .iter()
            .filter(|&&(off, len)| {
                let r_end = off.saturating_add(len as u64);
                off < end && r_end > start
            })
            .count()
    }
}

impl Storage for SpyStorage {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_range(&self, offset: u64, len: usize) -> hdf5_reader::error::Result<StorageBuffer> {
        self.reads.lock().unwrap().push((offset, len));
        self.inner.read_range(offset, len)
    }

    fn read_range_into(&self, offset: u64, dst: &mut [u8]) -> hdf5_reader::error::Result<()> {
        self.reads.lock().unwrap().push((offset, dst.len()));
        self.inner.read_range_into(offset, dst)
    }
}

fn build_classic_record_file(num_vars: usize, num_recs: usize, width: usize) -> Vec<u8> {
    let mut b = NcFileBuilder::new();
    let time = b.add_unlimited_dimension("time").unwrap();
    let x = b.add_dimension("x", width as u64).unwrap();
    let fixed_dim = b.add_dimension("fx", 4).unwrap();
    let fvar = b.add_variable::<f32>("fixed", &[fixed_dim]).unwrap();
    b.write_variable(fvar, &[1.0_f32, 2.0, 3.0, 4.0]).unwrap();
    let scalar = b.add_variable::<f64>("scalar", &[]).unwrap();
    b.write_variable(scalar, &[42.5]).unwrap();

    let mut handles = Vec::new();
    for v in 0..num_vars {
        handles.push(
            b.add_variable::<f32>(&format!("v{v:02}"), &[time, x])
                .unwrap(),
        );
    }
    for (vi, vh) in handles.into_iter().enumerate() {
        let mut vals = Vec::with_capacity(num_recs * width);
        for t in 0..num_recs {
            for ix in 0..width {
                vals.push((vi * 1000 + t * 100 + ix) as f32);
            }
        }
        b.write_variable(vh, &vals).unwrap();
    }
    b.to_vec(NcWriteOptions {
        format: NcWriteFormat::Classic,
    })
    .unwrap()
    .1
}

fn build_nc4_chunked_file() -> Vec<u8> {
    let mut b = NcFileBuilder::new();
    let t = b.add_dimension("time", 8).unwrap();
    let y = b.add_dimension("y", 4).unwrap();
    let x = b.add_dimension("x", 4).unwrap();
    let mut ids = Vec::new();
    for v in ["a", "b", "c"] {
        let id = b.add_variable::<f32>(v, &[t, y, x]).unwrap();
        b.set_variable_chunking(id, &[2, 2, 2]).unwrap();
        b.set_variable_deflate(id, Some(4), true).unwrap();
        ids.push((v, id));
    }
    for (vi, (_, id)) in ids.into_iter().enumerate() {
        let vals: Vec<f32> = (0..128)
            .map(|i| {
                if i == 5 {
                    f32::NAN
                } else {
                    (vi * 1000 + i) as f32
                }
            })
            .collect();
        b.write_variable(id, &vals).unwrap();
    }
    let s = b.add_variable::<i32>("scalar", &[]).unwrap();
    b.write_variable(s, &[77]).unwrap();
    b.to_vec(NcWriteOptions {
        format: NcWriteFormat::Nc4,
    })
    .unwrap()
    .1
}

#[test]
fn classic_manifest_and_batched_record_reads_coalesce_with_zero_manifest_payload_io() -> NcResult<()>
{
    let raw = build_classic_record_file(20, 6, 4);
    let spy = SpyStorage::new(raw.clone());
    let file = NcFile::from_storage(spy.clone())?;

    spy.reset();
    let manifests = file.all_variable_manifests()?;
    assert!(manifests.len() >= 22);
    let fixed_m = file.variable_manifest("fixed")?;
    assert_eq!(fixed_m.layout, NcManifestLayout::ClassicContiguous);
    assert_eq!(fixed_m.chunks.len(), 1);
    let rec_m = file.variable_manifest("v00")?;
    assert_eq!(rec_m.layout, NcManifestLayout::ClassicRecord);
    assert_eq!(rec_m.chunks.len(), 6);

    // Zero payload reads during manifest extraction.
    let first_payload = fixed_m.chunks[0].offset;
    let last_end = raw.len() as u64;
    assert_eq!(spy.reads_overlapping(first_payload, last_end), 0);

    // Reading manifest byte ranges matches full variable bytes.
    let mut fixed_bytes = Vec::new();
    for c in &fixed_m.chunks {
        let s = c.offset as usize;
        fixed_bytes.extend_from_slice(&raw[s..s + c.length as usize]);
    }
    let expected_fixed = file.read_variable::<f32>("fixed")?;
    let decoded_fixed: Vec<f32> = fixed_bytes
        .chunks_exact(4)
        .map(|b| f32::from_be_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    assert_eq!(expected_fixed.as_slice().unwrap(), decoded_fixed.as_slice());

    // Batch of 20 variables x 4 contiguous timesteps coalesces into <= 1 read per record block.
    let mut reqs = Vec::new();
    for v in 0..20 {
        reqs.push(ReadRequest::slice(
            format!("v{v:02}"),
            NcSliceInfo {
                selections: vec![
                    NcSliceInfoElem::Slice {
                        start: 1,
                        end: 5,
                        step: 1,
                    },
                    NcSliceInfoElem::Slice {
                        start: 0,
                        end: 4,
                        step: 1,
                    },
                ],
            },
        ));
    }
    reqs.push(ReadRequest::full("fixed"));
    reqs.push(ReadRequest::full("scalar"));
    reqs.push(ReadRequest::slice_flipped(
        "fixed",
        NcSliceInfo {
            selections: vec![NcSliceInfoElem::Slice {
                start: 0,
                end: 4,
                step: 1,
            }],
        },
        vec![0],
    ));
    reqs.push(ReadRequest::varn(
        "v03",
        vec![
            NcSliceInfo {
                selections: vec![
                    NcSliceInfoElem::Index(0),
                    NcSliceInfoElem::Slice {
                        start: 0,
                        end: 4,
                        step: 1,
                    },
                ],
            },
            NcSliceInfo {
                selections: vec![
                    NcSliceInfoElem::Index(5),
                    NcSliceInfoElem::Slice {
                        start: 0,
                        end: 4,
                        step: 1,
                    },
                ],
            },
        ],
    ));

    spy.reset();
    let results = file.read_batch(&reqs, BatchPolicy::default())?;
    assert_eq!(results.len(), reqs.len());
    // All 20 record vars across 4 contiguous records coalesce to <= 4 reads (typically 1!).
    let record_start = rec_m.chunks[1].offset;
    let record_end = rec_m.chunks[4].offset + rec_m.record_stride.unwrap();
    let overlapping = spy.reads_overlapping(record_start, record_end);
    assert!(
        overlapping <= 4,
        "expected coalesced reads <= 4 across 20 vars x 4 timesteps, got {overlapping}: {:?}",
        spy.reads()
    );

    // Check bit-exactness of first variable, flipped fixed, scalar, and get_varn.
    let BatchValue::Float(arr0) = &results[0] else {
        panic!("expected f32 batch result");
    };
    let ref0 = file.read_variable_slice::<f32>(
        "v00",
        &NcSliceInfo {
            selections: vec![
                NcSliceInfoElem::Slice {
                    start: 1,
                    end: 5,
                    step: 1,
                },
                NcSliceInfoElem::Slice {
                    start: 0,
                    end: 4,
                    step: 1,
                },
            ],
        },
    )?;
    assert_eq!(arr0, &ref0);
    let BatchValue::Float(flipped) = &results[22] else {
        panic!("expected f32 flipped result");
    };
    assert_eq!(flipped.as_slice().unwrap(), &[4.0, 3.0, 2.0, 1.0]);
    let BatchValue::Multi(varn) = &results[23] else {
        panic!("expected multi get_varn result");
    };
    assert_eq!(varn.len(), 2);
    Ok(())
}

#[test]
fn nc4_coalesced_reads_deduplicate_shared_chunks_under_small_budget() -> NcResult<()> {
    let raw = build_nc4_chunked_file();
    let spy = SpyStorage::new(raw);
    let file = NcFile::from_storage_with_options(spy.clone(), NcOpenOptions::default())?;

    // Check zero payload reads for chunk_manifest.
    spy.reset();
    let m_a = file.variable_manifest("a")?;
    assert_eq!(m_a.layout, NcManifestLayout::Chunked);
    assert!(!m_a.filters.is_empty());
    assert_eq!(m_a.zarr_codecs()?.compressor.is_some(), true);
    for c in &m_a.chunks {
        assert_eq!(
            spy.reads_overlapping(c.offset, c.offset + c.length),
            0,
            "variable_manifest must not touch chunk payload bytes"
        );
    }

    // Two overlapping requests touching the same chunk of "a" must decode that chunk once.
    let sel = NcSliceInfo {
        selections: vec![
            NcSliceInfoElem::Slice {
                start: 0,
                end: 2,
                step: 1,
            },
            NcSliceInfoElem::Slice {
                start: 0,
                end: 2,
                step: 1,
            },
            NcSliceInfoElem::Slice {
                start: 0,
                end: 2,
                step: 1,
            },
        ],
    };
    // Reset spy before the overlapping batch to verify every chunk is read & decoded once.
    spy.reset();
    let mut batch = file.batch().with_policy(BatchPolicy {
        max_memory_bytes: 16, // force multiple offset-ordered memory chunks
        ..BatchPolicy::default()
    });
    let r0 = batch.post_get_full("a");
    let r1 = batch.post(ReadRequest::slice("a", sel.clone()));
    let r2 = batch.post(ReadRequest::slice_flipped("a", sel, vec![0]));
    let r3 = batch.post_get_full("scalar");
    let out = batch.wait_all()?;

    let stats = file.chunk_cache_stats().unwrap();
    let unique_chunks_a = m_a.chunks.len() as u64;
    assert_eq!(
        stats.inserts, unique_chunks_a,
        "each chunk of 'a' must be decoded and cached exactly once across overlapping batch requests"
    );
    for c in &m_a.chunks {
        assert_eq!(
            spy.reads_overlapping(c.offset, c.offset + c.length),
            1,
            "chunk at offset {} must be read exactly once across overlapping requests",
            c.offset
        );
    }

    let BatchValue::Float(full_a) = &out[r0.0] else {
        panic!("expected f32 full array");
    };
    let ref_a = file.read_variable::<f32>("a")?;
    assert_eq!(full_a.shape(), ref_a.shape());
    for (x, y) in full_a.iter().zip(ref_a.iter()) {
        assert_eq!(x.to_bits(), y.to_bits());
    }
    let BatchValue::Float(slice_a) = &out[r1.0] else {
        panic!("expected f32 slice");
    };
    let BatchValue::Float(flip_a) = &out[r2.0] else {
        panic!("expected f32 flipped slice");
    };
    assert_eq!(slice_a[[0, 0, 0]], flip_a[[1, 0, 0]]);
    let BatchValue::Int(sc) = &out[r3.0] else {
        panic!("expected scalar i32");
    };
    assert_eq!(sc[[]], 77);

    // Verify NcFile cache parity methods.
    file.set_var_chunk_cache("b", 2 * 1024 * 1024, 521, 0.3)?;
    let cfg = file.get_var_chunk_cache("b")?.unwrap();
    assert_eq!(
        (cfg.max_bytes, cfg.max_slots, cfg.preemption),
        (2 * 1024 * 1024, 521, 0.3)
    );
    let auto_cfg = file
        .auto_size_var_chunk_cache("c", 0, 1024 * 1024, ChunkCacheAutoPolicy::default())?
        .unwrap();
    assert!(auto_cfg.max_bytes <= 1024 * 1024);
    Ok(())
}

#[test]
fn string_and_char_attribute_provenance_round_trips_losslessly() {
    let scalar_str = NcAttribute {
        name: "scalar_str".into(),
        value: NcAttrValue::Strings(vec!["hello".into()]),
    };
    let scalar_meta = NcAttrMeta {
        raw_type: Some(NcType::String),
        is_scalar: Some(true),
        charset: Some(NcStringCharset::Ascii),
        padding: Some(NcStringPadding::NullTerminate),
        raw_bytes: None,
    };
    let arr_str = NcAttribute {
        name: "arr_str".into(),
        value: NcAttrValue::Strings(vec!["world".into()]),
    };
    let arr_meta = NcAttrMeta {
        raw_type: Some(NcType::String),
        is_scalar: Some(false),
        charset: Some(NcStringCharset::Ascii),
        padding: Some(NcStringPadding::NullTerminate),
        raw_bytes: None,
    };
    let nul_char = NcAttribute {
        name: "_FillValue".into(),
        value: NcAttrValue::Chars(String::new()),
    };
    let nul_meta = NcAttrMeta {
        raw_type: Some(NcType::Char),
        is_scalar: Some(true),
        charset: Some(NcStringCharset::Ascii),
        padding: Some(NcStringPadding::NullPad),
        raw_bytes: Some(vec![0u8]),
    };

    let mut builder = hdf5_writer::Hdf5Builder::new();
    builder =
        builder.dataset(hdf5_writer::DatasetBuilder::typed_data("x", vec![1], &[1i32]).unwrap());
    builder =
        builder.attribute(nc_attr_to_hdf5_with_meta(&scalar_str, Some(&scalar_meta)).unwrap());
    builder = builder.attribute(nc_attr_to_hdf5_with_meta(&arr_str, Some(&arr_meta)).unwrap());
    builder = builder.attribute(nc_attr_to_hdf5_with_meta(&nul_char, Some(&nul_meta)).unwrap());
    let plan = builder.into_plan().unwrap();
    let bytes = hdf5_writer::Hdf5Writer::new(
        std::io::Cursor::new(Vec::new()),
        hdf5_writer::WriteOptions::default(),
    )
    .finish(plan)
    .unwrap()
    .into_inner();

    let file = NcFile::from_vec(bytes).unwrap();
    let s_attr = file.global_attribute("scalar_str").unwrap();
    assert_eq!(s_attr.value, NcAttrValue::Strings(vec!["hello".into()]));
    assert_eq!(s_attr.value.as_string().as_deref(), Some("hello"));
    let s_meta = file.global_attribute_meta("scalar_str").unwrap().unwrap();
    assert_eq!(s_meta.raw_type, Some(NcType::String));
    assert_eq!(s_meta.is_scalar, Some(true));

    let a_meta = file.global_attribute_meta("arr_str").unwrap().unwrap();
    assert_eq!(a_meta.raw_type, Some(NcType::String));
    assert_eq!(a_meta.is_scalar, Some(false));

    let f_meta = file.global_attribute_meta("_FillValue").unwrap().unwrap();
    assert_eq!(f_meta.raw_type, Some(NcType::Char));
    assert_eq!(f_meta.raw_bytes, Some(vec![0u8]));
}

#[test]
fn bit_layout_chunked_dataset_reads_consistently_across_paths_and_cache() {
    let raw_vals: Vec<u16> = (0u16..16)
        .map(|i| ((i.wrapping_mul(37).wrapping_add(11)) & 0x0fff) << 4)
        .collect();
    let mut ds_builder =
        hdf5_writer::DatasetBuilder::typed_data("packed", vec![4, 4], &raw_vals).unwrap();
    ds_builder = ds_builder.chunked(vec![2, 2]);
    let plan = hdf5_writer::Hdf5Builder::new()
        .dataset(ds_builder)
        .into_plan()
        .unwrap();
    let mut bytes = hdf5_writer::Hdf5Writer::new(
        std::io::Cursor::new(Vec::new()),
        hdf5_writer::WriteOptions::default(),
    )
    .finish(plan)
    .unwrap()
    .into_inner();

    // Patch FixedPoint datatype message (type=0x03, size=12, flags=0x00, v1 LE u16)
    // to set bit_offset=4, bit_precision=12 and refresh the enclosing OHDR v2 checksum.
    let needle: [u8; 12] = [
        0x10, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00,
    ];
    let mut patched = 0usize;
    for i in 0..bytes.len().saturating_sub(16) {
        if bytes[i] == 0x03
            && bytes[i + 1] == 0x0c
            && bytes[i + 2] == 0x00
            && bytes[i + 4..i + 16] == needle
        {
            bytes[i + 12..i + 14].copy_from_slice(&4u16.to_le_bytes());
            bytes[i + 14..i + 16].copy_from_slice(&12u16.to_le_bytes());
            let ohdr_start = (0..=i)
                .rev()
                .find(|&pos| bytes.get(pos..pos + 5) == Some(b"OHDR\x02"))
                .expect("enclosing OHDR v2 header");
            let flags = bytes[ohdr_start + 5];
            let size_width = 1usize << usize::from(flags & 0x03);
            let mut hdr_end = ohdr_start + 6;
            if (flags & 0x20) != 0 {
                hdr_end += 16;
            }
            if (flags & 0x10) != 0 {
                hdr_end += 4;
            }
            let mut chunk0_size = 0usize;
            for b_idx in 0..size_width {
                chunk0_size |= usize::from(bytes[hdr_end + b_idx]) << (8 * b_idx);
            }
            let checksum_pos = hdr_end + size_width + chunk0_size;
            let new_sum = hdf5_writer::jenkins_lookup3(&bytes[ohdr_start..checksum_pos]);
            bytes[checksum_pos..checksum_pos + 4].copy_from_slice(&new_sum.to_le_bytes());
            patched += 1;
        }
    }
    assert_eq!(patched, 1, "expected to patch one u16 datatype message");

    let h5 = hdf5_reader::Hdf5File::from_bytes(&bytes).unwrap();
    let h5_ds = h5.dataset("packed").unwrap();
    assert!(
        h5_ds.has_bit_layout(),
        "patched dataset must report bit_layout"
    );

    let file = NcFile::from_vec(bytes).unwrap();
    let expected: Vec<u16> = raw_vals.iter().map(|v| (v >> 4) & 0x0fff).collect();
    let normal_before = file.read_variable::<u16>("packed").unwrap();
    assert_eq!(normal_before.as_slice().unwrap(), expected.as_slice());

    let batched = file
        .read_batch(&[ReadRequest::full("packed")], BatchPolicy::default())
        .unwrap();
    let BatchValue::UShort(batch_arr) = &batched[0] else {
        panic!("expected UShort output");
    };
    assert_eq!(batch_arr.as_slice().unwrap(), expected.as_slice());

    let normal_after = file.read_variable::<u16>("packed").unwrap();
    assert_eq!(normal_after.as_slice().unwrap(), expected.as_slice());

    let manifests = file.all_variable_manifests().unwrap();
    assert_eq!(manifests.len(), 1);
    assert_eq!(manifests[0].1.dimensions.len(), 2);
}
