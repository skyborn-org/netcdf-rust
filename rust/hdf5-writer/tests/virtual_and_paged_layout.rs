//! Tests for HDF5 Virtual Datasets (VDS), paged file-space aggregation
//! (`H5F_FSPACE_STRATEGY_PAGE`), front-page prefetch range-request budgets,
//! and callback-driven session-governed slab streaming.

use std::io::Cursor;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use hdf5_core::UNLIMITED;
use hdf5_reader::{Hdf5File, RangeRequestStorage, StorageMode};
use hdf5_writer::{
    AttributeBuilder, DatasetBuilder, FileSpaceStrategy, FilterDescription, Hdf5Builder,
    Hdf5Writer, StreamingDatasetDef, StreamingHdf5Writer, VirtualConcatSource, VirtualLayoutSpec,
    WriteOptions, FILTER_DEFLATE, FILTER_FLETCHER32, FILTER_SHUFFLE,
};

fn f32_le(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn combo_filters() -> Vec<FilterDescription> {
    vec![
        FilterDescription {
            id: FILTER_SHUFFLE,
            name: None,
            client_data: Vec::new(),
        },
        FilterDescription {
            id: FILTER_DEFLATE,
            name: None,
            client_data: vec![3],
        },
        FilterDescription {
            id: FILTER_FLETCHER32,
            name: None,
            client_data: Vec::new(),
        },
    ]
}

#[test]
fn vds_concat_all_and_unlimited_roundtrip_and_missing_fill() {
    let dir = tempfile::tempdir().unwrap();
    let mut expected = Vec::new();
    let mut sources = Vec::new();
    for m in 0..10u64 {
        let fname = format!("month_{m}.h5");
        let path = dir.path().join(&fname);
        let vals: Vec<f32> = (0..12).map(|i| (m * 100 + i) as f32).collect();
        expected.extend_from_slice(&vals);
        let plan = Hdf5Builder::new()
            .dataset(DatasetBuilder::typed_data("temp", vec![2, 6], &vals).unwrap())
            .into_plan()
            .unwrap();
        let bytes = Hdf5Writer::new(Cursor::new(Vec::new()), WriteOptions::default())
            .finish(plan)
            .unwrap()
            .into_inner();
        std::fs::write(&path, bytes).unwrap();
        sources.push(VirtualConcatSource::new(fname, "/temp", vec![2, 6]));
    }

    let fill = -999.0_f32;
    let concat_spec = VirtualLayoutSpec::concat_along_axis(&[20, 6], 0, &sources, false).unwrap();
    let all_spec = VirtualLayoutSpec::all("month_0.h5", "/temp", false).unwrap();
    let unlim_spec =
        VirtualLayoutSpec::unlimited_printf("month_%b.h5", "/temp", &[20, 6], &[2, 6], 0, false)
            .unwrap();

    let vds_path = dir.path().join("virtual.h5");
    let plan = Hdf5Builder::new()
        .dataset(
            DatasetBuilder::typed::<f32>("concat", vec![20, 6])
                .fill_value(fill.to_le_bytes().to_vec())
                .virtual_layout(concat_spec),
        )
        .dataset(
            DatasetBuilder::typed::<f32>("single", vec![2, 6])
                .fill_value(fill.to_le_bytes().to_vec())
                .virtual_layout(all_spec),
        )
        .dataset(
            DatasetBuilder::typed::<f32>("unlim", vec![20, 6])
                .max_shape(vec![UNLIMITED, 6])
                .fill_value(fill.to_le_bytes().to_vec())
                .virtual_layout(unlim_spec),
        )
        .into_plan()
        .unwrap();
    let bytes = Hdf5Writer::new(Cursor::new(Vec::new()), WriteOptions::default())
        .finish(plan)
        .unwrap()
        .into_inner();
    std::fs::write(&vds_path, bytes).unwrap();

    let h5 = Hdf5File::open(&vds_path).unwrap();
    let got_concat = h5.dataset("/concat").unwrap().read_array::<f32>().unwrap();
    assert_eq!(got_concat.shape(), &[20, 6]);
    assert_eq!(
        got_concat.as_slice_memory_order().unwrap(),
        expected.as_slice()
    );

    let got_all = h5.dataset("/single").unwrap().read_array::<f32>().unwrap();
    assert_eq!(got_all.as_slice_memory_order().unwrap(), &expected[..12]);

    let got_unlim = h5.dataset("/unlim").unwrap().read_array::<f32>().unwrap();
    assert_eq!(
        got_unlim.as_slice_memory_order().unwrap(),
        expected.as_slice()
    );
    drop(h5);

    // Delete month 4 and verify both concat and unlimited templates return fill_value cleanly.
    std::fs::remove_file(dir.path().join("month_4.h5")).unwrap();
    let h5_missing = Hdf5File::open(&vds_path).unwrap();
    let got_missing = h5_missing
        .dataset("/concat")
        .unwrap()
        .read_array::<f32>()
        .unwrap();
    let slice = got_missing.as_slice_memory_order().unwrap();
    for m in 0..10usize {
        let block = &slice[m * 12..(m + 1) * 12];
        if m == 4 {
            assert!(block.iter().all(|&v| v == fill));
        } else {
            assert_eq!(block, &expected[m * 12..(m + 1) * 12]);
        }
    }
    let got_unlim_missing = h5_missing
        .dataset("/unlim")
        .unwrap()
        .read_array::<f32>()
        .unwrap();
    assert_eq!(got_unlim_missing.as_slice_memory_order().unwrap(), slice);
}

#[test]
fn vds_validates_shape_paths_and_extent_mismatch() {
    let bad_ext = vec![VirtualConcatSource::new("a.h5", "/x", vec![2, 4])];
    assert!(VirtualLayoutSpec::concat_along_axis(&[5, 4], 0, &bad_ext, false).is_err());

    let mismatched_inner = vec![
        VirtualConcatSource::new("a.h5", "/x", vec![2, 4]),
        VirtualConcatSource::new("b.h5", "/x", vec![2, 5]),
    ];
    assert!(VirtualLayoutSpec::concat_along_axis(&[4, 4], 0, &mismatched_inner, false).is_err());

    for bad_path in [
        "/abs/a.h5",
        r"\abs\a.h5",
        r"C:\abs\a.h5",
        "C:/abs/a.h5",
        r"\\server\share\a.h5",
        "../escape.h5",
        r"..\escape.h5",
    ] {
        let bad_src = vec![VirtualConcatSource::new(bad_path, "/x", vec![2, 4])];
        assert!(
            VirtualLayoutSpec::concat_along_axis(&[2, 4], 0, &bad_src, false).is_err(),
            "expected '{bad_path}' to be rejected when allow_absolute_paths=false"
        );
    }
    let abs_src = vec![VirtualConcatSource::new("/abs/a.h5", "/x", vec![2, 4])];
    assert!(VirtualLayoutSpec::concat_along_axis(&[2, 4], 0, &abs_src, true).is_ok());

    assert!(
        VirtualLayoutSpec::unlimited_printf("no_token.h5", "/x", &[4, 4], &[2, 4], 0, false)
            .is_err()
    );
}

fn build_twenty_var_file(page_size: Option<u64>) -> Vec<u8> {
    let mut builder = Hdf5Builder::new().attribute(AttributeBuilder::fixed_string("title", "test"));
    for i in 0..20usize {
        let vals: Vec<f32> = (0..64).map(|k| (i * 100 + k) as f32).collect();
        let mut ds = DatasetBuilder::typed_data(format!("var_{i:02}"), vec![8, 8], &vals)
            .unwrap()
            .chunked(vec![4, 8])
            .attribute(AttributeBuilder::fixed_string("units", "K"));
        for f in combo_filters() {
            ds = ds.filter(f);
        }
        builder = builder.dataset(ds);
    }
    // Add one chunk larger than 64 KiB to verify page-boundary alignment.
    let big: Vec<f32> = (0..(18 * 1024)).map(|i| i as f32).collect();
    builder = builder.dataset(
        DatasetBuilder::typed_data("large", vec![18 * 1024], &big)
            .unwrap()
            .chunked(vec![18 * 1024]),
    );
    let opts = match page_size {
        Some(ps) => WriteOptions::default().with_file_space(FileSpaceStrategy::page(ps).unwrap()),
        None => WriteOptions::default(),
    };
    let plan = builder.into_plan().unwrap();
    Hdf5Writer::new(Cursor::new(Vec::new()), opts)
        .finish(plan)
        .unwrap()
        .into_inner()
}

#[test]
fn paged_file_space_opens_twenty_vars_in_two_requests_and_aligns_chunks() {
    let page_size = 65_536u64;
    let unpaged_bytes = build_twenty_var_file(None);
    let paged_bytes = build_twenty_var_file(Some(page_size));
    assert_eq!(paged_bytes.len() as u64 % page_size, 0);

    // Baseline: count requests on unpaged file.
    let unpaged_reqs = Arc::new(AtomicUsize::new(0));
    let u_data = Arc::new(unpaged_bytes);
    let u_cnt = Arc::clone(&unpaged_reqs);
    let u_store = Arc::new(RangeRequestStorage::new(
        u_data.len() as u64,
        move |off, len| {
            u_cnt.fetch_add(1, Ordering::Relaxed);
            let s = off as usize;
            Ok(u_data[s..s + len].to_vec())
        },
    ));
    let u_file = Hdf5File::from_storage(u_store).unwrap();
    let u_root = u_file.root_group().unwrap();
    for i in 0..20usize {
        let ds = u_root.dataset(&format!("var_{i:02}")).unwrap();
        assert_eq!(ds.shape(), &[8, 8]);
        assert!(!ds.attributes().is_empty());
    }
    let baseline_open_reqs = unpaged_reqs.load(Ordering::Relaxed);
    assert!(
        baseline_open_reqs > 2,
        "baseline should require >2 requests"
    );

    // Paged: opening and inspecting all 20 variables takes <= 2 requests.
    let paged_reqs = Arc::new(AtomicUsize::new(0));
    let p_data = Arc::new(paged_bytes.clone());
    let p_cnt = Arc::clone(&paged_reqs);
    let p_store = Arc::new(RangeRequestStorage::new(
        p_data.len() as u64,
        move |off, len| {
            p_cnt.fetch_add(1, Ordering::Relaxed);
            let s = off as usize;
            Ok(p_data[s..s + len].to_vec())
        },
    ));
    let p_file = Hdf5File::from_storage(p_store).unwrap();
    assert_eq!(p_file.file_space_page_size(), Some(page_size));
    let p_root = p_file.root_group().unwrap();
    for i in 0..20usize {
        let ds = p_root.dataset(&format!("var_{i:02}")).unwrap();
        assert_eq!(ds.shape(), &[8, 8]);
        assert!(!ds.attributes().is_empty());
    }
    let paged_open_reqs = paged_reqs.load(Ordering::Relaxed);
    assert!(
        paged_open_reqs <= 2,
        "paged 20-var open took {paged_open_reqs} requests (baseline {baseline_open_reqs})"
    );

    // Every chunk smaller than a page must lie strictly within one page; large
    // chunks must start on a page boundary.
    let mem = Hdf5File::from_bytes(&paged_bytes).unwrap();
    for i in 0..20usize {
        let manifest = mem.chunk_manifest(&format!("/var_{i:02}")).unwrap();
        for ch in manifest.chunks {
            if ch.length < page_size {
                let start_page = ch.offset / page_size;
                let end_page = (ch.offset + ch.length - 1) / page_size;
                assert_eq!(start_page, end_page, "small chunk straddled page boundary");
            } else {
                assert_eq!(ch.offset % page_size, 0, "large chunk not page-aligned");
            }
        }
    }
    let large_manifest = mem.chunk_manifest("/large").unwrap();
    assert_eq!(large_manifest.chunks.len(), 1);
    assert_eq!(large_manifest.chunks[0].offset % page_size, 0);

    // Reading one large chunk (> page_size) issues exactly 1 request.
    let before_large = paged_reqs.load(Ordering::Relaxed);
    let large_arr = p_file
        .dataset("/large")
        .unwrap()
        .read_array::<f32>()
        .unwrap();
    let after_large = paged_reqs.load(Ordering::Relaxed);
    assert_eq!(after_large - before_large, 1);
    assert_eq!(large_arr.len(), 18 * 1024);
    assert_eq!(large_arr[[1234]], 1234.0);
}

#[test]
fn streaming_writer_supports_paged_file_space_and_session_callbacks() {
    let page_size = 65_536u64;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("stream_paged.h5");
    let def = StreamingDatasetDef::typed::<f32>("series", vec![12, 8])
        .chunked(vec![4, 8])
        .filter(FilterDescription {
            id: FILTER_SHUFFLE,
            name: None,
            client_data: Vec::new(),
        })
        .filter(FilterDescription {
            id: FILTER_DEFLATE,
            name: None,
            client_data: vec![2],
        });
    let mut writer = StreamingHdf5Writer::create_path(
        &path,
        vec![def],
        Vec::new(),
        Vec::new(),
        WriteOptions::default().with_file_space(FileSpaceStrategy::page(page_size).unwrap()),
    )
    .unwrap();
    let id = writer.dataset_id("series").unwrap();
    let expected: Vec<f32> = (0..(12 * 8)).map(|i| i as f32 * 0.5).collect();

    #[cfg(feature = "planner")]
    {
        use netcdf_planner::{AutoStreamMode, PlannedSession, ResourceBudget, SystemMemoryInfo};
        let mem = SystemMemoryInfo {
            total_bytes: 512 * 1024 * 1024,
            available_bytes: 256 * 1024 * 1024,
            process_rss_bytes: 16 * 1024 * 1024,
            cgroup_limit_bytes: None,
            cgroup_usage_bytes: None,
            scheduler_limit_bytes: None,
            logical_cpus: 2,
            allocation_cpus: 2,
            physical_cpus: 2,
            numa_nodes: 1,
            compressed_bytes: None,
            probe_source: "synthetic".to_string(),
        };
        let session = PlannedSession::with_overrides(
            ResourceBudget {
                max_mem_bytes: Some(256),
                num_threads: Some(1),
                auto_stream: AutoStreamMode::Always,
                ..Default::default()
            },
            mem,
            Some(2),
            None,
        )
        .unwrap();
        let windows = writer
            .write_slab_streaming_with_session(id, &[0, 0], &[12, 8], &session, |orig, sh| {
                let start = (orig[0] * 8) as usize;
                let count = (sh[0] * 8) as usize;
                Ok(f32_le(&expected[start..start + count]))
            })
            .unwrap();
        assert!(windows >= 1);
    }
    #[cfg(not(feature = "planner"))]
    {
        writer
            .write_slab(id, &[0, 0], &[12, 8], &f32_le(&expected))
            .unwrap();
    }

    let _file = writer.finish().unwrap();
    let len = std::fs::metadata(&path).unwrap().len();
    assert_eq!(len % page_size, 0);

    let h5 = Hdf5File::open_with_storage_mode(&path, StorageMode::BlockCache, Default::default())
        .unwrap();
    assert_eq!(h5.file_space_page_size(), Some(page_size));
    let got = h5.dataset("/series").unwrap().read_array::<f32>().unwrap();
    assert_eq!(got.as_slice_memory_order().unwrap(), expected.as_slice());
}

#[test]
fn vds_guards_same_file_cycles_dtypes_and_mismatched_selections() {
    use hdf5_writer::vds::{VirtualLayoutSpec, VirtualMapping, VirtualSelection};

    // 1. Valid same-file "." VDS plus cyclic self-reference rejected without stack overflow.
    let raw_vals: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
    let same_file_spec = VirtualLayoutSpec::new(vec![VirtualMapping {
        source_file: ".".into(),
        source_dataset: "/src".into(),
        source_selection: VirtualSelection::All,
        virtual_selection: VirtualSelection::All,
    }]);
    let cycle_spec = VirtualLayoutSpec::new(vec![VirtualMapping {
        source_file: ".".into(),
        source_dataset: "/cycle".into(),
        source_selection: VirtualSelection::All,
        virtual_selection: VirtualSelection::All,
    }]);
    let mismatch_count_spec = VirtualLayoutSpec::new(vec![VirtualMapping {
        source_file: ".".into(),
        source_dataset: "/src".into(),
        source_selection: VirtualSelection::Hyperslab {
            start: vec![0],
            stride: vec![2],
            count: vec![2],
            block: vec![1],
        },
        virtual_selection: VirtualSelection::Hyperslab {
            start: vec![0],
            stride: vec![1],
            count: vec![4],
            block: vec![1],
        },
    }]);
    let dtype_mismatch_spec = VirtualLayoutSpec::new(vec![VirtualMapping {
        source_file: ".".into(),
        source_dataset: "/src_i32".into(),
        source_selection: VirtualSelection::All,
        virtual_selection: VirtualSelection::All,
    }]);
    let i32_vals: Vec<i32> = vec![10, 20, 30, 40];
    let plan = Hdf5Builder::new()
        .dataset(DatasetBuilder::typed_data("src", vec![4], &raw_vals).unwrap())
        .dataset(DatasetBuilder::typed_data("src_i32", vec![4], &i32_vals).unwrap())
        .dataset(DatasetBuilder::typed::<f32>("same", vec![4]).virtual_layout(same_file_spec))
        .dataset(DatasetBuilder::typed::<f32>("cycle", vec![4]).virtual_layout(cycle_spec))
        .dataset(
            DatasetBuilder::typed::<f32>("mismatch_count", vec![4])
                .virtual_layout(mismatch_count_spec),
        )
        .dataset(
            DatasetBuilder::typed::<f32>("dtype_mismatch", vec![4])
                .virtual_layout(dtype_mismatch_spec),
        )
        .into_plan()
        .unwrap();
    let bytes = Hdf5Writer::new(Cursor::new(Vec::new()), WriteOptions::default())
        .finish(plan)
        .unwrap()
        .into_inner();
    let h5 = Hdf5File::from_bytes(&bytes).unwrap();
    assert_eq!(
        h5.dataset("/same")
            .unwrap()
            .read_array::<f32>()
            .unwrap()
            .as_slice_memory_order()
            .unwrap(),
        raw_vals.as_slice()
    );
    assert!(h5.dataset("/cycle").unwrap().read_array::<f32>().is_err());
    assert!(h5
        .dataset("/mismatch_count")
        .unwrap()
        .read_array::<f32>()
        .is_err());
    assert!(h5
        .dataset("/dtype_mismatch")
        .unwrap()
        .read_array::<f32>()
        .is_err());
}
