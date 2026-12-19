use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use hdf5_reader::error::Error;
use hdf5_reader::filters::FILTER_DEFLATE;
use hdf5_reader::{
    Datatype, FilesystemExternalLinkResolver, FilterRegistry, Hdf5File, OpenOptions, SliceInfo,
    SliceInfoElem,
};

fn fixtures_dir() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

#[test]
fn sohm_smli_and_btree_v2_tables_match_libhdf5() {
    for (fixture, count) in [
        ("sohm_smli_oh.h5", 1usize),
        ("sohm_smli_heap.h5", 2usize),
        ("sohm_smli_list.h5", 6usize),
        ("sohm_btree_list.h5", 6usize),
    ] {
        let path = fixtures_dir().join(fixture);
        let file = Hdf5File::open(&path).unwrap();
        for i in 0..count {
            let name = format!("d{i}");
            let ds = file.dataset(&name).unwrap();
            match ds.dtype() {
                Datatype::Enum { members, .. } => {
                    assert_eq!(members.len(), 4, "{fixture}/{name}");
                    assert_eq!(members[0].name, "A");
                    assert_eq!(members[3].name, "D");
                }
                other => panic!("{fixture}/{name}: expected Enum, got {other:?}"),
            }
            let native = ds.read_native_bytes().unwrap();
            let values: Vec<i32> = native
                .chunks_exact(4)
                .map(|c| i32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            assert_eq!(values, vec![0, 1, 2, 3], "{fixture}/{name}");
        }
    }
}

#[test]
fn packed_integer_and_bitfield_layouts_match_libhdf5() {
    let file = Hdf5File::open(fixtures_dir().join("packed_bitfields.h5")).unwrap();

    let expected_u12 = vec![0u32, 1, 2, 100, 1024, 2047, 4095, 7];
    for name in ["u12_off4_le", "u12_off4_be"] {
        let ds = file.dataset(name).unwrap();
        let arr = ds.read_array::<u32>().unwrap();
        assert_eq!(arr.as_slice().unwrap(), expected_u12.as_slice(), "{name}");
        let mut buf = vec![0u32; 8];
        ds.read_into(&mut buf).unwrap();
        assert_eq!(buf, expected_u12, "{name} read_into");
        let sliced = ds
            .read_slice::<u32>(&SliceInfo {
                selections: vec![SliceInfoElem::Slice {
                    start: 2,
                    end: 6,
                    step: 1,
                }],
            })
            .unwrap();
        assert_eq!(
            sliced.as_slice().unwrap(),
            &expected_u12[2..6],
            "{name} slice"
        );
        let native = ds.read_native_bytes().unwrap();
        let native_vals: Vec<u32> = native
            .chunks_exact(4)
            .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(native_vals, expected_u12, "{name} native bytes");
    }

    let expected_i12 = vec![0i32, 1, -1, -2048, 2047, -100, 100, -7];
    for name in ["i12_off4_le", "i12_off4_be"] {
        let ds = file.dataset(name).unwrap();
        let arr = ds.read_array::<i32>().unwrap();
        assert_eq!(arr.as_slice().unwrap(), expected_i12.as_slice(), "{name}");
        let mut buf = vec![0i32; 8];
        ds.read_into(&mut buf).unwrap();
        assert_eq!(buf, expected_i12, "{name} read_into");
    }

    let attr_vals = file
        .dataset("i12_off4_be")
        .unwrap()
        .attribute("packed_attr")
        .unwrap()
        .read_1d::<i32>()
        .unwrap();
    assert_eq!(attr_vals, expected_i12);

    let b12_native = file
        .dataset("b12_off4_le")
        .unwrap()
        .read_native_bytes()
        .unwrap();
    let b12_vals: Vec<u32> = b12_native
        .chunks_exact(4)
        .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(b12_vals, vec![0, 1, 0x5A5, 0xFFF, 0x800, 17, 2047, 3]);

    let u10 = file
        .dataset("u10_off3_u16")
        .unwrap()
        .read_array::<u16>()
        .unwrap();
    assert_eq!(u10.as_slice().unwrap(), &[0, 1, 15, 511, 1023, 42, 777, 8]);

    let i10 = file
        .dataset("i10_off3_i16be")
        .unwrap()
        .read_array::<i16>()
        .unwrap();
    assert_eq!(i10.as_slice().unwrap(), &[0, 1, -1, -512, 511, -33, 33, -9]);
}

#[test]
fn external_links_propagate_parent_options_and_chain_relative_dirs() {
    let tmp = tempfile::tempdir().unwrap();
    let sub = tmp.path().join("sub");
    std::fs::create_dir(&sub).unwrap();
    std::fs::copy(
        fixtures_dir().join("link_a.h5"),
        tmp.path().join("link_a.h5"),
    )
    .unwrap();
    std::fs::copy(fixtures_dir().join("link_b.h5"), sub.join("link_b.h5")).unwrap();
    std::fs::copy(fixtures_dir().join("link_c.h5"), sub.join("link_c.h5")).unwrap();

    // Chained 3-file external link plus custom filter registry propagation.
    let filter_calls = Arc::new(AtomicUsize::new(0));
    let calls_ref = Arc::clone(&filter_calls);
    let mut registry = FilterRegistry::new();
    registry.register(
        FILTER_DEFLATE,
        Box::new(move |_, _, _| {
            calls_ref.fetch_add(1, Ordering::Relaxed);
            Ok([101i32, 102, 103, 104, 105, 106, 107, 108]
                .into_iter()
                .flat_map(i32::to_le_bytes)
                .collect())
        }),
    );
    let file = Hdf5File::open_with_options(
        tmp.path().join("link_a.h5"),
        OpenOptions::default()
            .with_external_link_resolver(Arc::new(FilesystemExternalLinkResolver::new(tmp.path())))
            .with_filter_registry(registry),
    )
    .unwrap();
    let leaf = file
        .dataset("/to_b/to_c")
        .unwrap()
        .read_array::<i32>()
        .unwrap();
    assert_eq!(leaf.as_slice().unwrap(), &[10, 20, 30, 40]);
    let filtered = file
        .dataset("/to_b/custom_filtered")
        .unwrap()
        .read_array::<i32>()
        .unwrap();
    assert_eq!(
        filtered.as_slice().unwrap(),
        &[101, 102, 103, 104, 105, 106, 107, 108]
    );
    assert_eq!(filter_calls.load(Ordering::Relaxed), 1);

    // Without the custom override, the default built-in deflate decoder runs.
    let default_opts = Hdf5File::open_with_options(
        tmp.path().join("link_a.h5"),
        OpenOptions::default()
            .with_external_link_resolver(Arc::new(FilesystemExternalLinkResolver::new(tmp.path()))),
    )
    .unwrap();
    assert_eq!(
        default_opts
            .dataset("/to_b/custom_filtered")
            .unwrap()
            .read_array::<i32>()
            .unwrap()
            .as_slice()
            .unwrap(),
        &[10, 20, 30, 40, 50, 60, 70, 80]
    );

    // `max_read_bytes` is enforced on linked targets (16 bytes OK, 32 bytes refused).
    let tight_read = Hdf5File::open_with_options(
        tmp.path().join("link_a.h5"),
        OpenOptions::default()
            .with_external_link_resolver(Arc::new(FilesystemExternalLinkResolver::new(tmp.path())))
            .with_max_read_bytes(16),
    )
    .unwrap();
    assert_eq!(
        tight_read
            .dataset("/to_b/to_c")
            .unwrap()
            .read_array::<i32>()
            .unwrap()
            .as_slice()
            .unwrap(),
        &[10, 20, 30, 40]
    );
    let err = tight_read
        .dataset("/to_b/custom_filtered")
        .unwrap()
        .read_array::<i32>()
        .unwrap_err();
    assert!(
        matches!(err, Error::Context { ref source, .. } if matches!(source.as_ref(), Error::ResourceLimit(_)))
            || matches!(err, Error::ResourceLimit(_)),
        "expected ResourceLimit, got {err:?}"
    );

    // `max_object_header_bytes` is enforced when opening headers in linked files.
    let tight_hdr = Hdf5File::open_with_options(
        tmp.path().join("link_a.h5"),
        OpenOptions::default()
            .with_external_link_resolver(Arc::new(FilesystemExternalLinkResolver::new(tmp.path())))
            .with_max_object_header_bytes(16),
    )
    .unwrap();
    let err = tight_hdr.dataset("/to_b/to_c").err().expect("header limit");
    assert!(
        err.to_string().contains("header limit"),
        "expected header limit error, got {err}"
    );
}

#[test]
fn soft_link_cycle_errors_propagate_on_direct_lookup() {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/hdf5/soft_link_cycles.h5");
    if !path.exists() {
        eprintln!("SKIPPED: fixture soft_link_cycles.h5 not found");
        return;
    }
    let file = Hdf5File::open(path).unwrap();
    for name in ["/s", "/s/x", "/a", "/b"] {
        let err = file.dataset(name).err().expect("cycle should fail");
        let msg = err.to_string();
        assert!(
            msg.contains("cycle") || msg.contains("maximum depth"),
            "{name}: expected cycle/depth error, got {msg}"
        );
    }
}
