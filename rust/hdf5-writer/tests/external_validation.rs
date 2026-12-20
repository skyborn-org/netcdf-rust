//! External validation of hdf5-writer output against libhdf5 (via h5py).
//!
//! These tests are `#[ignore]`d because they need a Python interpreter with
//! `h5py` and `numpy` installed. Run them via
//! `scripts/validate-writer-output.sh`, or directly with:
//!
//! ```sh
//! NETCDF_RUST_EXTERNAL_VALIDATION=1 \
//! NETCDF_RUST_VALIDATOR_PYTHON=.venv312/bin/python \
//!   cargo test -p hdf5-writer --test external_validation -- --ignored
//! ```

use std::collections::BTreeMap;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::process::Command;

use hdf5_writer::{
    AllocTime, AttributeBuilder, ByteOrder, CompoundField, DatasetBuilder, Datatype, EnumMember,
    FillTime, FilterDescription, Hdf5Appender, Hdf5Builder, Hdf5Writer, LinkBuilder,
    StreamingDatasetDef, StreamingHdf5Writer, WriteOptions, FILTER_DEFLATE, FILTER_FLETCHER32,
    FILTER_SHUFFLE, UNLIMITED,
};
use serde_json::{json, Value};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn validator_python() -> String {
    std::env::var("NETCDF_RUST_VALIDATOR_PYTHON").unwrap_or_else(|_| "python3".to_string())
}

fn require_validation_env() {
    assert_eq!(
        std::env::var("NETCDF_RUST_EXTERNAL_VALIDATION").as_deref(),
        Ok("1"),
        "external validation tests need NETCDF_RUST_EXTERNAL_VALIDATION=1 and a Python \
         interpreter with h5py; run scripts/validate-writer-output.sh"
    );
}

fn write_file(dir: &Path, name: &str, builder: Hdf5Builder) {
    let plan = builder.into_plan().expect("plan should validate");
    let cursor = Hdf5Writer::new(Cursor::new(Vec::new()), WriteOptions::default())
        .finish(plan)
        .expect("write should succeed");
    std::fs::write(dir.join(name), cursor.into_inner()).expect("write file");
}

fn run_validator(dir: &Path, manifest: Value) {
    std::fs::write(
        dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .expect("write manifest");
    if let Ok(export) = std::env::var("NETCDF_RUST_VALIDATION_EXPORT") {
        let export = PathBuf::from(export);
        std::fs::create_dir_all(&export).expect("create export dir");
        for entry in std::fs::read_dir(dir).expect("read validation dir") {
            let path = entry.expect("dir entry").path();
            if path.is_file() {
                std::fs::copy(&path, export.join(path.file_name().unwrap())).expect("export file");
            }
        }
    }
    let script = repo_root().join("testdata/validate_writer_files.py");
    let output = Command::new(validator_python())
        .arg(&script)
        .arg(dir)
        .output()
        .expect("failed to launch validator python; set NETCDF_RUST_VALIDATOR_PYTHON");
    assert!(
        output.status.success(),
        "reference-library validation failed:\n--- stdout ---\n{}\n--- stderr ---\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
}

fn deflate(level: u32) -> FilterDescription {
    FilterDescription {
        id: FILTER_DEFLATE,
        name: None,
        client_data: vec![level],
    }
}

/// Contiguous/compact/scalar layouts, nested groups, and every attribute
/// flavor the writer supports.
fn layouts(dir: &Path) -> Value {
    let grid: Vec<i32> = (0..6).collect();
    let series = [1.5_f64, 2.5, 3.5, 4.5];
    let builder = Hdf5Builder::new()
        .dataset(
            DatasetBuilder::typed_data("outer/inner/grid", vec![2, 3], &grid)
                .unwrap()
                .attribute(AttributeBuilder::scalar("valid_max", 100_i32).unwrap()),
        )
        .dataset(
            DatasetBuilder::typed_data("series", vec![4], &series)
                .unwrap()
                .compact(),
        )
        .dataset(DatasetBuilder::typed_data("origin", Vec::<u64>::new(), &[42_i64]).unwrap())
        .attribute(AttributeBuilder::scalar("version", 3_i32).unwrap())
        .attribute(AttributeBuilder::vector("bounds", &[0.0_f64, 10.0]).unwrap())
        .attribute(AttributeBuilder::fixed_string("institution", "cairn"))
        .attribute(AttributeBuilder::vlen_strings("sources", &["a", "bc"]).unwrap())
        .group_attribute("outer", AttributeBuilder::fixed_string("kind", "container"));

    write_file(dir, "layouts.h5", builder);
    json!({
        "path": "layouts.h5",
        "kind": "hdf5",
        "groups": ["outer", "outer/inner"],
        "attributes": {
            "version": 3,
            "bounds": [0.0, 10.0],
            "institution": "cairn",
            "sources": ["a", "bc"]
        },
        "group_attributes": {"outer": {"kind": "container"}},
        "datasets": [
            {
                "name": "outer/inner/grid", "dtype": "i4", "shape": [2, 3],
                "layout": "contiguous", "values": [0, 1, 2, 3, 4, 5],
                "attributes": {"valid_max": 100}
            },
            {
                "name": "series", "dtype": "f8", "shape": [4],
                "layout": "compact", "values": [1.5, 2.5, 3.5, 4.5]
            },
            {"name": "origin", "dtype": "i8", "shape": [], "values": [42]}
        ]
    })
}

/// Chunked layouts with the deflate/shuffle/fletcher32 pipelines.
fn filters(dir: &Path) -> Value {
    let values: Vec<i32> = (0..24).collect();
    let small: Vec<i16> = (0..12).collect();
    let builder = Hdf5Builder::new()
        .dataset(
            DatasetBuilder::typed_data("deflated", vec![4, 6], &values)
                .unwrap()
                .chunked(vec![2, 3])
                .filter(deflate(6)),
        )
        .dataset(
            DatasetBuilder::typed_data("shuffled", vec![4, 6], &values)
                .unwrap()
                .chunked(vec![2, 6])
                .filter(FilterDescription {
                    id: FILTER_SHUFFLE,
                    name: None,
                    client_data: vec![4],
                })
                .filter(deflate(4)),
        )
        .dataset(
            DatasetBuilder::typed_data("checked", vec![3, 4], &small)
                .unwrap()
                .chunked(vec![3, 2])
                .filter(FilterDescription {
                    id: FILTER_FLETCHER32,
                    name: None,
                    client_data: Vec::new(),
                }),
        )
        .dataset(
            // Odd chunk byte counts exercise the fletcher32 trailing-byte rule.
            DatasetBuilder::typed_data("checked_odd", vec![5], &[1_i8, 2, 3, 4, 5])
                .unwrap()
                .chunked(vec![5])
                .filter(FilterDescription {
                    id: FILTER_FLETCHER32,
                    name: None,
                    client_data: Vec::new(),
                }),
        );

    write_file(dir, "filters.h5", builder);
    let expected: Vec<Value> = values.iter().map(|v| json!(v)).collect();
    json!({
        "path": "filters.h5",
        "kind": "hdf5",
        "datasets": [
            {
                "name": "deflated", "dtype": "i4", "shape": [4, 6], "layout": "chunked",
                "chunks": [2, 3], "filters": {"deflate": 6, "shuffle": false, "fletcher32": false},
                "values": expected
            },
            {
                "name": "shuffled", "dtype": "i4", "shape": [4, 6], "layout": "chunked",
                "chunks": [2, 6], "filters": {"deflate": 4, "shuffle": true, "fletcher32": false},
                "values": expected
            },
            {
                "name": "checked", "dtype": "i2", "shape": [3, 4], "layout": "chunked",
                "chunks": [3, 2], "filters": {"deflate": null, "shuffle": false, "fletcher32": true},
                "values": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
            },
            {
                "name": "checked_odd", "dtype": "i1", "shape": [5], "layout": "chunked",
                "chunks": [5], "filters": {"deflate": null, "shuffle": false, "fletcher32": true},
                "values": [1, 2, 3, 4, 5]
            }
        ]
    })
}

/// Fixed strings, vlen strings, and vlen integer sequences (global heap).
fn strings(dir: &Path) -> Value {
    let base = Datatype::FixedPoint {
        size: 4,
        signed: true,
        byte_order: ByteOrder::LittleEndian,
    };
    let sequences = vec![
        [1_i32.to_le_bytes(), 2_i32.to_le_bytes()].concat(),
        3_i32.to_le_bytes().to_vec(),
        Vec::new(),
        [
            10_i32.to_le_bytes(),
            11_i32.to_le_bytes(),
            12_i32.to_le_bytes(),
        ]
        .concat(),
    ];
    // More objects than one global heap collection can number.
    let many: Vec<String> = (0..70_000).map(|i| format!("s{i}")).collect();
    let builder = Hdf5Builder::new()
        .dataset(
            DatasetBuilder::fixed_string_data("fixed", vec![3], &["north", "south", "up"]).unwrap(),
        )
        .dataset(DatasetBuilder::vlen_string_data("many_vlen", vec![70_000], &many).unwrap())
        .dataset(
            DatasetBuilder::vlen_string_data("vlen_str", vec![2, 2], &["a", "bb", "ccc", ""])
                .unwrap(),
        )
        .dataset(
            DatasetBuilder::vlen_sequence_data("ragged", base, vec![2, 2], sequences).unwrap(),
        );

    write_file(dir, "strings.h5", builder);
    json!({
        "path": "strings.h5",
        "kind": "hdf5",
        "datasets": [
            {"name": "fixed", "shape": [3], "strings": ["north", "south", "up"]},
            {"name": "vlen_str", "dtype": "str", "shape": [2, 2], "strings": ["a", "bb", "ccc", ""]},
            {"name": "many_vlen", "dtype": "str", "shape": [70_000], "strings": many},
            {"name": "ragged", "shape": [2, 2], "vlen": [[1, 2], [3], [], [10, 11, 12]]}
        ]
    })
}

/// Resizable (unlimited max dims) chunked datasets, unfiltered and filtered.
fn resizable(dir: &Path) -> Value {
    let values: Vec<i32> = (0..12).collect();
    let many: Vec<i32> = (0..5000).collect();
    let builder = Hdf5Builder::new()
        .dataset(
            DatasetBuilder::typed_data("growing", vec![2, 6], &values)
                .unwrap()
                .chunked(vec![1, 6])
                .max_shape(vec![UNLIMITED, 6]),
        )
        .dataset(
            DatasetBuilder::typed_data("growing_deflated", vec![2, 6], &values)
                .unwrap()
                .chunked(vec![1, 6])
                .max_shape(vec![UNLIMITED, 6])
                .filter(deflate(5)),
        )
        .dataset(
            // 5000 chunks overflow a 64-entry B-tree node: a three-level tree.
            DatasetBuilder::typed_data("many_chunks", vec![5000], &many)
                .unwrap()
                .chunked(vec![1])
                .max_shape(vec![UNLIMITED])
                .filter(deflate(1)),
        );

    write_file(dir, "resizable.h5", builder);
    let expected: Vec<Value> = values.iter().map(|v| json!(v)).collect();
    json!({
        "path": "resizable.h5",
        "kind": "hdf5",
        "datasets": [
            {
                "name": "growing", "dtype": "i4", "shape": [2, 6], "maxshape": [null, 6],
                "layout": "chunked", "chunks": [1, 6], "values": expected
            },
            {
                "name": "growing_deflated", "dtype": "i4", "shape": [2, 6], "maxshape": [null, 6],
                "layout": "chunked", "chunks": [1, 6],
                "filters": {"deflate": 5, "shuffle": false, "fletcher32": false},
                "values": expected
            },
            {
                "name": "many_chunks", "dtype": "i4", "shape": [5000], "maxshape": [null],
                "layout": "chunked", "chunks": [1],
                "filters": {"deflate": 1, "shuffle": false, "fletcher32": false},
                "values": many
            }
        ]
    })
}

/// A fill value on an unallocated dataset: readers must synthesize the fill.
fn fillvalue(dir: &Path) -> Value {
    let builder = Hdf5Builder::new().dataset(
        DatasetBuilder::typed::<i32>("filled", vec![2, 2])
            .fill_value((-7_i32).to_le_bytes().to_vec()),
    );

    write_file(dir, "fillvalue.h5", builder);
    json!({
        "path": "fillvalue.h5",
        "kind": "hdf5",
        "datasets": [{
            "name": "filled", "dtype": "i4", "shape": [2, 2],
            "fillvalue": -7, "values": [-7, -7, -7, -7]
        }]
    })
}

/// Streaming writer with empty unlimited, multi-dim unlimited extend, edge chunks,
/// followed by two reopen-and-append cycles via `Hdf5Appender`.
fn streaming_and_appender(dir: &Path) -> Value {
    let stream_path = dir.join("streaming_append.h5");
    let defs = vec![
        StreamingDatasetDef::typed::<i32>("empty_unlim", vec![0, 3])
            .chunked(vec![2, 3])
            .max_shape(vec![UNLIMITED, 3]),
        StreamingDatasetDef::typed::<i32>("grid2d", vec![2, 3])
            .chunked(vec![2, 2])
            .max_shape(vec![UNLIMITED, UNLIMITED])
            .filter(deflate(3)),
        StreamingDatasetDef::typed::<f32>("no_fill_ds", vec![4])
            .chunked(vec![2])
            .no_fill(),
    ];
    let file = std::fs::File::create(&stream_path).expect("create streaming file");
    let mut writer = StreamingHdf5Writer::create(
        file,
        defs,
        Vec::new(),
        Vec::new(),
        WriteOptions::default().with_creation_order(true),
    )
    .expect("create StreamingHdf5Writer");
    let grid_id = writer.dataset_id("grid2d").unwrap();
    let initial: Vec<u8> = [1_i32, 2, 3, 4, 5, 6]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    writer
        .write_slab(grid_id, &[0, 0], &[2, 3], &initial)
        .unwrap();
    let nf_id = writer.dataset_id("no_fill_ds").unwrap();
    let nf_bytes: Vec<u8> = [1.0_f32, 2.0, 3.0, 4.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    writer.write_slab(nf_id, &[0], &[4], &nf_bytes).unwrap();
    writer.flush_pending().unwrap();
    writer.finish().unwrap();

    // First reopen-and-append cycle: extend multi-dim unlimited dataset & add a dataset.
    {
        let mut app = Hdf5Appender::open_path(&stream_path).expect("open Hdf5Appender #1");
        app.extend_dataset_shape("grid2d", &[3, 4]).unwrap();
        let row: Vec<u8> = [10_i32, 11, 12, 13]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        app.write_slab("grid2d", &[2, 0], &[1, 4], &row).unwrap();
        let extra = StreamingDatasetDef::typed::<i32>("added", vec![3]).chunked(vec![3]);
        let extra_bytes: Vec<u8> = [7_i32, 8, 9].iter().flat_map(|v| v.to_le_bytes()).collect();
        app.add_dataset(&extra, Some(&extra_bytes), &BTreeMap::new())
            .unwrap();
        app.finish().unwrap();
    }

    // Second reopen-and-append cycle: partial slab update on existing chunk.
    {
        let mut app = Hdf5Appender::open_path(&stream_path).expect("open Hdf5Appender #2");
        let patch: Vec<u8> = [99_i32].iter().flat_map(|v| v.to_le_bytes()).collect();
        app.write_slab("grid2d", &[0, 1], &[1, 1], &patch).unwrap();
        app.finish().unwrap();
    }

    json!({
        "path": "streaming_append.h5",
        "kind": "hdf5",
        "datasets": [
            {
                "name": "empty_unlim", "dtype": "i4", "shape": [0, 3], "maxshape": [null, 3],
                "layout": "chunked", "chunks": [2, 3], "values": []
            },
            {
                "name": "grid2d", "dtype": "i4", "shape": [3, 4], "maxshape": [null, null],
                "layout": "chunked", "chunks": [2, 2],
                "values": [1, 99, 3, 0, 4, 5, 6, 0, 10, 11, 12, 13]
            },
            {
                "name": "no_fill_ds", "dtype": "f4", "shape": [4],
                "layout": "chunked", "chunks": [2], "fill_time": "never",
                "values": [1.0, 2.0, 3.0, 4.0]
            },
            {
                "name": "added", "dtype": "i4", "shape": [3],
                "layout": "chunked", "chunks": [3], "values": [7, 8, 9]
            }
        ]
    })
}

/// Specialty datatypes (Opaque tag edge lengths, padded Compound, Enum, Array, Bitfield),
/// fill/alloc policies, and hard/soft links.
fn specialty_udts(dir: &Path) -> Value {
    let i32_le = Datatype::FixedPoint {
        size: 4,
        signed: true,
        byte_order: ByteOrder::LittleEndian,
    };
    let enum_dt = Datatype::Enum {
        base: Box::new(Datatype::FixedPoint {
            size: 1,
            signed: false,
            byte_order: ByteOrder::LittleEndian,
        }),
        members: vec![
            EnumMember {
                name: "LOW".into(),
                value: vec![0],
            },
            EnumMember {
                name: "HIGH".into(),
                value: vec![1],
            },
        ],
    };
    let opq_tag_max = "t".repeat(247);
    let comp_dt = Datatype::Compound {
        size: 12,
        fields: vec![
            CompoundField {
                name: "id".into(),
                byte_offset: 0,
                datatype: i32_le.clone(),
            },
            CompoundField {
                name: "tag".into(),
                byte_offset: 4,
                datatype: Datatype::Opaque {
                    size: 3,
                    tag: "abc".into(),
                },
            },
            CompoundField {
                name: "val".into(),
                byte_offset: 8,
                datatype: i32_le.clone(),
            },
        ],
    };
    let mut comp_bytes = Vec::new();
    comp_bytes.extend_from_slice(&7_i32.to_le_bytes());
    comp_bytes.extend_from_slice(&[0x0a, 0x0b, 0x0c, 0x00]);
    comp_bytes.extend_from_slice(&42_i32.to_le_bytes());

    let arr_dt = Datatype::Array {
        base: Box::new(i32_le.clone()),
        dims: vec![2],
    };
    let arr_bytes: Vec<u8> = [11_i32, 22, 33, 44]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();

    let builder = Hdf5Builder::new()
        .dataset(
            DatasetBuilder::new(
                "opq0",
                Datatype::Opaque {
                    size: 2,
                    tag: String::new(),
                },
                vec![1],
            )
            .raw_data(vec![0xaa, 0xbb]),
        )
        .dataset(
            DatasetBuilder::new(
                "opq7",
                Datatype::Opaque {
                    size: 2,
                    tag: "1234567".into(),
                },
                vec![1],
            )
            .raw_data(vec![0x01, 0x02]),
        )
        .dataset(
            DatasetBuilder::new(
                "opq247",
                Datatype::Opaque {
                    size: 2,
                    tag: opq_tag_max,
                },
                vec![1],
            )
            .raw_data(vec![0xde, 0xad]),
        )
        .dataset(DatasetBuilder::new("status", enum_dt, vec![2]).raw_data(vec![0_u8, 1]))
        .dataset(DatasetBuilder::new("record", comp_dt, vec![1]).raw_data(comp_bytes))
        .dataset(DatasetBuilder::new("vec2", arr_dt, vec![2]).raw_data(arr_bytes))
        .dataset(
            DatasetBuilder::typed_data("early_always", vec![3], &[5_i32, 6, 7])
                .unwrap()
                .fill_time(FillTime::Always)
                .alloc_time(AllocTime::Early),
        )
        .dataset(DatasetBuilder::typed_data("target", vec![2], &[10_i32, 20]).unwrap())
        .link(LinkBuilder::hard("hard_alias", "target"))
        .link(LinkBuilder::soft("soft_alias", "/target"));

    write_file(dir, "specialty_udts.h5", builder);
    json!({
        "path": "specialty_udts.h5",
        "kind": "hdf5",
        "datasets": [
            {"name": "opq0", "dtype": "opaque", "shape": [1], "opaque_hex": ["aabb"]},
            {"name": "opq7", "dtype": "opaque", "shape": [1], "opaque_hex": ["0102"]},
            {"name": "opq247", "dtype": "opaque", "shape": [1], "opaque_hex": ["dead"]},
            {"name": "status", "dtype": "enum", "shape": [2], "values": [0, 1]},
            {"name": "record", "dtype": "compound", "shape": [1], "check_values": false},
            {"name": "vec2", "shape": [2, 2], "array_values": [[11, 22], [33, 44]]},
            {"name": "early_always", "dtype": "i4", "shape": [3], "fill_time": "always", "values": [5, 6, 7]},
            {"name": "hard_alias", "dtype": "i4", "shape": [2], "values": [10, 20]},
            {"name": "soft_alias", "dtype": "i4", "shape": [2], "values": [10, 20]}
        ]
    })
}

#[test]
fn invalid_writer_definitions_are_rejected_before_emitting_bytes() {
    // Embedded NUL in dataset name.
    let nul_err = Hdf5Builder::new()
        .dataset(DatasetBuilder::typed::<i32>("bad\0name", vec![2]))
        .into_plan();
    assert!(
        nul_err.is_err(),
        "NUL byte in dataset name must be rejected"
    );

    // Rank 33 exceeds HDF5_MAX_RANK (32).
    let rank_err = Hdf5Builder::new()
        .dataset(DatasetBuilder::typed::<i32>("too_deep", vec![1; 33]))
        .into_plan();
    assert!(rank_err.is_err(), "rank 33 must be rejected");

    // Opaque tag > 247 bytes must be rejected before emitting file bytes.
    let opq_err = Hdf5Builder::new()
        .dataset(
            DatasetBuilder::new(
                "opq_bad",
                Datatype::Opaque {
                    size: 1,
                    tag: "x".repeat(248),
                },
                vec![1],
            )
            .raw_data(vec![0]),
        )
        .into_plan()
        .and_then(|plan| plan.encode(WriteOptions::default()));
    assert!(opq_err.is_err(), "opaque tag > 247 bytes must be rejected");

    // Overlapping compound fields must be rejected before emitting file bytes.
    let i32_le = Datatype::FixedPoint {
        size: 4,
        signed: true,
        byte_order: ByteOrder::LittleEndian,
    };
    let overlap_dt = Datatype::Compound {
        size: 6,
        fields: vec![
            CompoundField {
                name: "a".into(),
                byte_offset: 0,
                datatype: i32_le.clone(),
            },
            CompoundField {
                name: "b".into(),
                byte_offset: 2,
                datatype: i32_le,
            },
        ],
    };
    let overlap_err = Hdf5Builder::new()
        .dataset(DatasetBuilder::new("overlap", overlap_dt, vec![1]).raw_data(vec![0; 6]))
        .into_plan()
        .and_then(|plan| plan.encode(WriteOptions::default()));
    assert!(
        overlap_err.is_err(),
        "overlapping compound fields must be rejected"
    );
}

#[test]
#[ignore = "requires python with h5py; run scripts/validate-writer-output.sh"]
fn hdf5_files_validate_against_libhdf5() {
    require_validation_env();
    let dir = tempfile::tempdir().unwrap();
    let files = vec![
        layouts(dir.path()),
        filters(dir.path()),
        strings(dir.path()),
        resizable(dir.path()),
        fillvalue(dir.path()),
        streaming_and_appender(dir.path()),
        specialty_udts(dir.path()),
    ];
    run_validator(dir.path(), json!({"files": files}));
}
