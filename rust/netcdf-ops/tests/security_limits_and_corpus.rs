//! Deterministic security-limit and adversarial seed smoke tests.

use std::io::Cursor;
use std::sync::Arc;

use hdf5_reader::filters::{apply_pipeline_into_with_security, FILTER_DEFLATE};
use hdf5_reader::messages::filter_pipeline::FilterDescription;
use hdf5_reader::{ExternalLinkResolver, Hdf5File, OpenOptions, SecurityLimits};
use hdf5_writer::{
    AttributeBuilder, DatasetBuilder, Hdf5Builder, Hdf5Writer, LinkBuilder, WriteOptions,
};
use netcdf_reader::{NcFile, NcOpenOptions};

fn build_bytes(builder: Hdf5Builder) -> Vec<u8> {
    let plan = builder.into_plan().expect("plan validates");
    Hdf5Writer::new(Cursor::new(Vec::new()), WriteOptions::default())
        .finish(plan)
        .expect("write succeeds")
        .into_inner()
}

fn is_resource_limit(err: &hdf5_reader::error::Error) -> bool {
    match err {
        hdf5_reader::error::Error::ResourceLimit(_) => true,
        hdf5_reader::error::Error::Context { source, .. } => is_resource_limit(source),
        _ => false,
    }
}

fn is_nc_resource_limit(err: &netcdf_reader::Error) -> bool {
    matches!(err, netcdf_reader::Error::Hdf5(inner) if is_resource_limit(inner))
}

#[test]
fn group_depth_and_count_limits_reject_nested_hierarchy() {
    // 20 nested groups exceed SecurityLimits::untrusted().max_group_depth (16).
    let path = (0..20)
        .map(|i| format!("g{i}"))
        .collect::<Vec<_>>()
        .join("/")
        + "/leaf";
    let builder =
        Hdf5Builder::new().dataset(DatasetBuilder::typed_data(path, vec![2], &[1_i32, 2]).unwrap());
    let bytes = build_bytes(builder);

    let file = Hdf5File::from_bytes_with_options(
        &bytes,
        OpenOptions::default().with_security_limits(SecurityLimits::untrusted()),
    )
    .expect("open succeeds before traversal");
    let mut cur = file.root_group().unwrap();
    let mut hit_limit = false;
    for i in 0..20 {
        match cur.group(&format!("g{i}")) {
            Ok(next) => cur = next,
            Err(err) => {
                assert!(is_resource_limit(&err), "expected ResourceLimit, got {err}");
                hit_limit = true;
                break;
            }
        }
    }
    assert!(hit_limit, "expected max_group_depth rejection");

    // Explicit tight max_groups rejects opening more than 2 child groups.
    let mut many = Hdf5Builder::new();
    for i in 0..5 {
        many = many
            .dataset(DatasetBuilder::typed_data(format!("d{i}/v"), vec![1], &[i as i32]).unwrap());
    }
    let many_bytes = build_bytes(many);
    let limited = Hdf5File::from_bytes_with_options(
        &many_bytes,
        OpenOptions::default().with_security_limits(SecurityLimits::default().with_max_groups(2)),
    )
    .unwrap();
    let err = limited.root_group().unwrap().groups().err().unwrap();
    assert!(
        is_resource_limit(&err),
        "expected max_groups limit, got {err}"
    );
}

#[test]
fn visited_object_and_attribute_limits_reject_dense_objects() {
    let mut b = Hdf5Builder::new();
    for i in 0..6 {
        b = b.dataset(DatasetBuilder::typed_data(format!("v{i}"), vec![1], &[i as i32]).unwrap());
    }
    let bytes = build_bytes(b);
    let f = Hdf5File::from_bytes_with_options(
        &bytes,
        OpenOptions::default()
            .with_security_limits(SecurityLimits::default().with_max_visited_objects(3)),
    )
    .unwrap();
    let err = f.root_group().unwrap().members().err().unwrap();
    assert!(
        is_resource_limit(&err),
        "expected max_visited_objects limit, got {err}"
    );

    let mut attr_builder = Hdf5Builder::new();
    for i in 0..12 {
        attr_builder =
            attr_builder.attribute(AttributeBuilder::scalar(format!("a{i}"), i as i32).unwrap());
    }
    let attr_bytes = build_bytes(attr_builder);
    let af = Hdf5File::from_bytes_with_options(
        &attr_bytes,
        OpenOptions::default()
            .with_security_limits(SecurityLimits::default().with_max_attrs_per_object(5)),
    )
    .unwrap();
    let err = af.root_group().unwrap().attributes().unwrap_err();
    assert!(
        is_resource_limit(&err),
        "expected max_attrs_per_object limit, got {err}"
    );
}

#[test]
fn string_and_vlen_and_total_alloc_limits_reject_oversized_values() {
    let long_text = "x".repeat(4096);
    let b = Hdf5Builder::new()
        .dataset(DatasetBuilder::vlen_string_data("msg", vec![1], &[long_text.as_str()]).unwrap())
        .dataset(
            DatasetBuilder::vlen_string_data(
                "many_msgs",
                vec![8],
                &["a", "b", "c", "d", "e", "f", "g", "h"],
            )
            .unwrap(),
        );
    let bytes = build_bytes(b);

    let str_limited = Hdf5File::from_bytes_with_options(
        &bytes,
        OpenOptions::default()
            .with_security_limits(SecurityLimits::default().with_max_string_bytes(128)),
    )
    .unwrap();
    let err = str_limited
        .dataset("msg")
        .unwrap()
        .read_strings()
        .unwrap_err();
    assert!(
        is_resource_limit(&err),
        "expected max_string_bytes limit, got {err}"
    );

    let vlen_limited = Hdf5File::from_bytes_with_options(
        &bytes,
        OpenOptions::default()
            .with_security_limits(SecurityLimits::default().with_max_vlen_elements(4)),
    )
    .unwrap();
    let err = vlen_limited
        .dataset("many_msgs")
        .unwrap()
        .read_strings()
        .unwrap_err();
    assert!(
        is_resource_limit(&err),
        "expected max_vlen_elements limit, got {err}"
    );

    let alloc_limited = NcFile::from_bytes_with_options(
        &bytes,
        NcOpenOptions::default()
            .with_security_limits(SecurityLimits::default().with_max_total_alloc_bytes(64)),
    )
    .unwrap();
    let err = alloc_limited.read_variable_as_strings("msg").unwrap_err();
    assert!(
        is_nc_resource_limit(&err),
        "expected max_total_alloc_bytes limit, got {err}"
    );
}

#[test]
fn chained_deflate_expansion_ratio_rejects_zip_bomb() {
    let builder = Hdf5Builder::new().dataset(
        DatasetBuilder::typed_data("zeros", vec![16384], &vec![0_i32; 16384])
            .unwrap()
            .chunked(vec![16384])
            .filter(hdf5_writer::FilterDescription {
                id: hdf5_writer::FILTER_DEFLATE,
                name: None,
                client_data: vec![9],
            }),
    );
    let bytes = build_bytes(builder);
    let strict_file = Hdf5File::from_bytes_with_options(
        &bytes,
        OpenOptions::default().with_security_limits(SecurityLimits::untrusted()),
    )
    .unwrap();
    let err = strict_file
        .dataset("zeros")
        .unwrap()
        .read_array::<i32>()
        .unwrap_err();
    assert!(
        is_resource_limit(&err),
        "expected filter expansion limit, got {err}"
    );

    // Direct pipeline check with two deflate filters confirms general multi-stage enforcement.
    let ds = Hdf5File::from_bytes(&bytes)
        .unwrap()
        .dataset("zeros")
        .unwrap();
    let raw_chunk = ds.read_raw_chunk(&[0]).unwrap().expect("chunk exists");
    let double = [
        FilterDescription {
            id: FILTER_DEFLATE,
            name: None,
            client_data: vec![9],
        },
        FilterDescription {
            id: FILTER_DEFLATE,
            name: None,
            client_data: vec![9],
        },
    ];
    let mut decoded = Vec::new();
    let pipe_err = apply_pipeline_into_with_security(
        &raw_chunk.data,
        &double,
        0,
        4,
        None,
        Some(64 * 1024),
        Some(&SecurityLimits::untrusted()),
        &mut decoded,
    )
    .unwrap_err();
    assert!(
        is_resource_limit(&pipe_err),
        "expected pipeline expansion ResourceLimit, got {pipe_err}"
    );
}

struct RecursiveExtLinkResolver {
    bytes: Vec<u8>,
}

impl ExternalLinkResolver for RecursiveExtLinkResolver {
    fn resolve_external_link(
        &self,
        _filename: &str,
    ) -> hdf5_reader::error::Result<Option<Hdf5File>> {
        let next: Arc<dyn ExternalLinkResolver> = Arc::new(RecursiveExtLinkResolver {
            bytes: self.bytes.clone(),
        });
        Ok(Some(Hdf5File::from_bytes_with_options(
            &self.bytes,
            OpenOptions::default()
                .with_external_link_resolver(next)
                .with_security_limits(SecurityLimits::untrusted()),
        )?))
    }
}

#[test]
fn recursive_external_links_and_file_open_caps_return_resource_limit() {
    let b = Hdf5Builder::new()
        .link(LinkBuilder::external("loop", "self.h5", "/loop"))
        .dataset(DatasetBuilder::typed_data("v", vec![1], &[1_i32]).unwrap());
    let bytes = build_bytes(b);
    let resolver: Arc<dyn ExternalLinkResolver> = Arc::new(RecursiveExtLinkResolver {
        bytes: bytes.clone(),
    });

    let f = Hdf5File::from_bytes_with_options(
        &bytes,
        OpenOptions::default()
            .with_external_link_resolver(Arc::clone(&resolver))
            .with_security_limits(SecurityLimits::untrusted()),
    )
    .unwrap();
    let err = f.dataset("/loop").err().expect("recursive link must fail");
    assert!(
        is_resource_limit(&err),
        "expected external link depth ResourceLimit, got {err}"
    );

    let open_cap = Hdf5File::from_bytes_with_options(
        &bytes,
        OpenOptions::default()
            .with_external_link_resolver(resolver)
            .with_security_limits(
                SecurityLimits::default()
                    .with_max_external_file_opens(0)
                    .with_max_external_link_depth(8),
            ),
    )
    .unwrap();
    let err = open_cap.dataset("/loop").err().expect("open cap must fail");
    assert!(
        is_resource_limit(&err),
        "expected max_external_file_opens ResourceLimit, got {err}"
    );
}

struct StaticExtLinkResolver {
    bytes: Vec<u8>,
}

impl ExternalLinkResolver for StaticExtLinkResolver {
    fn resolve_external_link(
        &self,
        _filename: &str,
    ) -> hdf5_reader::error::Result<Option<Hdf5File>> {
        Ok(Some(Hdf5File::from_bytes_with_options(
            &self.bytes,
            OpenOptions::default().with_security_limits(SecurityLimits::untrusted()),
        )?))
    }
}

#[test]
fn soft_link_chain_does_not_consume_external_link_depth_budget() {
    let child_bytes = build_bytes(
        Hdf5Builder::new().dataset(DatasetBuilder::typed_data("v", vec![1], &[42_i32]).unwrap()),
    );
    let root_bytes = build_bytes(
        Hdf5Builder::new()
            .link(LinkBuilder::soft("soft1", "/soft2"))
            .link(LinkBuilder::soft("soft2", "/ext"))
            .link(LinkBuilder::external("ext", "child.h5", "/v")),
    );
    let resolver: Arc<dyn ExternalLinkResolver> =
        Arc::new(StaticExtLinkResolver { bytes: child_bytes });
    let file = Hdf5File::from_bytes_with_options(
        &root_bytes,
        OpenOptions::default()
            .with_external_link_resolver(resolver)
            .with_security_limits(SecurityLimits::untrusted()),
    )
    .unwrap();
    let ds = file
        .dataset("/soft1")
        .expect("2 soft hops + 1 external hop must succeed under max_external_link_depth=2");
    assert_eq!(ds.read_raw_bytes().unwrap(), 42_i32.to_le_bytes());
}

#[test]
fn adversarial_seed_corpus_never_panics() {
    // Compact adversarial seeds covering truncated headers, bogus lengths, and magics.
    let seeds: &[&[u8]] = &[
        b"",
        b"CDF\x01",
        b"CDF\x02\xff\xff\xff\xff\x00\x00\x00\x0a\xff\xff\xff\xff",
        b"CDF\x05\x00\x00\x00\x00\x00\x00\x00\x0a\x7f\xff\xff\xff\xff\xff\xff\xff",
        b"\x89HDF\r\n\x1a\n\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
        b"\x89HDF\r\n\x1a\n\x02\x08\x08\x00\xff\xff\xff\xff\xff\xff\xff\xff",
        b"\x89HDF\r\n\x1a\n\x03\x08\x08\x03\x00\x00\x00\x00\x00\x00\x00\x00",
    ];
    for seed in seeds {
        let _ = NcFile::from_bytes_with_options(
            seed,
            NcOpenOptions::default().with_security_limits(SecurityLimits::untrusted()),
        );
        let _ = Hdf5File::from_bytes_with_options(
            seed,
            OpenOptions::default().with_security_limits(SecurityLimits::untrusted()),
        );
    }
}
