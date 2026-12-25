//! Tests for soft/external/multiple hard links, reference datasets,
//! `Hdf5Appender` attribute CRUD, `OCHK` continuation preservation, and
//! superblock v0/v1 / v4 layout interoperability.

use std::io::Cursor;

use hdf5_core::{jenkins_lookup3, LinkTarget};
use hdf5_reader::messages::HdfMessage;
use hdf5_reader::Hdf5File;
use hdf5_writer::{
    AppenderOptions, AttributeBuilder, ChunkIndexFormat, DatasetBuilder, FilterDescription,
    Hdf5Appender, Hdf5Builder, Hdf5Writer, LinkBuilder, RegionReferenceTarget, WriteOptions,
    FILTER_DEFLATE, UNLIMITED,
};

#[test]
fn emits_soft_external_multiple_hard_links_and_references() {
    let data: Vec<i32> = (0..20).collect();
    let plan = Hdf5Builder::new()
        .dataset(
            DatasetBuilder::typed_data("grp/grid", vec![4, 5], &data)
                .unwrap()
                .attribute(AttributeBuilder::scalar("units", 1_i32).unwrap()),
        )
        .link(LinkBuilder::hard("grid_alias", "grp/grid"))
        .link(LinkBuilder::hard("nested/grid_alias_2", "grp/grid"))
        .link(LinkBuilder::hard("grp_alias", "grp"))
        .link(LinkBuilder::soft("soft_grid", "/grp/grid"))
        .link(LinkBuilder::soft("soft_dangling", "/does/not/exist"))
        .link(LinkBuilder::external("ext_grid", "other.h5", "/target"))
        .dataset(
            DatasetBuilder::object_reference_data(
                "obj_refs",
                vec![2],
                vec!["grp/grid".to_string(), "grid_alias".to_string()],
            )
            .unwrap(),
        )
        .dataset(
            DatasetBuilder::region_reference_data(
                "reg_refs",
                vec![2],
                vec![
                    RegionReferenceTarget::hyperslab("grp/grid", vec![1, 2], vec![2, 2]),
                    RegionReferenceTarget::points("grp/grid", vec![vec![0, 1], vec![3, 4]]),
                ],
            )
            .unwrap(),
        )
        .into_plan()
        .unwrap();

    let bytes = Hdf5Writer::new(Cursor::new(Vec::new()), WriteOptions::default())
        .finish(plan)
        .unwrap()
        .into_inner();

    let file = Hdf5File::from_bytes(&bytes).unwrap();
    let grid = file.dataset("/grp/grid").unwrap();
    let alias1 = file.dataset("/grid_alias").unwrap();
    let alias2 = file.dataset("/nested/grid_alias_2").unwrap();
    assert_eq!(grid.address(), alias1.address());
    assert_eq!(grid.address(), alias2.address());
    assert_eq!(
        alias1.read_array::<i32>().unwrap().as_slice().unwrap(),
        data.as_slice()
    );

    // Check OHDR v2 MSG_REF_COUNT (0x16) on shared dataset (ref_count = 3) and group (ref_count = 2).
    assert_ref_count_in_raw_ohdr(&bytes, grid.address(), 3);
    let grp_addr = file.group("/grp").unwrap().address();
    assert_ref_count_in_raw_ohdr(&bytes, grp_addr, 2);

    // Inspect raw Link messages on root header for soft and external entries.
    let root_hdr = file
        .get_or_parse_header(file.root_group().unwrap().address())
        .unwrap();
    let mut saw_soft = false;
    let mut saw_dangling = false;
    let mut saw_ext = false;
    for msg in &root_hdr.messages {
        if let HdfMessage::Link(link) = msg {
            match (&*link.name, &link.target) {
                ("soft_grid", LinkTarget::Soft { path }) => {
                    assert_eq!(path, "/grp/grid");
                    saw_soft = true;
                }
                ("soft_dangling", LinkTarget::Soft { path }) => {
                    assert_eq!(path, "/does/not/exist");
                    saw_dangling = true;
                }
                ("ext_grid", LinkTarget::External { filename, path }) => {
                    assert_eq!(filename, "other.h5");
                    assert_eq!(path, "/target");
                    saw_ext = true;
                }
                _ => {}
            }
        }
    }
    assert!(saw_soft && saw_dangling && saw_ext);

    // Verify object reference dataset resolves to the exact shared OHDR address.
    let obj_raw = file.dataset("/obj_refs").unwrap().read_raw_bytes().unwrap();
    assert_eq!(obj_raw.len(), 16);
    assert_eq!(
        u64::from_le_bytes(obj_raw[..8].try_into().unwrap()),
        grid.address()
    );
    assert_eq!(
        u64::from_le_bytes(obj_raw[8..16].try_into().unwrap()),
        grid.address()
    );

    // Verify region reference descriptors point to a valid GCOL block with the grid address.
    let reg_raw = file.dataset("/reg_refs").unwrap().read_raw_bytes().unwrap();
    assert_eq!(reg_raw.len(), 24);
    let col0 = u64::from_le_bytes(reg_raw[..8].try_into().unwrap());
    let idx0 = u32::from_le_bytes(reg_raw[8..12].try_into().unwrap());
    let col1 = u64::from_le_bytes(reg_raw[12..20].try_into().unwrap());
    let idx1 = u32::from_le_bytes(reg_raw[20..24].try_into().unwrap());
    assert_eq!(col0, col1);
    assert_eq!((idx0, idx1), (1, 2));

    let mut app = Hdf5Appender::open(Cursor::new(bytes)).unwrap();
    let gobj0 = app.read_global_heap_object(col0, idx0 as u16).unwrap();
    assert_eq!(
        u64::from_le_bytes(gobj0[..8].try_into().unwrap()),
        grid.address()
    );
    assert_eq!(u32::from_le_bytes(gobj0[8..12].try_into().unwrap()), 2); // hyperslab
    let gobj1 = app.read_global_heap_object(col1, idx1 as u16).unwrap();
    assert_eq!(
        u64::from_le_bytes(gobj1[..8].try_into().unwrap()),
        grid.address()
    );
    assert_eq!(u32::from_le_bytes(gobj1[8..12].try_into().unwrap()), 1); // points
}

#[test]
fn link_validation_rejects_cycles_and_missing_hard_targets() {
    let missing = Hdf5Builder::new()
        .link(LinkBuilder::hard("alias", "missing"))
        .into_plan();
    assert!(missing.is_err());

    let self_cycle = Hdf5Builder::new()
        .dataset(DatasetBuilder::typed_data("grp/a", vec![1], &[1_i32]).unwrap())
        .link(LinkBuilder::hard("grp/loop", "grp"))
        .into_plan();
    assert!(self_cycle.is_err());

    let mutual_cycle = Hdf5Builder::new()
        .dataset(DatasetBuilder::typed_data("g1/a", vec![1], &[1_i32]).unwrap())
        .dataset(DatasetBuilder::typed_data("g2/b", vec![1], &[2_i32]).unwrap())
        .link(LinkBuilder::hard("g1/to_g2", "g2"))
        .link(LinkBuilder::hard("g2/to_g1", "g1"))
        .into_plan();
    assert!(mutual_cycle.is_err());
}

#[test]
fn appender_attribute_crud_preserves_ochk_and_base_address() {
    let plan = Hdf5Builder::new()
        .dataset(
            DatasetBuilder::typed_data(
                "temp",
                vec![8],
                &[1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            )
            .unwrap()
            .max_shape(vec![UNLIMITED])
            .chunked(vec![4])
            .filter(FilterDescription {
                id: FILTER_DEFLATE,
                name: None,
                client_data: vec![1],
            })
            .attribute(AttributeBuilder::fixed_string(
                "long_note",
                "abcdefghijklmnopqrstuvwxyz0123456789abcdefghijklmnopqrstuvwxyz",
            )),
        )
        .attribute(AttributeBuilder::fixed_string(
            "title",
            "initial title with ample room for updates",
        ))
        .into_plan()
        .unwrap();
    let bytes = Hdf5Writer::new(Cursor::new(Vec::new()), WriteOptions::default())
        .finish(plan)
        .unwrap()
        .into_inner();

    let mut app = Hdf5Appender::open(Cursor::new(bytes)).unwrap();
    let base_ds_addr = app.dataset_address("temp").unwrap();

    // Add a new attribute triggering OCHK continuation without relocating base OHDR.
    app.set_attribute("temp", &AttributeBuilder::fixed_string("units", "kelvin"))
        .unwrap();
    assert_eq!(app.dataset_address("temp"), Some(base_ds_addr));

    // Update the dataset while OCHK continuation is active.
    let extra: Vec<u8> = [9.0_f32, 10.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    app.write_slab("temp", &[8], &[2], &extra).unwrap();

    // Replace existing attribute with a larger value, then delete it.
    app.set_attribute(
        "temp",
        &AttributeBuilder::fixed_string("units", "degrees_celsius_updated_label"),
    )
    .unwrap();
    assert!(app
        .dataset_info("temp")
        .unwrap()
        .attribute("units")
        .is_some());

    // Root group attribute update + add + delete.
    app.set_attribute("/", &AttributeBuilder::fixed_string("title", "short"))
        .unwrap();
    assert!(app.delete_attribute("temp", "long_note").unwrap());
    assert!(!app.delete_attribute("temp", "nonexistent").unwrap());
    assert!(app.delete_attribute("/", "title").unwrap());

    let out = app.finish().unwrap().into_inner();
    let file = Hdf5File::from_bytes(&out).unwrap();
    let ds = file.dataset("/temp").unwrap();
    assert_eq!(ds.address(), base_ds_addr);
    assert_eq!(
        ds.read_array::<f32>().unwrap().as_slice().unwrap(),
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    );
    assert!(ds.try_attribute("long_note").is_err());
    assert_eq!(
        ds.attribute("units").unwrap().read_string().unwrap(),
        "degrees_celsius_updated_label"
    );
    assert!(file.root_group().unwrap().attribute("title").is_err());
}

#[test]
fn appender_opens_superblock_v0_and_v1_read_only_and_rejects_mutation() {
    // Construct a minimal valid HDF5 superblock v0 file with an empty root group
    // (symbol table entry pointing at a v1 object header).
    let root_ohdr_addr: u64 = 0x100;
    let btree_addr: u64 = 0x200;
    let lheap_addr: u64 = 0x300;
    let mut buf = vec![0u8; 0x400];

    // Superblock v0 (96 bytes).
    buf[..8].copy_from_slice(b"\x89HDF\r\n\x1a\n");
    buf[8] = 0; // version 0
    buf[13] = 8; // offset_size
    buf[14] = 8; // length_size
    buf[16..18].copy_from_slice(&4u16.to_le_bytes()); // group leaf K
    buf[18..20].copy_from_slice(&16u16.to_le_bytes()); // group internal K
    buf[24..32].copy_from_slice(&0u64.to_le_bytes()); // base addr = 0
    buf[32..40].copy_from_slice(&u64::MAX.to_le_bytes()); // free-space addr
    let file_len = buf.len() as u64;
    buf[40..48].copy_from_slice(&file_len.to_le_bytes()); // eof
    buf[48..56].copy_from_slice(&u64::MAX.to_le_bytes()); // driver info addr
                                                          // Root group symbol table entry at offset 56 (40 bytes).
    buf[56..64].copy_from_slice(&0u64.to_le_bytes()); // link name offset
    buf[64..72].copy_from_slice(&root_ohdr_addr.to_le_bytes()); // object header addr
    buf[72..76].copy_from_slice(&1u32.to_le_bytes()); // cache type = 1 (group)
    buf[80..88].copy_from_slice(&btree_addr.to_le_bytes()); // B-tree addr
    buf[88..96].copy_from_slice(&lheap_addr.to_le_bytes()); // local heap addr

    // Minimal v1 object header at 0x100 with 1 Symbol Table message (0x11).
    let oh = root_ohdr_addr as usize;
    buf[oh] = 1; // version 1
    buf[oh + 2..oh + 4].copy_from_slice(&1u16.to_le_bytes()); // num_messages = 1
    buf[oh + 4..oh + 8].copy_from_slice(&1u32.to_le_bytes()); // ref_count = 1
    buf[oh + 8..oh + 12].copy_from_slice(&24u32.to_le_bytes()); // header data size
                                                                // Message 0: type 0x11 (symbol table), size 16.
    buf[oh + 16..oh + 18].copy_from_slice(&0x11u16.to_le_bytes());
    buf[oh + 18..oh + 20].copy_from_slice(&16u16.to_le_bytes());
    buf[oh + 24..oh + 32].copy_from_slice(&btree_addr.to_le_bytes());
    buf[oh + 32..oh + 40].copy_from_slice(&lheap_addr.to_le_bytes());

    // Empty v1 group B-tree node at 0x200.
    let bt = btree_addr as usize;
    buf[bt..bt + 4].copy_from_slice(b"TREE");
    buf[bt + 4] = 0; // group node
    buf[bt + 5] = 0; // leaf level
    buf[bt + 6..bt + 8].copy_from_slice(&0u16.to_le_bytes()); // 0 entries
    buf[bt + 8..bt + 16].copy_from_slice(&u64::MAX.to_le_bytes());
    buf[bt + 16..bt + 24].copy_from_slice(&u64::MAX.to_le_bytes());

    // Minimal local heap at 0x300.
    let lh = lheap_addr as usize;
    buf[lh..lh + 4].copy_from_slice(b"HEAP");
    buf[lh + 4] = 0;
    buf[lh + 8..lh + 16].copy_from_slice(&32u64.to_le_bytes()); // data segment size
    buf[lh + 16..lh + 24].copy_from_slice(&u64::MAX.to_le_bytes()); // free list head
    buf[lh + 24..lh + 32].copy_from_slice(&(lheap_addr + 32).to_le_bytes()); // data addr

    let mut app = Hdf5Appender::open(Cursor::new(buf)).unwrap();
    assert_eq!(app.superblock_version(), 0);
    assert!(app.is_read_only());
    assert!(app
        .set_attribute("/", &AttributeBuilder::scalar("k", 1_i32).unwrap())
        .is_err());
}

#[test]
fn ochk_fallback_eviction_replaces_attribute_without_duplication() {
    // Track creation order so hdr_len=6 and cont_msg_len=22. Chunk 1 (OCHK)
    // holds a 27-byte attribute "k" (rem=5<6) plus a continuation to chunk 2
    // (non_nil=2), forcing fallback eviction of "big" in chunk 0.
    fn push_v2_msg(out: &mut Vec<u8>, tid: u8, co: u16, payload: &[u8]) {
        out.push(tid);
        out.extend_from_slice(&(payload.len() as u16).to_le_bytes());
        out.push(0);
        out.extend_from_slice(&co.to_le_bytes());
        out.extend_from_slice(payload);
    }

    let mut k_payload = Vec::new();
    k_payload.push(2); // version 2
    k_payload.push(0); // flags
    k_payload.extend_from_slice(&1u16.to_le_bytes()); // name_size = 1 ("k")
    k_payload.extend_from_slice(&8u16.to_le_bytes()); // dt_size = 8
    k_payload.extend_from_slice(&4u16.to_le_bytes()); // ds_size = 4
    k_payload.push(b'k');
    k_payload.extend_from_slice(&[0x15, 0, 0, 0, 1, 0, 0, 0]); // opaque, 1 byte
    k_payload.extend_from_slice(&[2, 0, 0, 2]); // dataspace v2, rank=0, null
    assert_eq!(k_payload.len(), 21);

    let big_plan =
        fixed_string_attr_payload_for_test("big", b"abcdefghijklmnopqrstuvwxyz0123456789ABCD");

    let root_addr = 48u64;
    let mut ochk2_body = Vec::new();
    push_v2_msg(&mut ochk2_body, 0x0a, 0, &[0, 0]); // MSG_GROUP_INFO
    let mut ochk2 = Vec::new();
    ochk2.extend_from_slice(b"OCHK");
    ochk2.extend_from_slice(&ochk2_body);
    let ochk2_sum = jenkins_lookup3(&ochk2);
    ochk2.extend_from_slice(&ochk2_sum.to_le_bytes());

    let mut ochk1_body = Vec::new();
    push_v2_msg(&mut ochk1_body, 0x0c, 1, &k_payload);
    let cont2_pos = ochk1_body.len();
    push_v2_msg(&mut ochk1_body, 0x10, 0, &[0u8; 16]);
    let ochk1_len = 4 + ochk1_body.len() + 4;

    let mut ch0_body = Vec::new();
    let mut link_info = vec![0u8; 18];
    link_info[2..10].copy_from_slice(&u64::MAX.to_le_bytes());
    link_info[10..18].copy_from_slice(&u64::MAX.to_le_bytes());
    push_v2_msg(&mut ch0_body, 0x02, 0, &link_info);
    push_v2_msg(&mut ch0_body, 0x0c, 0, &big_plan);
    let cont1_pos = ch0_body.len();
    push_v2_msg(&mut ch0_body, 0x10, 0, &[0u8; 16]);
    let ch0_len = 4 + 1 + 1 + 1 + ch0_body.len() + 4;

    let ochk1_addr = root_addr + ch0_len as u64;
    let ochk2_addr = ochk1_addr + ochk1_len as u64;
    let eof = ochk2_addr + ochk2.len() as u64;

    ochk1_body[cont2_pos + 6..cont2_pos + 14].copy_from_slice(&ochk2_addr.to_le_bytes());
    ochk1_body[cont2_pos + 14..cont2_pos + 22].copy_from_slice(&(ochk2.len() as u64).to_le_bytes());
    let mut ochk1 = Vec::new();
    ochk1.extend_from_slice(b"OCHK");
    ochk1.extend_from_slice(&ochk1_body);
    let ochk1_sum = jenkins_lookup3(&ochk1);
    ochk1.extend_from_slice(&ochk1_sum.to_le_bytes());

    ch0_body[cont1_pos + 6..cont1_pos + 14].copy_from_slice(&ochk1_addr.to_le_bytes());
    ch0_body[cont1_pos + 14..cont1_pos + 22].copy_from_slice(&(ochk1.len() as u64).to_le_bytes());
    let mut ch0 = Vec::new();
    ch0.extend_from_slice(b"OHDR");
    ch0.push(2);
    ch0.push(0x04); // track_creation_order = true, 1-byte chunk0 len
    ch0.push(ch0_body.len() as u8);
    ch0.extend_from_slice(&ch0_body);
    let ch0_sum = jenkins_lookup3(&ch0);
    ch0.extend_from_slice(&ch0_sum.to_le_bytes());

    let mut sb = vec![0u8; 48];
    sb[..8].copy_from_slice(b"\x89HDF\r\n\x1a\n");
    sb[8] = 3;
    sb[9] = 8;
    sb[10] = 8;
    sb[20..28].copy_from_slice(&u64::MAX.to_le_bytes());
    sb[28..36].copy_from_slice(&eof.to_le_bytes());
    sb[36..44].copy_from_slice(&root_addr.to_le_bytes());
    let sb_sum = jenkins_lookup3(&sb[..44]);
    sb[44..48].copy_from_slice(&sb_sum.to_le_bytes());

    let mut file = sb;
    file.extend_from_slice(&ch0);
    file.extend_from_slice(&ochk1);
    file.extend_from_slice(&ochk2);

    let mut app = Hdf5Appender::open(Cursor::new(file)).unwrap();
    app.set_attribute("/", &AttributeBuilder::scalar("k", 42_i32).unwrap())
        .unwrap();
    app.set_attribute("/", &AttributeBuilder::scalar("k", 99_i32).unwrap())
        .unwrap();
    let out = app.finish().unwrap().into_inner();

    let r = Hdf5File::from_bytes(&out).unwrap();
    let raw_attrs = r.root_group().unwrap().raw_attributes().unwrap();
    let k_attrs: Vec<_> = raw_attrs
        .into_iter()
        .map(|a| a.into_parts().0)
        .filter(|a| a.name == "k")
        .collect();
    assert_eq!(k_attrs.len(), 1, "expected exactly 1 live 'k' attribute");
    assert_eq!(k_attrs[0].raw_data, 99_i32.to_le_bytes());
    assert!(r.root_group().unwrap().attribute("big").is_ok());
}

#[test]
fn reader_snapshot_refreshes_after_eof_growing_mutations() {
    let plan = Hdf5Builder::new()
        .attribute(AttributeBuilder::fixed_string(
            "note",
            "v0_initial_payload_padding",
        ))
        .dataset(
            DatasetBuilder::typed_data("x", vec![4], &[1_i32, 2, 3, 4])
                .unwrap()
                .max_shape(vec![UNLIMITED])
                .chunked(vec![2]),
        )
        .into_plan()
        .unwrap();
    let base = Hdf5Writer::new(Cursor::new(Vec::new()), WriteOptions::default())
        .finish(plan)
        .unwrap()
        .into_inner();
    let stale_snapshot = std::sync::Arc::new(hdf5_reader::storage::BytesStorage::new(base.clone()));
    let mut app = Hdf5Appender::open_with_storage(
        Cursor::new(base),
        stale_snapshot,
        AppenderOptions::default(),
    )
    .unwrap();
    app.set_attribute(
        "/",
        &AttributeBuilder::fixed_string(
            "note",
            "v1_much_longer_attribute_forcing_ochk_past_initial_eof_boundary",
        ),
    )
    .unwrap();
    app.set_attribute(
        "/",
        &AttributeBuilder::fixed_string(
            "note",
            "v2_even_longer_attribute_re_reading_live_ochk_metadata_safely",
        ),
    )
    .unwrap();
    app.write_slab(
        "x",
        &[4],
        &[2],
        &[5_i32.to_le_bytes(), 6_i32.to_le_bytes()].concat(),
    )
    .unwrap();
    let out = app.finish().unwrap().into_inner();
    let r = Hdf5File::from_bytes(&out).unwrap();
    assert_eq!(
        r.root_group()
            .unwrap()
            .attribute("note")
            .unwrap()
            .read_string()
            .unwrap(),
        "v2_even_longer_attribute_re_reading_live_ochk_metadata_safely"
    );
    assert_eq!(
        r.dataset("/x")
            .unwrap()
            .read_array::<i32>()
            .unwrap()
            .as_slice()
            .unwrap(),
        &[1, 2, 3, 4, 5, 6]
    );
}

fn fixed_string_attr_payload_for_test(name: &str, value: &[u8]) -> Vec<u8> {
    let mut buf = Vec::new();
    let name_b = [name.as_bytes(), &[0]].concat();
    let mut dt_b = vec![0x13, 0x00, 0x00, 0x00]; // fixed-length string class 3, v1
    dt_b.extend_from_slice(&(value.len() as u32).to_le_bytes());
    buf.push(3); // attr version 3
    buf.push(0); // flags
    buf.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
    buf.extend_from_slice(&(dt_b.len() as u16).to_le_bytes());
    buf.extend_from_slice(&4u16.to_le_bytes()); // scalar v2 dataspace
    buf.push(0); // utf8 encoding
    buf.extend_from_slice(&name_b);
    buf.extend_from_slice(&dt_b);
    buf.extend_from_slice(&[2, 0, 0, 0]); // v2 scalar dataspace
    buf.extend_from_slice(value);
    buf
}

fn assert_ref_count_in_raw_ohdr(file: &[u8], ohdr_addr: u64, expected_ref_count: u32) {
    let start = ohdr_addr as usize;
    assert_eq!(&file[start..start + 4], b"OHDR");
    assert_eq!(file[start + 4], 2);
    let flags = file[start + 5];
    let size_w = 1usize << usize::from(flags & 0x03);
    let mut off = start + 6;
    if (flags & 0x20) != 0 {
        off += 16;
    }
    if (flags & 0x10) != 0 {
        off += 4;
    }
    let mut len_bytes = [0u8; 8];
    len_bytes[..size_w].copy_from_slice(&file[off..off + size_w]);
    let chunk0_len = u64::from_le_bytes(len_bytes) as usize;
    off += size_w;
    let body = &file[off..off + chunk0_len];
    let hdr_len = if (flags & 0x04) != 0 { 6usize } else { 4usize };
    let chk_end = off + chunk0_len;
    let stored_sum = u32::from_le_bytes(file[chk_end..chk_end + 4].try_into().unwrap());
    assert_eq!(jenkins_lookup3(&file[start..chk_end]), stored_sum);

    let mut pos = 0usize;
    let mut found = None;
    while pos + hdr_len <= body.len() {
        let tid = body[pos];
        let sz = usize::from(u16::from_le_bytes([body[pos + 1], body[pos + 2]]));
        let p = &body[pos + hdr_len..pos + hdr_len + sz];
        if tid == 0x16 {
            assert_eq!(p.len(), 5);
            assert_eq!(p[0], 0);
            found = Some(u32::from_le_bytes(p[1..5].try_into().unwrap()));
        }
        pos += hdr_len + sz;
    }
    assert_eq!(found, Some(expected_ref_count));
}

#[test]
#[ignore = "requires H5W_ORACLE_DIR containing libhdf5-generated fixtures"]
fn libhdf5_oracle_links_and_appender() {
    let dir = std::path::PathBuf::from(
        std::env::var("H5W_ORACLE_DIR").expect("H5W_ORACLE_DIR must be set"),
    );

    // 1. Open libhdf5 superblock v0/v1 files (EARLIEST & indexed_K) read-only.
    for name in ["v0_earliest.h5", "v1_indexed.h5"] {
        let f = std::fs::File::open(dir.join(name)).unwrap();
        let mut app = Hdf5Appender::open_file_with_options(f, Default::default()).unwrap();
        assert!(app.is_read_only(), "{name} should open read-only");
        assert!(app.dataset_info("grid").is_some(), "{name} missing grid");
        let grid = app.dataset_info("grid").unwrap();
        assert_eq!(grid.shape, vec![4, 6]);
        assert!(!grid.filters.is_empty(), "{name} should retain v1 filters");
        assert!(
            grid.attribute("v1_attr").is_some(),
            "{name} missing v1_attr"
        );
        assert!(app.write_slab("grid", &[0, 0], &[1, 1], &[0u8; 4]).is_err());
    }

    // 2. Open libhdf5 SOHM file (shared attribute messages & datatypes).
    {
        let sohm_bytes = std::fs::read(dir.join("sohm.h5")).unwrap();
        let app = Hdf5Appender::open(Cursor::new(sohm_bytes)).unwrap();
        let d1 = app.dataset_info("ds1").expect("sohm ds1 missing");
        let d2 = app.dataset_info("ds2").expect("sohm ds2 missing");
        assert!(
            d1.attribute("shared_note").is_some(),
            "ds1 missing SOHM attr"
        );
        assert!(
            d2.attribute("shared_note").is_some(),
            "ds2 missing SOHM attr"
        );
    }

    // 3. Open & mutate libhdf5 libver='latest' layout v4 datasets.
    {
        let mut latest = std::fs::read(dir.join("latest_v4.h5")).unwrap();
        let tmp = dir.join("latest_v4_mutated.h5");
        std::fs::write(&tmp, &latest).unwrap();
        let rw = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&tmp)
            .unwrap();
        let mut app = Hdf5Appender::open_file_with_options(rw, Default::default()).unwrap();
        assert_eq!(app.superblock_version(), 3);
        let one_row_i32: Vec<u8> = [100_i32, 101, 102, 103]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        app.write_slab("single_unfilt", &[0, 0], &[1, 4], &one_row_i32)
            .unwrap();
        app.write_slab("single_filt", &[0, 0], &[1, 4], &one_row_i32)
            .unwrap();
        app.write_slab("implicit_ds", &[0, 0], &[1, 4], &one_row_i32)
            .unwrap();
        app.write_slab("fixed_arr_unfilt", &[0, 0], &[1, 4], &one_row_i32)
            .unwrap();
        app.write_slab("fixed_arr_filt", &[0, 0], &[1, 4], &one_row_i32)
            .unwrap();
        // Verify discovery of ExtensibleArray and BTreeV2 datasets.
        assert!(app.dataset_info("ext_arr_ds").is_some());
        assert!(app.dataset_info("btree_v2_ds").is_some());
        // Same-size unfiltered in-place overwrite on ExtensibleArray and BTreeV2.
        app.write_slab("ext_arr_ds", &[0, 0], &[1, 4], &one_row_i32)
            .unwrap();
        app.write_slab("btree_v2_ds", &[0, 0], &[1, 4], &one_row_i32)
            .unwrap();
        drop(app.finish().unwrap());
        latest.clear();
    }

    // 4. Emit links + refs + OCHK mutated file for external h5dump/h5ls/h5stat checks.
    {
        let target_plan = Hdf5Builder::new()
            .dataset(DatasetBuilder::typed_data("target", vec![3], &[10_i32, 20, 30]).unwrap())
            .into_plan()
            .unwrap();
        let target_bytes = Hdf5Writer::new(Cursor::new(Vec::new()), WriteOptions::default())
            .finish(target_plan)
            .unwrap()
            .into_inner();
        std::fs::write(dir.join("ext_target.h5"), target_bytes).unwrap();

        let data: Vec<i32> = (0..20).collect();
        let plan = Hdf5Builder::new()
            .dataset(
                DatasetBuilder::typed_data("grp/grid", vec![4, 5], &data)
                    .unwrap()
                    .attribute(AttributeBuilder::fixed_string(
                        "long_note",
                        "abcdefghijklmnopqrstuvwxyz0123456789abcdefghijklmnopqrstuvwxyz",
                    )),
            )
            .link(LinkBuilder::hard("grid_alias", "grp/grid"))
            .link(LinkBuilder::hard("nested/grid_alias_2", "grp/grid"))
            .link(LinkBuilder::hard("grp_alias", "grp"))
            .link(LinkBuilder::soft("soft_grid", "/grp/grid"))
            .link(LinkBuilder::external(
                "ext_grid",
                "ext_target.h5",
                "/target",
            ))
            .dataset(
                DatasetBuilder::object_reference_data(
                    "obj_refs",
                    vec![2],
                    vec!["grp/grid".to_string(), "grid_alias".to_string()],
                )
                .unwrap(),
            )
            .dataset(
                DatasetBuilder::region_reference_data(
                    "reg_refs",
                    vec![2],
                    vec![
                        RegionReferenceTarget::hyperslab("grp/grid", vec![1, 2], vec![2, 2]),
                        RegionReferenceTarget::points("grp/grid", vec![vec![0, 1], vec![3, 4]]),
                    ],
                )
                .unwrap(),
            )
            .into_plan()
            .unwrap();
        let bytes = Hdf5Writer::new(Cursor::new(Vec::new()), WriteOptions::default())
            .finish(plan)
            .unwrap()
            .into_inner();
        let mut app = Hdf5Appender::open(Cursor::new(bytes)).unwrap();
        app.set_attribute(
            "grp/grid",
            &AttributeBuilder::fixed_string("units", "kelvin"),
        )
        .unwrap();
        app.set_attribute(
            "grp/grid",
            &AttributeBuilder::fixed_string("units", "degrees_kelvin_updated"),
        )
        .unwrap();
        let out = app.finish().unwrap().into_inner();
        std::fs::write(dir.join("links_and_refs.h5"), out).unwrap();
    }
}

#[test]
fn rename_link_cross_group_relocating_ancestor_with_free_space_and_padding() {
    for n_pad in [0usize, 1, 8] {
        let mut builder = Hdf5Builder::new()
            .dataset(DatasetBuilder::typed_data("x", vec![4], &[10_i32, 20, 30, 40]).unwrap())
            .dataset(DatasetBuilder::typed_data("g/y", vec![2], &[7_i32, 8]).unwrap());
        for i in 0..n_pad {
            builder = builder.dataset(
                DatasetBuilder::typed_data(&format!("pad_{i}"), vec![1], &[i as i32]).unwrap(),
            );
        }
        let plan = builder.into_plan().unwrap();
        let base = Hdf5Writer::new(Cursor::new(Vec::new()), WriteOptions::default())
            .finish(plan)
            .unwrap()
            .into_inner();

        let mut app = Hdf5Appender::open_with_options(
            Cursor::new(base),
            AppenderOptions {
                free_space: hdf5_writer::FreeSpaceConfig {
                    enabled: true,
                    ..hdf5_writer::FreeSpaceConfig::default()
                },
                ..AppenderOptions::default()
            },
        )
        .unwrap();

        // Relocates root header "" while creating "newdir" and reuses free space.
        app.rename_link("x", "newdir/x").unwrap();
        // Relocates intermediate group "g" while creating "g/sub".
        app.rename_link("g/y", "g/sub/y").unwrap();

        let out = app.finish_verified().unwrap().into_inner();
        let reopened = Hdf5File::from_bytes(&out).unwrap();
        let root = reopened.root_group().unwrap();
        assert!(root.datasets().unwrap().iter().all(|d| d.name() != "x"));
        assert!(root.groups().unwrap().iter().any(|g| g.name() == "newdir"));
        assert!(reopened.dataset("/x").is_err());
        assert_eq!(
            reopened
                .dataset("/newdir/x")
                .unwrap()
                .read_array::<i32>()
                .unwrap()
                .as_slice()
                .unwrap(),
            &[10, 20, 30, 40]
        );
        assert!(reopened.dataset("/g/y").is_err());
        assert_eq!(
            reopened
                .dataset("/g/sub/y")
                .unwrap()
                .read_array::<i32>()
                .unwrap()
                .as_slice()
                .unwrap(),
            &[7, 8]
        );
        for i in 0..n_pad {
            assert_eq!(
                reopened
                    .dataset(&format!("/pad_{i}"))
                    .unwrap()
                    .read_array::<i32>()
                    .unwrap()
                    .as_slice()
                    .unwrap(),
                &[i as i32]
            );
        }
    }
}

#[test]
fn create_group_runs_under_mutation_guard_and_updates_superblock_immediately() {
    let plan = Hdf5Builder::new()
        .dataset(DatasetBuilder::typed_data("x", vec![2], &[1_i32, 2]).unwrap())
        .into_plan()
        .unwrap();
    let base = Hdf5Writer::new(Cursor::new(Vec::new()), WriteOptions::default())
        .finish(plan)
        .unwrap()
        .into_inner();

    let mut sb_before = [0u8; 48];
    sb_before.copy_from_slice(&base[..48]);
    let eof_before = u64::from_le_bytes(sb_before[28..36].try_into().unwrap());
    let root_before = u64::from_le_bytes(sb_before[36..44].try_into().unwrap());

    let mut app = Hdf5Appender::open(Cursor::new(base)).unwrap();
    app.create_group("a/b").unwrap();

    // Superblock on disk must already reflect the new root header and EOF before finish().
    let mut sb_mid = [0u8; 48];
    app.read_raw_range(0, &mut sb_mid).unwrap();
    let consistency_mid = sb_mid[11];
    let eof_mid = u64::from_le_bytes(sb_mid[28..36].try_into().unwrap());
    let root_mid = u64::from_le_bytes(sb_mid[36..44].try_into().unwrap());
    assert_eq!(
        consistency_mid, 0,
        "mutation guard must clear write-access flag"
    );
    assert_ne!(root_mid, root_before, "superblock root address must update");
    assert!(eof_mid > eof_before, "superblock EOF must advance");

    let mut mid_bytes = vec![0u8; eof_mid as usize];
    app.read_raw_range(0, &mut mid_bytes).unwrap();
    let mid_file = Hdf5File::from_bytes(&mid_bytes).unwrap();
    assert!(mid_file.group("/a/b").is_ok());

    let final_bytes = app.finish_verified().unwrap().into_inner();
    let final_file = Hdf5File::from_bytes(&final_bytes).unwrap();
    assert!(final_file.group("/a/b").is_ok());
}

#[test]
fn create_group_and_rename_link_reject_collisions_and_empty_segments_without_mutating() {
    let plan = Hdf5Builder::new()
        .dataset(DatasetBuilder::typed_data("x", vec![2], &[1_i32, 2]).unwrap())
        .dataset(DatasetBuilder::typed_data("y", vec![2], &[3_i32, 4]).unwrap())
        .link(LinkBuilder::soft("s", "/x"))
        .into_plan()
        .unwrap();
    let base = Hdf5Writer::new(Cursor::new(Vec::new()), WriteOptions::default())
        .finish(plan)
        .unwrap()
        .into_inner();
    let eof_before = u64::from_le_bytes(base[28..36].try_into().unwrap());
    let root_before = u64::from_le_bytes(base[36..44].try_into().unwrap());

    let mut app = Hdf5Appender::open(Cursor::new(base)).unwrap();

    // Dataset and non-group link collisions must fail cleanly before mutating disk.
    for bad in ["x", "x/b", "s", "s/b", "a//b"] {
        assert!(
            app.create_group(bad).is_err(),
            "create_group({bad:?}) must be rejected"
        );
    }
    for (src, dst) in [
        ("y", "x/b/y"),
        ("y", "s/b/y"),
        ("y", "s"),
        ("y", "a//b/y"),
        ("a//b", "z"),
    ] {
        assert!(
            app.rename_link(src, dst).is_err(),
            "rename_link({src:?}, {dst:?}) must be rejected"
        );
    }

    // Superblock, consistency_flags, EOF, and root address must remain untouched.
    let mut sb_mid = [0u8; 48];
    app.read_raw_range(0, &mut sb_mid).unwrap();
    assert_eq!(sb_mid[11], 0);
    assert_eq!(
        u64::from_le_bytes(sb_mid[28..36].try_into().unwrap()),
        eof_before
    );
    assert_eq!(
        u64::from_le_bytes(sb_mid[36..44].try_into().unwrap()),
        root_before
    );

    // Subsequent valid mutations must succeed (mutation_failed was not poisoned).
    app.create_group("valid/sub").unwrap();
    app.rename_link("y", "valid/sub/y").unwrap();
    let out = app.finish_verified().unwrap().into_inner();
    let reopened = Hdf5File::from_bytes(&out).unwrap();
    assert_eq!(
        reopened
            .dataset("/x")
            .unwrap()
            .read_array::<i32>()
            .unwrap()
            .as_slice()
            .unwrap(),
        &[1, 2]
    );
    assert_eq!(
        reopened
            .dataset("/valid/sub/y")
            .unwrap()
            .read_array::<i32>()
            .unwrap()
            .as_slice()
            .unwrap(),
        &[3, 4]
    );
    assert!(reopened.dataset("/y").is_err());
}

#[test]
fn v4_single_chunk_shrink_resize_masks_tail_without_resurrection() {
    let init: Vec<i32> = (1..=12).collect();
    let plan = Hdf5Builder::new()
        .dataset(
            DatasetBuilder::typed_data("single", vec![4, 3], &init)
                .unwrap()
                .max_shape(vec![4, 3])
                .chunked(vec![4, 3])
                .fill_value((-77_i32).to_le_bytes().to_vec())
                .filter(FilterDescription {
                    id: FILTER_DEFLATE,
                    name: None,
                    client_data: vec![3],
                }),
        )
        .into_plan()
        .unwrap();
    let bytes = Hdf5Writer::new(
        Cursor::new(Vec::new()),
        WriteOptions::default().with_chunk_index_format(ChunkIndexFormat::V4SingleChunk),
    )
    .finish(plan)
    .unwrap()
    .into_inner();

    let mut app = Hdf5Appender::open(Cursor::new(bytes)).unwrap();
    app.resize_dataset_shape("/single", &[2, 2]).unwrap();
    app.resize_dataset_shape("/single", &[4, 3]).unwrap();
    let out = app.finish_verified().unwrap().into_inner();

    let r = Hdf5File::from_bytes(&out).unwrap();
    let got = r.dataset("/single").unwrap().read_array::<i32>().unwrap();
    assert_eq!(got.shape(), &[4, 3]);
    assert_eq!(
        got.as_slice().unwrap(),
        &[1, 2, -77, 4, 5, -77, -77, -77, -77, -77, -77, -77]
    );

    // Shrink to zero elements along axis 0, then regrow: every element must read fill value.
    let mut app2 = Hdf5Appender::open(Cursor::new(out)).unwrap();
    app2.resize_dataset_shape("/single", &[0, 3]).unwrap();
    app2.resize_dataset_shape("/single", &[2, 3]).unwrap();
    let out2 = app2.finish_verified().unwrap().into_inner();
    let r2 = Hdf5File::from_bytes(&out2).unwrap();
    let got2 = r2.dataset("/single").unwrap().read_array::<i32>().unwrap();
    assert_eq!(got2.shape(), &[2, 3]);
    assert_eq!(got2.as_slice().unwrap(), &[-77, -77, -77, -77, -77, -77]);
}
