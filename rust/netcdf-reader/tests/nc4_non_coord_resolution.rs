#![cfg(feature = "netcdf4")]

use hdf5_reader::checksum::jenkins_lookup3;
use hdf5_reader::ChunkCacheAutoPolicy;
use netcdf_reader::{
    BatchPolicy, BatchValue, NcFile, NcSliceInfo, NcSliceInfoElem, NcType, ReadRequest,
};

fn write_ohdr_v2(msgs: &[(u8, Vec<u8>)]) -> Vec<u8> {
    let mut body = Vec::new();
    for (mtype, payload) in msgs {
        body.push(*mtype);
        body.extend_from_slice(&(payload.len() as u16).to_le_bytes());
        body.push(0); // flags
        body.extend_from_slice(payload);
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"OHDR");
    out.push(2); // version
    out.push(1); // flags: 2-byte chunk0 size
    out.extend_from_slice(&(body.len() as u16).to_le_bytes());
    out.extend_from_slice(&body);
    let ck = jenkins_lookup3(&out);
    out.extend_from_slice(&ck.to_le_bytes());
    out
}

fn write_superblock_v2(buf: &mut [u8], root_addr: u64, eof: u64) {
    let mut sb = Vec::with_capacity(48);
    sb.extend_from_slice(&[0x89, b'H', b'D', b'F', 0x0d, 0x0a, 0x1a, 0x0a]);
    sb.push(2); // version
    sb.push(8); // offset size
    sb.push(8); // length size
    sb.push(0); // consistency flags
    sb.extend_from_slice(&0u64.to_le_bytes()); // base
    sb.extend_from_slice(&u64::MAX.to_le_bytes()); // ext
    sb.extend_from_slice(&eof.to_le_bytes());
    sb.extend_from_slice(&root_addr.to_le_bytes());
    let ck = jenkins_lookup3(&sb);
    sb.extend_from_slice(&ck.to_le_bytes());
    buf[..48].copy_from_slice(&sb);
}

fn i32_le_datatype_msg() -> Vec<u8> {
    let mut dt = Vec::new();
    dt.extend_from_slice(&[0x10, 0x08, 0x00, 0x00]); // class 0 (fixed), v1, LE, signed
    dt.extend_from_slice(&4u32.to_le_bytes());
    dt.extend_from_slice(&0u16.to_le_bytes());
    dt.extend_from_slice(&32u16.to_le_bytes());
    dt
}

fn f32_le_datatype_msg() -> Vec<u8> {
    let mut dt = Vec::new();
    dt.extend_from_slice(&[0x21, 0x20, 0x00, 0x00]); // class 1 (float), v1, LE
    dt.extend_from_slice(&4u32.to_le_bytes());
    dt.extend_from_slice(&0u16.to_le_bytes());
    dt.extend_from_slice(&32u16.to_le_bytes());
    dt.extend_from_slice(&23u8.to_le_bytes()); // exp loc
    dt.extend_from_slice(&8u8.to_le_bytes()); // exp size
    dt.extend_from_slice(&0u8.to_le_bytes()); // mant loc
    dt.extend_from_slice(&23u8.to_le_bytes()); // mant size
    dt.extend_from_slice(&127u32.to_le_bytes()); // exp bias
    dt
}

fn simple_1d_dataspace_msg(len: u64) -> Vec<u8> {
    let mut ds = vec![2, 1, 0, 0];
    ds.extend_from_slice(&len.to_le_bytes());
    ds
}

fn link_msg(name: &str, target_addr: u64) -> Vec<u8> {
    let mut link = vec![1, 0, name.len() as u8];
    link.extend_from_slice(name.as_bytes());
    link.extend_from_slice(&target_addr.to_le_bytes());
    link
}

fn fixed_ascii_attr_msg(name: &str, value: &str) -> Vec<u8> {
    let mut m = Vec::new();
    m.push(3); // version 3
    m.push(0); // flags
    m.extend_from_slice(&(name.len() as u16 + 1).to_le_bytes());
    m.extend_from_slice(&8u16.to_le_bytes()); // datatype size
    m.extend_from_slice(&4u16.to_le_bytes()); // dataspace size (scalar v2)
    m.push(0); // UTF-8
    m.extend_from_slice(name.as_bytes());
    m.push(0);
    // fixed string datatype (version 1, class 3, nullpad=1, ascii=0)
    m.extend_from_slice(&[0x13, 0x01, 0x00, 0x00]);
    m.extend_from_slice(&(value.len() as u32).to_le_bytes());
    // scalar dataspace v2
    m.extend_from_slice(&[2, 0, 0, 0]);
    m.extend_from_slice(value.as_bytes());
    m
}

fn dim_list_attr_msg(scale_addrs: &[u64]) -> Vec<u8> {
    let name = "DIMENSION_LIST";
    let ds_size = 12usize; // v2 1D dataspace (4 + 8)
    let dt_size = 16usize; // vlen header (8) + base ref dt (8)
    let mut m = Vec::new();
    m.push(3); // version 3
    m.push(0); // flags
    m.extend_from_slice(&(name.len() as u16 + 1).to_le_bytes());
    m.extend_from_slice(&(dt_size as u16).to_le_bytes());
    m.extend_from_slice(&(ds_size as u16).to_le_bytes());
    m.push(0); // encoding
    m.extend_from_slice(name.as_bytes());
    m.push(0);
    // vlen datatype: class 9 (vlen), v1, sequence type=0
    m.extend_from_slice(&[0x19, 0x00, 0x00, 0x00]);
    m.extend_from_slice(&16u32.to_le_bytes()); // vlen struct size on disk
                                               // base type: object reference (class 7, v1, object ref = 0)
    m.extend_from_slice(&[0x17, 0x00, 0x00, 0x00]);
    m.extend_from_slice(&8u32.to_le_bytes());
    // 1D dataspace v2 with len = scale_addrs.len()
    m.extend_from_slice(&[2, 1, 0, 0]);
    m.extend_from_slice(&(scale_addrs.len() as u64).to_le_bytes());
    // vlen entries are filled later once gcol is written; placeholder here
    m.resize(m.len() + scale_addrs.len() * 16, 0);
    m
}

fn deflate_filter_pipeline_msg(level: u32) -> Vec<u8> {
    // Filter pipeline message (0x0B) version 2:
    // version=2, num_filters=1, id=1 (deflate), flags=0, num_client_data=1, client_data=[level]
    let mut m = vec![2, 1];
    m.extend_from_slice(&1u16.to_le_bytes()); // filter id = 1 (DEFLATE)
    m.extend_from_slice(&0u16.to_le_bytes()); // flags
    m.extend_from_slice(&1u16.to_le_bytes()); // num_client_data
    m.extend_from_slice(&level.to_le_bytes());
    m
}

fn zlib_stored_block(raw: &[u8]) -> Vec<u8> {
    // Valid zlib stream (RFC 1950 + RFC 1951 stored block, no compression).
    let mut out = Vec::with_capacity(raw.len() + 11);
    out.extend_from_slice(&[0x78, 0x01]); // CMF/FLG (deflate, fastest, FCHECK ok)
    out.push(0x01); // BFINAL=1, BTYPE=00 (stored)
    let len = raw.len() as u16;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(&(!len).to_le_bytes());
    out.extend_from_slice(raw);
    // Adler-32
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for &b in raw {
        s1 = (s1 + u32::from(b)) % 65521;
        s2 = (s2 + s1) % 65521;
    }
    let adler = (s2 << 16) | s1;
    out.extend_from_slice(&adler.to_be_bytes());
    out
}

fn write_chunked_1d_btree(
    buf: &mut [u8],
    btree_addr: u64,
    payload_start: u64,
    chunk_elems: u32,
    chunks: &[Vec<u8>],
) -> u64 {
    let mut tree = Vec::new();
    tree.extend_from_slice(b"TREE");
    tree.push(1); // raw data
    tree.push(0); // level 0
    tree.extend_from_slice(&(chunks.len() as u16).to_le_bytes());
    tree.extend_from_slice(&u64::MAX.to_le_bytes());
    tree.extend_from_slice(&u64::MAX.to_le_bytes());

    let mut cursor = payload_start;
    for (cid, chunk_bytes) in chunks.iter().enumerate() {
        let off = (cid as u64) * u64::from(chunk_elems);
        tree.extend_from_slice(&(chunk_bytes.len() as u32).to_le_bytes());
        tree.extend_from_slice(&0u32.to_le_bytes()); // filter_mask
        tree.extend_from_slice(&off.to_le_bytes());
        tree.extend_from_slice(&0u64.to_le_bytes());
        tree.extend_from_slice(&cursor.to_le_bytes());
        buf[cursor as usize..cursor as usize + chunk_bytes.len()].copy_from_slice(chunk_bytes);
        cursor += chunk_bytes.len() as u64;
    }
    let total_elems = (chunks.len() as u64) * u64::from(chunk_elems);
    tree.extend_from_slice(&0u32.to_le_bytes());
    tree.extend_from_slice(&0u32.to_le_bytes());
    tree.extend_from_slice(&total_elems.to_le_bytes());
    tree.extend_from_slice(&0u64.to_le_bytes());
    buf[btree_addr as usize..btree_addr as usize + tree.len()].copy_from_slice(&tree);
    cursor
}

/// Build an NC4 HDF5 file with:
/// - root hidden dim scale `/x` (size 4, contiguous) + `/_nc4_non_coord_x` (f32, 2 chunks, deflate(4))
/// - root coord var `/y` (f32, size 4, 1 chunk)
/// - subgroup `/g` with hidden dim scale `/g/x` (size 4) + `/g/_nc4_non_coord_x` (f32, 2 chunks, deflate(6))
fn build_non_coord_nc4_fixture() -> Vec<u8> {
    let root_addr = 64u64;
    let g_addr = 320u64;
    let x_scale_addr = 576u64;
    let x_var_addr = 896u64;
    let y_coord_addr = 1344u64;
    let gx_scale_addr = 1792u64;
    let gx_var_addr = 2112u64;

    let gcol_addr = 2560u64;
    let x_var_btree = 3072u64;
    let y_coord_btree = 3584u64;
    let gx_var_btree = 4096u64;
    let data_start = 4608u64;

    let mut buf = vec![0u8; 16384];

    // Write global heap collection for DIMENSION_LIST references:
    // index 1 -> x_scale_addr, index 2 -> y_coord_addr, index 3 -> gx_scale_addr
    let mut gcol = Vec::new();
    gcol.extend_from_slice(b"GCOL");
    gcol.push(1); // version
    gcol.extend_from_slice(&[0, 0, 0]);
    let mut objs = Vec::new();
    for (idx, addr) in [
        (1u16, x_scale_addr),
        (2u16, y_coord_addr),
        (3u16, gx_scale_addr),
    ] {
        objs.extend_from_slice(&idx.to_le_bytes());
        objs.extend_from_slice(&1u16.to_le_bytes()); // refcount
        objs.extend_from_slice(&0u32.to_le_bytes()); // reserved
        objs.extend_from_slice(&8u64.to_le_bytes()); // size
        objs.extend_from_slice(&addr.to_le_bytes());
    }
    let col_size = 16 + objs.len() as u64;
    gcol.extend_from_slice(&col_size.to_le_bytes());
    gcol.extend_from_slice(&objs);
    buf[gcol_addr as usize..gcol_addr as usize + gcol.len()].copy_from_slice(&gcol);

    // Helper to patch DIMENSION_LIST vlen entry
    let make_dim_list = |obj_idx: u16| -> Vec<u8> {
        let mut msg = dim_list_attr_msg(&[0]);
        let off = msg.len() - 16;
        msg[off..off + 4].copy_from_slice(&1u32.to_le_bytes()); // seq len = 1
        msg[off + 4..off + 12].copy_from_slice(&gcol_addr.to_le_bytes());
        msg[off + 12..off + 14].copy_from_slice(&obj_idx.to_le_bytes());
        msg[off + 14..off + 16].copy_from_slice(&0u16.to_le_bytes());
        msg
    };

    // Chunks for root `_nc4_non_coord_x`: 2 chunks of 2 f32s ([10.0, 20.0], [30.0, 40.0]) with deflate
    let c0_raw: Vec<u8> = [10.0f32, 20.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let c1_raw: Vec<u8> = [30.0f32, 40.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut cursor = write_chunked_1d_btree(
        &mut buf,
        x_var_btree,
        data_start,
        2,
        &[zlib_stored_block(&c0_raw), zlib_stored_block(&c1_raw)],
    );

    // Chunks for root `y`: 1 chunk of 4 f32s ([1.0, 2.0, 3.0, 4.0])
    let y_raw: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    cursor = write_chunked_1d_btree(&mut buf, y_coord_btree, cursor, 4, &[y_raw]);

    // Chunks for `g/_nc4_non_coord_x`: 2 chunks of 2 f32s ([100.0, 200.0], [300.0, 400.0]) with deflate
    let gc0_raw: Vec<u8> = [100.0f32, 200.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let gc1_raw: Vec<u8> = [300.0f32, 400.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    cursor = write_chunked_1d_btree(
        &mut buf,
        gx_var_btree,
        cursor,
        2,
        &[zlib_stored_block(&gc0_raw), zlib_stored_block(&gc1_raw)],
    );

    // Hidden scale payloads (zeroed i32[4])
    let x_scale_data_addr = cursor;
    cursor += 16;
    let gx_scale_data_addr = cursor;
    let eof = cursor + 16;

    let mut contig_x = vec![3, 1];
    contig_x.extend_from_slice(&x_scale_data_addr.to_le_bytes());
    contig_x.extend_from_slice(&16u64.to_le_bytes());

    let mut contig_gx = vec![3, 1];
    contig_gx.extend_from_slice(&gx_scale_data_addr.to_le_bytes());
    contig_gx.extend_from_slice(&16u64.to_le_bytes());

    let mut chunk_2 = vec![3, 2, 2];
    chunk_2.extend_from_slice(&x_var_btree.to_le_bytes());
    chunk_2.extend_from_slice(&2u32.to_le_bytes());
    chunk_2.extend_from_slice(&4u32.to_le_bytes());

    let mut chunk_y = vec![3, 2, 2];
    chunk_y.extend_from_slice(&y_coord_btree.to_le_bytes());
    chunk_y.extend_from_slice(&4u32.to_le_bytes());
    chunk_y.extend_from_slice(&4u32.to_le_bytes());

    let mut chunk_gx = vec![3, 2, 2];
    chunk_gx.extend_from_slice(&gx_var_btree.to_le_bytes());
    chunk_gx.extend_from_slice(&2u32.to_le_bytes());
    chunk_gx.extend_from_slice(&4u32.to_le_bytes());

    let x_scale_hdr = write_ohdr_v2(&[
        (0x01, simple_1d_dataspace_msg(4)),
        (0x03, i32_le_datatype_msg()),
        (0x08, contig_x),
        (0x0C, fixed_ascii_attr_msg("CLASS", "DIMENSION_SCALE")),
        (
            0x0C,
            fixed_ascii_attr_msg(
                "NAME",
                "This is a netCDF dimension but not a netCDF variable.",
            ),
        ),
    ]);
    let x_var_hdr = write_ohdr_v2(&[
        (0x01, simple_1d_dataspace_msg(4)),
        (0x03, f32_le_datatype_msg()),
        (0x08, chunk_2),
        (0x0B, deflate_filter_pipeline_msg(4)),
        (0x0C, make_dim_list(2)), // uses dim y (index 2)
    ]);
    let y_coord_hdr = write_ohdr_v2(&[
        (0x01, simple_1d_dataspace_msg(4)),
        (0x03, f32_le_datatype_msg()),
        (0x08, chunk_y),
        (0x0C, fixed_ascii_attr_msg("CLASS", "DIMENSION_SCALE")),
        (0x0C, fixed_ascii_attr_msg("NAME", "y")),
    ]);
    let gx_scale_hdr = write_ohdr_v2(&[
        (0x01, simple_1d_dataspace_msg(4)),
        (0x03, i32_le_datatype_msg()),
        (0x08, contig_gx),
        (0x0C, fixed_ascii_attr_msg("CLASS", "DIMENSION_SCALE")),
        (
            0x0C,
            fixed_ascii_attr_msg(
                "NAME",
                "This is a netCDF dimension but not a netCDF variable.",
            ),
        ),
    ]);
    let gx_var_hdr = write_ohdr_v2(&[
        (0x01, simple_1d_dataspace_msg(4)),
        (0x03, f32_le_datatype_msg()),
        (0x08, chunk_gx),
        (0x0B, deflate_filter_pipeline_msg(6)),
        (0x0C, make_dim_list(2)), // uses dim y (index 2)
    ]);

    let g_hdr = write_ohdr_v2(&[
        (0x06, link_msg("x", gx_scale_addr)),
        (0x06, link_msg("_nc4_non_coord_x", gx_var_addr)),
    ]);
    let root_hdr = write_ohdr_v2(&[
        (0x06, link_msg("x", x_scale_addr)),
        (0x06, link_msg("_nc4_non_coord_x", x_var_addr)),
        (0x06, link_msg("y", y_coord_addr)),
        (0x06, link_msg("g", g_addr)),
        (
            0x0C,
            fixed_ascii_attr_msg("_NCProperties", "version=2,netcdf=4.9.0"),
        ),
    ]);

    buf[root_addr as usize..root_addr as usize + root_hdr.len()].copy_from_slice(&root_hdr);
    buf[g_addr as usize..g_addr as usize + g_hdr.len()].copy_from_slice(&g_hdr);
    buf[x_scale_addr as usize..x_scale_addr as usize + x_scale_hdr.len()]
        .copy_from_slice(&x_scale_hdr);
    buf[x_var_addr as usize..x_var_addr as usize + x_var_hdr.len()].copy_from_slice(&x_var_hdr);
    buf[y_coord_addr as usize..y_coord_addr as usize + y_coord_hdr.len()]
        .copy_from_slice(&y_coord_hdr);
    buf[gx_scale_addr as usize..gx_scale_addr as usize + gx_scale_hdr.len()]
        .copy_from_slice(&gx_scale_hdr);
    buf[gx_var_addr as usize..gx_var_addr as usize + gx_var_hdr.len()].copy_from_slice(&gx_var_hdr);

    buf.truncate(eof as usize);
    write_superblock_v2(&mut buf, root_addr, eof);
    buf
}

#[test]
fn nc4_non_coord_metadata_cache_manifests_and_coalesced_reads_resolve_backing_datasets() {
    let bytes = build_non_coord_nc4_fixture();
    let nc = NcFile::from_vec(bytes).unwrap();

    // Logical variable metadata resolves to f32 variables, not hidden i32 scales.
    assert_eq!(nc.variable("x").unwrap().dtype(), &NcType::Float);
    assert_eq!(nc.variable("g/x").unwrap().dtype(), &NcType::Float);

    // variable_filters must resolve `/_nc4_non_coord_x` and `/g/_nc4_non_coord_x`.
    let fx = nc.variable_filters("x").unwrap();
    assert_eq!(fx.len(), 1);
    assert_eq!(fx[0].0, 1);
    assert_eq!(fx[0].2, vec![4]);

    let fgx = nc.variable_filters("g/x").unwrap();
    assert_eq!(fgx.len(), 1);
    assert_eq!(fgx[0].0, 1);
    assert_eq!(fgx[0].2, vec![6]);

    // chunk_manifest must inspect the 2-chunk f32 variable, not the contiguous i32 scale.
    let mx = nc.chunk_manifest("x").unwrap().unwrap();
    assert_eq!(mx.chunks.len(), 2);
    assert_eq!(mx.chunk_shape, vec![2]);

    let mgx = nc.chunk_manifest("g/x").unwrap().unwrap();
    assert_eq!(mgx.chunks.len(), 2);
    assert_eq!(mgx.chunk_shape, vec![2]);

    // chunk_manifests must translate `_nc4_non_coord_` paths and omit hidden dim-only scales.
    let all = nc.chunk_manifests().unwrap();
    let summary: Vec<(&str, usize)> = all
        .iter()
        .map(|(p, m)| (p.as_str(), m.chunks.len()))
        .collect();
    assert_eq!(summary, vec![("/g/x", 2), ("/x", 2), ("/y", 1)]);

    // Per-variable chunk cache APIs must configure and track hits on the backing dataset.
    nc.set_var_chunk_cache("x", 1024 * 1024, 16, 0.5).unwrap();
    let cfg = nc.get_var_chunk_cache("x").unwrap().unwrap();
    assert_eq!(cfg.max_bytes, 1024 * 1024);
    assert_eq!(cfg.max_slots, 16);

    let full_1d = NcSliceInfo {
        selections: vec![NcSliceInfoElem::Slice {
            start: 0,
            end: 4,
            step: 1,
        }],
    };
    let s1 = nc.read_variable_slice::<f32>("x", &full_1d).unwrap();
    assert_eq!(s1.as_slice().unwrap(), &[10.0, 20.0, 30.0, 40.0]);
    let s2 = nc.read_variable_slice::<f32>("x", &full_1d).unwrap();
    assert_eq!(s2.as_slice().unwrap(), &[10.0, 20.0, 30.0, 40.0]);
    let stats = nc.var_chunk_cache_stats("x").unwrap().unwrap();
    assert!(
        stats.hits >= 2,
        "expected cache hits on _nc4_non_coord_x, got {stats:?}"
    );

    let auto_cfg = nc
        .auto_size_var_chunk_cache("g/x", 0, 1024 * 1024, ChunkCacheAutoPolicy::default())
        .unwrap()
        .unwrap();
    assert!(auto_cfg.max_bytes > 0);
    let gs1 = nc.read_variable_slice::<f32>("g/x", &full_1d).unwrap();
    assert_eq!(gs1.as_slice().unwrap(), &[100.0, 200.0, 300.0, 400.0]);
    let gs2 = nc.read_variable_slice::<f32>("g/x", &full_1d).unwrap();
    assert_eq!(gs2.as_slice().unwrap(), &[100.0, 200.0, 300.0, 400.0]);
    let gstats = nc.var_chunk_cache_stats("g/x").unwrap().unwrap();
    assert!(
        gstats.hits >= 2,
        "expected cache hits on g/_nc4_non_coord_x, got {gstats:?}"
    );

    // Coalesced batch read must read the backing f32 datasets rather than failing or reading i32 scales.
    let batch = nc
        .read_batch(
            &[
                ReadRequest::full("x"),
                ReadRequest::full("g/x"),
                ReadRequest::full("y"),
            ],
            BatchPolicy::default(),
        )
        .unwrap();
    assert_eq!(batch.len(), 3);
    match &batch[0] {
        BatchValue::Float(arr) => assert_eq!(arr.as_slice().unwrap(), &[10.0, 20.0, 30.0, 40.0]),
        other => panic!("expected Float batch for x, got {other:?}"),
    }
    match &batch[1] {
        BatchValue::Float(arr) => {
            assert_eq!(arr.as_slice().unwrap(), &[100.0, 200.0, 300.0, 400.0]);
        }
        other => panic!("expected Float batch for g/x, got {other:?}"),
    }
    match &batch[2] {
        BatchValue::Float(arr) => assert_eq!(arr.as_slice().unwrap(), &[1.0, 2.0, 3.0, 4.0]),
        other => panic!("expected Float batch for y, got {other:?}"),
    }

    // Direct lookup of the stripped backing path `_nc4_non_coord_x` must remain hidden.
    assert!(nc.variable("_nc4_non_coord_x").is_err());
    assert!(nc.chunk_manifest("_nc4_non_coord_x").is_err());
    assert!(nc.variable_filters("_nc4_non_coord_x").is_err());
}

/// Build an NC4 fixture with a coordinate DIMENSION_SCALE legitimately named `_nc4_non_coord_foo`
/// (and grouped `g/_nc4_non_coord_bar`) plus a stripped non-coord var `/_nc4_non_coord_z`.
fn build_named_non_coord_scale_fixture() -> Vec<u8> {
    let root_addr = 64u64;
    let g_addr = 320u64;
    let foo_addr = 576u64;
    let bar_addr = 1024u64;
    let z_scale_addr = 1472u64;
    let z_var_addr = 1792u64;

    let gcol_addr = 2304u64;
    let foo_btree = 2816u64;
    let bar_btree = 3328u64;
    let z_var_btree = 3840u64;
    let data_start = 4352u64;

    let mut buf = vec![0u8; 16384];

    // GCOL index 1 -> z_scale_addr
    let mut gcol = Vec::new();
    gcol.extend_from_slice(b"GCOL");
    gcol.push(1);
    gcol.extend_from_slice(&[0, 0, 0]);
    let mut objs = Vec::new();
    objs.extend_from_slice(&1u16.to_le_bytes());
    objs.extend_from_slice(&1u16.to_le_bytes());
    objs.extend_from_slice(&0u32.to_le_bytes());
    objs.extend_from_slice(&8u64.to_le_bytes());
    objs.extend_from_slice(&z_scale_addr.to_le_bytes());
    let col_size = 16 + objs.len() as u64;
    gcol.extend_from_slice(&col_size.to_le_bytes());
    gcol.extend_from_slice(&objs);
    buf[gcol_addr as usize..gcol_addr as usize + gcol.len()].copy_from_slice(&gcol);

    let mut z_dim_list = dim_list_attr_msg(&[0]);
    let off = z_dim_list.len() - 16;
    z_dim_list[off..off + 4].copy_from_slice(&1u32.to_le_bytes());
    z_dim_list[off + 4..off + 12].copy_from_slice(&gcol_addr.to_le_bytes());
    z_dim_list[off + 12..off + 14].copy_from_slice(&1u16.to_le_bytes());
    z_dim_list[off + 14..off + 16].copy_from_slice(&0u16.to_le_bytes());

    let foo_raw: Vec<u8> = [1.5f32, 2.5, 3.5, 4.5]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut cursor = write_chunked_1d_btree(
        &mut buf,
        foo_btree,
        data_start,
        2,
        &[
            zlib_stored_block(&foo_raw[..8]),
            zlib_stored_block(&foo_raw[8..]),
        ],
    );

    let bar_raw: Vec<u8> = [10.0f32, 20.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    cursor = write_chunked_1d_btree(
        &mut buf,
        bar_btree,
        cursor,
        2,
        &[zlib_stored_block(&bar_raw)],
    );

    let z_raw: Vec<u8> = [7.0f32, 8.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    cursor = write_chunked_1d_btree(&mut buf, z_var_btree, cursor, 2, &[z_raw]);

    let z_scale_data_addr = cursor;
    let eof = cursor + 8;

    let mut contig_z = vec![3, 1];
    contig_z.extend_from_slice(&z_scale_data_addr.to_le_bytes());
    contig_z.extend_from_slice(&8u64.to_le_bytes());

    let mut chunk_foo = vec![3, 2, 2];
    chunk_foo.extend_from_slice(&foo_btree.to_le_bytes());
    chunk_foo.extend_from_slice(&2u32.to_le_bytes());
    chunk_foo.extend_from_slice(&4u32.to_le_bytes());

    let mut chunk_bar = vec![3, 2, 2];
    chunk_bar.extend_from_slice(&bar_btree.to_le_bytes());
    chunk_bar.extend_from_slice(&2u32.to_le_bytes());
    chunk_bar.extend_from_slice(&4u32.to_le_bytes());

    let mut chunk_z = vec![3, 2, 2];
    chunk_z.extend_from_slice(&z_var_btree.to_le_bytes());
    chunk_z.extend_from_slice(&2u32.to_le_bytes());
    chunk_z.extend_from_slice(&4u32.to_le_bytes());

    let foo_hdr = write_ohdr_v2(&[
        (0x01, simple_1d_dataspace_msg(4)),
        (0x03, f32_le_datatype_msg()),
        (0x08, chunk_foo),
        (0x0B, deflate_filter_pipeline_msg(4)),
        (0x0C, fixed_ascii_attr_msg("CLASS", "DIMENSION_SCALE")),
        (0x0C, fixed_ascii_attr_msg("NAME", "_nc4_non_coord_foo")),
    ]);
    let bar_hdr = write_ohdr_v2(&[
        (0x01, simple_1d_dataspace_msg(2)),
        (0x03, f32_le_datatype_msg()),
        (0x08, chunk_bar),
        (0x0B, deflate_filter_pipeline_msg(6)),
        (0x0C, fixed_ascii_attr_msg("CLASS", "DIMENSION_SCALE")),
        (0x0C, fixed_ascii_attr_msg("NAME", "_nc4_non_coord_bar")),
    ]);
    let z_scale_hdr = write_ohdr_v2(&[
        (0x01, simple_1d_dataspace_msg(2)),
        (0x03, i32_le_datatype_msg()),
        (0x08, contig_z),
        (0x0C, fixed_ascii_attr_msg("CLASS", "DIMENSION_SCALE")),
        (
            0x0C,
            fixed_ascii_attr_msg(
                "NAME",
                "This is a netCDF dimension but not a netCDF variable.",
            ),
        ),
    ]);
    let z_var_hdr = write_ohdr_v2(&[
        (0x01, simple_1d_dataspace_msg(2)),
        (0x03, f32_le_datatype_msg()),
        (0x08, chunk_z),
        (0x0C, z_dim_list),
    ]);

    let g_hdr = write_ohdr_v2(&[(0x06, link_msg("_nc4_non_coord_bar", bar_addr))]);
    let root_hdr = write_ohdr_v2(&[
        (0x06, link_msg("_nc4_non_coord_foo", foo_addr)),
        (0x06, link_msg("z", z_scale_addr)),
        (0x06, link_msg("_nc4_non_coord_z", z_var_addr)),
        (0x06, link_msg("g", g_addr)),
        (
            0x0C,
            fixed_ascii_attr_msg("_NCProperties", "version=2,netcdf=4.9.0"),
        ),
    ]);

    buf[root_addr as usize..root_addr as usize + root_hdr.len()].copy_from_slice(&root_hdr);
    buf[g_addr as usize..g_addr as usize + g_hdr.len()].copy_from_slice(&g_hdr);
    buf[foo_addr as usize..foo_addr as usize + foo_hdr.len()].copy_from_slice(&foo_hdr);
    buf[bar_addr as usize..bar_addr as usize + bar_hdr.len()].copy_from_slice(&bar_hdr);
    buf[z_scale_addr as usize..z_scale_addr as usize + z_scale_hdr.len()]
        .copy_from_slice(&z_scale_hdr);
    buf[z_var_addr as usize..z_var_addr as usize + z_var_hdr.len()].copy_from_slice(&z_var_hdr);
    buf.truncate(eof as usize);
    write_superblock_v2(&mut buf, root_addr, eof);
    buf
}

#[test]
fn coordinate_variables_named_nc4_non_coord_resolve_before_and_after_indexing() {
    let bytes = build_named_non_coord_scale_fixture();

    // 1. Unindexed path (before root_group / light_root_group is called).
    let unindexed = NcFile::from_vec(bytes.clone()).unwrap();
    assert_eq!(
        unindexed.variable_filters("_nc4_non_coord_foo").unwrap()[0].2,
        vec![4]
    );
    assert_eq!(
        unindexed.variable_filters("g/_nc4_non_coord_bar").unwrap()[0].2,
        vec![6]
    );
    assert_eq!(
        unindexed
            .chunk_manifest("_nc4_non_coord_foo")
            .unwrap()
            .unwrap()
            .chunks
            .len(),
        2
    );
    unindexed
        .set_var_chunk_cache("_nc4_non_coord_foo", 1024 * 1024, 16, 0.5)
        .unwrap();
    assert_eq!(
        unindexed
            .read_variable::<f32>("_nc4_non_coord_foo")
            .unwrap()
            .as_slice()
            .unwrap(),
        &[1.5, 2.5, 3.5, 4.5]
    );
    assert_eq!(
        unindexed
            .read_variable::<f32>("g/_nc4_non_coord_bar")
            .unwrap()
            .as_slice()
            .unwrap(),
        &[10.0, 20.0]
    );
    // Stripped non-coord backing dataset must still be rejected via raw `_nc4_non_coord_z`.
    assert!(unindexed.chunk_manifest("_nc4_non_coord_z").is_err());

    // 2. Indexed path (after chunk_manifests / root_group populates dataset_index).
    let indexed = NcFile::from_vec(bytes).unwrap();
    let manifests = indexed.chunk_manifests().unwrap();
    let summary: Vec<(&str, usize)> = manifests
        .iter()
        .map(|(p, m)| (p.as_str(), m.chunks.len()))
        .collect();
    assert_eq!(
        summary,
        vec![
            ("/_nc4_non_coord_foo", 2),
            ("/g/_nc4_non_coord_bar", 1),
            ("/z", 1)
        ]
    );
    assert_eq!(
        indexed.variable_filters("_nc4_non_coord_foo").unwrap()[0].2,
        vec![4]
    );
    assert_eq!(
        indexed
            .chunk_manifest("g/_nc4_non_coord_bar")
            .unwrap()
            .unwrap()
            .chunks
            .len(),
        1
    );
    assert!(indexed.chunk_manifest("_nc4_non_coord_z").is_err());
    let coalesced = indexed
        .read_batch(
            &[
                ReadRequest::full("_nc4_non_coord_foo"),
                ReadRequest::full("g/_nc4_non_coord_bar"),
                ReadRequest::full("z"),
            ],
            BatchPolicy::default(),
        )
        .unwrap();
    match &coalesced[0] {
        BatchValue::Float(a) => assert_eq!(a.as_slice().unwrap(), &[1.5, 2.5, 3.5, 4.5]),
        other => panic!("expected Float for _nc4_non_coord_foo, got {other:?}"),
    }
    match &coalesced[1] {
        BatchValue::Float(a) => assert_eq!(a.as_slice().unwrap(), &[10.0, 20.0]),
        other => panic!("expected Float for g/_nc4_non_coord_bar, got {other:?}"),
    }
    match &coalesced[2] {
        BatchValue::Float(a) => assert_eq!(a.as_slice().unwrap(), &[7.0, 8.0]),
        other => panic!("expected Float for z, got {other:?}"),
    }
}
