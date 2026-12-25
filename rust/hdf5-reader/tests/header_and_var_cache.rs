use std::sync::Arc;

use hdf5_reader::checksum::jenkins_lookup3;
use hdf5_reader::{ChunkCacheAutoPolicy, Hdf5File, OpenOptions};

fn write_ohdr_v2(msgs: &[(u8, Vec<u8>)]) -> Vec<u8> {
    let mut body = Vec::new();
    for (msg_type, data) in msgs {
        body.push(*msg_type);
        body.extend_from_slice(&(data.len() as u16).to_le_bytes());
        body.push(0); // flags
        body.extend_from_slice(data);
    }
    let mut buf = Vec::new();
    buf.extend_from_slice(b"OHDR");
    buf.push(2); // version
    let flags = if body.len() <= u8::MAX as usize {
        0u8
    } else if body.len() <= u16::MAX as usize {
        1u8
    } else {
        2u8
    };
    buf.push(flags);
    match flags {
        0 => buf.push(body.len() as u8),
        1 => buf.extend_from_slice(&(body.len() as u16).to_le_bytes()),
        _ => buf.extend_from_slice(&(body.len() as u32).to_le_bytes()),
    }
    buf.extend_from_slice(&body);
    let csum = jenkins_lookup3(&buf);
    buf.extend_from_slice(&csum.to_le_bytes());
    buf
}

fn build_many_datasets_h5(count: usize, pad_attr_len: usize) -> Vec<u8> {
    let sb_size = 48u64;
    let mut out = vec![0u8; sb_size as usize];

    // Fixed-point i32 LE datatype message (class 0, version 1, size 4).
    let mut dt = vec![0x10u8, 0x00, 0x00, 0x00];
    dt.extend_from_slice(&4u32.to_le_bytes());
    dt.extend_from_slice(&0u16.to_le_bytes());
    dt.extend_from_slice(&32u16.to_le_bytes());
    // Simple 1-D dataspace with length 1.
    let mut ds = vec![2u8, 1, 0, 0];
    ds.extend_from_slice(&1u64.to_le_bytes());
    // Compact layout with 4 bytes inline.
    let layout = vec![3u8, 0, 4, 0, 1, 0, 0, 0];
    // Padding attribute to give each header measurable memory weight.
    let attr_name = b"pad\0";
    let mut attr = vec![3u8, 0];
    attr.extend_from_slice(&(attr_name.len() as u16).to_le_bytes());
    attr.extend_from_slice(&(dt.len() as u16).to_le_bytes());
    attr.extend_from_slice(&(ds.len() as u16).to_le_bytes());
    attr.push(0); // ASCII
    attr.extend_from_slice(attr_name);
    let mut str_dt = vec![0x13u8, 0x00, 0x00, 0x00];
    str_dt.extend_from_slice(&(pad_attr_len as u32).to_le_bytes());
    let mut attr2 = vec![3u8, 0];
    attr2.extend_from_slice(&(attr_name.len() as u16).to_le_bytes());
    attr2.extend_from_slice(&(str_dt.len() as u16).to_le_bytes());
    attr2.extend_from_slice(&4u16.to_le_bytes()); // scalar v2 dataspace
    attr2.push(0);
    attr2.extend_from_slice(attr_name);
    attr2.extend_from_slice(&str_dt);
    attr2.extend_from_slice(&[2u8, 0, 0, 0]);
    attr2.extend(std::iter::repeat_n(b'x', pad_attr_len));
    let _ = attr;

    let mut link_msgs = Vec::with_capacity(count);
    for i in 0..count {
        let addr = out.len() as u64;
        let hdr = write_ohdr_v2(&[
            (0x01, ds.clone()),
            (0x03, dt.clone()),
            (0x08, layout.clone()),
            (0x0C, attr2.clone()),
        ]);
        out.extend_from_slice(&hdr);

        let name = format!("d{i:05}");
        let name_bytes = name.as_bytes();
        let mut lm = vec![1u8, 0]; // version 1, hard link, 1-byte name len
        lm.push(name_bytes.len() as u8);
        lm.extend_from_slice(name_bytes);
        lm.extend_from_slice(&addr.to_le_bytes());
        link_msgs.push((0x06u8, lm));
    }

    // Place root group header at EOF using continuation chunks if needed?
    // Even cleaner: build a 2-level tree of 100 groups x 100 datasets = 10,000 datasets
    // so every OHDR chunk stays small and well within u32 length.
    let _ = link_msgs;
    out.truncate(sb_size as usize);

    let per_group = 100usize;
    let n_groups = count.div_ceil(per_group);
    let mut root_links = Vec::with_capacity(n_groups);
    for g in 0..n_groups {
        let start = g * per_group;
        let end = (start + per_group).min(count);
        let mut grp_links = Vec::with_capacity(end - start);
        for i in start..end {
            let addr = out.len() as u64;
            let hdr = write_ohdr_v2(&[
                (0x01, ds.clone()),
                (0x03, dt.clone()),
                (0x08, layout.clone()),
                (0x0C, attr2.clone()),
            ]);
            out.extend_from_slice(&hdr);
            let name = format!("d{i:05}");
            let nb = name.as_bytes();
            let mut lm = vec![1u8, 0, nb.len() as u8];
            lm.extend_from_slice(nb);
            lm.extend_from_slice(&addr.to_le_bytes());
            grp_links.push((0x06u8, lm));
        }
        let g_addr = out.len() as u64;
        let g_hdr = write_ohdr_v2(&grp_links);
        out.extend_from_slice(&g_hdr);
        let gname = format!("g{g:03}");
        let gb = gname.as_bytes();
        let mut lm = vec![1u8, 0, gb.len() as u8];
        lm.extend_from_slice(gb);
        lm.extend_from_slice(&g_addr.to_le_bytes());
        root_links.push((0x06u8, lm));
    }

    let root_addr = out.len() as u64;
    let root_hdr = write_ohdr_v2(&root_links);
    out.extend_from_slice(&root_hdr);

    let eof = out.len() as u64;
    let mut sb = Vec::with_capacity(sb_size as usize);
    sb.extend_from_slice(b"\x89HDF\r\n\x1a\n");
    sb.push(2); // version
    sb.push(8); // offset size
    sb.push(8); // length size
    sb.push(0); // consistency flags
    sb.extend_from_slice(&0u64.to_le_bytes());
    sb.extend_from_slice(&u64::MAX.to_le_bytes());
    sb.extend_from_slice(&eof.to_le_bytes());
    sb.extend_from_slice(&root_addr.to_le_bytes());
    let csum = jenkins_lookup3(&sb);
    sb.extend_from_slice(&csum.to_le_bytes());
    out[..sb.len()].copy_from_slice(&sb);
    out
}

#[test]
fn walking_ten_thousand_datasets_respects_lru_cap_and_evict_on_close() {
    let bytes: Arc<[u8]> = build_many_datasets_h5(10_000, 128).into();

    // 1. Bounded 1 MiB LRU header cache.
    let cap = 1024 * 1024usize;
    let bounded = Hdf5File::from_bytes_with_options(
        &bytes,
        OpenOptions::default().with_max_metadata_cache_bytes(Some(cap)),
    )
    .unwrap();
    let root = bounded.root_group().unwrap();
    let mut visited = 0usize;
    for grp in root.groups().unwrap() {
        for ds in grp.datasets().unwrap() {
            assert_eq!(ds.shape(), &[1]);
            visited += 1;
        }
    }
    assert_eq!(visited, 10_000);
    let stats = bounded.header_cache_stats();
    assert!(
        stats.current_bytes <= cap,
        "header cache bytes {} exceeded cap {}",
        stats.current_bytes,
        cap
    );
    assert!(
        stats.evictions > 0,
        "expected LRU evictions under 1 MiB cap"
    );

    // 2. evict_on_close drops dataset headers as handles close.
    let evicting =
        Hdf5File::from_bytes_with_options(&bytes, OpenOptions::default().with_evict_on_close(true))
            .unwrap();
    let root_e = evicting.root_group().unwrap();
    for grp in root_e.groups().unwrap() {
        for ds in grp.datasets().unwrap() {
            assert_eq!(ds.shape(), &[1]);
        }
    }
    let e_stats = evicting.header_cache_stats();
    assert!(
        e_stats.entries <= 2,
        "expected only root group header retained after closing groups/datasets, got {}",
        e_stats.entries
    );
    assert!(e_stats.evictions >= 10_000);
}

#[test]
fn file_level_and_persistent_var_chunk_cache_api_tracks_hits_without_redecode() {
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/hdf5/chunked_gzip.h5");
    if !fixture.exists() {
        return;
    }
    let file = Hdf5File::open_with_options(
        &fixture,
        OpenOptions::default().with_chunk_cache_preemption(0.5),
    )
    .unwrap();
    assert_eq!(file.get_chunk_cache().2, 0.5);

    let manifests = file.chunk_manifests().unwrap();
    let Some((path, _)) = manifests
        .iter()
        .find(|(_, m)| m.layout == hdf5_reader::ManifestLayout::Chunked && !m.chunks.is_empty())
    else {
        return;
    };

    file.set_var_chunk_cache(path, 8 * 1024 * 1024, 1021, 0.25)
        .unwrap();
    let cfg = file.get_var_chunk_cache(path).unwrap();
    assert_eq!(
        (cfg.max_bytes, cfg.max_slots, cfg.preemption),
        (8 * 1024 * 1024, 1021, 0.25)
    );

    // Repeated opens reuse the persistent per-variable cache and avoid re-decoding.
    let ds1 = file.dataset(path).unwrap();
    let _ = ds1.read_raw_bytes().unwrap();
    let s1 = file.var_chunk_cache_stats(path).unwrap();
    let ds2 = file.dataset(path).unwrap();
    let _ = ds2.read_raw_bytes().unwrap();
    let s2 = file.var_chunk_cache_stats(path).unwrap();
    assert_eq!(
        s2.misses, s1.misses,
        "cached chunks must not miss/re-decode on second read"
    );
    assert!(s2.hits > s1.hits || s1.entries == 0);

    let auto_cfg = file
        .auto_size_var_chunk_cache(path, 0, 4 * 1024 * 1024, ChunkCacheAutoPolicy::default())
        .unwrap();
    assert!(auto_cfg.max_bytes <= 4 * 1024 * 1024);
    assert!(auto_cfg.max_slots >= 521);

    // Wrong-length raw chunks must be rejected before populating the cache.
    let ds_fresh = file.dataset(path).unwrap();
    let fresh_manifest = ds_fresh.chunk_manifest().unwrap();
    let first = &fresh_manifest.chunks[0];
    let ds_isolated = file.dataset(path).unwrap();
    file.set_var_chunk_cache(path, 8 * 1024 * 1024, 1021, 0.25)
        .unwrap();
    let ds_check = file.dataset(path).unwrap();
    let err = ds_check.decode_and_cache_raw_chunk(
        &[0u8; 1],
        &first.offsets,
        first.filter_mask,
        &fresh_manifest.chunk_shape,
        fresh_manifest.element_size,
    );
    assert!(err.is_err(), "truncated chunk must fail validation");
    assert!(
        ds_check.lookup_cached_chunk(&first.offsets).is_none(),
        "rejected chunk must not poison the chunk cache"
    );
    let after_err = file.var_chunk_cache_stats(path).unwrap();
    assert_eq!(after_err.inserts, 0);
    let _ = ds_isolated;
}

#[test]
fn chunk_cache_keys_match_across_internal_reads_lookup_and_raw_decode() {
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/hdf5/chunked_gzip.h5");
    if !fixture.exists() {
        return;
    }
    let file = Hdf5File::open(&fixture).unwrap();
    let manifests = file.chunk_manifests().unwrap();
    let Some((path, _)) = manifests
        .iter()
        .find(|(_, m)| m.layout == hdf5_reader::ManifestLayout::Chunked && !m.chunks.is_empty())
    else {
        return;
    };

    // 1. read_raw_bytes() populates the cache; lookup_cached_chunk() must hit.
    file.set_var_chunk_cache(path, 8 * 1024 * 1024, 1021, 0.25)
        .unwrap();
    let ds = file.dataset(path).unwrap();
    let manifest = ds.chunk_manifest().unwrap();
    let first = &manifest.chunks[0];
    let _ = ds.read_raw_bytes().unwrap();
    let after_raw = file.var_chunk_cache_stats(path).unwrap();
    assert!(after_raw.entries > 0);
    let cached = ds.lookup_cached_chunk(&first.offsets);
    assert!(
        cached.is_some(),
        "lookup_cached_chunk must hit entry inserted by read_raw_bytes"
    );
    let after_lookup = file.var_chunk_cache_stats(path).unwrap();
    assert_eq!(after_lookup.misses, after_raw.misses);
    assert!(after_lookup.hits > after_raw.hits);

    // 2. decode_and_cache_raw_chunk() populates the cache; read_raw_slice_bytes() must hit.
    file.set_var_chunk_cache(path, 8 * 1024 * 1024, 1021, 0.25)
        .unwrap();
    let ds_fresh = file.dataset(path).unwrap();
    let coords: Vec<u64> = first
        .offsets
        .iter()
        .zip(manifest.chunk_shape.iter())
        .map(|(&off, &cs)| off / cs)
        .collect();
    let raw_chunk = ds_fresh.read_raw_chunk(&coords).unwrap().unwrap();
    let decoded = ds_fresh
        .decode_and_cache_raw_chunk(
            &raw_chunk.data,
            &first.offsets,
            raw_chunk.filter_mask,
            &manifest.chunk_shape,
            manifest.element_size,
        )
        .unwrap();
    assert!(!decoded.is_empty());
    let before_slice = file.var_chunk_cache_stats(path).unwrap();
    assert_eq!(before_slice.misses, 0);
    assert_eq!(before_slice.entries, 1);

    let shape = ds_fresh.shape();
    let selections = first
        .offsets
        .iter()
        .zip(manifest.chunk_shape.iter())
        .zip(shape.iter())
        .map(|((&off, &cs), &dim)| hdf5_reader::SliceInfoElem::Slice {
            start: off,
            end: (off + cs).min(dim),
            step: 1,
        })
        .collect();
    let slice_bytes = ds_fresh
        .read_raw_slice_bytes(&hdf5_reader::SliceInfo { selections })
        .unwrap();
    assert!(!slice_bytes.is_empty());
    let after_slice = file.var_chunk_cache_stats(path).unwrap();
    assert_eq!(
        after_slice.misses, before_slice.misses,
        "read_raw_slice_bytes must hit the chunk populated by decode_and_cache_raw_chunk"
    );
    assert!(after_slice.hits > before_slice.hits);
    assert_eq!(after_slice.entries, before_slice.entries);
}
