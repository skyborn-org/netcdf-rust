#![cfg(feature = "archive")]

use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use flate2::write::GzEncoder;
use flate2::Compression;
use hdf5_reader::storage::{BytesStorage, DynStorage, Storage, StorageBuffer};
use netcdf_nczarr::checksum::xxh64;
use netcdf_nczarr::codec::zstd as nczarr_zstd;
use netcdf_nczarr::store::{ZipCompression, ZipStoreWriter};
use netcdf_reader::archive::zstd_seek::{
    SeekableZstdStorage, SEEKABLE_FOOTER_MAGIC, SEEKABLE_SKIPPABLE_MAGIC,
};
use netcdf_reader::archive::{
    detect_storage_container, list_archive_members, open_archive_storage, split_archive_spec,
    ContainerKind, SubRangeStorage,
};
use netcdf_reader::{detect_format_in_bytes, detect_format_with_offset, NcFile, NcOpenOptions};

fn fixture_bytes(rel: &str) -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata")
        .join(rel);
    std::fs::read(path).unwrap()
}

fn build_cdf1_fixture(val_offset: f32) -> Vec<u8> {
    let mut b = Vec::new();
    let pad = |buf: &mut Vec<u8>| {
        while buf.len() % 4 != 0 {
            buf.push(0);
        }
    };
    let push_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u32).to_be_bytes());
        buf.extend_from_slice(s.as_bytes());
        pad(buf);
    };
    let push_text_attr = |buf: &mut Vec<u8>, name: &str, val: &str| {
        push_str(buf, name);
        buf.extend_from_slice(&2u32.to_be_bytes()); // NC_CHAR
        buf.extend_from_slice(&(val.len() as u32).to_be_bytes());
        buf.extend_from_slice(val.as_bytes());
        pad(buf);
    };

    b.extend_from_slice(b"CDF\x01");
    b.extend_from_slice(&0u32.to_be_bytes()); // numrecs
                                              // dim_list
    b.extend_from_slice(&10u32.to_be_bytes()); // NC_DIMENSION
    b.extend_from_slice(&1u32.to_be_bytes());
    push_str(&mut b, "x");
    b.extend_from_slice(&4u32.to_be_bytes());
    // gatt_list
    b.extend_from_slice(&12u32.to_be_bytes()); // NC_ATTRIBUTE
    b.extend_from_slice(&1u32.to_be_bytes());
    push_text_attr(&mut b, "title", "archive fixture");
    // var_list
    b.extend_from_slice(&11u32.to_be_bytes()); // NC_VARIABLE
    b.extend_from_slice(&1u32.to_be_bytes());
    push_str(&mut b, "temp");
    b.extend_from_slice(&1u32.to_be_bytes()); // ndims
    b.extend_from_slice(&0u32.to_be_bytes()); // dimid 0
    b.extend_from_slice(&0u32.to_be_bytes()); // ABSENT vatt_list
    b.extend_from_slice(&0u32.to_be_bytes());
    b.extend_from_slice(&5u32.to_be_bytes()); // NC_FLOAT
    b.extend_from_slice(&16u32.to_be_bytes()); // vsize
    let begin_pos = b.len();
    b.extend_from_slice(&0u32.to_be_bytes()); // begin placeholder
    let data_start = b.len() as u32;
    b[begin_pos..begin_pos + 4].copy_from_slice(&data_start.to_be_bytes());
    for i in 0..4 {
        b.extend_from_slice(&(val_offset + i as f32).to_be_bytes());
    }
    b
}

fn tar_header(name: &str, prefix: &str, typeflag: u8, size: u64) -> [u8; 512] {
    let mut h = [0u8; 512];
    h[..name.len()].copy_from_slice(name.as_bytes());
    h[100..108].copy_from_slice(b"0000644\0");
    h[108..116].copy_from_slice(b"0000000\0");
    h[116..124].copy_from_slice(b"0000000\0");
    let size_oct = format!("{size:011o}\0");
    h[124..136].copy_from_slice(size_oct.as_bytes());
    h[136..148].copy_from_slice(b"00000000000\0");
    h[148..156].copy_from_slice(b"        ");
    h[156] = typeflag;
    h[257..263].copy_from_slice(b"ustar\0");
    h[263..265].copy_from_slice(b"00");
    if !prefix.is_empty() {
        h[345..345 + prefix.len()].copy_from_slice(prefix.as_bytes());
    }
    let sum: u64 = h.iter().map(|&x| u64::from(x)).sum();
    let chk = format!("{sum:06o}\0 ");
    h[148..156].copy_from_slice(chk.as_bytes());
    h
}

fn push_tar_entry(out: &mut Vec<u8>, name: &str, prefix: &str, typeflag: u8, payload: &[u8]) {
    out.extend_from_slice(&tar_header(name, prefix, typeflag, payload.len() as u64));
    out.extend_from_slice(payload);
    let rem = payload.len() % 512;
    if rem != 0 {
        out.resize(out.len() + (512 - rem), 0);
    }
}

fn finish_tar(out: &mut Vec<u8>) {
    out.resize(out.len() + 1024, 0);
}

fn build_pax_header(path: &str) -> Vec<u8> {
    let mut len = format!(" path={path}\n").len() + 2;
    loop {
        let rec = format!("{len} path={path}\n");
        if rec.len() == len {
            return rec.into_bytes();
        }
        len = rec.len();
    }
}

fn build_seekable_zstd(payload: &[u8], frame_size: usize, checksum: bool) -> Vec<u8> {
    let mut out = Vec::new();
    let mut entries: Vec<(u32, u32, Option<u32>)> = Vec::new();
    for chunk in payload.chunks(frame_size) {
        let comp = nczarr_zstd::compress(chunk, checksum).unwrap();
        let csum = checksum.then(|| xxh64(chunk, 0) as u32);
        entries.push((comp.len() as u32, chunk.len() as u32, csum));
        out.extend_from_slice(&comp);
    }
    let entry_bytes: u32 = if checksum { 12 } else { 8 };
    let body_len = (entries.len() as u32) * entry_bytes + 9;
    out.extend_from_slice(&SEEKABLE_SKIPPABLE_MAGIC.to_le_bytes());
    out.extend_from_slice(&body_len.to_le_bytes());
    for (c, d, cs) in &entries {
        out.extend_from_slice(&c.to_le_bytes());
        out.extend_from_slice(&d.to_le_bytes());
        if let Some(v) = cs {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    out.push(if checksum { 0x80 } else { 0x00 });
    out.extend_from_slice(&SEEKABLE_FOOTER_MAGIC.to_le_bytes());
    out
}

fn gzip_bytes(data: &[u8]) -> Vec<u8> {
    let mut enc = GzEncoder::new(Vec::new(), Compression::default());
    enc.write_all(data).unwrap();
    enc.finish().unwrap()
}

fn zip_bytes(entries: &[(&str, &[u8])], compression: ZipCompression) -> Vec<u8> {
    let mut buf = Vec::new();
    let mut w = ZipStoreWriter::new(&mut buf, compression);
    for (name, data) in entries {
        w.put(name, data).unwrap();
    }
    w.finish().unwrap();
    buf
}

struct CountingStorage {
    inner: DynStorage,
    reads: AtomicUsize,
    bytes_read: AtomicUsize,
}

impl Storage for CountingStorage {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_range(&self, offset: u64, len: usize) -> hdf5_reader::error::Result<StorageBuffer> {
        self.reads.fetch_add(1, Ordering::Relaxed);
        self.bytes_read.fetch_add(len, Ordering::Relaxed);
        self.inner.read_range(offset, len)
    }
}

#[test]
fn plain_file_fast_path_and_member_guard() {
    let tmp = tempfile::tempdir().unwrap();
    let nc_path = tmp.path().join("plain.nc");
    let raw = build_cdf1_fixture(1.0);
    std::fs::write(&nc_path, &raw).unwrap();

    let nc = NcFile::open(&nc_path).unwrap();
    assert_eq!(
        nc.read_variable::<f32>("temp").unwrap().as_slice().unwrap(),
        &[1.0, 2.0, 3.0, 4.0]
    );

    let opts = NcOpenOptions::default().with_archive_member("temp.nc");
    assert!(NcFile::open_with_options(&nc_path, opts).is_err());

    let members = list_archive_members(&nc_path, None).unwrap();
    assert_eq!(members.len(), 1);
    assert_eq!(members[0].method, "plain");
    assert!(members[0].is_zero_copy);
}

#[test]
fn gzip_and_multi_member_gzip_roundtrip_and_bomb_limit() {
    let tmp = tempfile::tempdir().unwrap();
    let raw = build_cdf1_fixture(10.0);
    let gz_path = tmp.path().join("sample.nc.gz");
    let mut multi = gzip_bytes(&raw[..raw.len() / 2]);
    multi.extend_from_slice(&gzip_bytes(&raw[raw.len() / 2..]));
    std::fs::write(&gz_path, &multi).unwrap();

    let nc = NcFile::open(&gz_path).unwrap();
    assert_eq!(
        nc.read_variable::<f32>("temp").unwrap().as_slice().unwrap(),
        &[10.0, 11.0, 12.0, 13.0]
    );

    let from_mem = NcFile::from_bytes(&multi).unwrap();
    assert_eq!(
        from_mem
            .read_variable::<f32>("temp")
            .unwrap()
            .as_slice()
            .unwrap(),
        &[10.0, 11.0, 12.0, 13.0]
    );

    let limited = NcOpenOptions::default().with_max_archive_bytes(raw.len() - 1);
    assert!(NcFile::open_with_options(&gz_path, limited).is_err());
}

#[test]
fn zstd_and_seekable_zstd_random_access() {
    let tmp = tempfile::tempdir().unwrap();
    let raw = fixture_bytes("netcdf4/nc4_basic.nc");
    let plain = NcFile::from_bytes(&raw).unwrap();
    let expected_vars: Vec<String> = plain
        .variables()
        .unwrap()
        .iter()
        .map(|v| v.name.clone())
        .collect();

    let zst_bytes = nczarr_zstd::compress(&raw, true).unwrap();
    let zst_path = tmp.path().join("sample.nc.zst");
    std::fs::write(&zst_path, &zst_bytes).unwrap();
    let nc_zst = NcFile::open(&zst_path).unwrap();
    let got_vars: Vec<String> = nc_zst
        .variables()
        .unwrap()
        .iter()
        .map(|v| v.name.clone())
        .collect();
    assert_eq!(got_vars, expected_vars);

    let limited = NcOpenOptions::default().with_max_archive_bytes(16);
    assert!(NcFile::open_with_options(&zst_path, limited).is_err());

    // Multi-frame seekable zstd random-access verification.
    let seek_bytes = build_seekable_zstd(&raw, 512, true);
    let seek_path = tmp.path().join("seekable.nc.zst");
    std::fs::write(&seek_path, &seek_bytes).unwrap();
    let members = list_archive_members(&seek_path, None).unwrap();
    assert_eq!(members[0].method, "zstd-seekable");
    assert!(members[0].is_zero_copy);

    let nc_seek = NcFile::open(&seek_path).unwrap();
    let seek_vars: Vec<String> = nc_seek
        .variables()
        .unwrap()
        .iter()
        .map(|v| v.name.clone())
        .collect();
    assert_eq!(seek_vars, expected_vars);

    // Spy test: reading a tiny slice of a large seekable payload only touches overlapping frames.
    let big_payload: Vec<u8> = (0..(16 * 4096)).map(|i| (i % 251) as u8).collect();
    let big_seek = build_seekable_zstd(&big_payload, 4096, true);
    let spy = Arc::new(CountingStorage {
        inner: Arc::new(BytesStorage::new(big_seek)),
        reads: AtomicUsize::new(0),
        bytes_read: AtomicUsize::new(0),
    });
    let opened = open_archive_storage(
        Arc::clone(&spy) as DynStorage,
        None,
        None,
        Some("big.nc.zst"),
    )
    .unwrap();
    let mid = opened.read_range(5 * 4096 + 100, 64).unwrap();
    assert_eq!(mid.as_ref(), &big_payload[5 * 4096 + 100..5 * 4096 + 164]);
    assert!(
        spy.bytes_read.load(Ordering::Relaxed) < big_payload.len() / 2,
        "seekable zstd must not read the entire archive for a single-frame slice"
    );

    // Corrupt seek-table checksum must fail.
    let mut bad = seek_bytes.clone();
    let csum_pos = bad.len() - 9 - 4;
    bad[csum_pos] ^= 0xff;
    let bad_storage = Arc::new(BytesStorage::new(bad)) as DynStorage;
    let bad_opened = open_archive_storage(bad_storage, None, None, Some("bad.nc.zst")).unwrap();
    assert!(bad_opened.read_range(0, raw.len()).is_err());
}

#[test]
fn seekable_zstd_rejects_oob_len_before_allocating() {
    let payload = vec![42u8; 256];
    let seek_bytes = build_seekable_zstd(&payload, 256, true);
    let storage = Arc::new(BytesStorage::new(seek_bytes)) as DynStorage;
    let opened = open_archive_storage(storage, None, None, Some("one_frame.nc.zst")).unwrap();

    let err = match opened.read_range(0, usize::MAX / 2) {
        Ok(_) => panic!("OOB len must fail before allocating"),
        Err(err) => err,
    };
    assert!(
        matches!(err, hdf5_reader::error::Error::UnexpectedEof { .. }),
        "expected UnexpectedEof, got {err:?}"
    );
    let err_overflow = match opened.read_range(u64::MAX - 4, 8) {
        Ok(_) => panic!("overflowing offset + len must fail"),
        Err(err) => err,
    };
    assert!(
        matches!(
            err_overflow,
            hdf5_reader::error::Error::OffsetOutOfBounds(_)
        ),
        "expected OffsetOutOfBounds, got {err_overflow:?}"
    );
}

#[test]
fn zip_store_zero_copy_deflate_member_spec_and_security() {
    let tmp = tempfile::tempdir().unwrap();
    let raw_a = build_cdf1_fixture(1.0);
    let raw_b = build_cdf1_fixture(20.0);

    // Auto-select single .nc alongside non-nc file; verify STORE is zero-copy.
    let store_zip = zip_bytes(
        &[("README.txt", b"notes"), ("nested/a.nc", &raw_a)],
        ZipCompression::Store,
    );
    let store_path = tmp.path().join("single.zip");
    std::fs::write(&store_path, &store_zip).unwrap();

    let members = list_archive_members(&store_path, None).unwrap();
    assert_eq!(members.len(), 2);
    let nc_member = members.iter().find(|m| m.name == "nested/a.nc").unwrap();
    assert_eq!(nc_member.method, "store");
    assert!(nc_member.is_zero_copy);
    let data_off = nc_member.data_offset.unwrap() as usize;

    let outer_arc: Arc<[u8]> = Arc::from(store_zip.clone());
    let expected_ptr = outer_arc[data_off..].as_ptr();
    let view = SubRangeStorage::new(
        Arc::new(BytesStorage::from_shared(outer_arc)),
        data_off as u64,
        raw_a.len() as u64,
    )
    .unwrap();
    let buf = view.read_range(0, raw_a.len()).unwrap();
    assert_eq!(buf.as_ptr(), expected_ptr);

    let nc = NcFile::open(&store_path).unwrap();
    assert_eq!(
        nc.read_variable::<f32>("temp").unwrap().as_slice().unwrap(),
        &[1.0, 2.0, 3.0, 4.0]
    );

    // Multi-member DEFLATE ZIP with explicit `::` and `member=` selection.
    let multi_zip = zip_bytes(
        &[("a.nc", &raw_a), ("b.nc", &raw_b)],
        ZipCompression::Deflate(6),
    );
    let multi_path = tmp.path().join("multi.zip");
    std::fs::write(&multi_path, &multi_zip).unwrap();

    assert!(NcFile::open(&multi_path).is_err());
    let spec = format!("{}::b.nc", multi_path.display());
    assert_eq!(split_archive_spec(&spec).unwrap().1, Some("b.nc"));
    let nc_b = NcFile::open(&spec).unwrap();
    assert_eq!(
        nc_b.read_variable::<f32>("temp")
            .unwrap()
            .as_slice()
            .unwrap(),
        &[20.0, 21.0, 22.0, 23.0]
    );

    let opts = NcOpenOptions::default().with_archive_member("a.nc");
    let nc_a = NcFile::open_with_options(&multi_path, opts).unwrap();
    assert_eq!(
        nc_a.read_variable::<f32>("temp")
            .unwrap()
            .as_slice()
            .unwrap(),
        &[1.0, 2.0, 3.0, 4.0]
    );

    // Corrupt CRC32 must fail.
    let mut bad_zip = multi_zip.clone();
    let crc_off = bad_zip
        .windows(4)
        .position(|w| w == [0x50, 0x4b, 0x01, 0x02])
        .unwrap()
        + 16;
    bad_zip[crc_off] ^= 0xaa;
    assert!(NcFile::from_bytes(&bad_zip).is_err());

    // Encrypted bit flag must fail.
    let mut enc_zip = store_zip;
    let cd_off = enc_zip
        .windows(4)
        .position(|w| w == [0x50, 0x4b, 0x01, 0x02])
        .unwrap();
    enc_zip[cd_off + 8] |= 1;
    assert!(NcFile::from_bytes(&enc_zip).is_err());
}

#[test]
fn tar_ustar_pax_gnu_and_compressed_tar_streams() {
    let tmp = tempfile::tempdir().unwrap();
    let raw = build_cdf1_fixture(50.0);

    // Build TAR with README before the unique NetCDF member using PAX long path.
    let long_name = "archive_dir/sub_directory/climate_model_run_with_long_name_for_pax.nc";
    let mut tar = Vec::new();
    push_tar_entry(&mut tar, "README.txt", "", b'0', b"metadata");
    push_tar_entry(
        &mut tar,
        "PaxHeader/item",
        "",
        b'x',
        &build_pax_header(long_name),
    );
    push_tar_entry(&mut tar, "truncated_placeholder.nc", "", b'0', &raw);
    push_tar_entry(&mut tar, "sym.nc", "", b'2', b"");
    finish_tar(&mut tar);

    let tar_path = tmp.path().join("bundle.tar");
    std::fs::write(&tar_path, &tar).unwrap();
    let members = list_archive_members(&tar_path, None).unwrap();
    assert_eq!(members.len(), 2);
    assert_eq!(members[1].name, long_name);
    assert!(members[1].is_zero_copy);

    let nc_tar = NcFile::open(&tar_path).unwrap();
    assert_eq!(
        nc_tar
            .read_variable::<f32>("temp")
            .unwrap()
            .as_slice()
            .unwrap(),
        &[50.0, 51.0, 52.0, 53.0]
    );

    // Symlink target must not be selectable.
    let sym_opts = NcOpenOptions::default().with_archive_member("sym.nc");
    assert!(NcFile::open_with_options(&tar_path, sym_opts).is_err());

    // `.tar.gz` and `.tar.zst` must auto-select the unique .nc even when README comes first.
    let tgz_path = tmp.path().join("bundle.tar.gz");
    std::fs::write(&tgz_path, gzip_bytes(&tar)).unwrap();
    let nc_tgz = NcFile::open(&tgz_path).unwrap();
    assert_eq!(
        nc_tgz
            .read_variable::<f32>("temp")
            .unwrap()
            .as_slice()
            .unwrap(),
        &[50.0, 51.0, 52.0, 53.0]
    );

    let tzst_path = tmp.path().join("bundle.tar.zst");
    std::fs::write(&tzst_path, nczarr_zstd::compress(&tar, true).unwrap()).unwrap();
    let nc_tzst = NcFile::open(&tzst_path).unwrap();
    assert_eq!(
        nc_tzst
            .read_variable::<f32>("temp")
            .unwrap()
            .as_slice()
            .unwrap(),
        &[50.0, 51.0, 52.0, 53.0]
    );

    // Path traversal inside TAR must be rejected.
    let mut evil_tar = Vec::new();
    push_tar_entry(&mut evil_tar, "../escape.nc", "", b'0', &raw);
    finish_tar(&mut evil_tar);
    assert!(NcFile::from_bytes(&evil_tar).is_err());

    // GNU LongName (`L`) + USTAR prefix.
    let mut gnu_tar = Vec::new();
    push_tar_entry(
        &mut gnu_tar,
        "././@LongLink",
        "",
        b'L',
        b"gnu/nested/data.nc\0",
    );
    push_tar_entry(&mut gnu_tar, "short.nc", "", b'0', &raw);
    finish_tar(&mut gnu_tar);
    let nc_gnu = NcFile::from_bytes(&gnu_tar).unwrap();
    assert_eq!(
        nc_gnu
            .read_variable::<f32>("temp")
            .unwrap()
            .as_slice()
            .unwrap(),
        &[50.0, 51.0, 52.0, 53.0]
    );

    let mut pref_tar = Vec::new();
    push_tar_entry(&mut pref_tar, "leaf.nc", "deep/prefix", b'0', &raw);
    finish_tar(&mut pref_tar);
    let pref_path = tmp.path().join("prefix.tar");
    std::fs::write(&pref_path, &pref_tar).unwrap();
    let pref_members = list_archive_members(&pref_path, None).unwrap();
    assert_eq!(pref_members[0].name, "deep/prefix/leaf.nc");

    // Local PAX (`x`) and GNU LongName (`L`) attached to directory (`5`) headers must not leak
    // onto the following regular `.nc` member.
    let mut dir_leak_tar = Vec::new();
    push_tar_entry(
        &mut dir_leak_tar,
        "PaxHeader/dir",
        "",
        b'x',
        &build_pax_header("very/long/directory/name/with/trailing/slash/"),
    );
    push_tar_entry(&mut dir_leak_tar, "shortdir/", "", b'5', &[]);
    push_tar_entry(
        &mut dir_leak_tar,
        "././@LongLink",
        "",
        b'L',
        b"another/gnu/directory/with/trailing/slash/\0",
    );
    push_tar_entry(&mut dir_leak_tar, "shortdir2/", "", b'5', &[]);
    push_tar_entry(&mut dir_leak_tar, "a.nc", "", b'0', &raw);
    finish_tar(&mut dir_leak_tar);
    let dir_leak_path = tmp.path().join("dir_overrides.tar");
    std::fs::write(&dir_leak_path, &dir_leak_tar).unwrap();
    let dir_members = list_archive_members(&dir_leak_path, None).unwrap();
    assert_eq!(dir_members.len(), 1);
    assert_eq!(dir_members[0].name, "a.nc");
    let nc_after_dirs = NcFile::open(&dir_leak_path).unwrap();
    assert_eq!(
        nc_after_dirs
            .read_variable::<f32>("temp")
            .unwrap()
            .as_slice()
            .unwrap(),
        &[50.0, 51.0, 52.0, 53.0]
    );

    // Global PAX `path` overrides USTAR `prefix/name`.
    let mut gpax_tar = Vec::new();
    push_tar_entry(
        &mut gpax_tar,
        "PaxHeader/global",
        "",
        b'g',
        &build_pax_header("global/override.nc"),
    );
    push_tar_entry(&mut gpax_tar, "leaf.nc", "ustar/prefix", b'0', &raw);
    finish_tar(&mut gpax_tar);
    let gpax_path = tmp.path().join("global_pax.tar");
    std::fs::write(&gpax_path, &gpax_tar).unwrap();
    let gpax_members = list_archive_members(&gpax_path, None).unwrap();
    assert_eq!(gpax_members[0].name, "global/override.nc");
}

#[test]
fn plain_tar_with_nc4_first_member_detection_and_selection() {
    let tmp = tempfile::tempdir().unwrap();
    let nc4_a = fixture_bytes("netcdf4/nc4_basic.nc");
    let nc4_b = fixture_bytes("netcdf4/nc4_scalar_variable.nc");
    let expected_a_vars: Vec<String> = NcFile::from_bytes(&nc4_a)
        .unwrap()
        .variables()
        .unwrap()
        .iter()
        .map(|v| v.name.clone())
        .collect();
    let expected_b_vars: Vec<String> = NcFile::from_bytes(&nc4_b)
        .unwrap()
        .variables()
        .unwrap()
        .iter()
        .map(|v| v.name.clone())
        .collect();

    // Single NC4/HDF5 member placed immediately at offset 512 (same offset as an HDF5 user block).
    let mut single_tar = Vec::new();
    push_tar_entry(&mut single_tar, "inner.nc", "", b'0', &nc4_a);
    finish_tar(&mut single_tar);
    let single_path = tmp.path().join("single_nc4.tar");
    std::fs::write(&single_path, &single_tar).unwrap();

    let storage: DynStorage = Arc::new(BytesStorage::new(single_tar.clone()));
    assert_eq!(
        detect_storage_container(&storage).unwrap(),
        ContainerKind::Tar
    );
    assert!(detect_format_in_bytes(&single_tar).is_err());
    assert!(detect_format_with_offset(&single_path).is_err());

    let members = list_archive_members(&single_path, None).unwrap();
    assert_eq!(members.len(), 1);
    assert_eq!(members[0].name, "inner.nc");
    assert_eq!(members[0].method, "tar");
    assert!(members[0].is_zero_copy);

    let spec = format!("{}::inner.nc", single_path.display());
    for nc in [
        NcFile::open(&single_path).unwrap(),
        NcFile::open(&spec).unwrap(),
        NcFile::open_with_options(
            &single_path,
            NcOpenOptions::default().with_archive_member("inner.nc"),
        )
        .unwrap(),
        NcFile::from_bytes(&single_tar).unwrap(),
        NcFile::from_storage(Arc::clone(&storage)).unwrap(),
    ] {
        let got: Vec<String> = nc
            .variables()
            .unwrap()
            .iter()
            .map(|v| v.name.clone())
            .collect();
        assert_eq!(got, expected_a_vars);
    }

    // Multi-member TAR with NC4/HDF5 as member #1 must fail without member selection
    // instead of silently opening member #1 as an HDF5 user-block file.
    let mut multi_tar = Vec::new();
    push_tar_entry(&mut multi_tar, "first.nc", "", b'0', &nc4_a);
    push_tar_entry(&mut multi_tar, "second.nc", "", b'0', &nc4_b);
    finish_tar(&mut multi_tar);
    let multi_path = tmp.path().join("multi_nc4.tar");
    std::fs::write(&multi_path, &multi_tar).unwrap();

    assert!(NcFile::open(&multi_path).is_err());
    assert!(NcFile::from_bytes(&multi_tar).is_err());
    let second_spec = format!("{}::second.nc", multi_path.display());
    let nc_second = NcFile::open(&second_spec).unwrap();
    let got_second: Vec<String> = nc_second
        .variables()
        .unwrap()
        .iter()
        .map(|v| v.name.clone())
        .collect();
    assert_eq!(got_second, expected_b_vars);
}

struct RangeCountingStorage {
    inner: DynStorage,
    read_range_calls: AtomicUsize,
    read_range_into_calls: AtomicUsize,
    read_ranges_into_calls: AtomicUsize,
    read_ranges_into_items: AtomicUsize,
}

impl RangeCountingStorage {
    fn new(inner: DynStorage) -> Self {
        Self {
            inner,
            read_range_calls: AtomicUsize::new(0),
            read_range_into_calls: AtomicUsize::new(0),
            read_ranges_into_calls: AtomicUsize::new(0),
            read_ranges_into_items: AtomicUsize::new(0),
        }
    }

    fn reset(&self) {
        self.read_range_calls.store(0, Ordering::Relaxed);
        self.read_range_into_calls.store(0, Ordering::Relaxed);
        self.read_ranges_into_calls.store(0, Ordering::Relaxed);
        self.read_ranges_into_items.store(0, Ordering::Relaxed);
    }
}

impl Storage for RangeCountingStorage {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_range(&self, offset: u64, len: usize) -> hdf5_reader::error::Result<StorageBuffer> {
        self.read_range_calls.fetch_add(1, Ordering::Relaxed);
        self.inner.read_range(offset, len)
    }

    fn read_range_into(&self, offset: u64, dst: &mut [u8]) -> hdf5_reader::error::Result<()> {
        self.read_range_into_calls.fetch_add(1, Ordering::Relaxed);
        self.inner.read_range_into(offset, dst)
    }

    fn read_ranges_into(&self, ops: &mut [(u64, &mut [u8])]) -> hdf5_reader::error::Result<()> {
        self.read_ranges_into_calls.fetch_add(1, Ordering::Relaxed);
        self.read_ranges_into_items
            .fetch_add(ops.len(), Ordering::Relaxed);
        self.inner.read_ranges_into(ops)
    }
}

#[test]
fn sub_range_storage_forwards_multi_range_reads_for_tar_and_zip() {
    let payload: Vec<u8> = (0..4096).map(|i| ((i * 17 + 3) % 251) as u8).collect();

    // 1. Direct SubRangeStorage dispatch, empty/single/multi-range, and fail-fast OOB.
    let mut outer = vec![0xAAu8; 256];
    outer.extend_from_slice(&payload);
    outer.extend_from_slice(&[0xBBu8; 128]);
    let spy = Arc::new(RangeCountingStorage::new(Arc::new(BytesStorage::new(
        outer,
    ))));
    let sub =
        SubRangeStorage::new(Arc::clone(&spy) as DynStorage, 256, payload.len() as u64).unwrap();

    // Empty ops makes zero backend calls.
    let mut empty_ops: Vec<(u64, &mut [u8])> = Vec::new();
    sub.read_ranges_into(&mut empty_ops).unwrap();
    assert_eq!(spy.read_range_calls.load(Ordering::Relaxed), 0);
    assert_eq!(spy.read_range_into_calls.load(Ordering::Relaxed), 0);
    assert_eq!(spy.read_ranges_into_calls.load(Ordering::Relaxed), 0);

    // Single op delegates directly to read_range_into.
    let mut single_buf = vec![0u8; 64];
    sub.read_ranges_into(&mut [(100, single_buf.as_mut_slice())])
        .unwrap();
    assert_eq!(single_buf, payload[100..164]);
    assert_eq!(spy.read_range_into_calls.load(Ordering::Relaxed), 1);
    assert_eq!(spy.read_ranges_into_calls.load(Ordering::Relaxed), 0);
    assert_eq!(spy.read_range_calls.load(Ordering::Relaxed), 0);

    // Multi-range forwards in a single inner.read_ranges_into call.
    spy.reset();
    let ranges = [(0usize, 32usize), (512, 64), (2000, 128), (4000, 96)];
    let mut bufs: Vec<Vec<u8>> = ranges.iter().map(|(_, len)| vec![0u8; *len]).collect();
    {
        let mut ops: Vec<(u64, &mut [u8])> = ranges
            .iter()
            .zip(bufs.iter_mut())
            .map(|((off, _), b)| (*off as u64, b.as_mut_slice()))
            .collect();
        sub.read_ranges_into(&mut ops).unwrap();
    }
    assert_eq!(spy.read_ranges_into_calls.load(Ordering::Relaxed), 1);
    assert_eq!(spy.read_ranges_into_items.load(Ordering::Relaxed), 4);
    assert_eq!(spy.read_range_into_calls.load(Ordering::Relaxed), 0);
    assert_eq!(spy.read_range_calls.load(Ordering::Relaxed), 0);
    for ((off, len), buf) in ranges.iter().zip(bufs.iter()) {
        assert_eq!(buf.as_slice(), &payload[*off..*off + *len]);
    }

    // Fail-fast OOB (UnexpectedEof) before calling inner.
    spy.reset();
    let mut ok_buf = vec![0u8; 16];
    let mut oob_buf = vec![0u8; 16];
    let err = sub
        .read_ranges_into(&mut [
            (0, ok_buf.as_mut_slice()),
            (payload.len() as u64 - 8, oob_buf.as_mut_slice()),
        ])
        .unwrap_err();
    assert!(matches!(
        err,
        hdf5_reader::error::Error::UnexpectedEof { .. }
    ));
    assert_eq!(spy.read_ranges_into_calls.load(Ordering::Relaxed), 0);
    assert_eq!(spy.read_range_into_calls.load(Ordering::Relaxed), 0);
    assert_eq!(spy.read_range_calls.load(Ordering::Relaxed), 0);

    // Fail-fast offset overflow (OffsetOutOfBounds) before calling inner.
    let err_ovf = sub
        .read_ranges_into(&mut [
            (0, ok_buf.as_mut_slice()),
            (u64::MAX - 4, oob_buf.as_mut_slice()),
        ])
        .unwrap_err();
    assert!(matches!(
        err_ovf,
        hdf5_reader::error::Error::OffsetOutOfBounds(_)
    ));
    assert_eq!(spy.read_ranges_into_calls.load(Ordering::Relaxed), 0);

    // 2. TAR archive member via SubRangeStorage.
    let mut tar_bytes = Vec::new();
    push_tar_entry(&mut tar_bytes, "data.nc", "", b'0', &payload);
    finish_tar(&mut tar_bytes);
    let tar_spy = Arc::new(RangeCountingStorage::new(Arc::new(BytesStorage::new(
        tar_bytes,
    ))));
    let tar_member = open_archive_storage(
        Arc::clone(&tar_spy) as DynStorage,
        None,
        None,
        Some("bundle.tar"),
    )
    .unwrap();
    tar_spy.reset();
    let mut tar_bufs: Vec<Vec<u8>> = ranges.iter().map(|(_, len)| vec![0u8; *len]).collect();
    {
        let mut ops: Vec<(u64, &mut [u8])> = ranges
            .iter()
            .zip(tar_bufs.iter_mut())
            .map(|((off, _), b)| (*off as u64, b.as_mut_slice()))
            .collect();
        tar_member.read_ranges_into(&mut ops).unwrap();
    }
    assert_eq!(tar_spy.read_ranges_into_calls.load(Ordering::Relaxed), 1);
    assert_eq!(tar_spy.read_ranges_into_items.load(Ordering::Relaxed), 4);
    assert_eq!(tar_spy.read_range_into_calls.load(Ordering::Relaxed), 0);
    assert_eq!(tar_spy.read_range_calls.load(Ordering::Relaxed), 0);
    for ((off, len), buf) in ranges.iter().zip(tar_bufs.iter()) {
        assert_eq!(buf.as_slice(), &payload[*off..*off + *len]);
    }

    // 3. Stored ZIP archive member via SubRangeStorage.
    let store_zip = zip_bytes(&[("data.nc", &payload)], ZipCompression::Store);
    let zip_spy = Arc::new(RangeCountingStorage::new(Arc::new(BytesStorage::new(
        store_zip,
    ))));
    let zip_member = open_archive_storage(
        Arc::clone(&zip_spy) as DynStorage,
        None,
        None,
        Some("bundle.zip"),
    )
    .unwrap();
    zip_spy.reset();
    let mut zip_bufs: Vec<Vec<u8>> = ranges.iter().map(|(_, len)| vec![0u8; *len]).collect();
    {
        let mut ops: Vec<(u64, &mut [u8])> = ranges
            .iter()
            .zip(zip_bufs.iter_mut())
            .map(|((off, _), b)| (*off as u64, b.as_mut_slice()))
            .collect();
        zip_member.read_ranges_into(&mut ops).unwrap();
    }
    assert_eq!(zip_spy.read_ranges_into_calls.load(Ordering::Relaxed), 1);
    assert_eq!(zip_spy.read_ranges_into_items.load(Ordering::Relaxed), 4);
    assert_eq!(zip_spy.read_range_into_calls.load(Ordering::Relaxed), 0);
    assert_eq!(zip_spy.read_range_calls.load(Ordering::Relaxed), 0);
    for ((off, len), buf) in ranges.iter().zip(zip_bufs.iter()) {
        assert_eq!(buf.as_slice(), &payload[*off..*off + *len]);
    }
}

#[test]
fn seekable_zstd_coalesces_multi_range_and_multi_frame_reads() {
    let frame_size = 1024usize;
    let payload: Vec<u8> = (0..(12 * frame_size))
        .map(|i| ((i * 29 + 7) % 251) as u8)
        .collect();
    let seek_bytes = build_seekable_zstd(&payload, frame_size, true);
    let spy = Arc::new(RangeCountingStorage::new(Arc::new(BytesStorage::new(
        seek_bytes,
    ))));
    let opened =
        SeekableZstdStorage::open(Arc::clone(&spy) as DynStorage, 64 * 1024 * 1024).unwrap();

    // 1. Multi-range read with duplicate and overlapping ranges across 4 unique frames (0, 1, 3, 5).
    spy.reset();
    let reqs = [
        (100usize, 120usize),        // frame 0
        (150, 80),                   // frame 0 (overlapping)
        (frame_size - 32, 96),       // frames 0 and 1
        (3 * frame_size + 10, 64),   // frame 3
        (3 * frame_size + 10, 64),   // frame 3 (duplicate)
        (5 * frame_size + 500, 100), // frame 5
    ];
    let mut bufs: Vec<Vec<u8>> = reqs.iter().map(|(_, len)| vec![0u8; *len]).collect();
    {
        let mut ops: Vec<(u64, &mut [u8])> = reqs
            .iter()
            .zip(bufs.iter_mut())
            .map(|((off, _), b)| (*off as u64, b.as_mut_slice()))
            .collect();
        opened.read_ranges_into(&mut ops).unwrap();
    }
    assert_eq!(spy.read_ranges_into_calls.load(Ordering::Relaxed), 1);
    assert_eq!(spy.read_ranges_into_items.load(Ordering::Relaxed), 4);
    assert_eq!(spy.read_range_calls.load(Ordering::Relaxed), 0);
    assert_eq!(spy.read_range_into_calls.load(Ordering::Relaxed), 0);
    for ((off, len), buf) in reqs.iter().zip(bufs.iter()) {
        assert_eq!(buf.as_slice(), &payload[*off..*off + *len]);
    }

    // 2. Re-reading cached ranges issues zero backend I/O.
    spy.reset();
    {
        let mut ops: Vec<(u64, &mut [u8])> = reqs
            .iter()
            .zip(bufs.iter_mut())
            .map(|((off, _), b)| (*off as u64, b.as_mut_slice()))
            .collect();
        opened.read_ranges_into(&mut ops).unwrap();
    }
    assert_eq!(spy.read_ranges_into_calls.load(Ordering::Relaxed), 0);
    assert_eq!(spy.read_range_calls.load(Ordering::Relaxed), 0);
    assert_eq!(spy.read_range_into_calls.load(Ordering::Relaxed), 0);

    // 3. Partial cache hit (frames 0 & 3 cached, frames 2 & 4 uncached) fetches only 2 missing frames.
    spy.reset();
    let partial_reqs = [
        (20usize, 40usize),       // frame 0 (cached)
        (2 * frame_size + 5, 50), // frame 2 (missing)
        (3 * frame_size + 5, 50), // frame 3 (cached)
        (4 * frame_size + 5, 50), // frame 4 (missing)
    ];
    let mut partial_bufs: Vec<Vec<u8>> = partial_reqs
        .iter()
        .map(|(_, len)| vec![0u8; *len])
        .collect();
    {
        let mut ops: Vec<(u64, &mut [u8])> = partial_reqs
            .iter()
            .zip(partial_bufs.iter_mut())
            .map(|((off, _), b)| (*off as u64, b.as_mut_slice()))
            .collect();
        opened.read_ranges_into(&mut ops).unwrap();
    }
    assert_eq!(spy.read_ranges_into_calls.load(Ordering::Relaxed), 1);
    assert_eq!(spy.read_ranges_into_items.load(Ordering::Relaxed), 2);
    assert_eq!(spy.read_range_calls.load(Ordering::Relaxed), 0);
    assert_eq!(spy.read_range_into_calls.load(Ordering::Relaxed), 0);
    for ((off, len), buf) in partial_reqs.iter().zip(partial_bufs.iter()) {
        assert_eq!(buf.as_slice(), &payload[*off..*off + *len]);
    }

    // 4. Multi-frame single read_range_into across 4 uncached frames (8..12) uses one read_ranges_into call.
    spy.reset();
    let start = 8 * frame_size + 16;
    let span_len = 3 * frame_size + 200;
    let mut multi_buf = vec![0u8; span_len];
    opened
        .read_range_into(start as u64, &mut multi_buf)
        .unwrap();
    assert_eq!(multi_buf.as_slice(), &payload[start..start + span_len]);
    assert_eq!(spy.read_ranges_into_calls.load(Ordering::Relaxed), 1);
    assert_eq!(spy.read_ranges_into_items.load(Ordering::Relaxed), 4);
    assert_eq!(spy.read_range_calls.load(Ordering::Relaxed), 0);
    assert_eq!(spy.read_range_into_calls.load(Ordering::Relaxed), 0);
}

#[test]
fn seekable_zstd_bounds_frame_windows_and_validates_errors() {
    let frame_size = 512usize;
    let num_frames = 24usize;
    let payload: Vec<u8> = (0..(num_frames * frame_size))
        .map(|i| ((i * 13 + 5) % 251) as u8)
        .collect();
    let seek_bytes = build_seekable_zstd(&payload, frame_size, true);

    // 1. Spanning 24 frames (> MAX_CACHED_FRAMES = 16) issues 2 bounded read_ranges_into windows (16 + 8)
    //    and preserves exact output even though window 2 evicts early cached frames.
    let spy = Arc::new(RangeCountingStorage::new(Arc::new(BytesStorage::new(
        seek_bytes.clone(),
    ))));
    let opened =
        SeekableZstdStorage::open(Arc::clone(&spy) as DynStorage, 64 * 1024 * 1024).unwrap();
    spy.reset();
    let mut all = vec![0u8; payload.len()];
    opened.read_range_into(0, &mut all).unwrap();
    assert_eq!(all, payload);
    assert_eq!(spy.read_ranges_into_calls.load(Ordering::Relaxed), 2);
    assert_eq!(
        spy.read_ranges_into_items.load(Ordering::Relaxed),
        num_frames
    );
    assert_eq!(spy.read_range_calls.load(Ordering::Relaxed), 0);
    assert_eq!(spy.read_range_into_calls.load(Ordering::Relaxed), 0);

    // 2. Empty ops and empty individual dst buffers succeed without backend I/O.
    spy.reset();
    let mut empty_ops: Vec<(u64, &mut [u8])> = Vec::new();
    opened.read_ranges_into(&mut empty_ops).unwrap();
    let mut zero_a = Vec::new();
    let mut zero_b = Vec::new();
    opened
        .read_ranges_into(&mut [
            (0, zero_a.as_mut_slice()),
            (payload.len() as u64, zero_b.as_mut_slice()),
        ])
        .unwrap();
    assert_eq!(spy.read_ranges_into_calls.load(Ordering::Relaxed), 0);
    assert_eq!(spy.read_range_calls.load(Ordering::Relaxed), 0);

    // 3. Fail-fast OOB and overflow before any backend I/O.
    let mut buf_a = vec![0u8; 32];
    let mut buf_b = vec![0u8; 32];
    let err_eof = opened
        .read_ranges_into(&mut [
            (0, buf_a.as_mut_slice()),
            (payload.len() as u64 - 8, buf_b.as_mut_slice()),
        ])
        .unwrap_err();
    assert!(matches!(
        err_eof,
        hdf5_reader::error::Error::UnexpectedEof { .. }
    ));
    assert_eq!(spy.read_ranges_into_calls.load(Ordering::Relaxed), 0);

    let err_ovf = opened
        .read_ranges_into(&mut [
            (0, buf_a.as_mut_slice()),
            (u64::MAX - 4, buf_b.as_mut_slice()),
        ])
        .unwrap_err();
    assert!(matches!(
        err_ovf,
        hdf5_reader::error::Error::OffsetOutOfBounds(_)
    ));
    assert_eq!(spy.read_ranges_into_calls.load(Ordering::Relaxed), 0);

    // 4. Corrupt checksum returns InvalidData on read_ranges_into.
    let mut bad = seek_bytes;
    let csum_pos = bad.len() - 9 - 4;
    bad[csum_pos] ^= 0xff;
    let bad_opened = open_archive_storage(
        Arc::new(BytesStorage::new(bad)) as DynStorage,
        None,
        None,
        Some("bad_checksum.nc.zst"),
    )
    .unwrap();
    let mut b0 = vec![0u8; 32];
    let mut b_last = vec![0u8; 32];
    let err_bad = bad_opened
        .read_ranges_into(&mut [
            (0, b0.as_mut_slice()),
            (
                (num_frames - 1) as u64 * frame_size as u64,
                b_last.as_mut_slice(),
            ),
        ])
        .unwrap_err();
    assert!(matches!(err_bad, hdf5_reader::error::Error::InvalidData(_)));
}

#[test]
fn tar_stream_skips_oversized_leading_non_nc_member_and_rejects_dot_slash_symlink() {
    use std::io::Cursor;

    use netcdf_reader::archive::tar::open_tar_stream_member_storage;

    let raw = build_cdf1_fixture(77.0);
    let oversized = vec![0xAAu8; 2048];

    // 1. Oversized leading non-NetCDF member (> max_bytes=1024) must not abort
    //    auto-selection before reaching a small unique NetCDF member.
    let mut tar = Vec::new();
    push_tar_entry(&mut tar, "README.bin", "", b'0', &oversized);
    push_tar_entry(&mut tar, "data.nc", "", b'0', &raw);
    finish_tar(&mut tar);

    let selected = open_tar_stream_member_storage(&mut Cursor::new(&tar), None, 1024).unwrap();
    let nc = NcFile::from_storage(selected).unwrap();
    assert_eq!(
        nc.read_variable::<f32>("temp").unwrap().as_slice().unwrap(),
        &[77.0, 78.0, 79.0, 80.0]
    );

    // 2. When an oversized non-NetCDF member is the sole member, report size limit error.
    let mut sole_big = Vec::new();
    push_tar_entry(&mut sole_big, "README.bin", "", b'0', &oversized);
    finish_tar(&mut sole_big);
    let err = open_tar_stream_member_storage(&mut Cursor::new(&sole_big), None, 1024)
        .err()
        .expect("sole oversized member must fail");
    assert!(
        err.to_string().contains("exceeds max archive limit"),
        "unexpected error: {err}"
    );

    // 3. Disallowed symlink stored with leading `./` must still be rejected when requested without `./`.
    let mut sym_tar = Vec::new();
    push_tar_entry(&mut sym_tar, "./link.nc", "", b'2', b"");
    finish_tar(&mut sym_tar);
    let sym_err = open_tar_stream_member_storage(&mut Cursor::new(&sym_tar), Some("link.nc"), 4096)
        .err()
        .expect("disallowed ./link.nc requested as link.nc must fail");
    assert!(
        sym_err.to_string().contains("symlink") && sym_err.to_string().contains("link.nc"),
        "unexpected symlink error: {sym_err}"
    );
}
