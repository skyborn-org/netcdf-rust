use netcdf_reader::{
    detect_format_in_bytes, detect_format_with_offset, NcFile, NcFormat, NcOpenOptions,
    NcSliceInfo, NcSliceInfoElem, NcStorageMode,
};

fn pnetcdf_fixture(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/pnetcdf")
        .join(name)
}

#[test]
fn storage_mode_parse_and_classic_modes_agree() {
    assert_eq!(NcStorageMode::parse("auto").unwrap(), NcStorageMode::Auto);
    assert_eq!(NcStorageMode::parse("FILE").unwrap(), NcStorageMode::File);
    assert_eq!(NcStorageMode::parse("mmap").unwrap(), NcStorageMode::Mmap);
    assert_eq!(
        NcStorageMode::parse("block_cache").unwrap(),
        NcStorageMode::BlockCache
    );
    assert!(NcStorageMode::parse("unknown").is_err());

    let path = pnetcdf_fixture("pnetcdf_cdf1_fixed.nc");
    let baseline =
        NcFile::open_with_storage_mode(&path, NcStorageMode::File, NcOpenOptions::default())
            .unwrap();
    let var_name = baseline.variables().unwrap()[0].name().to_string();
    let expected = baseline.read_variable_as_f64(&var_name).unwrap();

    for mode in [
        NcStorageMode::Auto,
        NcStorageMode::File,
        NcStorageMode::Mmap,
        NcStorageMode::BlockCache,
    ] {
        let file = NcFile::open_with_storage_mode(&path, mode, NcOpenOptions::default()).unwrap();
        assert_eq!(file.format(), NcFormat::Classic);
        assert_eq!(file.read_variable_as_f64(&var_name).unwrap(), expected);
    }
}

#[test]
fn format_detection_reports_hdf5_user_block_offset() {
    let hdf5_magic = [0x89u8, b'H', b'D', b'F', 0x0D, 0x0A, 0x1A, 0x0A];
    for offset in [0usize, 512, 1024, 4096] {
        let mut buf = vec![0u8; offset];
        buf.extend_from_slice(&hdf5_magic);
        assert_eq!(
            detect_format_in_bytes(&buf).unwrap(),
            (NcFormat::Nc4, offset as u64)
        );
    }
    let mut bad = vec![0u8; 700];
    bad.extend_from_slice(&hdf5_magic);
    assert!(detect_format_in_bytes(&bad).is_err());

    let classic_path = pnetcdf_fixture("pnetcdf_cdf2_interleaved_records.nc");
    assert_eq!(
        detect_format_with_offset(&classic_path).unwrap(),
        (NcFormat::Offset64, 0)
    );

    let user_block_path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/hdf5/user_block.h5");
    let (fmt, off) = detect_format_with_offset(&user_block_path).unwrap();
    assert_eq!(fmt, NcFormat::Nc4);
    assert!(off >= 512 && off.is_power_of_two());
}

#[cfg(feature = "netcdf4")]
#[test]
fn nc4_storage_modes_and_chunk_scoped_string_and_vlen_slices() {
    use netcdf_reader::NcValue;

    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/netcdf4/nc4_descendant_unlimited.nc");
    for mode in [
        NcStorageMode::Auto,
        NcStorageMode::File,
        NcStorageMode::Mmap,
        NcStorageMode::BlockCache,
    ] {
        let file = NcFile::open_with_storage_mode(&path, mode, NcOpenOptions::default()).unwrap();
        assert_eq!(file.format(), NcFormat::Nc4);

        let sel = NcSliceInfo {
            selections: vec![NcSliceInfoElem::Slice {
                start: 1,
                end: 4,
                step: 1,
            }],
        };
        let labels = file.read_variable_strings_slice("labels", &sel).unwrap();
        assert_eq!(labels, vec!["b", "", ""]);
        let label_bytes = file
            .read_variable_string_bytes_slice("labels", &sel)
            .unwrap();
        assert_eq!(label_bytes, vec![b"b".to_vec(), vec![], vec![]]);

        let seq_sel = NcSliceInfo {
            selections: vec![NcSliceInfoElem::Slice {
                start: 0,
                end: 2,
                step: 1,
            }],
        };
        let seqs = file
            .read_variable_user_defined_slice("sequences", &seq_sel)
            .unwrap();
        assert_eq!(seqs.shape(), &[2]);
        assert_eq!(
            seqs[0],
            NcValue::VLen(vec![NcValue::Int(7), NcValue::Int(8)])
        );
        assert_eq!(seqs[1], NcValue::VLen(vec![]));

        let lens = file
            .read_variable_user_defined_slice_with("sequences", &seq_sel, |view| {
                Ok(view.vlen_values()?.len())
            })
            .unwrap();
        assert_eq!(lens.as_slice().unwrap(), &[2, 0]);
    }

    // NC_CHAR chunk-scoped slice on multidimensional coordinate variable.
    let char_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/netcdf4/nc4_multidim_coordinates.nc");
    let char_file = NcFile::open(&char_path).unwrap();
    let var = char_file.variable("time").unwrap();
    if var.dtype == netcdf_reader::NcType::Char && var.ndim() == 2 {
        let full = char_file.read_char_bytes("time").unwrap();
        let sel = NcSliceInfo {
            selections: vec![
                NcSliceInfoElem::Slice {
                    start: 0,
                    end: 1,
                    step: 1,
                },
                NcSliceInfoElem::Slice {
                    start: 0,
                    end: u64::MAX,
                    step: 1,
                },
            ],
        };
        let sliced = char_file.read_char_slice("time", &sel).unwrap();
        assert_eq!(sliced.shape(), &[1, full.shape()[1]]);
        assert_eq!(
            sliced.as_slice().unwrap(),
            &full.as_slice().unwrap()[..full.shape()[1]]
        );
    }
}

#[test]
fn classic_char_string_slice_honors_encoding() {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"CDF\x01");
    buf.extend_from_slice(&0u32.to_be_bytes());
    buf.extend_from_slice(&0x0000_000Au32.to_be_bytes());
    buf.extend_from_slice(&2u32.to_be_bytes());
    for (name, size) in [("n", 2u32), ("strlen", 4u32)] {
        buf.extend_from_slice(&(name.len() as u32).to_be_bytes());
        buf.extend_from_slice(name.as_bytes());
        while buf.len() % 4 != 0 {
            buf.push(0);
        }
        buf.extend_from_slice(&size.to_be_bytes());
    }
    buf.extend_from_slice(&0u32.to_be_bytes());
    buf.extend_from_slice(&0u32.to_be_bytes());
    buf.extend_from_slice(&0x0000_000Bu32.to_be_bytes());
    buf.extend_from_slice(&1u32.to_be_bytes());
    buf.extend_from_slice(&4u32.to_be_bytes());
    buf.extend_from_slice(b"tags");
    buf.extend_from_slice(&2u32.to_be_bytes());
    buf.extend_from_slice(&0u32.to_be_bytes());
    buf.extend_from_slice(&1u32.to_be_bytes());
    buf.extend_from_slice(&0u32.to_be_bytes());
    buf.extend_from_slice(&0u32.to_be_bytes());
    buf.extend_from_slice(&2u32.to_be_bytes());
    buf.extend_from_slice(&8u32.to_be_bytes());
    let off = (buf.len() as u32) + 4;
    buf.extend_from_slice(&off.to_be_bytes());
    buf.extend_from_slice(b"alp\0bet\0");

    let file = NcFile::from_bytes(&buf).unwrap();
    let sel = NcSliceInfo {
        selections: vec![
            NcSliceInfoElem::Slice {
                start: 1,
                end: 2,
                step: 1,
            },
            NcSliceInfoElem::Slice {
                start: 0,
                end: u64::MAX,
                step: 1,
            },
        ],
    };
    assert_eq!(
        file.read_variable_strings_slice("tags", &sel).unwrap(),
        vec!["bet"]
    );
    assert_eq!(
        file.read_variable_string_bytes_slice("tags", &sel).unwrap(),
        vec![b"bet\0".to_vec()]
    );
}

#[cfg(feature = "netcdf4")]
#[test]
fn nc4_multi_var_read_and_slice_share_chunk_cache_entries() {
    use netcdf_reader::{BatchPolicy, ReadRequest};

    let bytes = include_bytes!("../../../testdata/netcdf4/nc4_compressed.nc");
    let nc = NcFile::from_bytes(bytes).unwrap();
    let var = nc
        .variables()
        .unwrap()
        .into_iter()
        .find(|v| !v.dimensions.is_empty())
        .unwrap();
    let var_name = var.name().to_string();
    let shape = var.shape().to_vec();

    // 1. Batch read populates the dataset chunk cache via decode_and_cache_raw_chunk;
    //    subsequent variable slice read must hit those entries without re-decoding.
    nc.set_var_chunk_cache(&var_name, 8 * 1024 * 1024, 1021, 0.25)
        .unwrap();
    let batched = nc
        .read_batch(&[ReadRequest::full(&var_name)], BatchPolicy::default())
        .unwrap();
    assert_eq!(batched.len(), 1);
    let after_batch = nc.var_chunk_cache_stats(&var_name).unwrap().unwrap();
    assert!(after_batch.entries > 0);
    assert_eq!(after_batch.misses, 0);

    let sel = NcSliceInfo {
        selections: shape
            .iter()
            .map(|&d| NcSliceInfoElem::Slice {
                start: 0,
                end: d,
                step: 1,
            })
            .collect(),
    };
    let sliced = nc.read_variable_slice_as_f64(&var_name, &sel).unwrap();
    assert_eq!(sliced.len(), shape.iter().product::<u64>() as usize);
    let after_slice = nc.var_chunk_cache_stats(&var_name).unwrap().unwrap();
    assert_eq!(
        after_slice.misses, after_batch.misses,
        "slice read must hit chunks cached by batch reader"
    );
    assert!(after_slice.hits > after_batch.hits);

    // 2. Reverse direction: slice read populates the cache; batch lookup_cached_chunk must hit.
    nc.set_var_chunk_cache(&var_name, 8 * 1024 * 1024, 1021, 0.25)
        .unwrap();
    let _ = nc.read_variable_slice_as_f64(&var_name, &sel).unwrap();
    let after_first_slice = nc.var_chunk_cache_stats(&var_name).unwrap().unwrap();
    assert!(after_first_slice.entries > 0);
    let _ = nc
        .read_batch(&[ReadRequest::full(&var_name)], BatchPolicy::default())
        .unwrap();
    let after_second_batch = nc.var_chunk_cache_stats(&var_name).unwrap().unwrap();
    assert_eq!(after_second_batch.inserts, after_first_slice.inserts);
    assert!(after_second_batch.hits > after_first_slice.hits);
}
