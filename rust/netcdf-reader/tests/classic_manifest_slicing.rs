//! Unit tests for Classic CDF-1/2/5 manifest extraction, outer-dim virtual
//! chunk slicing, explicit `_FillValue` encoding, and O(1) record offset math.

use netcdf_core::{NcAttrValue, NcAttribute, NcDimension, NcType, NcVariable};
use netcdf_reader::{NcByteOrder, NcChunkManifest, NcManifestLayout};

#[expect(
    clippy::too_many_arguments,
    reason = "test fixture builder for classic manifest slicing cases"
)]
fn make_var(
    name: &str,
    dims: Vec<(&str, u64, bool)>,
    dtype: NcType,
    data_offset: u64,
    data_size: u64,
    is_record_var: bool,
    record_size: u64,
    fill: Option<NcAttrValue>,
) -> NcVariable {
    let mut attributes = Vec::new();
    if let Some(value) = fill {
        attributes.push(NcAttribute {
            name: "_FillValue".to_string(),
            value,
        });
    }
    NcVariable {
        name: name.to_string(),
        dimensions: dims
            .into_iter()
            .map(|(n, size, is_unlimited)| NcDimension {
                name: n.to_string(),
                size,
                is_unlimited,
            })
            .collect(),
        dtype,
        attributes,
        data_offset,
        _data_size: data_size,
        is_record_var,
        record_size,
        chunk_shape: None,
    }
}

#[test]
fn classic_contiguous_virtual_slicing_and_fill_value() {
    // shape=(10, 4) float32 -> 16 bytes/row, 160 bytes total; slice at 48 bytes -> 3 rows/chunk.
    let var = make_var(
        "temp",
        vec![("y", 10, false), ("x", 4, false)],
        NcType::Float,
        512,
        160,
        false,
        0,
        Some(NcAttrValue::Floats(vec![-999.0])),
    );
    let m = NcChunkManifest::from_classic_with_options(&var, 0, 0, Some(48)).unwrap();
    assert_eq!(m.layout, NcManifestLayout::ClassicContiguous);
    assert_eq!(m.byte_order, Some(NcByteOrder::Big));
    assert_eq!(m.fill_value, Some((-999.0_f32).to_be_bytes().to_vec()));
    assert_eq!(m.chunk_shape, vec![3, 4]);
    assert_eq!(m.chunk_grid_shape, vec![4, 1]);
    assert_eq!(m.chunks.len(), 4);
    assert_eq!(m.chunks[0].offset, 512);
    assert_eq!(m.chunks[0].length, 48);
    assert_eq!(m.chunks[3].offset, 512 + 9 * 16);
    assert_eq!(m.chunks[3].length, 16);
}

#[test]
fn classic_record_span_o1_and_zero_records() {
    let var = make_var(
        "u",
        vec![("time", 0, true), ("y", 3, false)],
        NcType::Double,
        1024,
        0,
        true,
        24,
        Some(NcAttrValue::Doubles(vec![-9999.0])),
    );
    let span = NcChunkManifest::classic_record_span(&var, 5, 64).unwrap();
    assert_eq!(span, Some((1024 + 5 * 64, 24)));

    let empty = NcChunkManifest::from_classic(&var, 0, 64).unwrap();
    assert_eq!(empty.layout, NcManifestLayout::ClassicRecord);
    assert_eq!(empty.chunks.len(), 0);
    assert_eq!(empty.dataset_shape, vec![0, 3]);
    assert_eq!(empty.fill_value, Some((-9999.0_f64).to_be_bytes().to_vec()));

    let filled = NcChunkManifest::from_classic(&var, 4, 64).unwrap();
    assert_eq!(filled.chunks.len(), 4);
    assert_eq!(filled.chunks[2].offset, 1024 + 128);
    assert!(filled.dense_locations(2).is_err());
}
