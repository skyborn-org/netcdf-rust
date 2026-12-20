use std::io::Cursor;

use hdf5_reader::{Hdf5File, ManifestLayout};
use hdf5_writer::{
    DatasetBuilder, FilterDescription, Hdf5Builder, Hdf5Writer, LayoutPromotionConfig,
    LayoutPromotionPolicy, StreamingDatasetDef, StreamingHdf5Writer, WriteOptions, FILTER_DEFLATE,
    UNLIMITED,
};

#[test]
fn strict_and_auto_promote_produce_valid_hdf5_layouts() {
    let config = LayoutPromotionConfig::default();

    // Oversized compact rejected under StrictLayout.
    let oversized_err = DatasetBuilder::typed::<i32>("big", vec![20_000])
        .compact()
        .apply_layout_promotion(LayoutPromotionPolicy::StrictLayout, config);
    assert!(oversized_err.is_err());

    // Oversized compact promoted to Contiguous under AutoPromote.
    let big_vals: Vec<i32> = (0..20_000).collect();
    let small_vals: Vec<i32> = (0..16).collect();
    let filt_vals: Vec<i32> = (0..64).collect();

    let small = DatasetBuilder::typed::<i32>("small", vec![16])
        .compact()
        .apply_layout_promotion(LayoutPromotionPolicy::AutoPromote, config)
        .unwrap()
        .data(&small_vals)
        .unwrap();
    let big = DatasetBuilder::typed::<i32>("big", vec![20_000])
        .compact()
        .apply_layout_promotion(LayoutPromotionPolicy::AutoPromote, config)
        .unwrap()
        .data(&big_vals)
        .unwrap();
    let filtered = DatasetBuilder::typed::<i32>("filtered", vec![8, 8])
        .compact()
        .filter(FilterDescription {
            id: FILTER_DEFLATE,
            name: None,
            client_data: vec![4],
        })
        .apply_layout_promotion(LayoutPromotionPolicy::AutoPromote, config)
        .unwrap()
        .data(&filt_vals)
        .unwrap();

    let plan = Hdf5Builder::new()
        .dataset(small)
        .dataset(big)
        .dataset(filtered)
        .into_plan()
        .unwrap();
    let bytes = Hdf5Writer::new(Cursor::new(Vec::new()), WriteOptions::default())
        .finish(plan)
        .unwrap()
        .into_inner();

    let h5 = Hdf5File::from_vec(bytes).unwrap();
    assert_eq!(
        h5.chunk_manifest("/small").unwrap().layout,
        ManifestLayout::Compact
    );
    assert_eq!(
        h5.chunk_manifest("/big").unwrap().layout,
        ManifestLayout::Contiguous
    );
    assert_eq!(
        h5.chunk_manifest("/filtered").unwrap().layout,
        ManifestLayout::Chunked
    );
    assert_eq!(
        h5.dataset("/big")
            .unwrap()
            .read_array::<i32>()
            .unwrap()
            .as_slice()
            .unwrap(),
        big_vals.as_slice()
    );
    assert_eq!(
        h5.dataset("/filtered")
            .unwrap()
            .read_array::<i32>()
            .unwrap()
            .as_slice()
            .unwrap(),
        filt_vals.as_slice()
    );
}

#[test]
fn streaming_dataset_auto_promotes_unlimited_contiguous_to_chunked() {
    let config = LayoutPromotionConfig::default();
    let def = StreamingDatasetDef::typed::<f32>("series", vec![0, 4])
        .max_shape(vec![UNLIMITED, 4])
        .apply_layout_promotion(LayoutPromotionPolicy::AutoPromote, config)
        .unwrap();
    let mut writer = StreamingHdf5Writer::create(
        Cursor::new(Vec::new()),
        vec![def],
        Vec::new(),
        Vec::new(),
        WriteOptions::default(),
    )
    .unwrap();
    let id = writer.dataset_id("series").unwrap();
    writer
        .write_chunk(id, &[0, 0], &bytemuck_f32_le(&[1.0, 2.0, 3.0, 4.0]))
        .unwrap();
    let bytes = writer.finish().unwrap().into_inner();
    let h5 = Hdf5File::from_vec(bytes).unwrap();
    assert_eq!(
        h5.chunk_manifest("/series").unwrap().layout,
        ManifestLayout::Chunked
    );
    let read = h5.dataset("/series").unwrap().read_array::<f32>().unwrap();
    assert_eq!(read.as_slice().unwrap(), &[1.0, 2.0, 3.0, 4.0]);
}

fn bytemuck_f32_le(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}
