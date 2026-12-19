//! Property test: any dataset the builder accepts must read back with the
//! same shape and values, whatever its layout, chunk shape or compression.

use std::io::Cursor;

use hdf5_reader::Hdf5File;
use hdf5_writer::{
    DatasetBuilder, FilterDescription, Hdf5Builder, Hdf5Writer, WriteOptions, FILTER_DEFLATE,
};
use proptest::prelude::*;

#[derive(Debug, Clone)]
struct DatasetSpec {
    shape: Vec<u64>,
    /// `None` is contiguous; otherwise one chunk extent per dimension.
    chunk: Option<Vec<u64>>,
    deflate: bool,
}

fn dataset_strategy() -> impl Strategy<Value = DatasetSpec> {
    prop::collection::vec(1u64..=5, 1..=3)
        .prop_flat_map(|shape| {
            let chunk_dims: Vec<_> = shape.iter().map(|&dim| 1u64..=dim).collect();
            (Just(shape), proptest::option::of(chunk_dims), any::<bool>())
        })
        .prop_map(|(shape, chunk, deflate)| DatasetSpec {
            shape,
            deflate: deflate && chunk.is_some(),
            chunk,
        })
}

proptest! {
    // `PROPTEST_CASES` (default 256) scales the run; no regression files are
    // written next to the sources.
    #![proptest_config(ProptestConfig {
        failure_persistence: None,
        ..ProptestConfig::default()
    })]

    #[test]
    fn datasets_roundtrip_through_the_reader(
        specs in prop::collection::vec(dataset_strategy(), 1..=3),
    ) {
        let mut builder = Hdf5Builder::new();
        let mut expected = Vec::new();
        for (index, spec) in specs.iter().enumerate() {
            let count = spec.shape.iter().product::<u64>() as usize;
            let values: Vec<i32> = (0..count).map(|k| (index * 1000 + k) as i32).collect();
            let name = format!("d{index}");
            let mut dataset = DatasetBuilder::typed_data(&name, spec.shape.clone(), &values)?;
            if let Some(chunk) = &spec.chunk {
                dataset = dataset.chunked(chunk.clone());
            }
            if spec.deflate {
                dataset = dataset.filter(FilterDescription {
                    id: FILTER_DEFLATE,
                    name: None,
                    client_data: vec![4],
                });
            }
            builder = builder.dataset(dataset);
            expected.push((name, spec.shape.clone(), values));
        }

        let plan = builder.into_plan()?;
        let bytes = Hdf5Writer::new(Cursor::new(Vec::new()), WriteOptions::default())
            .finish(plan)?
            .into_inner();

        let file = Hdf5File::from_bytes(&bytes)?;
        for (name, shape, values) in &expected {
            let dataset = file.dataset(&format!("/{name}"))?;
            prop_assert_eq!(dataset.shape(), shape.as_slice());
            let array = dataset.read_array::<i32>()?;
            let got: Vec<i32> = array.iter().copied().collect();
            prop_assert_eq!(&got, values, "dataset {} mismatch", name);
        }
    }
}
