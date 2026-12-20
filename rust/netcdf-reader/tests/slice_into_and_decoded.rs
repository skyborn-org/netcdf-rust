use std::path::PathBuf;

use netcdf_reader::{
    CfDecodedArray, NcFile, NcOpenOptions, NcSliceInfo, NcSliceInfoElem, NcStorageMode, NcType,
    DEFAULT_COALESCE_MAX_GAP_BYTES, DEFAULT_COALESCE_MAX_SPAN_BYTES,
};

fn fixture_path(dir: &str, name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata")
        .join(dir)
        .join(name)
}

fn full_sel(ndim: usize) -> NcSliceInfo {
    NcSliceInfo {
        selections: vec![
            NcSliceInfoElem::Slice {
                start: 0,
                end: u64::MAX,
                step: 1,
            };
            ndim
        ],
    }
}

fn strided_sel(shape: &[u64]) -> NcSliceInfo {
    NcSliceInfo {
        selections: shape
            .iter()
            .enumerate()
            .map(|(i, &dim)| {
                let start = if dim > 2 { 1 } else { 0 };
                let step = if dim > 3 && i % 2 == 0 { 2 } else { 1 };
                NcSliceInfoElem::Slice {
                    start,
                    end: dim,
                    step,
                }
            })
            .collect(),
    }
}

#[test]
fn classic_slice_into_matches_allocating_reads() {
    let path = fixture_path("pnetcdf", "pnetcdf_cdf1_fixed.nc");
    let file = NcFile::open(&path).unwrap();
    let var = file
        .variables()
        .unwrap()
        .iter()
        .find(|v| matches!(v.dtype(), NcType::Float | NcType::Double | NcType::Int))
        .unwrap()
        .clone();
    let name = var.name().to_string();
    let shape = var.shape();
    for sel in [full_sel(shape.len()), strided_sel(&shape)] {
        match var.dtype() {
            NcType::Float => {
                let expected = file.read_variable_slice::<f32>(&name, &sel).unwrap();
                let mut dst = vec![0.0f32; expected.len()];
                file.read_variable_slice_into::<f32>(&name, &sel, &mut dst)
                    .unwrap();
                assert_eq!(dst.as_slice(), expected.as_slice().unwrap());
                #[cfg(feature = "rayon")]
                {
                    let mut par = vec![0.0f32; expected.len()];
                    file.read_variable_slice_into_parallel::<f32>(&name, &sel, &mut par)
                        .unwrap();
                    assert_eq!(par.as_slice(), expected.as_slice().unwrap());
                }
            }
            NcType::Double => {
                let expected = file.read_variable_slice::<f64>(&name, &sel).unwrap();
                let mut dst = vec![0.0f64; expected.len()];
                file.read_variable_slice_into::<f64>(&name, &sel, &mut dst)
                    .unwrap();
                assert_eq!(dst.as_slice(), expected.as_slice().unwrap());
            }
            NcType::Int => {
                let expected = file.read_variable_slice::<i32>(&name, &sel).unwrap();
                let mut dst = vec![0i32; expected.len()];
                file.read_variable_slice_into::<i32>(&name, &sel, &mut dst)
                    .unwrap();
                assert_eq!(dst.as_slice(), expected.as_slice().unwrap());
            }
            other => panic!("unexpected type {other:?}"),
        }
    }
    let bad_sel = full_sel(shape.len());
    let mut short = vec![0f32; 0];
    assert!(file
        .read_variable_slice_into::<f32>(&name, &bad_sel, &mut short)
        .is_err());
}

#[cfg(feature = "netcdf4")]
#[test]
fn nc4_slice_into_pool_fused_cf_and_offset_sorted_plan() {
    let path = fixture_path("netcdf4", "nc4_compressed.nc");
    let file = NcFile::open(&path).unwrap();
    let var = file
        .variables()
        .unwrap()
        .iter()
        .find(|v| *v.dtype() == NcType::Float && v.ndim() >= 2)
        .or_else(|| {
            file.variables()
                .unwrap()
                .iter()
                .find(|v| *v.dtype() == NcType::Double && v.ndim() >= 1)
        })
        .unwrap()
        .clone();
    let name = var.name().to_string();
    let shape = var.shape();
    let full = full_sel(shape.len());
    let strided = strided_sel(&shape);

    #[cfg(feature = "rayon")]
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();

    for sel in [&full, &strided] {
        let expected_f64 = file
            .read_variable_slice_decoded(&name, sel, true, true, true)
            .unwrap();
        match expected_f64 {
            CfDecodedArray::Float32(exp) => {
                let mut dst = vec![f32::NAN; exp.len()];
                file.read_variable_slice_decoded_into_f32(&name, sel, true, true, true, &mut dst)
                    .unwrap();
                for (a, b) in dst.iter().zip(exp.iter()) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
            CfDecodedArray::Float64(exp) => {
                let mut dst = vec![f64::NAN; exp.len()];
                file.read_variable_slice_decoded_into_f64(&name, sel, true, true, true, &mut dst)
                    .unwrap();
                for (a, b) in dst.iter().zip(exp.iter()) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }
        }

        if *var.dtype() == NcType::Float {
            let expected = file.read_variable_slice::<f32>(&name, sel).unwrap();
            let mut dst = vec![0.0f32; expected.len()];
            file.read_variable_slice_into::<f32>(&name, sel, &mut dst)
                .unwrap();
            assert_eq!(dst.as_slice(), expected.as_slice().unwrap());
            #[cfg(feature = "rayon")]
            {
                let mut par = vec![0.0f32; expected.len()];
                file.read_variable_slice_into_parallel::<f32>(&name, sel, &mut par)
                    .unwrap();
                assert_eq!(par.as_slice(), expected.as_slice().unwrap());

                let mut pooled = vec![0.0f32; expected.len()];
                file.read_variable_slice_into_in_pool::<f32>(&name, sel, &mut pooled, &pool)
                    .unwrap();
                assert_eq!(pooled.as_slice(), expected.as_slice().unwrap());

                let pooled_arr = file
                    .read_variable_slice_in_pool::<f32>(&name, sel, &pool)
                    .unwrap();
                assert_eq!(pooled_arr, expected);
            }

            if let Some((_ds, plan)) = file
                .prepare_chunk_slice_plan::<f32>(
                    &name,
                    sel,
                    DEFAULT_COALESCE_MAX_GAP_BYTES,
                    DEFAULT_COALESCE_MAX_SPAN_BYTES,
                )
                .unwrap()
            {
                let mut prev_start = 0u64;
                for i in 0..plan.span_count() {
                    let (start, end) = plan.span_bounds(i).unwrap();
                    if end > start {
                        assert!(start >= prev_start);
                        prev_start = start;
                    }
                }
            }
        }
    }
}

#[cfg(feature = "netcdf4")]
#[test]
fn nc4_user_block_reuses_sniffed_handle_across_storage_modes() {
    let path = fixture_path("hdf5", "user_block.h5");
    for mode in [
        NcStorageMode::Auto,
        NcStorageMode::File,
        NcStorageMode::Mmap,
        NcStorageMode::BlockCache,
    ] {
        let file = NcFile::open_with_storage_mode(&path, mode, NcOpenOptions::default()).unwrap();
        let expected = file.read_variable::<f64>("group/data").unwrap();
        let sel = full_sel(expected.ndim());
        let mut dst = vec![0.0f64; expected.len()];
        file.read_variable_slice_into::<f64>("group/data", &sel, &mut dst)
            .unwrap();
        assert_eq!(dst.as_slice(), expected.as_slice().unwrap());
    }
}

#[cfg(feature = "netcdf4")]
#[test]
fn nc4_decoded_slice_enforces_read_budget_and_u64_max_step() {
    let path = fixture_path("netcdf4", "nc4_compressed.nc");
    let full_file = NcFile::open(&path).unwrap();
    let var = full_file
        .variables()
        .unwrap()
        .iter()
        .find(|v| {
            matches!(v.dtype(), NcType::Float | NcType::Double) && v.shape().iter().all(|&d| d >= 2)
        })
        .unwrap()
        .clone();
    let name = var.name().to_string();
    let shape = var.shape();

    // Strided slice with step = u64::MAX must select exactly one element without overflow or hang.
    let single_step_sel = NcSliceInfo {
        selections: shape
            .iter()
            .map(|&dim| NcSliceInfoElem::Slice {
                start: 1,
                end: dim,
                step: u64::MAX,
            })
            .collect(),
    };
    let expected = full_file
        .read_variable_slice_decoded(&name, &single_step_sel, true, true, true)
        .unwrap();
    match expected {
        CfDecodedArray::Float32(exp) => {
            assert_eq!(exp.len(), 1);
            let mut dst = vec![f32::NAN; 1];
            full_file
                .read_variable_slice_decoded_into_f32(
                    &name,
                    &single_step_sel,
                    true,
                    true,
                    true,
                    &mut dst,
                )
                .unwrap();
            assert_eq!(dst[0].to_bits(), exp.iter().next().unwrap().to_bits());
        }
        CfDecodedArray::Float64(exp) => {
            assert_eq!(exp.len(), 1);
            let mut dst = vec![f64::NAN; 1];
            full_file
                .read_variable_slice_decoded_into_f64(
                    &name,
                    &single_step_sel,
                    true,
                    true,
                    true,
                    &mut dst,
                )
                .unwrap();
            assert_eq!(dst[0].to_bits(), exp.iter().next().unwrap().to_bits());
        }
    }

    // Strict max_read_bytes must fail fast before allocating output buffers.
    let limited =
        NcFile::open_with_options(&path, NcOpenOptions::default().with_max_read_bytes(1)).unwrap();
    let sel = full_sel(shape.len());
    let err = limited
        .read_variable_slice_decoded(&name, &sel, true, true, true)
        .unwrap_err();
    assert!(
        matches!(err, netcdf_reader::Error::Hdf5(_)) && err.to_string().contains("read limit"),
        "unexpected error: {err}"
    );
    let mut dst_f64 = vec![0.0f64; 1];
    let err_into = limited
        .read_variable_slice_decoded_into_f64(&name, &sel, true, true, true, &mut dst_f64)
        .unwrap_err();
    assert!(
        matches!(err_into, netcdf_reader::Error::Hdf5(_))
            && err_into.to_string().contains("read limit"),
        "unexpected error: {err_into}"
    );
}
