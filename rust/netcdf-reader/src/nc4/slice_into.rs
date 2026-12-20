//! Zero-copy hyperslab `*_into`, cross-file chunk-plan export, and fused
//! single-pass CF `mask_and_scale` decode for NetCDF-4 (HDF5-backed) variables.

use hdf5_reader::datatype_api::H5Type;
use hdf5_reader::{ByteOrder, ChunkSlicePlan, Dataset, Datatype};
#[cfg(feature = "rayon")]
use ndarray::ArrayD;
#[cfg(feature = "rayon")]
use rayon::ThreadPool;

use crate::error::Result;
use crate::types::NcSliceInfo;
use crate::PreparedCfDecode;

use super::{to_hdf5_slice_info, Nc4File};

#[inline]
fn decode_int_elem(raw: &[u8], signed: bool, byte_order: ByteOrder) -> i128 {
    match (raw.len(), signed, byte_order) {
        (1, true, _) => i128::from(raw[0] as i8),
        (1, false, _) => i128::from(raw[0]),
        (2, true, ByteOrder::LittleEndian) => i128::from(i16::from_le_bytes([raw[0], raw[1]])),
        (2, true, ByteOrder::BigEndian) => i128::from(i16::from_be_bytes([raw[0], raw[1]])),
        (2, false, ByteOrder::LittleEndian) => i128::from(u16::from_le_bytes([raw[0], raw[1]])),
        (2, false, ByteOrder::BigEndian) => i128::from(u16::from_be_bytes([raw[0], raw[1]])),
        (4, true, ByteOrder::LittleEndian) => {
            i128::from(i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
        }
        (4, true, ByteOrder::BigEndian) => {
            i128::from(i32::from_be_bytes([raw[0], raw[1], raw[2], raw[3]]))
        }
        (4, false, ByteOrder::LittleEndian) => {
            i128::from(u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
        }
        (4, false, ByteOrder::BigEndian) => {
            i128::from(u32::from_be_bytes([raw[0], raw[1], raw[2], raw[3]]))
        }
        (8, true, ByteOrder::LittleEndian) => i128::from(i64::from_le_bytes([
            raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
        ])),
        (8, true, ByteOrder::BigEndian) => i128::from(i64::from_be_bytes([
            raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
        ])),
        (8, false, ByteOrder::LittleEndian) => i128::from(u64::from_le_bytes([
            raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
        ])),
        (8, false, ByteOrder::BigEndian) => i128::from(u64::from_be_bytes([
            raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
        ])),
        _ => 0,
    }
}

#[inline]
fn decode_float_elem(raw: &[u8], byte_order: ByteOrder) -> f64 {
    match (raw.len(), byte_order) {
        (4, ByteOrder::LittleEndian) => {
            f64::from(f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
        }
        (4, ByteOrder::BigEndian) => {
            f64::from(f32::from_be_bytes([raw[0], raw[1], raw[2], raw[3]]))
        }
        (8, ByteOrder::LittleEndian) => f64::from_le_bytes([
            raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
        ]),
        (8, ByteOrder::BigEndian) => f64::from_be_bytes([
            raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
        ]),
        _ => f64::NAN,
    }
}

#[derive(Clone, Copy)]
enum NumericKind {
    Int { signed: bool, byte_order: ByteOrder },
    Float { byte_order: ByteOrder },
}

fn classify_numeric_dtype(dtype: &Datatype) -> Option<(usize, NumericKind)> {
    match dtype {
        Datatype::FixedPoint {
            size,
            signed,
            byte_order,
        } if matches!(size, 1 | 2 | 4 | 8) => Some((
            *size as usize,
            NumericKind::Int {
                signed: *signed,
                byte_order: *byte_order,
            },
        )),
        Datatype::FloatingPoint { size, byte_order } if matches!(size, 4 | 8) => Some((
            *size as usize,
            NumericKind::Float {
                byte_order: *byte_order,
            },
        )),
        _ => None,
    }
}

fn fill_bytes_or_zero(dataset: &Dataset, width: usize) -> [u8; 8] {
    let mut raw = [0u8; 8];
    if let Some(fv) = dataset.fill_value() {
        if let Some(ref bytes) = fv.value {
            if bytes.len() == width && width <= 8 {
                raw[..width].copy_from_slice(bytes);
            }
        }
    }
    raw
}

impl Nc4File {
    /// Read a typed slice directly into a caller-provided buffer.
    pub fn read_variable_slice_into<T: H5Type>(
        &self,
        path: &str,
        selection: &NcSliceInfo,
        dst: &mut [T],
    ) -> Result<()> {
        let dataset = self.dataset(path)?;
        let hdf5_sel = to_hdf5_slice_info(selection);
        Ok(dataset.read_slice_into::<T>(&hdf5_sel, dst)?)
    }

    /// Read a typed slice directly into `dst` using chunk-level parallelism.
    #[cfg(feature = "rayon")]
    pub fn read_variable_slice_into_parallel<T: H5Type>(
        &self,
        path: &str,
        selection: &NcSliceInfo,
        dst: &mut [T],
    ) -> Result<()> {
        let dataset = self.dataset(path)?;
        let hdf5_sel = to_hdf5_slice_info(selection);
        Ok(dataset.read_slice_into_parallel::<T>(&hdf5_sel, dst)?)
    }

    /// Read a typed slice directly into `dst` inside the provided Rayon thread pool.
    #[cfg(feature = "rayon")]
    pub fn read_variable_slice_into_in_pool<T: H5Type>(
        &self,
        path: &str,
        selection: &NcSliceInfo,
        dst: &mut [T],
        pool: &ThreadPool,
    ) -> Result<()> {
        let dataset = self.dataset(path)?;
        let hdf5_sel = to_hdf5_slice_info(selection);
        Ok(dataset.read_slice_into_in_pool::<T>(&hdf5_sel, dst, pool)?)
    }

    /// Read a typed slice inside the provided Rayon thread pool.
    #[cfg(feature = "rayon")]
    pub fn read_variable_slice_in_pool<T: H5Type>(
        &self,
        path: &str,
        selection: &NcSliceInfo,
        pool: &ThreadPool,
    ) -> Result<ArrayD<T>> {
        let dataset = self.dataset(path)?;
        let hdf5_sel = to_hdf5_slice_info(selection);
        Ok(dataset.read_slice_in_pool::<T>(&hdf5_sel, pool)?)
    }

    /// Export a precomputed offset-sorted coalesced chunk plan for cross-file scheduling.
    pub fn prepare_chunk_slice_plan<T: H5Type>(
        &self,
        path: &str,
        selection: &NcSliceInfo,
        max_gap_bytes: u64,
        max_span_bytes: u64,
    ) -> Result<Option<(Dataset, ChunkSlicePlan)>> {
        let dataset = self.dataset(path)?;
        let hdf5_sel = to_hdf5_slice_info(selection);
        let Some(plan) =
            dataset.prepare_chunk_slice_plan::<T>(&hdf5_sel, max_gap_bytes, max_span_bytes)?
        else {
            return Ok(None);
        };
        Ok(Some((dataset, plan)))
    }

    /// Fused single-pass CF decode into `dst` (`f64`) inside the HDF5 chunk loop.
    pub(crate) fn try_read_variable_slice_decoded_f64(
        &self,
        path: &str,
        selection: &NcSliceInfo,
        prepared: &PreparedCfDecode,
        dst: &mut [f64],
        parallel: bool,
    ) -> Result<bool> {
        let dataset = self.dataset(path)?;
        let Some((width, kind)) = classify_numeric_dtype(dataset.dtype()) else {
            return Ok(false);
        };
        let hdf5_sel = to_hdf5_slice_info(selection);
        let fill_raw = fill_bytes_or_zero(&dataset, width);
        let decode = move |raw: &[u8]| match kind {
            NumericKind::Int { signed, byte_order } => {
                prepared.decode_int_f64(decode_int_elem(raw, signed, byte_order))
            }
            NumericKind::Float { byte_order } => {
                prepared.decode_float_f64(decode_float_elem(raw, byte_order))
            }
        };
        let fill_decoded = decode(&fill_raw[..width]);
        Ok(dataset.try_read_slice_decoded_into(
            &hdf5_sel,
            dst,
            width,
            fill_decoded,
            decode,
            parallel,
        )?)
    }

    /// Fused single-pass CF decode into `dst` (`f32`) inside the HDF5 chunk loop.
    pub(crate) fn try_read_variable_slice_decoded_f32(
        &self,
        path: &str,
        selection: &NcSliceInfo,
        prepared: &PreparedCfDecode,
        dst: &mut [f32],
        parallel: bool,
    ) -> Result<bool> {
        let dataset = self.dataset(path)?;
        let Some((width, kind)) = classify_numeric_dtype(dataset.dtype()) else {
            return Ok(false);
        };
        let hdf5_sel = to_hdf5_slice_info(selection);
        let fill_raw = fill_bytes_or_zero(&dataset, width);
        let decode = move |raw: &[u8]| match kind {
            NumericKind::Int { signed, byte_order } => {
                prepared.decode_int_f32(decode_int_elem(raw, signed, byte_order))
            }
            NumericKind::Float { byte_order } => {
                prepared.decode_float_f32(decode_float_elem(raw, byte_order))
            }
        };
        let fill_decoded = decode(&fill_raw[..width]);
        Ok(dataset.try_read_slice_decoded_into(
            &hdf5_sel,
            dst,
            width,
            fill_decoded,
            decode,
            parallel,
        )?)
    }
}
