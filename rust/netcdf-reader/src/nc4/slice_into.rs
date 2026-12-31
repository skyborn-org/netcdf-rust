//! Zero-copy hyperslab `*_into`, cross-file chunk-plan export, and fused
//! single-pass CF `mask_and_scale` decode for NetCDF-4 (HDF5-backed) variables.

use std::mem::MaybeUninit;

use hdf5_reader::datatype_api::H5Type;
use hdf5_reader::{ByteOrder, ChunkSlicePlan, Dataset, Datatype};
use ndarray::ArrayD;
#[cfg(feature = "rayon")]
use netcdf_parallel::ThreadPool;

use crate::error::Result;
use crate::types::NcSliceInfo;
use crate::{CfFloatOut, FastScale, PreparedCfDecode};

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

/// Hoisted per-read CF decode specification so inner chunk loops execute with
/// native-width conversions and zero per-element branching.
#[derive(Clone, Copy)]
enum RunDecodePlan<'a> {
    I8 {
        fill: Option<i8>,
        scale: FastScale,
    },
    U8 {
        fill: Option<u8>,
        scale: FastScale,
    },
    I16 {
        be: bool,
        fill: Option<i16>,
        scale: FastScale,
    },
    U16 {
        be: bool,
        fill: Option<u16>,
        scale: FastScale,
    },
    I32 {
        be: bool,
        fill: Option<i32>,
        scale: FastScale,
    },
    U32 {
        be: bool,
        fill: Option<u32>,
        scale: FastScale,
    },
    F32 {
        be: bool,
        fill: Option<f64>,
        scale: FastScale,
    },
    F64 {
        be: bool,
        fill: Option<f64>,
        scale: FastScale,
    },
    General {
        width: usize,
        kind: NumericKind,
        prepared: &'a PreparedCfDecode,
    },
}

#[inline]
fn decode_int_run<T, Out, const W: usize>(
    src: &[u8],
    dst: &mut [MaybeUninit<Out>],
    fill: Option<T>,
    scale: FastScale,
    read: impl Fn(&[u8]) -> T,
    to_f64: impl Fn(T) -> f64,
    to_f32: impl Fn(T) -> f32,
) where
    T: Copy + PartialEq,
    Out: CfFloatOut,
{
    match (fill, scale) {
        (None, FastScale::None) => {
            for (raw, slot) in src.chunks_exact(W).zip(dst.iter_mut()) {
                slot.write(Out::from_f64(to_f64(read(raw))));
            }
        }
        (Some(fv), FastScale::None) => {
            for (raw, slot) in src.chunks_exact(W).zip(dst.iter_mut()) {
                let v = read(raw);
                slot.write(if v == fv {
                    Out::NAN
                } else {
                    Out::from_f64(to_f64(v))
                });
            }
        }
        (None, FastScale::F32 { scale, offset }) => {
            for (raw, slot) in src.chunks_exact(W).zip(dst.iter_mut()) {
                slot.write(Out::from_f32_unpacked(to_f32(read(raw)) * scale + offset));
            }
        }
        (Some(fv), FastScale::F32 { scale, offset }) => {
            for (raw, slot) in src.chunks_exact(W).zip(dst.iter_mut()) {
                let v = read(raw);
                slot.write(if v == fv {
                    Out::NAN
                } else {
                    Out::from_f32_unpacked(to_f32(v) * scale + offset)
                });
            }
        }
        (None, FastScale::F64 { scale, offset }) => {
            for (raw, slot) in src.chunks_exact(W).zip(dst.iter_mut()) {
                slot.write(Out::from_f64(to_f64(read(raw)) * scale + offset));
            }
        }
        (Some(fv), FastScale::F64 { scale, offset }) => {
            for (raw, slot) in src.chunks_exact(W).zip(dst.iter_mut()) {
                let v = read(raw);
                slot.write(if v == fv {
                    Out::NAN
                } else {
                    Out::from_f64(to_f64(v) * scale + offset)
                });
            }
        }
    }
}

#[inline]
fn decode_float_run<Out: CfFloatOut, const W: usize>(
    src: &[u8],
    dst: &mut [MaybeUninit<Out>],
    fill: Option<f64>,
    scale: FastScale,
    read: impl Fn(&[u8]) -> f64,
) {
    let fill_is_nan = fill.is_some_and(f64::is_nan);
    match (fill, fill_is_nan, scale) {
        (None, _, FastScale::None) => {
            for (raw, slot) in src.chunks_exact(W).zip(dst.iter_mut()) {
                slot.write(Out::from_f64(read(raw)));
            }
        }
        (Some(fv), false, FastScale::None) => {
            for (raw, slot) in src.chunks_exact(W).zip(dst.iter_mut()) {
                let v = read(raw);
                slot.write(if v == fv { Out::NAN } else { Out::from_f64(v) });
            }
        }
        (Some(_), true, FastScale::None) => {
            for (raw, slot) in src.chunks_exact(W).zip(dst.iter_mut()) {
                let v = read(raw);
                slot.write(if v.is_nan() {
                    Out::NAN
                } else {
                    Out::from_f64(v)
                });
            }
        }
        (None, _, FastScale::F32 { scale, offset }) => {
            for (raw, slot) in src.chunks_exact(W).zip(dst.iter_mut()) {
                slot.write(Out::from_f32_unpacked((read(raw) as f32) * scale + offset));
            }
        }
        (Some(fv), false, FastScale::F32 { scale, offset }) => {
            for (raw, slot) in src.chunks_exact(W).zip(dst.iter_mut()) {
                let v = read(raw);
                slot.write(if v == fv {
                    Out::NAN
                } else {
                    Out::from_f32_unpacked((v as f32) * scale + offset)
                });
            }
        }
        (Some(_), true, FastScale::F32 { scale, offset }) => {
            for (raw, slot) in src.chunks_exact(W).zip(dst.iter_mut()) {
                let v = read(raw);
                slot.write(if v.is_nan() {
                    Out::NAN
                } else {
                    Out::from_f32_unpacked((v as f32) * scale + offset)
                });
            }
        }
        (None, _, FastScale::F64 { scale, offset }) => {
            for (raw, slot) in src.chunks_exact(W).zip(dst.iter_mut()) {
                slot.write(Out::from_f64(read(raw) * scale + offset));
            }
        }
        (Some(fv), false, FastScale::F64 { scale, offset }) => {
            for (raw, slot) in src.chunks_exact(W).zip(dst.iter_mut()) {
                let v = read(raw);
                slot.write(if v == fv {
                    Out::NAN
                } else {
                    Out::from_f64(v * scale + offset)
                });
            }
        }
        (Some(_), true, FastScale::F64 { scale, offset }) => {
            for (raw, slot) in src.chunks_exact(W).zip(dst.iter_mut()) {
                let v = read(raw);
                slot.write(if v.is_nan() {
                    Out::NAN
                } else {
                    Out::from_f64(v * scale + offset)
                });
            }
        }
    }
}

impl RunDecodePlan<'_> {
    #[inline]
    fn decode_run<Out: CfFloatOut>(&self, src: &[u8], dst: &mut [MaybeUninit<Out>]) {
        match *self {
            Self::I8 { fill, scale } => decode_int_run::<i8, Out, 1>(
                src,
                dst,
                fill,
                scale,
                |r| r[0] as i8,
                f64::from,
                f32::from,
            ),
            Self::U8 { fill, scale } => {
                decode_int_run::<u8, Out, 1>(src, dst, fill, scale, |r| r[0], f64::from, f32::from)
            }
            Self::I16 { be, fill, scale } => {
                if be {
                    decode_int_run::<i16, Out, 2>(
                        src,
                        dst,
                        fill,
                        scale,
                        |r| i16::from_be_bytes([r[0], r[1]]),
                        f64::from,
                        f32::from,
                    );
                } else {
                    decode_int_run::<i16, Out, 2>(
                        src,
                        dst,
                        fill,
                        scale,
                        |r| i16::from_le_bytes([r[0], r[1]]),
                        f64::from,
                        f32::from,
                    );
                }
            }
            Self::U16 { be, fill, scale } => {
                if be {
                    decode_int_run::<u16, Out, 2>(
                        src,
                        dst,
                        fill,
                        scale,
                        |r| u16::from_be_bytes([r[0], r[1]]),
                        f64::from,
                        f32::from,
                    );
                } else {
                    decode_int_run::<u16, Out, 2>(
                        src,
                        dst,
                        fill,
                        scale,
                        |r| u16::from_le_bytes([r[0], r[1]]),
                        f64::from,
                        f32::from,
                    );
                }
            }
            Self::I32 { be, fill, scale } => {
                if be {
                    decode_int_run::<i32, Out, 4>(
                        src,
                        dst,
                        fill,
                        scale,
                        |r| i32::from_be_bytes([r[0], r[1], r[2], r[3]]),
                        f64::from,
                        |v| v as f32,
                    );
                } else {
                    decode_int_run::<i32, Out, 4>(
                        src,
                        dst,
                        fill,
                        scale,
                        |r| i32::from_le_bytes([r[0], r[1], r[2], r[3]]),
                        f64::from,
                        |v| v as f32,
                    );
                }
            }
            Self::U32 { be, fill, scale } => {
                if be {
                    decode_int_run::<u32, Out, 4>(
                        src,
                        dst,
                        fill,
                        scale,
                        |r| u32::from_be_bytes([r[0], r[1], r[2], r[3]]),
                        f64::from,
                        |v| v as f32,
                    );
                } else {
                    decode_int_run::<u32, Out, 4>(
                        src,
                        dst,
                        fill,
                        scale,
                        |r| u32::from_le_bytes([r[0], r[1], r[2], r[3]]),
                        f64::from,
                        |v| v as f32,
                    );
                }
            }
            Self::F32 { be, fill, scale } => {
                if be {
                    decode_float_run::<Out, 4>(src, dst, fill, scale, |r| {
                        f64::from(f32::from_be_bytes([r[0], r[1], r[2], r[3]]))
                    });
                } else {
                    decode_float_run::<Out, 4>(src, dst, fill, scale, |r| {
                        f64::from(f32::from_le_bytes([r[0], r[1], r[2], r[3]]))
                    });
                }
            }
            Self::F64 { be, fill, scale } => {
                if be {
                    decode_float_run::<Out, 8>(src, dst, fill, scale, |r| {
                        f64::from_be_bytes([r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]])
                    });
                } else {
                    decode_float_run::<Out, 8>(src, dst, fill, scale, |r| {
                        f64::from_le_bytes([r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]])
                    });
                }
            }
            Self::General {
                width,
                kind,
                prepared,
            } => {
                for (raw, slot) in src.chunks_exact(width).zip(dst.iter_mut()) {
                    let val = match kind {
                        NumericKind::Int { signed, byte_order } => {
                            Out::decode_int(prepared, decode_int_elem(raw, signed, byte_order))
                        }
                        NumericKind::Float { byte_order } => {
                            Out::decode_float(prepared, decode_float_elem(raw, byte_order))
                        }
                    };
                    slot.write(val);
                }
            }
        }
    }
}

fn narrow_fill<T: TryFrom<i128>>(fill: Option<i128>) -> Option<T> {
    fill.and_then(|v| T::try_from(v).ok())
}

struct CfRunDecoder<Out, F> {
    fill_decoded: Out,
    decode_run: F,
}

#[expect(
    clippy::type_complexity,
    reason = "returns unboxed closure matching CfRunDecoder generic parameter"
)]
fn build_cf_run_decoder<'a, Out: CfFloatOut>(
    dataset: &Dataset,
    width: usize,
    kind: NumericKind,
    prepared: &'a PreparedCfDecode,
) -> CfRunDecoder<Out, impl Fn(&[u8], &mut [MaybeUninit<Out>]) + Sync + 'a> {
    let fill_raw = fill_bytes_or_zero(dataset, width);
    let fill_decoded = match kind {
        NumericKind::Int { signed, byte_order } => Out::decode_int(
            prepared,
            decode_int_elem(&fill_raw[..width], signed, byte_order),
        ),
        NumericKind::Float { byte_order } => {
            Out::decode_float(prepared, decode_float_elem(&fill_raw[..width], byte_order))
        }
    };
    let scale = prepared.fast_scale();
    let plan = match kind {
        NumericKind::Int { signed, byte_order } => {
            let eff_signed = if prepared.flip_signedness() {
                !signed
            } else {
                signed
            };
            let be = matches!(byte_order, ByteOrder::BigEndian);
            match (width, eff_signed, prepared.single_fill_i128()) {
                (1, true, Some(f)) => RunDecodePlan::I8 {
                    fill: narrow_fill(f),
                    scale,
                },
                (1, false, Some(f)) => RunDecodePlan::U8 {
                    fill: narrow_fill(f),
                    scale,
                },
                (2, true, Some(f)) => RunDecodePlan::I16 {
                    be,
                    fill: narrow_fill(f),
                    scale,
                },
                (2, false, Some(f)) => RunDecodePlan::U16 {
                    be,
                    fill: narrow_fill(f),
                    scale,
                },
                (4, true, Some(f)) => RunDecodePlan::I32 {
                    be,
                    fill: narrow_fill(f),
                    scale,
                },
                (4, false, Some(f)) => RunDecodePlan::U32 {
                    be,
                    fill: narrow_fill(f),
                    scale,
                },
                _ => RunDecodePlan::General {
                    width,
                    kind,
                    prepared,
                },
            }
        }
        NumericKind::Float { byte_order } => {
            let be = matches!(byte_order, ByteOrder::BigEndian);
            match (width, prepared.single_fill_f64()) {
                (4, Some(fill)) => RunDecodePlan::F32 { be, fill, scale },
                (8, Some(fill)) => RunDecodePlan::F64 { be, fill, scale },
                _ => RunDecodePlan::General {
                    width,
                    kind,
                    prepared,
                },
            }
        }
    };
    let decode_run = move |src: &[u8], dst: &mut [MaybeUninit<Out>]| {
        plan.decode_run(src, dst);
    };
    CfRunDecoder {
        fill_decoded,
        decode_run,
    }
}

impl Nc4File {
    /// Read a typed slice through the bounded I/O-CPU decoupled prefetch pipeline
    /// when multiple offset-sorted spans exist and `io_concurrency < compute_threads`.
    pub fn read_variable_slice_decoupled<T: H5Type + Copy + Send + Sync>(
        &self,
        path: &str,
        selection: &NcSliceInfo,
        io_concurrency: usize,
        compute_threads: usize,
        max_prefetch_bytes: usize,
    ) -> Result<(ArrayD<T>, bool)> {
        let dataset = self.dataset(path)?;
        let hdf5_sel = to_hdf5_slice_info(selection);
        Ok(dataset.read_slice_decoupled::<T>(
            &hdf5_sel,
            io_concurrency,
            compute_threads,
            max_prefetch_bytes,
        )?)
    }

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

    /// Fused single-pass CF decode into `dst` inside the HDF5 chunk loop.
    pub(crate) fn try_read_variable_slice_decoded<Out: CfFloatOut>(
        &self,
        path: &str,
        selection: &NcSliceInfo,
        prepared: &PreparedCfDecode,
        dst: &mut [Out],
        parallel: bool,
    ) -> Result<bool> {
        let dataset = self.dataset(path)?;
        let Some((width, kind)) = classify_numeric_dtype(dataset.dtype()) else {
            return Ok(false);
        };
        let hdf5_sel = to_hdf5_slice_info(selection);
        let decoder = build_cf_run_decoder::<Out>(&dataset, width, kind, prepared);
        Ok(dataset.try_read_slice_decoded_into(
            &hdf5_sel,
            dst,
            width,
            decoder.fill_decoded,
            decoder.decode_run,
            parallel,
        )?)
    }

    /// Fused single-pass CF decode returning a freshly allocated array only after
    /// layout eligibility and `max_read_bytes` checks succeed.
    pub(crate) fn try_read_variable_slice_decoded_array<Out: CfFloatOut>(
        &self,
        path: &str,
        selection: &NcSliceInfo,
        prepared: &PreparedCfDecode,
        parallel: bool,
    ) -> Result<Option<ArrayD<Out>>> {
        let dataset = self.dataset(path)?;
        let Some((width, kind)) = classify_numeric_dtype(dataset.dtype()) else {
            return Ok(None);
        };
        let hdf5_sel = to_hdf5_slice_info(selection);
        let decoder = build_cf_run_decoder::<Out>(&dataset, width, kind, prepared);
        Ok(dataset.try_read_slice_decoded(
            &hdf5_sel,
            width,
            decoder.fill_decoded,
            decoder.decode_run,
            parallel,
        )?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{NcAttrValue, NcAttribute, NcDimension, NcType, NcVariable};
    use crate::CfDecode;

    fn make_var(dtype: NcType, attrs: Vec<(&str, NcAttrValue)>) -> NcVariable {
        NcVariable {
            name: "v".into(),
            dimensions: vec![NcDimension {
                name: "x".into(),
                size: 4,
                is_unlimited: false,
            }],
            dtype,
            attributes: attrs
                .into_iter()
                .map(|(k, v)| NcAttribute {
                    name: k.into(),
                    value: v,
                })
                .collect(),
            data_offset: 0,
            _data_size: 0,
            is_record_var: false,
            record_size: 0,
            chunk_shape: None,
        }
    }

    fn run_plan_f64(plan: RunDecodePlan<'_>, raw: &[u8]) -> Vec<f64> {
        let count = match plan {
            RunDecodePlan::I8 { .. } | RunDecodePlan::U8 { .. } => raw.len(),
            RunDecodePlan::I16 { .. } | RunDecodePlan::U16 { .. } => raw.len() / 2,
            RunDecodePlan::I32 { .. } | RunDecodePlan::U32 { .. } | RunDecodePlan::F32 { .. } => {
                raw.len() / 4
            }
            RunDecodePlan::F64 { .. } => raw.len() / 8,
            RunDecodePlan::General { width, .. } => raw.len() / width,
        };
        let mut out = vec![MaybeUninit::<f64>::uninit(); count];
        plan.decode_run(raw, &mut out);
        // SAFETY: `decode_run` writes every element of `out`.
        out.into_iter()
            .map(|v| unsafe { v.assume_init() })
            .collect()
    }

    fn assert_bits_eq(got: &[f64], exp: &[f64]) {
        assert_eq!(got.len(), exp.len());
        for (a, b) in got.iter().zip(exp.iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "mismatch: {a:?} vs {b:?}");
        }
    }

    #[test]
    fn fast_run_decoder_matches_reference_bit_exact() {
        // Scaled i16 LE with _FillValue and f64 scale/offset.
        let var = make_var(
            NcType::Short,
            vec![
                ("_FillValue", NcAttrValue::Shorts(vec![-32767])),
                ("scale_factor", NcAttrValue::Doubles(vec![0.01])),
                ("add_offset", NcAttrValue::Doubles(vec![273.15])),
            ],
        );
        let prepared =
            PreparedCfDecode::from_variable(&var, CfDecode::MaskAndUnpack, true).unwrap();
        let vals: [i16; 5] = [-32767, -100, 0, 123, 32767];
        let mut raw = Vec::new();
        for v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let exp: Vec<f64> = vals
            .iter()
            .map(|&v| prepared.decode_int_f64(i128::from(v)))
            .collect();
        let fast = RunDecodePlan::I16 {
            be: false,
            fill: narrow_fill(prepared.single_fill_i128().unwrap()),
            scale: prepared.fast_scale(),
        };
        assert_bits_eq(&run_plan_f64(fast, &raw), &exp);

        // Signed i16 with _Unsigned="true" and f32 scale/offset.
        let uvar = make_var(
            NcType::Short,
            vec![
                ("_Unsigned", NcAttrValue::Chars("true".into())),
                ("_FillValue", NcAttrValue::Shorts(vec![-1])),
                ("scale_factor", NcAttrValue::Floats(vec![0.25])),
                ("add_offset", NcAttrValue::Floats(vec![1.5])),
            ],
        );
        let uprep = PreparedCfDecode::from_variable(&uvar, CfDecode::MaskAndUnpack, true).unwrap();
        assert!(uprep.flip_signedness());
        let uexp: Vec<f64> = vals
            .iter()
            .map(|&v| uprep.decode_int_f64(i128::from(v)))
            .collect();
        let ufast = RunDecodePlan::U16 {
            be: false,
            fill: narrow_fill(uprep.single_fill_i128().unwrap()),
            scale: uprep.fast_scale(),
        };
        assert_bits_eq(&run_plan_f64(ufast, &raw), &uexp);

        // Big-endian f32 with NaN _FillValue.
        let fvar = make_var(
            NcType::Float,
            vec![("_FillValue", NcAttrValue::Floats(vec![f32::NAN]))],
        );
        let fprep = PreparedCfDecode::from_variable(&fvar, CfDecode::MaskAndUnpack, true).unwrap();
        let fvals: [f32; 4] = [-1.5, 0.0, f32::NAN, 42.25];
        let mut fraw = Vec::new();
        for v in fvals {
            fraw.extend_from_slice(&v.to_be_bytes());
        }
        let fexp: Vec<f64> = fvals
            .iter()
            .map(|&v| fprep.decode_float_f64(f64::from(v)))
            .collect();
        let ffast = RunDecodePlan::F32 {
            be: true,
            fill: fprep.single_fill_f64().unwrap(),
            scale: fprep.fast_scale(),
        };
        assert_bits_eq(&run_plan_f64(ffast, &fraw), &fexp);
    }
}
