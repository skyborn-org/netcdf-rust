//! Variable-level read methods for classic NetCDF files.
//!
//! Provides convenience methods for reading variable data from a `ClassicFile`,
//! with type-checked access and support for both record and non-record variables.

#![cfg_attr(
    not(test),
    deny(
        clippy::arithmetic_side_effects,
        clippy::indexing_slicing,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap
    )
)]

use std::mem::MaybeUninit;

use ndarray::ArrayD;

use crate::error::{Error, Result};
use crate::types::{
    checked_mul_u64, checked_shape_elements, checked_usize_from_u64, NcType, NcVariable,
};

use super::data::{self, NcReadType};
use super::storage::ClassicStorage;
use super::ClassicFile;

#[derive(Clone, Debug)]
enum ResolvedClassicSelectionDim {
    Index(u64),
    Slice {
        start: u64,
        step: u64,
        count: usize,
        is_full_unit_stride: bool,
    },
}

impl ResolvedClassicSelectionDim {
    fn is_full_unit_stride(&self) -> bool {
        matches!(
            self,
            Self::Slice {
                is_full_unit_stride: true,
                ..
            }
        )
    }
}

#[derive(Clone, Debug)]
struct ResolvedClassicSelection {
    dims: Vec<ResolvedClassicSelectionDim>,
    result_shape: Vec<usize>,
    result_elements: usize,
}

struct BlockReadContext<'a> {
    base_offset: u64,
    plan: &'a ContiguousSelectionPlan,
}

struct ContiguousSelectionPlan {
    dims: Vec<ResolvedClassicSelectionDim>,
    strides: Vec<u64>,
    tail_start: usize,
    block_elements: usize,
    block_bytes: usize,
    elem_size: u64,
}

#[derive(Clone, Debug)]
struct PlannedReadSpan {
    offset: u64,
    elements: usize,
    bytes: usize,
}

#[cfg(feature = "rayon")]
#[derive(Debug)]
struct PlannedReadChunk {
    spans: Vec<PlannedReadSpan>,
    elements: usize,
}

struct RecordSliceContext<'a> {
    storage: &'a ClassicStorage,
    base_offset: u64,
    record_stride: u64,
    inner_elements: usize,
    inner_plan: &'a ContiguousSelectionPlan,
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "explicit narrowing conversion to f32 requested by caller"
)]
#[inline]
fn cast_double_to_f32(value: f64) -> f32 {
    value as f32
}

#[cfg(feature = "rayon")]
struct SendSlicePtr<T>(*mut T);

#[cfg(feature = "rayon")]
impl<T> Clone for SendSlicePtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}

#[cfg(feature = "rayon")]
impl<T> Copy for SendSlicePtr<T> {}

// SAFETY: only used to address disjoint chunk sub-slices of an exclusively
// borrowed slice that outlives the scoped `try_for_each_indexed` call.
#[cfg(feature = "rayon")]
unsafe impl<T: Send> Send for SendSlicePtr<T> {}

// SAFETY: each parallel index accesses a strictly disjoint range of elements.
#[cfg(feature = "rayon")]
unsafe impl<T: Send> Sync for SendSlicePtr<T> {}

fn promote_array<S, D>(
    arr: ArrayD<S>,
    #[cfg(feature = "rayon")] min_bytes: usize,
    cast: impl Fn(S) -> D + Sync,
) -> Result<ArrayD<D>>
where
    S: Copy + Send + Sync + 'static,
    D: Send + 'static,
{
    let shape = arr.shape().to_vec();
    let len = arr.len();
    if len == 0 {
        return ArrayD::from_shape_vec(ndarray::IxDyn(&shape), Vec::new())
            .map_err(|e| Error::InvalidData(format!("failed to create array: {e}")));
    }
    let Some(src) = arr.as_slice() else {
        return Ok(arr.mapv(cast));
    };
    let mut dst = data::try_uninit_vec::<D>(len)?;
    #[cfg(feature = "rayon")]
    {
        let out_bytes = len.saturating_mul(std::mem::size_of::<D>());
        if out_bytes >= min_bytes {
            let chunk_elems = (8 * 1024 * 1024usize)
                .checked_div(std::mem::size_of::<D>())
                .unwrap_or(1)
                .max(1);
            let chunk_count = len.div_ceil(chunk_elems);
            let dst_base = SendSlicePtr(dst.as_mut_ptr());
            let _ = crate::try_for_each_indexed::<(), _>(chunk_count, true, |chunk| {
                let start = chunk.saturating_mul(chunk_elems);
                let count = len.saturating_sub(start).min(chunk_elems);
                let end = start.saturating_add(count);
                let Some(in_chunk) = src.get(start..end) else {
                    return Ok(());
                };
                let base = dst_base;
                // SAFETY: each chunk index owns the disjoint range `start..start + count`
                // inside `dst`, which outlives this parallel loop.
                let out_chunk = unsafe { std::slice::from_raw_parts_mut(base.0.add(start), count) };
                for (slot, &val) in out_chunk.iter_mut().zip(in_chunk.iter()) {
                    slot.write(cast(val));
                }
                Ok(())
            });
        } else {
            for (slot, &val) in dst.iter_mut().zip(src.iter()) {
                slot.write(cast(val));
            }
        }
    }
    #[cfg(not(feature = "rayon"))]
    {
        for (slot, &val) in dst.iter_mut().zip(src.iter()) {
            slot.write(cast(val));
        }
    }
    // SAFETY: every slot in `dst` was written from `src` (same length `len`).
    let values = unsafe { data::assume_init_vec(dst) };
    ArrayD::from_shape_vec(ndarray::IxDyn(&shape), values)
        .map_err(|e| Error::InvalidData(format!("failed to create array: {e}")))
}

macro_rules! promote_classic_var {
    ($self:expr, $var:expr, $out:ty, $from_f64:expr) => {{
        #[cfg(feature = "rayon")]
        let min_bytes = $self.storage.parallel_read_policy().min_bytes;
        match $var.dtype {
            NcType::Byte => promote_array(
                $self.read_typed_variable_maybe_parallel::<i8>($var)?,
                #[cfg(feature = "rayon")]
                min_bytes,
                |v| v as $out,
            ),
            NcType::Short => promote_array(
                $self.read_typed_variable_maybe_parallel::<i16>($var)?,
                #[cfg(feature = "rayon")]
                min_bytes,
                |v| v as $out,
            ),
            NcType::Int => promote_array(
                $self.read_typed_variable_maybe_parallel::<i32>($var)?,
                #[cfg(feature = "rayon")]
                min_bytes,
                |v| v as $out,
            ),
            NcType::Float => promote_array(
                $self.read_typed_variable_maybe_parallel::<f32>($var)?,
                #[cfg(feature = "rayon")]
                min_bytes,
                |v| v as $out,
            ),
            NcType::Double => promote_array(
                $self.read_typed_variable_maybe_parallel::<f64>($var)?,
                #[cfg(feature = "rayon")]
                min_bytes,
                $from_f64,
            ),
            NcType::UByte => promote_array(
                $self.read_typed_variable_maybe_parallel::<u8>($var)?,
                #[cfg(feature = "rayon")]
                min_bytes,
                |v| v as $out,
            ),
            NcType::UShort => promote_array(
                $self.read_typed_variable_maybe_parallel::<u16>($var)?,
                #[cfg(feature = "rayon")]
                min_bytes,
                |v| v as $out,
            ),
            NcType::UInt => promote_array(
                $self.read_typed_variable_maybe_parallel::<u32>($var)?,
                #[cfg(feature = "rayon")]
                min_bytes,
                |v| v as $out,
            ),
            NcType::Int64 => promote_array(
                $self.read_typed_variable_maybe_parallel::<i64>($var)?,
                #[cfg(feature = "rayon")]
                min_bytes,
                |v| v as $out,
            ),
            NcType::UInt64 => promote_array(
                $self.read_typed_variable_maybe_parallel::<u64>($var)?,
                #[cfg(feature = "rayon")]
                min_bytes,
                |v| v as $out,
            ),
            _ => Err(Error::TypeMismatch {
                expected: "numeric type".to_string(),
                actual: format!("{:?}", $var.dtype),
            }),
        }
    }};
}

macro_rules! promote_classic_slice {
    ($self:expr, $name:expr, $var:expr, $selection:expr, $out:ty, $from_f64:expr) => {{
        #[cfg(feature = "rayon")]
        let min_bytes = $self.storage.parallel_read_policy().min_bytes;
        match $var.dtype {
            NcType::Byte => promote_array(
                $self.read_variable_slice_maybe_parallel::<i8>($name, $selection)?,
                #[cfg(feature = "rayon")]
                min_bytes,
                |v| v as $out,
            ),
            NcType::Short => promote_array(
                $self.read_variable_slice_maybe_parallel::<i16>($name, $selection)?,
                #[cfg(feature = "rayon")]
                min_bytes,
                |v| v as $out,
            ),
            NcType::Int => promote_array(
                $self.read_variable_slice_maybe_parallel::<i32>($name, $selection)?,
                #[cfg(feature = "rayon")]
                min_bytes,
                |v| v as $out,
            ),
            NcType::Float => promote_array(
                $self.read_variable_slice_maybe_parallel::<f32>($name, $selection)?,
                #[cfg(feature = "rayon")]
                min_bytes,
                |v| v as $out,
            ),
            NcType::Double => promote_array(
                $self.read_variable_slice_maybe_parallel::<f64>($name, $selection)?,
                #[cfg(feature = "rayon")]
                min_bytes,
                $from_f64,
            ),
            NcType::UByte => promote_array(
                $self.read_variable_slice_maybe_parallel::<u8>($name, $selection)?,
                #[cfg(feature = "rayon")]
                min_bytes,
                |v| v as $out,
            ),
            NcType::UShort => promote_array(
                $self.read_variable_slice_maybe_parallel::<u16>($name, $selection)?,
                #[cfg(feature = "rayon")]
                min_bytes,
                |v| v as $out,
            ),
            NcType::UInt => promote_array(
                $self.read_variable_slice_maybe_parallel::<u32>($name, $selection)?,
                #[cfg(feature = "rayon")]
                min_bytes,
                |v| v as $out,
            ),
            NcType::Int64 => promote_array(
                $self.read_variable_slice_maybe_parallel::<i64>($name, $selection)?,
                #[cfg(feature = "rayon")]
                min_bytes,
                |v| v as $out,
            ),
            NcType::UInt64 => promote_array(
                $self.read_variable_slice_maybe_parallel::<u64>($name, $selection)?,
                #[cfg(feature = "rayon")]
                min_bytes,
                |v| v as $out,
            ),
            _ => Err(Error::TypeMismatch {
                expected: "numeric type".to_string(),
                actual: format!("{:?}", $var.dtype),
            }),
        }
    }};
}

impl ClassicFile {
    /// Read a variable's data as an ndarray of the specified type.
    ///
    /// The type parameter `T` must match the variable's NetCDF type. For example,
    /// use `f32` for NC_FLOAT variables and `f64` for NC_DOUBLE variables.
    pub fn read_variable<T: NcReadType>(&self, name: &str) -> Result<ArrayD<T>> {
        self.read_typed_variable(self.find_typed_variable::<T>(name)?)
    }

    /// Read a variable's data using Rayon for large classic byte ranges.
    #[cfg(feature = "rayon")]
    pub fn read_variable_parallel<T: NcReadType>(&self, name: &str) -> Result<ArrayD<T>> {
        let var = self.find_typed_variable::<T>(name)?;

        if var.is_record_var {
            data::read_record_variable_parallel_from_storage(
                &self.storage,
                var,
                self.numrecs,
                self.record_stride,
                self.max_read_bytes,
            )
        } else {
            data::read_non_record_variable_parallel_from_storage(
                &self.storage,
                var,
                self.max_read_bytes,
            )
        }
    }

    /// Read a variable's data into a caller-provided typed buffer.
    pub fn read_variable_into<T: NcReadType>(&self, name: &str, dst: &mut [T]) -> Result<()> {
        let var = self.find_typed_variable::<T>(name)?;

        if var.is_record_var {
            data::read_record_variable_into_from_storage(
                &self.storage,
                var,
                self.numrecs,
                self.record_stride,
                dst,
            )
        } else {
            data::read_non_record_variable_into_from_storage(&self.storage, var, dst)
        }
    }

    /// Read a variable's data with automatic type promotion to f64.
    ///
    /// This reads any numeric variable and converts all values to f64,
    /// which is convenient for analysis but may lose precision for i64/u64.
    pub fn read_variable_as_f64(&self, name: &str) -> Result<ArrayD<f64>> {
        let var = self.find_variable(name)?;
        if var.dtype == NcType::Double {
            return self.read_typed_variable_maybe_parallel::<f64>(var);
        }
        promote_classic_var!(self, var, f64, |v| v)
    }

    /// Read a variable's data with automatic type promotion to f32.
    pub fn read_variable_as_f32(&self, name: &str) -> Result<ArrayD<f32>> {
        let var = self.find_variable(name)?;
        if var.dtype == NcType::Float {
            return self.read_typed_variable_maybe_parallel::<f32>(var);
        }
        promote_classic_var!(self, var, f32, cast_double_to_f32)
    }

    /// Read a char variable as a `String` (or `Vec<String>` for multi-dimensional).
    pub fn read_variable_as_string(&self, name: &str) -> Result<String> {
        let mut strings = self.read_variable_as_strings(name)?;
        match strings.len() {
            1 => Ok(strings.swap_remove(0)),
            0 => Err(Error::InvalidData(format!(
                "variable '{}' contains no string elements",
                name
            ))),
            count => Err(Error::InvalidData(format!(
                "variable '{}' contains {count} strings; use read_variable_as_strings()",
                name
            ))),
        }
    }

    /// Read a char variable as a flat vector of strings.
    ///
    /// For 2-D and higher char arrays, the last dimension is interpreted as the
    /// string length and the leading dimensions are flattened.
    pub fn read_variable_as_strings(&self, name: &str) -> Result<Vec<String>> {
        let var = self.find_variable(name)?;
        if var.dtype != NcType::Char {
            return Err(Error::TypeMismatch {
                expected: "Char".to_string(),
                actual: format!("{:?}", var.dtype),
            });
        }

        let arr = self.read_typed_variable::<u8>(var)?;
        let bytes = crate::array_as_cow_slice(&arr);
        decode_char_variable_strings(var, &bytes)
    }

    /// Read raw single-byte characters from an `NC_CHAR` variable preserving shape.
    pub fn read_char_bytes(&self, name: &str) -> Result<ArrayD<u8>> {
        let var = self.find_variable(name)?;
        if var.dtype != NcType::Char {
            return Err(Error::TypeMismatch {
                expected: "Char".to_string(),
                actual: format!("{:?}", var.dtype),
            });
        }
        self.read_typed_variable_maybe_parallel::<u8>(var)
    }

    /// Read raw byte slices from an `NC_CHAR` variable, split along the trailing axis.
    pub fn read_variable_string_bytes(&self, name: &str) -> Result<Vec<Vec<u8>>> {
        let var = self.find_variable(name)?;
        if var.dtype != NcType::Char {
            return Err(Error::TypeMismatch {
                expected: "Char".to_string(),
                actual: format!("{:?}", var.dtype),
            });
        }
        let arr = self.read_typed_variable::<u8>(var)?;
        let bytes = crate::array_as_cow_slice(&arr);
        split_char_variable_bytes(var, &bytes)
    }

    /// Read raw single-byte characters from an `NC_CHAR` hyperslab preserving shape.
    pub fn read_char_slice(
        &self,
        name: &str,
        selection: &crate::types::NcSliceInfo,
    ) -> Result<ArrayD<u8>> {
        let var = self.find_variable(name)?;
        if var.dtype != NcType::Char {
            return Err(Error::TypeMismatch {
                expected: "Char".to_string(),
                actual: format!("{:?}", var.dtype),
            });
        }
        let resolved = resolve_classic_selection(
            var,
            selection,
            if var.is_record_var { self.numrecs } else { 0 },
        )?;
        check_selection_fits_file::<u8>(var, &resolved, self.storage.len())?;
        check_selection_budget::<u8>(var, &resolved, self.max_read_bytes)?;

        self.read_resolved_slice_alloc::<u8>(var, &resolved, cfg!(feature = "rayon"))
    }

    /// Read raw byte slices from an `NC_CHAR` hyperslab, splitting along the trailing axis.
    pub fn read_variable_string_bytes_slice(
        &self,
        name: &str,
        selection: &crate::types::NcSliceInfo,
    ) -> Result<Vec<Vec<u8>>> {
        let arr = self.read_char_slice(name, selection)?;
        let shape: Vec<u64> = arr.shape().iter().map(|&d| d as u64).collect();
        let bytes = crate::array_as_cow_slice(&arr);
        split_char_bytes_by_shape(name, &shape, &bytes)
    }

    /// Read strings from an `NC_CHAR` hyperslab, honoring `_Encoding`.
    pub fn read_variable_strings_slice(
        &self,
        name: &str,
        selection: &crate::types::NcSliceInfo,
    ) -> Result<Vec<String>> {
        let var = self.find_variable(name)?;
        if var.dtype != NcType::Char {
            return Err(Error::TypeMismatch {
                expected: "Char".to_string(),
                actual: format!("{:?}", var.dtype),
            });
        }
        let arr = self.read_char_slice(name, selection)?;
        let shape: Vec<u64> = arr.shape().iter().map(|&d| d as u64).collect();
        let bytes = crate::array_as_cow_slice(&arr);
        decode_char_bytes_by_shape(var, &shape, &bytes)
    }

    /// Read a slice (hyperslab) of a variable.
    ///
    /// Classic variables are read directly from the on-disk byte ranges for
    /// arbitrary selections.
    pub fn read_variable_slice<T: NcReadType>(
        &self,
        name: &str,
        selection: &crate::types::NcSliceInfo,
    ) -> Result<ArrayD<T>> {
        let var = self.find_typed_variable::<T>(name)?;
        let resolved = resolve_classic_selection(
            var,
            selection,
            if var.is_record_var { self.numrecs } else { 0 },
        )?;
        check_selection_fits_file::<T>(var, &resolved, self.storage.len())?;
        check_selection_budget::<T>(var, &resolved, self.max_read_bytes)?;

        self.read_resolved_slice_alloc::<T>(var, &resolved, false)
    }

    /// Read a slice (hyperslab) directly into a caller-provided typed buffer.
    pub fn read_variable_slice_into<T: NcReadType>(
        &self,
        name: &str,
        selection: &crate::types::NcSliceInfo,
        dst: &mut [T],
    ) -> Result<()> {
        let var = self.find_typed_variable::<T>(name)?;
        let resolved = resolve_classic_selection(
            var,
            selection,
            if var.is_record_var { self.numrecs } else { 0 },
        )?;
        check_selection_fits_file::<T>(var, &resolved, self.storage.len())?;
        check_selection_budget::<T>(var, &resolved, self.max_read_bytes)?;
        check_slice_dst_len(dst.len(), resolved.result_elements)?;
        self.read_resolved_slice_into::<T, T>(var, &resolved, dst, false)
    }

    /// Read a variable slice using Rayon for large planned byte ranges.
    #[cfg(feature = "rayon")]
    pub fn read_variable_slice_parallel<T: NcReadType>(
        &self,
        name: &str,
        selection: &crate::types::NcSliceInfo,
    ) -> Result<ArrayD<T>> {
        let var = self.find_typed_variable::<T>(name)?;
        let resolved = resolve_classic_selection(
            var,
            selection,
            if var.is_record_var { self.numrecs } else { 0 },
        )?;
        check_selection_fits_file::<T>(var, &resolved, self.storage.len())?;
        check_selection_budget::<T>(var, &resolved, self.max_read_bytes)?;

        self.read_resolved_slice_alloc::<T>(var, &resolved, true)
    }

    /// Read a variable slice directly into `dst` using Rayon for large planned byte ranges.
    #[cfg(feature = "rayon")]
    pub fn read_variable_slice_into_parallel<T: NcReadType>(
        &self,
        name: &str,
        selection: &crate::types::NcSliceInfo,
        dst: &mut [T],
    ) -> Result<()> {
        let var = self.find_typed_variable::<T>(name)?;
        let resolved = resolve_classic_selection(
            var,
            selection,
            if var.is_record_var { self.numrecs } else { 0 },
        )?;
        check_selection_fits_file::<T>(var, &resolved, self.storage.len())?;
        check_selection_budget::<T>(var, &resolved, self.max_read_bytes)?;
        check_slice_dst_len(dst.len(), resolved.result_elements)?;
        self.read_resolved_slice_into::<T, T>(var, &resolved, dst, true)
    }

    fn read_resolved_slice_alloc<T: NcReadType>(
        &self,
        var: &NcVariable,
        resolved: &ResolvedClassicSelection,
        parallel: bool,
    ) -> Result<ArrayD<T>> {
        let mut values = data::try_uninit_vec::<T>(resolved.result_elements)?;
        self.read_resolved_slice_into::<T, MaybeUninit<T>>(var, resolved, &mut values, parallel)?;
        // SAFETY: `read_resolved_slice_into` initializes all `resolved.result_elements` slots.
        let values = unsafe { data::assume_init_vec(values) };
        debug_assert_eq!(values.len(), resolved.result_elements);
        ArrayD::from_shape_vec(ndarray::IxDyn(&resolved.result_shape), values)
            .map_err(|e| Error::InvalidData(format!("failed to create array: {e}")))
    }

    fn read_resolved_slice_into<T: NcReadType, S: data::NcSlot<T> + Send>(
        &self,
        var: &NcVariable,
        resolved: &ResolvedClassicSelection,
        dst: &mut [S],
        parallel: bool,
    ) -> Result<()> {
        if resolved.result_elements == 0 {
            return Ok(());
        }
        if !var.is_record_var {
            #[cfg(feature = "rayon")]
            if parallel {
                return read_non_record_variable_slice_into_parallel::<T, S>(
                    &self.storage,
                    var,
                    resolved,
                    dst,
                );
            }
            #[cfg(not(feature = "rayon"))]
            let _ = parallel;
            return read_non_record_variable_slice_into::<T, S>(&self.storage, var, resolved, dst);
        }

        #[cfg(feature = "rayon")]
        if parallel {
            return read_record_variable_slice_into_parallel::<T, S>(
                &self.storage,
                var,
                self.numrecs,
                self.record_stride,
                resolved,
                dst,
            );
        }
        #[cfg(not(feature = "rayon"))]
        let _ = parallel;
        read_record_variable_slice_into::<T, S>(
            &self.storage,
            var,
            self.numrecs,
            self.record_stride,
            resolved,
            dst,
        )
    }

    /// Read a slice with automatic type promotion to f64.
    pub fn read_variable_slice_as_f64(
        &self,
        name: &str,
        selection: &crate::types::NcSliceInfo,
    ) -> Result<ArrayD<f64>> {
        let var = self.find_variable(name)?;
        if var.dtype == NcType::Double {
            return self.read_variable_slice_maybe_parallel::<f64>(name, selection);
        }
        promote_classic_slice!(self, name, var, selection, f64, |v| v)
    }

    /// Read a slice with automatic type promotion to f32.
    pub fn read_variable_slice_as_f32(
        &self,
        name: &str,
        selection: &crate::types::NcSliceInfo,
    ) -> Result<ArrayD<f32>> {
        let var = self.find_variable(name)?;
        if var.dtype == NcType::Float {
            return self.read_variable_slice_maybe_parallel::<f32>(name, selection);
        }
        promote_classic_slice!(self, name, var, selection, f32, cast_double_to_f32)
    }

    fn read_variable_slice_maybe_parallel<T: NcReadType>(
        &self,
        name: &str,
        selection: &crate::types::NcSliceInfo,
    ) -> Result<ArrayD<T>> {
        #[cfg(feature = "rayon")]
        {
            self.read_variable_slice_parallel::<T>(name, selection)
        }
        #[cfg(not(feature = "rayon"))]
        {
            self.read_variable_slice::<T>(name, selection)
        }
    }

    fn read_typed_variable_maybe_parallel<T: NcReadType>(
        &self,
        var: &NcVariable,
    ) -> Result<ArrayD<T>> {
        #[cfg(feature = "rayon")]
        {
            if var.is_record_var {
                data::read_record_variable_parallel_from_storage(
                    &self.storage,
                    var,
                    self.numrecs,
                    self.record_stride,
                    self.max_read_bytes,
                )
            } else {
                data::read_non_record_variable_parallel_from_storage(
                    &self.storage,
                    var,
                    self.max_read_bytes,
                )
            }
        }
        #[cfg(not(feature = "rayon"))]
        {
            self.read_typed_variable::<T>(var)
        }
    }

    /// Internal: find a variable by name or path, as [`crate::NcFile::variable`] does.
    fn find_variable(&self, name: &str) -> Result<&NcVariable> {
        self.root_group
            .variable(name)
            .ok_or_else(|| Error::VariableNotFound(name.to_string()))
    }

    /// Internal: find a variable by name or path, checking it is stored as `T`.
    fn find_typed_variable<T: NcReadType>(&self, name: &str) -> Result<&NcVariable> {
        let var = self.find_variable(name)?;
        let expected = T::nc_type();
        if var.dtype != expected {
            return Err(Error::TypeMismatch {
                expected: format!("{:?}", expected),
                actual: format!("{:?}", var.dtype),
            });
        }
        Ok(var)
    }

    /// Internal: read a variable with the correct record handling.
    fn read_typed_variable<T: NcReadType>(&self, var: &NcVariable) -> Result<ArrayD<T>> {
        if var.is_record_var {
            data::read_record_variable_from_storage(
                &self.storage,
                var,
                self.numrecs,
                self.record_stride,
                self.max_read_bytes,
            )
        } else {
            data::read_non_record_variable_from_storage(&self.storage, var, self.max_read_bytes)
        }
    }
}

/// Split raw bytes of a char variable into per-string byte slices.
pub(crate) fn split_char_bytes_by_shape(
    var_name: &str,
    shape: &[u64],
    bytes: &[u8],
) -> Result<Vec<Vec<u8>>> {
    if shape.len() <= 1 {
        return Ok(vec![bytes.to_vec()]);
    }

    let string_len = checked_usize_from_u64(
        *shape
            .last()
            .ok_or_else(|| Error::InvalidData("char variable missing string axis".into()))?,
        "char string length",
    )?;
    let string_count_u64 = checked_shape_elements(
        shape
            .get(..shape.len().saturating_sub(1))
            .unwrap_or_default(),
        "char string count",
    )?;
    let string_count = checked_usize_from_u64(string_count_u64, "char string count")?;
    let expected_bytes = string_count.checked_mul(string_len).ok_or_else(|| {
        Error::InvalidData("char string byte count exceeds platform usize".to_string())
    })?;

    if bytes.len() < expected_bytes {
        return Err(Error::InvalidData(format!(
            "char variable '{var_name}' data too short: need {expected_bytes} bytes, have {}",
            bytes.len()
        )));
    }

    if string_len == 0 {
        return Ok(vec![Vec::new(); string_count]);
    }

    Ok(bytes
        .get(..expected_bytes)
        .unwrap_or_default()
        .chunks_exact(string_len)
        .map(<[u8]>::to_vec)
        .collect())
}

pub(crate) fn split_char_variable_bytes(var: &NcVariable, bytes: &[u8]) -> Result<Vec<Vec<u8>>> {
    split_char_bytes_by_shape(&var.name, &var.shape(), bytes)
}

/// Split the bytes of a char array into strings using `shape`, honoring `_Encoding`
/// and falling back losslessly to Latin-1 for invalid UTF-8 bytes.
pub(crate) fn decode_char_bytes_by_shape(
    var: &NcVariable,
    shape: &[u64],
    bytes: &[u8],
) -> Result<Vec<String>> {
    let encoding = crate::text::variable_encoding(var);
    let rows = split_char_bytes_by_shape(&var.name, shape, bytes)?;
    Ok(rows
        .into_iter()
        .map(|row| decode_char_string(&row, encoding.as_deref()))
        .collect())
}

/// Split the bytes of a char variable into strings: the last dimension is the string length,
/// and the leading dimensions are flattened. Honors `_Encoding` and falls back losslessly
/// to Latin-1 for invalid UTF-8 bytes.
pub(crate) fn decode_char_variable_strings(var: &NcVariable, bytes: &[u8]) -> Result<Vec<String>> {
    decode_char_bytes_by_shape(var, &var.shape(), bytes)
}

fn decode_char_string(bytes: &[u8], encoding: Option<&str>) -> String {
    let trimmed = crate::text::trim_trailing_nuls(bytes);
    crate::text::decode_bytes_lossless(trimmed, encoding)
}

fn variable_shape_for_selection(var: &NcVariable, numrecs: u64) -> Vec<u64> {
    let mut shape = var.shape();
    if var.is_record_var {
        if let Some(first) = shape.first_mut() {
            *first = numrecs;
        }
    }
    shape
}

fn row_major_strides(shape: &[u64], context: &str) -> Result<Vec<u64>> {
    let ndim = shape.len();
    if ndim == 0 {
        return Ok(Vec::new());
    }

    let mut strides = vec![1u64; ndim];
    let mut acc = 1u64;
    for (axis, (stride, &dim)) in strides.iter_mut().zip(shape.iter()).enumerate().rev() {
        *stride = acc;
        // The slowest axis has no outer stride to feed, so skip its product.
        if axis > 0 {
            acc = checked_mul_u64(acc, dim, context)?;
        }
    }
    Ok(strides)
}

fn resolve_classic_selection(
    var: &NcVariable,
    selection: &crate::types::NcSliceInfo,
    numrecs: u64,
) -> Result<ResolvedClassicSelection> {
    use crate::types::NcSliceInfoElem;

    let shape = variable_shape_for_selection(var, numrecs);
    if selection.selections.len() != shape.len() {
        return Err(Error::InvalidData(format!(
            "selection has {} dimensions but variable '{}' has {}",
            selection.selections.len(),
            var.name,
            shape.len()
        )));
    }

    let mut dims = Vec::with_capacity(shape.len());
    let mut result_shape = Vec::new();
    let mut result_elements = 1usize;

    for (dim, (sel, &dim_size)) in selection.selections.iter().zip(shape.iter()).enumerate() {
        match sel {
            NcSliceInfoElem::Index(idx) => {
                if *idx >= dim_size {
                    return Err(Error::InvalidData(format!(
                        "index {} out of bounds for dimension {} (size {})",
                        idx, dim, dim_size
                    )));
                }
                dims.push(ResolvedClassicSelectionDim::Index(*idx));
            }
            NcSliceInfoElem::Slice { start, end, step } => {
                if *step == 0 {
                    return Err(Error::InvalidData("slice step cannot be 0".to_string()));
                }
                if *start > dim_size {
                    return Err(Error::InvalidData(format!(
                        "slice start {} out of bounds for dimension {} (size {})",
                        start, dim, dim_size
                    )));
                }

                let actual_end = if *end == u64::MAX {
                    dim_size
                } else {
                    (*end).min(dim_size)
                };
                let count_u64 = if *start >= actual_end {
                    0
                } else {
                    actual_end.saturating_sub(*start).div_ceil(*step)
                };
                let count = checked_usize_from_u64(count_u64, "classic slice result dimension")?;

                result_shape.push(count);
                result_elements = result_elements.checked_mul(count).ok_or_else(|| {
                    Error::InvalidData(
                        "classic slice result element count exceeds platform usize".to_string(),
                    )
                })?;
                dims.push(ResolvedClassicSelectionDim::Slice {
                    start: *start,
                    step: *step,
                    count,
                    is_full_unit_stride: *start == 0 && actual_end == dim_size && *step == 1,
                });
            }
        }
    }

    Ok(ResolvedClassicSelection {
        dims,
        result_shape,
        result_elements,
    })
}

/// Classic data are uncompressed: every selected element is its own byte range in the file, so
/// a selection needing more bytes than the file holds comes from a corrupt header (a dimension
/// of 4.4e12 asked for a 26 TB buffer and aborted the process; ModernViewer MV-110 fuzzing).
fn check_selection_budget<T: NcReadType>(
    var: &NcVariable,
    resolved: &ResolvedClassicSelection,
    max_read_bytes: usize,
) -> Result<()> {
    let bytes = resolved
        .result_elements
        .checked_mul(T::element_size())
        .ok_or_else(|| {
            Error::InvalidData(format!(
                "selection of variable '{}' exceeds platform usize",
                var.name
            ))
        })?;
    data::check_read_budget(
        bytes,
        max_read_bytes,
        &format!("selection of variable '{}'", var.name),
    )
}

fn check_selection_fits_file<T: NcReadType>(
    var: &NcVariable,
    resolved: &ResolvedClassicSelection,
    file_len: u64,
) -> Result<()> {
    // `T` matches the variable's type (checked by the callers), so this is its size on disk.
    let bytes = (resolved.result_elements as u64).checked_mul(T::element_size() as u64);
    match bytes {
        Some(bytes) if bytes <= file_len => Ok(()),
        _ => Err(Error::InvalidData(format!(
            "selection of variable '{}' ({} elements) exceeds the {file_len}-byte file; the header is corrupt",
            var.name, resolved.result_elements
        ))),
    }
}

fn check_slice_dst_len(actual: usize, expected: usize) -> Result<()> {
    if actual != expected {
        return Err(Error::InvalidData(format!(
            "destination slice has {actual} elements, selection requires {expected}"
        )));
    }
    Ok(())
}

fn read_non_record_variable_slice_into<T: NcReadType, S: data::NcSlot<T>>(
    storage: &ClassicStorage,
    var: &NcVariable,
    resolved: &ResolvedClassicSelection,
    dst: &mut [S],
) -> Result<()> {
    let shape = variable_shape_for_selection(var, 0);
    let plan = build_contiguous_selection_plan::<T>(&shape, &resolved.dims)?;
    let spans = plan_contiguous_selection_spans(var.data_offset, &plan, resolved.result_elements)?;
    read_planned_spans_serial_into::<T, S>(storage, &spans, dst)
}

#[cfg(feature = "rayon")]
fn read_non_record_variable_slice_into_parallel<T: NcReadType, S: data::NcSlot<T> + Send>(
    storage: &ClassicStorage,
    var: &NcVariable,
    resolved: &ResolvedClassicSelection,
    dst: &mut [S],
) -> Result<()> {
    let shape = variable_shape_for_selection(var, 0);
    let plan = build_contiguous_selection_plan::<T>(&shape, &resolved.dims)?;
    let spans = plan_contiguous_selection_spans(var.data_offset, &plan, resolved.result_elements)?;
    read_planned_spans_maybe_parallel_into::<T, S>(storage, &spans, dst)
}

fn read_record_variable_slice_into<T: NcReadType, S: data::NcSlot<T>>(
    storage: &ClassicStorage,
    var: &NcVariable,
    numrecs: u64,
    record_stride: u64,
    resolved: &ResolvedClassicSelection,
    dst: &mut [S],
) -> Result<()> {
    if resolved.result_elements == 0 {
        return Ok(());
    }

    let shape = variable_shape_for_selection(var, numrecs);
    let (Some(inner_shape), Some(inner_dims_slice), Some(record_dim)) = (
        shape.get(1..),
        resolved.dims.get(1..),
        resolved.dims.first(),
    ) else {
        return Err(Error::InvalidData(
            "record variable selection must have at least one dimension".to_string(),
        ));
    };
    let inner_dims = inner_dims_slice.to_vec();
    let inner_elements = selection_result_elements(&inner_dims)?;
    let inner_plan = build_contiguous_selection_plan::<T>(inner_shape, &inner_dims)?;
    let context = RecordSliceContext {
        storage,
        base_offset: var.data_offset,
        record_stride,
        inner_elements,
        inner_plan: &inner_plan,
    };

    match record_dim {
        ResolvedClassicSelectionDim::Index(record) => {
            read_records_slice_into::<T, S>(&context, *record, 1, 1, dst)?;
        }
        ResolvedClassicSelectionDim::Slice {
            start, step, count, ..
        } => {
            read_records_slice_into::<T, S>(&context, *start, *step, *count, dst)?;
        }
    }
    Ok(())
}

#[cfg(feature = "rayon")]
fn read_record_variable_slice_into_parallel<T: NcReadType, S: data::NcSlot<T> + Send>(
    storage: &ClassicStorage,
    var: &NcVariable,
    numrecs: u64,
    record_stride: u64,
    resolved: &ResolvedClassicSelection,
    dst: &mut [S],
) -> Result<()> {
    if resolved.result_elements == 0 {
        return Ok(());
    }

    let shape = variable_shape_for_selection(var, numrecs);
    let (Some(inner_shape), Some(inner_dims_slice), Some(record_dim)) = (
        shape.get(1..),
        resolved.dims.get(1..),
        resolved.dims.first(),
    ) else {
        return Err(Error::InvalidData(
            "record variable selection must have at least one dimension".to_string(),
        ));
    };
    let inner_dims = inner_dims_slice.to_vec();
    let inner_elements = selection_result_elements(&inner_dims)?;
    let inner_plan = build_contiguous_selection_plan::<T>(inner_shape, &inner_dims)?;
    let total_bytes = resolved
        .result_elements
        .checked_mul(T::element_size())
        .ok_or_else(|| Error::InvalidData("classic slice byte count exceeds usize".into()))?;
    let policy = storage.parallel_read_policy();

    // Fast path: contiguous inner record slab.
    // On dynamic range storage, delegate directly to bounded multi-range
    // dispatch so we do not multiply Rayon workers by HTTP concurrency workers.
    if inner_plan.tail_start == 0 {
        if let ResolvedClassicSelectionDim::Slice {
            start, step, count, ..
        } = *record_dim
        {
            let range_plan = data::RecordRangeReadPlan {
                base_offset: var.data_offset,
                record_stride,
                elements_per_record: inner_elements,
                bytes_per_record: inner_plan.block_bytes,
            };
            if storage.is_range_backing() {
                return data::read_strided_record_slabs_into::<T, S>(
                    storage,
                    &range_plan,
                    start,
                    step,
                    count,
                    dst,
                );
            }
            if total_bytes >= policy.min_bytes && count > 1 && inner_elements > 0 {
                let records_per_chunk = policy
                    .target_chunk_bytes
                    .checked_div(inner_plan.block_bytes)
                    .unwrap_or(1)
                    .max(1);
                let elements_per_chunk =
                    records_per_chunk
                        .checked_mul(inner_elements)
                        .ok_or_else(|| {
                            Error::InvalidData(
                                "classic record chunk element count exceeds usize".into(),
                            )
                        })?;
                let total_len = dst.len();
                let chunk_count = total_len.div_ceil(elements_per_chunk);
                let dst_base = SendSlicePtr(dst.as_mut_ptr());
                return crate::try_for_each_indexed(chunk_count, true, |chunk| {
                    let start_elem = chunk.checked_mul(elements_per_chunk).ok_or_else(|| {
                        Error::InvalidData("classic record chunk offset exceeds usize".into())
                    })?;
                    let chunk_len = total_len.saturating_sub(start_elem).min(elements_per_chunk);
                    let base = dst_base;
                    // SAFETY: each chunk index owns the disjoint range `start_elem..start_elem + chunk_len`
                    // within `dst`, which outlives this parallel loop.
                    let chunk_dst = unsafe {
                        std::slice::from_raw_parts_mut(base.0.add(start_elem), chunk_len)
                    };
                    let ordinal = chunk.checked_mul(records_per_chunk).ok_or_else(|| {
                        Error::InvalidData("classic record chunk offset exceeds usize".into())
                    })?;
                    let first_record = start
                        .checked_add(checked_mul_u64(
                            ordinal as u64,
                            step,
                            "classic record slice coordinate",
                        )?)
                        .ok_or_else(|| {
                            Error::InvalidData("classic record slice coordinate exceeds u64".into())
                        })?;
                    let records = chunk_dst.len().checked_div(inner_elements).ok_or_else(|| {
                        Error::InvalidData("classic inner elements is zero".into())
                    })?;
                    data::read_strided_record_slabs_into::<T, S>(
                        storage,
                        &range_plan,
                        first_record,
                        step,
                        records,
                        chunk_dst,
                    )
                });
            }
        }
    }

    let inner_spans = plan_contiguous_selection_spans(0, &inner_plan, inner_elements)?;
    let est_spans = match record_dim {
        ResolvedClassicSelectionDim::Index(_) => inner_spans.len(),
        ResolvedClassicSelectionDim::Slice { count, .. } => count
            .saturating_mul(inner_spans.len())
            .min(resolved.result_elements),
    };
    let mut spans = Vec::with_capacity(est_spans);
    match record_dim {
        ResolvedClassicSelectionDim::Index(record) => append_preplanned_record_spans(
            var.data_offset,
            record_stride,
            &inner_spans,
            *record,
            &mut spans,
        )?,
        ResolvedClassicSelectionDim::Slice {
            start, step, count, ..
        } => {
            for ordinal in 0..*count {
                let record = start
                    .checked_add(checked_mul_u64(
                        ordinal as u64,
                        *step,
                        "classic record slice coordinate",
                    )?)
                    .ok_or_else(|| {
                        Error::InvalidData(
                            "classic record slice coordinate exceeds u64".to_string(),
                        )
                    })?;
                append_preplanned_record_spans(
                    var.data_offset,
                    record_stride,
                    &inner_spans,
                    record,
                    &mut spans,
                )?;
            }
        }
    }

    read_planned_spans_maybe_parallel_into::<T, S>(storage, &spans, dst)
}

fn read_records_slice_into<T: NcReadType, S: data::NcSlot<T>>(
    context: &RecordSliceContext<'_>,
    start: u64,
    step: u64,
    count: usize,
    dst: &mut [S],
) -> Result<()> {
    if count == 0 || context.inner_elements == 0 {
        return Ok(());
    }

    // Common case: entire inner record slab is contiguous (e.g. `var[t0:t1, :, :]`).
    if context.inner_plan.tail_start == 0 {
        let range_plan = data::RecordRangeReadPlan {
            base_offset: context.base_offset,
            record_stride: context.record_stride,
            elements_per_record: context.inner_elements,
            bytes_per_record: context.inner_plan.block_bytes,
        };
        return data::read_strided_record_slabs_into::<T, S>(
            context.storage,
            &range_plan,
            start,
            step,
            count,
            dst,
        );
    }

    // Precompute relative spans inside one record once, then decode straight into `dst`.
    let inner_spans =
        plan_contiguous_selection_spans(0, context.inner_plan, context.inner_elements)?;
    if let Some(file_bytes) = context.storage.as_bytes() {
        let mut dst_start = 0usize;
        for ordinal in 0..count {
            let record = start
                .checked_add(checked_mul_u64(
                    ordinal as u64,
                    step,
                    "classic record slice coordinate",
                )?)
                .ok_or_else(|| {
                    Error::InvalidData("classic record slice coordinate exceeds u64".into())
                })?;
            let rec_offset = context
                .base_offset
                .checked_add(checked_mul_u64(
                    record,
                    context.record_stride,
                    "classic record byte offset",
                )?)
                .ok_or_else(|| {
                    Error::InvalidData("classic record byte offset exceeds u64".into())
                })?;
            for span in &inner_spans {
                let abs_offset = rec_offset.checked_add(span.offset).ok_or_else(|| {
                    Error::InvalidData("classic slice byte offset exceeds u64".into())
                })?;
                let start_usize = checked_usize_from_u64(abs_offset, "classic slice byte offset")?;
                let end_usize = start_usize.checked_add(span.bytes).ok_or_else(|| {
                    Error::InvalidData("classic slice byte end exceeds usize".into())
                })?;
                let dst_end = dst_start.checked_add(span.elements).ok_or_else(|| {
                    Error::InvalidData("classic slice destination end exceeds usize".into())
                })?;
                S::decode_slice(
                    data::subslice(file_bytes, start_usize, end_usize)?,
                    data::subslice_mut(dst, dst_start, dst_end)?,
                )?;
                dst_start = dst_end;
            }
        }
        return Ok(());
    }

    // Positional storage: build merged absolute spans once, then read in coalesced windows.
    let mut spans = Vec::with_capacity(count.saturating_mul(inner_spans.len()));
    for ordinal in 0..count {
        let record = start
            .checked_add(checked_mul_u64(
                ordinal as u64,
                step,
                "classic record slice coordinate",
            )?)
            .ok_or_else(|| {
                Error::InvalidData("classic record slice coordinate exceeds u64".into())
            })?;
        append_preplanned_record_spans(
            context.base_offset,
            context.record_stride,
            &inner_spans,
            record,
            &mut spans,
        )?;
    }
    read_planned_spans_coalesced_into::<T, S>(context.storage, &spans, dst)
}

fn append_preplanned_record_spans(
    base_offset: u64,
    record_stride: u64,
    inner_spans: &[PlannedReadSpan],
    record: u64,
    spans: &mut Vec<PlannedReadSpan>,
) -> Result<()> {
    let record_offset = base_offset
        .checked_add(checked_mul_u64(
            record,
            record_stride,
            "classic record byte offset",
        )?)
        .ok_or_else(|| Error::InvalidData("classic record byte offset exceeds u64".into()))?;
    for rel in inner_spans {
        let offset = record_offset
            .checked_add(rel.offset)
            .ok_or_else(|| Error::InvalidData("classic record span offset exceeds u64".into()))?;
        push_planned_span(
            spans,
            PlannedReadSpan {
                offset,
                elements: rel.elements,
                bytes: rel.bytes,
            },
        )?;
    }
    Ok(())
}

fn read_planned_spans_coalesced_into<T: NcReadType, S: data::NcSlot<T>>(
    storage: &ClassicStorage,
    spans: &[PlannedReadSpan],
    dst: &mut [S],
) -> Result<()> {
    if let Some(file_bytes) = storage.as_bytes() {
        let mut dst_start = 0usize;
        for span in spans {
            let start_usize = checked_usize_from_u64(span.offset, "classic slice byte offset")?;
            let end_usize = start_usize
                .checked_add(span.bytes)
                .ok_or_else(|| Error::InvalidData("classic slice byte end exceeds usize".into()))?;
            let dst_end = dst_start.checked_add(span.elements).ok_or_else(|| {
                Error::InvalidData("classic planned destination range exceeds usize".into())
            })?;
            S::decode_slice(
                data::subslice(file_bytes, start_usize, end_usize)?,
                data::subslice_mut(dst, dst_start, dst_end)?,
            )?;
            dst_start = dst_end;
        }
        return Ok(());
    }

    let mut reader = data::ClassicMultiRangeReader::for_storage(storage);
    let mut idx = 0usize;
    let mut dst_start = 0usize;
    while idx < spans.len() {
        let Some(first) = spans.get(idx) else {
            break;
        };
        let win_start = first.offset;
        let mut win_end = first
            .offset
            .checked_add(first.bytes as u64)
            .ok_or_else(|| Error::InvalidData("classic coalesced span end exceeds u64".into()))?;
        let mut group_end = idx.saturating_add(1);
        while let Some(next) = spans.get(group_end) {
            let next_end = next.offset.checked_add(next.bytes as u64).ok_or_else(|| {
                Error::InvalidData("classic coalesced span end exceeds u64".into())
            })?;
            let Some(gap) = next.offset.checked_sub(win_end) else {
                break;
            };
            let Some(new_len) = next_end.checked_sub(win_start) else {
                break;
            };
            if gap > data::COALESCE_MAX_GAP_BYTES
                || new_len > data::COALESCE_MAX_WINDOW_BYTES as u64
            {
                break;
            }
            win_end = next_end;
            group_end = group_end.saturating_add(1);
        }

        if group_end == idx.saturating_add(1) {
            let dst_end = dst_start.checked_add(first.elements).ok_or_else(|| {
                Error::InvalidData("classic planned destination range exceeds usize".into())
            })?;
            reader.push_direct::<T, S>(
                storage,
                dst,
                win_start,
                first.bytes,
                dst_start,
                first.elements,
            )?;
            dst_start = dst_end;
            idx = group_end;
            continue;
        }

        let win_bytes = checked_usize_from_u64(
            win_end.saturating_sub(win_start),
            "classic coalesced window length",
        )?;
        let group_spans = spans.get(idx..group_end).unwrap_or_default();
        reader.push_window::<T, S>(storage, dst, win_start, win_bytes, &mut |slices| {
            for span in group_spans {
                let rel_offset = checked_usize_from_u64(
                    span.offset.saturating_sub(win_start),
                    "classic coalesced span offset",
                )?;
                let dst_end = dst_start.checked_add(span.elements).ok_or_else(|| {
                    Error::InvalidData("classic planned destination range exceeds usize".into())
                })?;
                slices.push(data::WindowSlice {
                    rel_offset,
                    byte_len: span.bytes,
                    dst_start,
                    dst_elements: span.elements,
                });
                dst_start = dst_end;
            }
            Ok(())
        })?;
        idx = group_end;
    }
    reader.finish::<T, S>(storage, dst)
}

fn selection_result_elements(dims: &[ResolvedClassicSelectionDim]) -> Result<usize> {
    let mut elements = 1usize;
    for dim in dims {
        if let ResolvedClassicSelectionDim::Slice { count, .. } = dim {
            elements = elements.checked_mul(*count).ok_or_else(|| {
                Error::InvalidData(
                    "classic slice result element count exceeds platform usize".to_string(),
                )
            })?;
        }
    }
    Ok(elements)
}

fn read_planned_spans_serial_into<T: NcReadType, S: data::NcSlot<T>>(
    storage: &ClassicStorage,
    spans: &[PlannedReadSpan],
    dst: &mut [S],
) -> Result<()> {
    let total_elements = planned_spans_total_elements(spans)?;
    if total_elements != dst.len() {
        return Err(Error::InvalidData(format!(
            "classic planned span element count {total_elements} does not match result size {}",
            dst.len()
        )));
    }

    read_planned_spans_coalesced_into::<T, S>(storage, spans, dst)
}

fn build_contiguous_selection_plan<T: NcReadType>(
    shape: &[u64],
    dims: &[ResolvedClassicSelectionDim],
) -> Result<ContiguousSelectionPlan> {
    let strides = row_major_strides(shape, "classic slice stride")?;
    let tail_start = dims
        .iter()
        .rposition(|dim| !dim.is_full_unit_stride())
        .map_or(0, |idx| idx.saturating_add(1));
    let block_elements_u64 = checked_shape_elements(
        shape.get(tail_start..).ok_or_else(|| {
            Error::InvalidData("classic slice tail axis out of range".to_string())
        })?,
        "classic slice contiguous block element count",
    )?;
    let block_elements = checked_usize_from_u64(
        block_elements_u64,
        "classic slice contiguous block element count",
    )?;
    let block_bytes = checked_usize_from_u64(
        checked_mul_u64(
            block_elements_u64,
            T::element_size() as u64,
            "classic slice contiguous block size in bytes",
        )?,
        "classic slice contiguous block size in bytes",
    )?;

    Ok(ContiguousSelectionPlan {
        dims: dims.to_vec(),
        strides,
        tail_start,
        block_elements,
        block_bytes,
        elem_size: T::element_size() as u64,
    })
}

fn plan_contiguous_selection_spans(
    base_offset: u64,
    plan: &ContiguousSelectionPlan,
    result_elements: usize,
) -> Result<Vec<PlannedReadSpan>> {
    if result_elements == 0 {
        return Ok(Vec::new());
    }

    let mut spans = Vec::new();
    let context = BlockReadContext { base_offset, plan };
    plan_selected_blocks_recursive(0, 0, &context, &mut spans)?;
    Ok(spans)
}

fn planned_spans_total_elements(spans: &[PlannedReadSpan]) -> Result<usize> {
    let mut total = 0usize;
    for span in spans {
        total = total.checked_add(span.elements).ok_or_else(|| {
            Error::InvalidData("classic planned element count exceeds platform usize".to_string())
        })?;
    }
    Ok(total)
}

fn plan_selected_blocks_recursive(
    level: usize,
    current_offset: u64,
    context: &BlockReadContext<'_>,
    spans: &mut Vec<PlannedReadSpan>,
) -> Result<()> {
    if level == context.plan.tail_start {
        let byte_offset = checked_mul_u64(
            current_offset,
            context.plan.elem_size,
            "classic slice element byte offset",
        )?;
        let start = context
            .base_offset
            .checked_add(byte_offset)
            .ok_or_else(|| {
                Error::InvalidData("classic slice byte offset exceeds u64".to_string())
            })?;

        push_planned_span(
            spans,
            PlannedReadSpan {
                offset: start,
                elements: context.plan.block_elements,
                bytes: context.plan.block_bytes,
            },
        )?;
        return Ok(());
    }

    let next_level = level.saturating_add(1);
    let (Some(dim), Some(&stride)) = (
        context.plan.dims.get(level),
        context.plan.strides.get(level),
    ) else {
        return Err(Error::InvalidData(
            "classic slice plan level out of range".to_string(),
        ));
    };
    match dim {
        ResolvedClassicSelectionDim::Index(idx) => plan_selected_blocks_recursive(
            next_level,
            current_offset
                .checked_add(checked_mul_u64(
                    *idx,
                    stride,
                    "classic slice logical element offset",
                )?)
                .ok_or_else(|| {
                    Error::InvalidData(
                        "classic slice logical element offset exceeds u64".to_string(),
                    )
                })?,
            context,
            spans,
        ),
        ResolvedClassicSelectionDim::Slice {
            start, step, count, ..
        } => {
            let start = *start;
            let step = *step;
            let count = *count;
            for ordinal in 0..count {
                let coord = start
                    .checked_add(checked_mul_u64(
                        ordinal as u64,
                        step,
                        "classic slice coordinate",
                    )?)
                    .ok_or_else(|| {
                        Error::InvalidData("classic slice coordinate exceeds u64".to_string())
                    })?;
                plan_selected_blocks_recursive(
                    next_level,
                    current_offset
                        .checked_add(checked_mul_u64(
                            coord,
                            stride,
                            "classic slice logical element offset",
                        )?)
                        .ok_or_else(|| {
                            Error::InvalidData(
                                "classic slice logical element offset exceeds u64".to_string(),
                            )
                        })?,
                    context,
                    spans,
                )?;
            }
            Ok(())
        }
    }
}

fn push_planned_span(spans: &mut Vec<PlannedReadSpan>, span: PlannedReadSpan) -> Result<()> {
    if span.bytes == 0 {
        return Ok(());
    }

    if let Some(last) = spans.last_mut() {
        let last_end = last.offset.checked_add(last.bytes as u64).ok_or_else(|| {
            Error::InvalidData("classic planned byte span exceeds u64".to_string())
        })?;
        if last_end == span.offset {
            last.bytes = last.bytes.checked_add(span.bytes).ok_or_else(|| {
                Error::InvalidData("classic planned byte span exceeds platform usize".to_string())
            })?;
            last.elements = last.elements.checked_add(span.elements).ok_or_else(|| {
                Error::InvalidData(
                    "classic planned element span exceeds platform usize".to_string(),
                )
            })?;
            return Ok(());
        }
    }

    spans.push(span);
    Ok(())
}

#[cfg(feature = "rayon")]
fn read_planned_spans_maybe_parallel_into<T: NcReadType, S: data::NcSlot<T> + Send>(
    storage: &ClassicStorage,
    spans: &[PlannedReadSpan],
    dst: &mut [S],
) -> Result<()> {
    let total_bytes = planned_spans_total_bytes(spans)?;
    let policy = storage.parallel_read_policy();
    // Dynamic range backings handle concurrency inside `read_ranges_into`;
    // avoid multiplying Rayon workers by HTTP concurrency workers.
    if storage.is_range_backing() || total_bytes < policy.min_bytes || spans.is_empty() {
        return read_planned_spans_serial_into::<T, S>(storage, spans, dst);
    }

    let total_elements = planned_spans_total_elements(spans)?;
    if total_elements != dst.len() {
        return Err(Error::InvalidData(format!(
            "classic planned span element count {total_elements} does not match result size {}",
            dst.len()
        )));
    }

    let (chunks, elements_per_chunk) =
        split_planned_spans_for_parallel::<T>(spans, policy.target_chunk_bytes)?;
    debug_assert_eq!(dst.len().div_ceil(elements_per_chunk), chunks.len());
    let total_len = dst.len();
    let dst_base = SendSlicePtr(dst.as_mut_ptr());
    crate::try_for_each_indexed(chunks.len(), true, |idx| {
        let start_elem = idx.checked_mul(elements_per_chunk).ok_or_else(|| {
            Error::InvalidData("classic planned chunk offset exceeds usize".into())
        })?;
        let chunk_len = total_len.saturating_sub(start_elem).min(elements_per_chunk);
        let base = dst_base;
        // SAFETY: each chunk index owns the disjoint range `start_elem..start_elem + chunk_len`
        // within `dst`, which outlives this parallel loop.
        let chunk_dst =
            unsafe { std::slice::from_raw_parts_mut(base.0.add(start_elem), chunk_len) };
        let chunk = chunks
            .get(idx)
            .ok_or_else(|| Error::InvalidData("classic planned chunk index out of range".into()))?;
        read_planned_chunk_into::<T, S>(storage, chunk, chunk_dst)
    })
}

#[cfg(feature = "rayon")]
fn planned_spans_total_bytes(spans: &[PlannedReadSpan]) -> Result<usize> {
    let mut total = 0usize;
    for span in spans {
        total = total.checked_add(span.bytes).ok_or_else(|| {
            Error::InvalidData("classic planned byte count exceeds platform usize".to_string())
        })?;
    }
    Ok(total)
}

#[cfg(feature = "rayon")]
fn split_planned_spans_for_parallel<T: NcReadType>(
    spans: &[PlannedReadSpan],
    target_chunk_bytes: usize,
) -> Result<(Vec<PlannedReadChunk>, usize)> {
    let elem_size = T::element_size();
    let elements_per_chunk = target_chunk_bytes
        .checked_div(elem_size)
        .unwrap_or(1)
        .max(1);
    let mut chunks = Vec::new();
    let mut current = PlannedReadChunk {
        spans: Vec::new(),
        elements: 0,
    };

    for span in spans {
        let mut remaining = span.elements;
        let mut offset = span.offset;
        while remaining > 0 {
            if current.elements == elements_per_chunk {
                chunks.push(current);
                current = PlannedReadChunk {
                    spans: Vec::new(),
                    elements: 0,
                };
            }

            let available = elements_per_chunk.saturating_sub(current.elements);
            let elements = remaining.min(available);
            let bytes = elements.checked_mul(elem_size).ok_or_else(|| {
                Error::InvalidData(
                    "classic planned chunk byte count exceeds platform usize".to_string(),
                )
            })?;

            current.spans.push(PlannedReadSpan {
                offset,
                elements,
                bytes,
            });
            current.elements = current.elements.checked_add(elements).ok_or_else(|| {
                Error::InvalidData(
                    "classic planned chunk element count exceeds platform usize".to_string(),
                )
            })?;
            remaining = remaining.saturating_sub(elements);
            offset = offset.checked_add(bytes as u64).ok_or_else(|| {
                Error::InvalidData("classic planned chunk byte offset exceeds u64".to_string())
            })?;
        }
    }

    if current.elements > 0 {
        chunks.push(current);
    }

    Ok((chunks, elements_per_chunk))
}

#[cfg(feature = "rayon")]
fn read_planned_chunk_into<T: NcReadType, S: data::NcSlot<T>>(
    storage: &ClassicStorage,
    chunk: &PlannedReadChunk,
    dst: &mut [S],
) -> Result<()> {
    if dst.len() != chunk.elements {
        return Err(Error::InvalidData(format!(
            "classic planned chunk destination has {} elements, expected {}",
            dst.len(),
            chunk.elements
        )));
    }

    read_planned_spans_coalesced_into::<T, S>(storage, &chunk.spans, dst)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::NcDimension;

    fn char_variable(shape: &[u64]) -> NcVariable {
        NcVariable {
            name: "chars".to_string(),
            dimensions: shape
                .iter()
                .enumerate()
                .map(|(i, &size)| NcDimension {
                    name: format!("d{i}"),
                    size,
                    is_unlimited: false,
                })
                .collect(),
            dtype: NcType::Char,
            attributes: vec![],
            data_offset: 0,
            _data_size: 0,
            is_record_var: false,
            record_size: 0,
            chunk_shape: None,
        }
    }

    #[test]
    fn decode_char_variable_strings_1d() {
        let var = char_variable(&[5]);
        let strings = decode_char_variable_strings(&var, b"alpha").unwrap();
        assert_eq!(strings, vec!["alpha"]);
    }

    #[test]
    fn decode_char_variable_strings_2d() {
        let var = char_variable(&[2, 5]);
        let strings = decode_char_variable_strings(&var, b"alphabeta\0").unwrap();
        assert_eq!(strings, vec!["alpha", "beta"]);
    }
}
