//! Unified NetCDF write API supporting:
//! - planner-governed streaming writes (`StreamingNetcdfWriter` + `PlannedSession`),
//! - cloud-optimized paged aggregation (`FileSpaceStrategy::Page`),
//! - incremental `append_dim` and `region` updates (`Nc4Appender`).

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

pub use hdf5_core::ByteOrder;
use hdf5_core::{
    Datatype, FilterDescription, FILTER_DEFLATE, FILTER_FLETCHER32, FILTER_NBIT,
    FILTER_SCALEOFFSET, FILTER_SHUFFLE, FILTER_SZIP,
};
use hdf5_writer::{
    bfloat16_datatype, complex_compound_datatype, complex_datatype, ieee_float16_datatype,
    quantize_f32_le_in_place, quantize_f64_le_in_place, AttributeBuilder, DeflateProfile, FillTime,
    Hdf5Appender, QuantizeConfig, QuantizeFloatType, StreamingDatasetDef, UNLIMITED,
};
use netcdf_core::{
    complex_compound_component_size, NcAttrValue, NcAttribute, NcFormat, NcType, NC_FILL_DOUBLE,
    NC_FILL_FLOAT,
};
use netcdf_planner::{PlannedSession, ResourceBudget};
use netcdf_reader::NcFile;
use netcdf_writer::{
    compute_packing_params, compute_packing_params_f32, pack_f32_to_le_bytes, pack_f64_to_le_bytes,
    AppendVarSlice, AppendVariableSpec, CfPackingConfig, FileSpaceStrategy, Nc4Appender,
    NcEndianness, NcFileBuilder, NcWriteFormat, NcWriteOptions, StreamingNcSchema,
    StreamingNetcdfWriter,
};

use crate::common::{
    check_chunk_nonzero, choose_default_nc4_chunk_shape, classic_write_scalar_bytes,
    classic_write_slab_bytes, copy_user_attrs, for_each_box_row, is_hidden_dim_scale_attr,
    is_nc4_write_format, nc_attr_to_h5, nc_type_to_h5, read_var_slab_bytes_le, row_major_strides,
    schema_add_variable, set_fill_value_from_le, slice_for_box, unique_temp_path,
};
use crate::filters::{
    is_active_compression, is_custom_compression, resolve_var_filters, VarFilterOptions,
};
use crate::nc4_sink::{Nc4SinkBuilder, SinkVar};
use crate::{OpsError, Result};

fn validate_var_payload(var: &WriteVarRef<'_>) -> Result<usize> {
    if var.dim_names.len() != var.shape.len() {
        return Err(OpsError::SchemaMismatch(format!(
            "variable '{}' has {} dim name(s) but shape rank {}",
            var.name,
            var.dim_names.len(),
            var.shape.len()
        )));
    }
    let elem_bytes = var.dtype.size()?;
    let elem_count = var.shape.iter().try_fold(1u64, |acc, &d| {
        acc.checked_mul(d)
            .ok_or_else(|| OpsError::InvalidOption("variable element count overflow".into()))
    })?;
    let expected_u64 = elem_count
        .checked_mul(u64::try_from(elem_bytes).unwrap_or(0))
        .ok_or_else(|| OpsError::InvalidOption("variable byte count overflow".into()))?;
    let expected = usize::try_from(expected_u64)
        .map_err(|_| OpsError::InvalidOption("variable byte count overflows usize".into()))?;
    if var.data_le.len() != expected {
        return Err(OpsError::SchemaMismatch(format!(
            "variable '{}' data length {} does not match shape {:?} * {} bytes ({expected})",
            var.name,
            var.data_le.len(),
            var.shape,
            elem_bytes
        )));
    }
    Ok(expected)
}

/// Write open mode matching xarray `to_netcdf` semantics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WriteDatasetMode {
    #[default]
    Overwrite,
    Append,
    Exclusive,
}

/// Half-open slice specification `[start, stop)` along one named dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegionSliceSpec {
    pub start: u64,
    pub stop: u64,
}

/// Optional CF linear integer packing specification for a variable write.
#[derive(Debug, Clone)]
pub struct CfPackingInput {
    pub target_dtype: NcType,
    pub scale_factor: Option<f64>,
    pub add_offset: Option<f64>,
    pub fill_value: Option<i64>,
    pub auto_pack: bool,
    pub allow_saturate: bool,
}

/// Single variable payload supplied to [`write_dataset`].
#[derive(Debug, Clone)]
pub struct WriteVarInput {
    pub name: String,
    pub dim_names: Vec<String>,
    pub dtype: NcType,
    pub shape: Vec<u64>,
    pub data_le: Vec<u8>,
    pub chunk_shape: Option<Vec<u64>>,
    pub deflate_level: Option<u8>,
    pub shuffle: bool,
    pub fletcher32: bool,
    pub fill_value_le: Option<Vec<u8>>,
    pub attributes: Vec<NcAttribute>,
    pub packing: Option<CfPackingInput>,
}

/// Borrowed variable payload view supplied to zero-copy [`write_dataset_refs_ext`].
#[derive(Debug, Clone, Copy)]
pub struct WriteVarRef<'a> {
    pub name: &'a str,
    pub dim_names: &'a [String],
    pub dtype: &'a NcType,
    pub shape: &'a [u64],
    pub data_le: &'a [u8],
    pub chunk_shape: Option<&'a [u64]>,
    pub deflate_level: Option<u8>,
    pub shuffle: bool,
    pub fletcher32: bool,
    pub fill_value_le: Option<&'a [u8]>,
    pub attributes: &'a [NcAttribute],
    pub packing: Option<&'a CfPackingInput>,
}

impl<'a> From<&'a WriteVarInput> for WriteVarRef<'a> {
    fn from(var: &'a WriteVarInput) -> Self {
        Self {
            name: &var.name,
            dim_names: &var.dim_names,
            dtype: &var.dtype,
            shape: &var.shape,
            data_le: &var.data_le,
            chunk_shape: var.chunk_shape.as_deref(),
            deflate_level: var.deflate_level,
            shuffle: var.shuffle,
            fletcher32: var.fletcher32,
            fill_value_le: var.fill_value_le.as_deref(),
            attributes: &var.attributes,
            packing: var.packing.as_ref(),
        }
    }
}

/// Per-variable codec and quantization settings applied uniformly across
/// `write_dataset`, `write_dataset_bytes`, and `mode="a"` updates.
#[derive(Debug, Clone, Default)]
pub struct VarEncodingOptions {
    pub compression: Option<String>,
    pub complevel: Option<u32>,
    pub blosc_shuffle: Option<i64>,
    pub blocksize: Option<u32>,
    pub quantize: Option<QuantizeConfig>,
    pub deflate_profile: Option<DeflateProfile>,
}

/// Extended 16-bit floating-point storage formats outside classic NetCDF-4 primitives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtendedFloatKind {
    Float16,
    BFloat16,
}

/// On-disk HDF5 encoding for `complex64` / `complex128` variables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ComplexStorageKind {
    /// Standard `{ r, i }` compound struct compatible with `h5py` and `netCDF4-python`.
    #[default]
    Compound,
    /// Native HDF5 2.0 `H5T_COMPLEX` (class 11, version 5).
    Hdf5Complex,
}

/// Optional extended datatype encoding metadata for a single variable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExtendedVarOptions {
    pub float_kind: Option<ExtendedFloatKind>,
    pub complex_storage: ComplexStorageKind,
    pub byte_order: ByteOrder,
}

impl Default for ExtendedVarOptions {
    fn default() -> Self {
        Self {
            float_kind: None,
            complex_storage: ComplexStorageKind::Compound,
            byte_order: ByteOrder::LittleEndian,
        }
    }
}

/// Options governing [`write_dataset`] and [`write_dataset_bytes`].
#[derive(Debug, Clone)]
pub struct WriteDatasetOptions {
    pub mode: WriteDatasetMode,
    pub format: NcWriteFormat,
    pub unlimited_dims: BTreeSet<String>,
    pub append_dim: Option<String>,
    pub region: Option<BTreeMap<String, RegionSliceSpec>>,
    pub file_space: FileSpaceStrategy,
    pub max_mem_bytes: Option<u128>,
    pub global_attrs: Vec<NcAttribute>,
    /// Write via sibling temp file + `sync_all` + atomic rename (default `true`).
    pub atomic: bool,
    /// Optional per-variable codec and quantization specifications keyed by variable name.
    pub var_encodings: BTreeMap<String, VarEncodingOptions>,
}

impl Default for WriteDatasetOptions {
    fn default() -> Self {
        Self {
            mode: WriteDatasetMode::Overwrite,
            format: NcWriteFormat::Nc4,
            unlimited_dims: BTreeSet::new(),
            append_dim: None,
            region: None,
            file_space: FileSpaceStrategy::Default,
            max_mem_bytes: None,
            global_attrs: Vec::new(),
            atomic: true,
            var_encodings: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone)]
struct CfQuantContainer {
    name: String,
    algorithm: String,
    implementation: String,
}

#[derive(Debug, Clone)]
struct PreparedWriteVar<'a> {
    name: &'a str,
    dim_names: &'a [String],
    dtype: NcType,
    shape: &'a [u64],
    data_le: Cow<'a, [u8]>,
    chunk_shape: Option<&'a [u64]>,
    fill_value_le: Option<Cow<'a, [u8]>>,
    attributes: Cow<'a, [NcAttribute]>,
    effective_chunk: Option<Vec<u64>>,
    filters: Vec<FilterDescription>,
    deflate_profile: Option<DeflateProfile>,
    builder_quantize: Option<QuantizeConfig>,
    cf_container: Option<CfQuantContainer>,
    h5_datatype: Option<Datatype>,
    raw_fill_attr: Option<AttributeBuilder>,
}

fn is_extended_or_compound(var: &WriteVarRef<'_>, ext: Option<&ExtendedVarOptions>) -> bool {
    ext.is_some_and(|e| {
        e.float_kind.is_some()
            || e.byte_order == ByteOrder::BigEndian
            || e.complex_storage == ComplexStorageKind::Hdf5Complex
    }) || complex_compound_component_size(var.dtype).is_some()
        || matches!(var.dtype, NcType::Compound { .. })
}

fn validate_big_endian_swap(dtype: &NcType, var_name: &str) -> Result<()> {
    match dtype {
        NcType::Byte
        | NcType::UByte
        | NcType::Char
        | NcType::String
        | NcType::Opaque { .. }
        | NcType::Short
        | NcType::UShort
        | NcType::Int
        | NcType::UInt
        | NcType::Float
        | NcType::Int64
        | NcType::UInt64
        | NcType::Double => Ok(()),
        NcType::Enum { base, .. } | NcType::Array { base, .. } => {
            validate_big_endian_swap(base, var_name)
        }
        NcType::Compound { .. } if complex_compound_component_size(dtype).is_some() => Ok(()),
        NcType::Compound { .. } => Err(OpsError::Unsupported(format!(
            "big-endian swap unsupported for generic compound variable '{var_name}'"
        ))),
        NcType::VLen { .. } => Err(OpsError::Unsupported(format!(
            "big-endian swap unsupported for VLen variable '{var_name}'"
        ))),
    }
}

fn swap_ext_bytes_in_place(dtype: &NcType, bytes: &mut [u8], var_name: &str) -> Result<()> {
    match dtype {
        NcType::Byte | NcType::UByte | NcType::Char | NcType::String | NcType::Opaque { .. } => {
            Ok(())
        }
        NcType::Short | NcType::UShort => {
            netcdf_core::byteswap::swap_endian_in_place(bytes, 2);
            Ok(())
        }
        NcType::Int | NcType::UInt | NcType::Float => {
            netcdf_core::byteswap::swap_endian_in_place(bytes, 4);
            Ok(())
        }
        NcType::Int64 | NcType::UInt64 | NcType::Double => {
            netcdf_core::byteswap::swap_endian_in_place(bytes, 8);
            Ok(())
        }
        NcType::Enum { base, .. } | NcType::Array { base, .. } => {
            swap_ext_bytes_in_place(base, bytes, var_name)
        }
        NcType::Compound { .. } => {
            if let Some(comp_size) = complex_compound_component_size(dtype) {
                netcdf_core::byteswap::swap_endian_in_place(bytes, usize::from(comp_size));
                Ok(())
            } else {
                Err(OpsError::Unsupported(format!(
                    "big-endian swap unsupported for generic compound variable '{var_name}'"
                )))
            }
        }
        NcType::VLen { .. } => Err(OpsError::Unsupported(format!(
            "big-endian swap unsupported for VLen variable '{var_name}'"
        ))),
    }
}

fn resolve_extended_h5_dtype(
    var_name: &str,
    dtype: &NcType,
    ext: Option<&ExtendedVarOptions>,
) -> Result<(Option<Datatype>, ByteOrder)> {
    let order = ext.map_or(ByteOrder::LittleEndian, |e| e.byte_order);
    if let Some(fk) = ext.and_then(|e| e.float_kind) {
        if *dtype != NcType::UShort {
            return Err(OpsError::SchemaMismatch(format!(
                "extended 16-bit float {:?} expects UShort (2-byte raw bit view), got {dtype:?}",
                fk
            )));
        }
        let h5_dt = match fk {
            ExtendedFloatKind::Float16 => ieee_float16_datatype(order),
            ExtendedFloatKind::BFloat16 => bfloat16_datatype(order),
        };
        return Ok((Some(h5_dt), order));
    }
    if let Some(comp_size) = complex_compound_component_size(dtype) {
        let storage = ext.map_or(ComplexStorageKind::Compound, |e| e.complex_storage);
        let h5_dt = match storage {
            ComplexStorageKind::Compound => complex_compound_datatype(comp_size, order)?,
            ComplexStorageKind::Hdf5Complex => complex_datatype(comp_size, order)?,
        };
        return Ok((Some(h5_dt), order));
    }
    if order == ByteOrder::BigEndian {
        validate_big_endian_swap(dtype, var_name)?;
        return Ok((
            Some(netcdf_writer::nc_type_to_hdf5_with_order(
                dtype,
                hdf5_core::ByteOrder::BigEndian,
            )?),
            order,
        ));
    }
    Ok((None, order))
}

fn resolve_region_origin(
    var: &WriteVarRef<'_>,
    region: &BTreeMap<String, RegionSliceSpec>,
) -> Result<Vec<u64>> {
    let mut origin = vec![0u64; var.dim_names.len()];
    let mut matched_region_dim = false;
    for (axis, dname) in var.dim_names.iter().enumerate() {
        if let Some(slice) = region.get(dname.trim_matches('/')) {
            if slice.stop < slice.start {
                return Err(OpsError::InvalidOption(format!(
                    "region slice stop ({}) < start ({}) for dim '{dname}'",
                    slice.stop, slice.start
                )));
            }
            let expected = slice.stop - slice.start;
            if var.shape[axis] != expected {
                return Err(OpsError::SchemaMismatch(format!(
                    "variable '{}' dim '{dname}' length {} does not match region length {expected}",
                    var.name, var.shape[axis]
                )));
            }
            origin[axis] = slice.start;
            matched_region_dim = true;
        }
    }
    if !matched_region_dim {
        return Err(OpsError::InvalidOption(format!(
            "variable '{}' does not span any dimension in region",
            var.name
        )));
    }
    Ok(origin)
}

fn prepare_write_batch<'a>(
    vars: &[WriteVarRef<'a>],
    ext_dtypes: &BTreeMap<String, ExtendedVarOptions>,
    format: NcWriteFormat,
    options: &WriteDatasetOptions,
) -> Result<(Vec<PreparedWriteVar<'a>>, PlannedSession)> {
    let mut reserved_names: BTreeSet<String> = vars
        .iter()
        .map(|v| v.name.trim_matches('/').to_string())
        .collect();
    let is_dim_unlim = |dname: &str| {
        options.unlimited_dims.contains(dname)
            || options
                .append_dim
                .as_deref()
                .is_some_and(|a| a.trim_matches('/') == dname.trim_matches('/'))
    };
    let prepared: Vec<PreparedWriteVar<'a>> = vars
        .iter()
        .map(|rv| {
            let unlim_flags: Vec<bool> = rv.dim_names.iter().map(|d| is_dim_unlim(d)).collect();
            prepare_write_var(
                rv,
                options.var_encodings.get(rv.name),
                ext_dtypes.get(rv.name),
                format,
                &unlim_flags,
                true,
                &mut reserved_names,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let session = PlannedSession::new(ResourceBudget {
        max_mem_bytes: options.max_mem_bytes,
        ..Default::default()
    })?;
    Ok((prepared, session))
}

fn is_lossy_or_int_only_filter(comp: Option<&str>) -> bool {
    comp.is_some_and(|c| {
        let k = c.trim().to_ascii_lowercase();
        matches!(k.as_str(), "scaleoffset" | "nbit" | "zfp" | "sz3")
            || k.starts_with("zfp:")
            || k.starts_with("sz3:")
    })
}

fn has_custom_filter_or_quantize(vars: &[WriteVarRef<'_>], options: &WriteDatasetOptions) -> bool {
    vars.iter().any(|v| {
        options.var_encodings.get(v.name).is_some_and(|enc| {
            is_custom_compression(enc.compression.as_deref()) || enc.quantize.is_some()
        })
    })
}

fn has_extended_vars(
    vars: &[WriteVarRef<'_>],
    ext_dtypes: &BTreeMap<String, ExtendedVarOptions>,
) -> bool {
    vars.iter()
        .any(|v| is_extended_or_compound(v, ext_dtypes.get(v.name)))
}

fn resolve_fill_attr(dtype: &NcType, bytes: &[u8]) -> Result<NcAttribute> {
    let value = match dtype {
        NcType::Byte if bytes.len() == 1 => NcAttrValue::Bytes(vec![bytes[0] as i8]),
        NcType::UByte if bytes.len() == 1 => NcAttrValue::UBytes(vec![bytes[0]]),
        NcType::Char if bytes.len() == 1 => {
            NcAttrValue::Chars(String::from_utf8_lossy(bytes).into_owned())
        }
        NcType::Short if bytes.len() == 2 => {
            NcAttrValue::Shorts(vec![i16::from_le_bytes([bytes[0], bytes[1]])])
        }
        NcType::UShort if bytes.len() == 2 => {
            NcAttrValue::UShorts(vec![u16::from_le_bytes([bytes[0], bytes[1]])])
        }
        NcType::Int if bytes.len() == 4 => NcAttrValue::Ints(vec![i32::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3],
        ])]),
        NcType::UInt if bytes.len() == 4 => NcAttrValue::UInts(vec![u32::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3],
        ])]),
        NcType::Int64 if bytes.len() == 8 => NcAttrValue::Int64s(vec![i64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ])]),
        NcType::UInt64 if bytes.len() == 8 => NcAttrValue::UInt64s(vec![u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ])]),
        NcType::Float if bytes.len() == 4 => NcAttrValue::Floats(vec![f32::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3],
        ])]),
        NcType::Double if bytes.len() == 8 => NcAttrValue::Doubles(vec![f64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ])]),
        _ => {
            return Err(OpsError::InvalidOption(format!(
                "fill value byte length {} incompatible with dtype {dtype:?}",
                bytes.len()
            )));
        }
    };
    Ok(NcAttribute {
        name: "_FillValue".to_string(),
        value,
    })
}

fn collect_exempt_bits_f32(fill_le: Option<&[u8]>, attrs: &[NcAttribute]) -> Vec<u32> {
    let mut out = Vec::new();
    if let Some(fv) = fill_le {
        if fv.len() == 4 {
            out.push(u32::from_le_bytes([fv[0], fv[1], fv[2], fv[3]]));
        }
    } else {
        out.push(NC_FILL_FLOAT.to_bits());
    }
    for attr in attrs {
        if attr.name == "_FillValue" || attr.name == "missing_value" {
            match &attr.value {
                NcAttrValue::Floats(vals) => out.extend(vals.iter().map(|v| v.to_bits())),
                NcAttrValue::Doubles(vals) => {
                    out.extend(vals.iter().map(|v| (*v as f32).to_bits()))
                }
                _ => {}
            }
        }
    }
    out
}

fn collect_exempt_bits_f64(fill_le: Option<&[u8]>, attrs: &[NcAttribute]) -> Vec<u64> {
    let mut out = Vec::new();
    if let Some(fv) = fill_le {
        if fv.len() == 8 {
            out.push(u64::from_le_bytes([
                fv[0], fv[1], fv[2], fv[3], fv[4], fv[5], fv[6], fv[7],
            ]));
        }
    } else {
        out.push(NC_FILL_DOUBLE.to_bits());
    }
    for attr in attrs {
        if attr.name == "_FillValue" || attr.name == "missing_value" {
            match &attr.value {
                NcAttrValue::Doubles(vals) => out.extend(vals.iter().map(|v| v.to_bits())),
                NcAttrValue::Floats(vals) => {
                    out.extend(vals.iter().map(|v| f64::from(*v).to_bits()))
                }
                _ => {}
            }
        }
    }
    out
}

fn quantize_float_type_for(dtype: &NcType) -> Result<QuantizeFloatType> {
    match dtype {
        NcType::Float => Ok(QuantizeFloatType::F32),
        NcType::Double => Ok(QuantizeFloatType::F64),
        other => Err(OpsError::InvalidOption(format!(
            "quantization requires float or double variable, got {other:?}"
        ))),
    }
}

pub(crate) struct QuantizeSliceCtx<'a> {
    pub(crate) full_shape: &'a [u64],
    pub(crate) origin: Option<&'a [u64]>,
    pub(crate) slab_shape: &'a [u64],
    pub(crate) fill_le: Option<&'a [u8]>,
    pub(crate) attrs: &'a [NcAttribute],
}

pub(crate) fn quantize_bytes_slab(
    dtype: &NcType,
    data_le: &mut [u8],
    cfg: &QuantizeConfig,
    ctx: QuantizeSliceCtx<'_>,
) -> Result<()> {
    let qtype = quantize_float_type_for(dtype)?;
    cfg.validate(qtype)?;
    let apply_slice = |slice: &mut [u8], offset: u64| -> Result<()> {
        match dtype {
            NcType::Float => {
                let exempt = collect_exempt_bits_f32(ctx.fill_le, ctx.attrs);
                quantize_f32_le_in_place(slice, cfg, offset, &exempt)?;
            }
            NcType::Double => {
                let exempt = collect_exempt_bits_f64(ctx.fill_le, ctx.attrs);
                quantize_f64_le_in_place(slice, cfg, offset, &exempt)?;
            }
            other => {
                return Err(OpsError::InvalidOption(format!(
                    "quantization requires float or double variable, got {other:?}"
                )));
            }
        }
        Ok(())
    };
    let rank = ctx.slab_shape.len();
    let Some(orig) = ctx.origin else {
        return apply_slice(data_le, 0);
    };
    if rank <= 1 || cfg.mode != hdf5_writer::QuantizeMode::BitGroom {
        let offset = if rank == 1 { orig[0] } else { 0 };
        return apply_slice(data_le, offset);
    }
    let elem_u64 = u64::try_from(dtype.size()?).unwrap_or(1);
    let strides = row_major_strides(ctx.full_shape)?;
    let row_elems = ctx.slab_shape[rank - 1];
    let row_bytes = usize::try_from(
        row_elems
            .checked_mul(elem_u64)
            .ok_or_else(|| OpsError::InvalidOption("quantize row byte count overflow".into()))?,
    )
    .map_err(|_| OpsError::InvalidOption("quantize row bytes overflow usize".into()))?;
    let outer_count = usize::try_from(
        ctx.slab_shape[..rank - 1]
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| OpsError::InvalidOption("quantize outer count overflow".into()))?,
    )
    .map_err(|_| OpsError::InvalidOption("quantize outer count overflow usize".into()))?;
    let mut coords = vec![0u64; rank - 1];
    for r in 0..outer_count {
        let mut elem_off = orig[rank - 1];
        for d in 0..(rank - 1) {
            elem_off = elem_off
                .saturating_add(orig[d].saturating_add(coords[d]).saturating_mul(strides[d]));
        }
        let start = r
            .checked_mul(row_bytes)
            .ok_or_else(|| OpsError::InvalidOption("quantize slice offset overflow".into()))?;
        let end = start
            .checked_add(row_bytes)
            .ok_or_else(|| OpsError::InvalidOption("quantize slice end overflow".into()))?;
        let row = data_le
            .get_mut(start..end)
            .ok_or_else(|| OpsError::InvalidOption("quantize row slice out of bounds".into()))?;
        apply_slice(row, elem_off)?;
        let _ = crate::common::increment_coords(&mut coords, &ctx.slab_shape[..rank - 1]);
    }
    Ok(())
}

fn ensure_quantize_attrs(
    attrs: &mut Vec<NcAttribute>,
    cfg: &QuantizeConfig,
    reserved: &mut BTreeSet<String>,
) -> Option<CfQuantContainer> {
    let nc_attr = cfg.mode.netcdf_attr_name();
    if !attrs.iter().any(|a| a.name == nc_attr) {
        attrs.push(NcAttribute {
            name: nc_attr.to_string(),
            value: NcAttrValue::Ints(vec![i32::from(cfg.precision)]),
        });
    }
    if !cfg.write_cf_metadata {
        return None;
    }
    let algo = cfg.mode.cf_algorithm_name().to_string();
    let implementation = cfg
        .cf_implementation
        .clone()
        .unwrap_or_else(|| format!("netcdf-rust {}", env!("CARGO_PKG_VERSION")));
    let base_leaf = cfg
        .cf_container_name
        .clone()
        .unwrap_or_else(|| format!("quantization_info_{algo}"));
    let mut suffix = 0usize;
    let chosen = loop {
        let leaf = if suffix == 0 {
            base_leaf.clone()
        } else {
            format!("{base_leaf}_{suffix}")
        };
        if reserved.insert(leaf.clone()) {
            break leaf;
        }
        suffix += 1;
    };
    if !attrs.iter().any(|a| a.name == "quantization") {
        attrs.push(NcAttribute {
            name: "quantization".to_string(),
            value: NcAttrValue::Chars(chosen.clone()),
        });
    }
    let p_attr = cfg.mode.cf_precision_attr_name();
    if !attrs.iter().any(|a| a.name == p_attr) {
        attrs.push(NcAttribute {
            name: p_attr.to_string(),
            value: NcAttrValue::Ints(vec![i32::from(cfg.precision)]),
        });
    }
    Some(CfQuantContainer {
        name: chosen,
        algorithm: algo,
        implementation,
    })
}

fn prepare_write_var<'a>(
    raw_var: &WriteVarRef<'a>,
    enc: Option<&VarEncodingOptions>,
    ext: Option<&ExtendedVarOptions>,
    format: NcWriteFormat,
    is_unlim_dims: &[bool],
    pre_quantize: bool,
    reserved_names: &mut BTreeSet<String>,
) -> Result<PreparedWriteVar<'a>> {
    validate_var_payload(raw_var)?;
    let is_unlimited = is_unlim_dims.iter().any(|&u| u);
    let is_nc4 = is_nc4_write_format(format);
    let (h5_datatype, byte_order) = resolve_extended_h5_dtype(raw_var.name, raw_var.dtype, ext)?;
    let is_ext_float_or_complex = ext.is_some_and(|e| e.float_kind.is_some())
        || complex_compound_component_size(raw_var.dtype).is_some();
    let has_non_default_ext = ext.is_some_and(|e| {
        e.float_kind.is_some()
            || e.byte_order == ByteOrder::BigEndian
            || e.complex_storage == ComplexStorageKind::Hdf5Complex
    });
    if (is_ext_float_or_complex || has_non_default_ext) && format != NcWriteFormat::Nc4 {
        return Err(OpsError::IncompatibleFormat {
            target: format,
            reason: format!(
                "variable '{}' extended float/complex, big-endian byte_order, or H5T_COMPLEX storage requires NETCDF4, got {format:?}",
                raw_var.name
            ),
        });
    }
    if let Some(cs) = raw_var.chunk_shape {
        if !is_nc4 {
            return Err(OpsError::IncompatibleFormat {
                target: format,
                reason: format!("chunking requires NETCDF4, got {format:?}"),
            });
        }
        check_chunk_nonzero(cs, raw_var.name)?;
    }
    let comp = enc.and_then(|e| e.compression.as_deref());
    let quant_cfg = enc.and_then(|e| e.quantize.as_ref());
    if is_ext_float_or_complex
        && (is_lossy_or_int_only_filter(comp) || quant_cfg.is_some() || raw_var.packing.is_some())
    {
        return Err(OpsError::Unsupported(format!(
            "lossy/integer codecs, quantization, and CF packing are unsupported for extended float/complex variable '{}'",
            raw_var.name
        )));
    }
    if raw_var.deflate_level.is_some() && is_custom_compression(comp) {
        return Err(OpsError::InvalidOption(format!(
            "variable '{}' specifies conflicting deflate_level and compression '{}'",
            raw_var.name,
            comp.unwrap_or_default()
        )));
    }
    let has_compression = is_active_compression(comp) || raw_var.deflate_level.is_some();
    let has_filters = has_compression || raw_var.shuffle || raw_var.fletcher32;
    if (has_filters || quant_cfg.is_some()) && !is_nc4 {
        return Err(OpsError::IncompatibleFormat {
            target: format,
            reason: format!("compression filters and quantization require NETCDF4, got {format:?}"),
        });
    }

    let mut dtype = raw_var.dtype.clone();
    let mut data_le: Cow<'a, [u8]> = Cow::Borrowed(raw_var.data_le);
    let mut fill_value_le: Option<Cow<'a, [u8]>> = raw_var.fill_value_le.map(Cow::Borrowed);
    let mut attributes: Cow<'a, [NcAttribute]> = Cow::Borrowed(raw_var.attributes);
    let mut builder_quantize = None;
    let mut cf_container = None;
    if let Some(qcfg) = quant_cfg {
        let qtype = quantize_float_type_for(&dtype)?;
        qcfg.validate(qtype)?;
        if pre_quantize || raw_var.packing.is_some() {
            quantize_bytes_slab(
                &dtype,
                data_le.to_mut(),
                qcfg,
                QuantizeSliceCtx {
                    full_shape: raw_var.shape,
                    origin: None,
                    slab_shape: raw_var.shape,
                    fill_le: fill_value_le.as_deref(),
                    attrs: &attributes,
                },
            )?;
            cf_container = ensure_quantize_attrs(attributes.to_mut(), qcfg, reserved_names);
        } else {
            builder_quantize = Some(qcfg.clone());
        }
    }

    if let Some(pack) = raw_var.packing {
        let packed = apply_cf_packing_parts(raw_var.name, &dtype, &data_le, pack, &attributes)?;
        dtype = packed.dtype;
        data_le = Cow::Owned(packed.data_le);
        fill_value_le = packed.fill_value_le.map(Cow::Owned);
        attributes = Cow::Owned(packed.attributes);
    }

    if byte_order == ByteOrder::BigEndian {
        swap_ext_bytes_in_place(&dtype, data_le.to_mut(), raw_var.name)?;
        if let Some(fv) = fill_value_le.as_mut() {
            swap_ext_bytes_in_place(&dtype, fv.to_mut(), raw_var.name)?;
        }
    }
    if has_filters && raw_var.shape.is_empty() {
        return Err(OpsError::InvalidOption(format!(
            "scalar (0-D) variable '{}' cannot use compression filters",
            raw_var.name
        )));
    }
    let effective_chunk = match raw_var.chunk_shape {
        Some(cs) => Some(cs.to_vec()),
        None if is_nc4 && !raw_var.shape.is_empty() && (has_filters || is_unlimited) => {
            let elem_size = dtype.size()?;
            Some(choose_default_nc4_chunk_shape(
                raw_var.shape,
                is_unlim_dims,
                elem_size,
            )?)
        }
        None => None,
    };
    let (eff_comp, eff_lvl) = if let Some(c) = comp {
        (Some(c), enc.and_then(|e| e.complevel))
    } else if let Some(lvl) = raw_var.deflate_level {
        (Some("deflate"), Some(u32::from(lvl)))
    } else {
        (None, None)
    };
    let filters = if is_nc4 {
        resolve_var_filters(
            &dtype,
            effective_chunk.as_deref(),
            fill_value_le.as_deref(),
            VarFilterOptions {
                compression: eff_comp,
                complevel: eff_lvl,
                shuffle: raw_var.shuffle,
                blosc_shuffle: enc.and_then(|e| e.blosc_shuffle),
                blocksize: enc.and_then(|e| e.blocksize),
                fletcher32: raw_var.fletcher32,
            },
        )?
    } else {
        Vec::new()
    };
    let mut raw_fill_attr = None;
    if let Some(fv) = fill_value_le.as_deref() {
        if let Some(ref h5_dt) = h5_datatype {
            let expected = dtype.size()?;
            if fv.len() != expected {
                return Err(OpsError::InvalidOption(format!(
                    "fill value byte length {} incompatible with dtype {:?}",
                    fv.len(),
                    dtype
                )));
            }
            raw_fill_attr = Some(AttributeBuilder::new(
                "_FillValue",
                h5_dt.clone(),
                Vec::new(),
                fv.to_vec(),
            ));
        } else if !attributes.iter().any(|a| a.name == "_FillValue") {
            attributes.to_mut().push(resolve_fill_attr(&dtype, fv)?);
        }
    }
    Ok(PreparedWriteVar {
        name: raw_var.name,
        dim_names: raw_var.dim_names,
        dtype,
        shape: raw_var.shape,
        data_le,
        chunk_shape: raw_var.chunk_shape,
        fill_value_le,
        attributes,
        effective_chunk,
        filters,
        deflate_profile: enc.and_then(|e| e.deflate_profile),
        builder_quantize,
        cf_container,
        h5_datatype,
        raw_fill_attr,
    })
}

/// Report returned by [`write_dataset`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WriteDatasetReport {
    pub output_path: PathBuf,
    pub format: String,
    pub windows_written: usize,
    pub file_space_page_size: Option<u64>,
    pub appended_dim: Option<String>,
    pub appended_count: u64,
}

/// Write, stream, append along `append_dim`, or update a chunk-scoped `region`
/// in a NetCDF file.
pub fn write_dataset(
    path: impl AsRef<Path>,
    dims: &[(String, u64)],
    vars: &[WriteVarInput],
    options: &WriteDatasetOptions,
) -> Result<WriteDatasetReport> {
    write_dataset_ext(path, dims, vars, &BTreeMap::new(), options)
}

/// Write a NetCDF dataset with optional extended floating-point (`float16`,
/// `bfloat16`), complex storage (`H5T_COMPLEX` or `{ r, i }` compound), and
/// explicit per-variable byte-order descriptors.
pub fn write_dataset_ext(
    path: impl AsRef<Path>,
    dims: &[(String, u64)],
    vars: &[WriteVarInput],
    ext_dtypes: &BTreeMap<String, ExtendedVarOptions>,
    options: &WriteDatasetOptions,
) -> Result<WriteDatasetReport> {
    let refs: Vec<WriteVarRef<'_>> = vars.iter().map(WriteVarRef::from).collect();
    write_dataset_refs_ext(path, dims, &refs, ext_dtypes, options)
}

/// Zero-copy borrowed-slice counterpart to [`write_dataset_ext`].
pub fn write_dataset_refs_ext<'a>(
    path: impl AsRef<Path>,
    dims: &[(String, u64)],
    vars: &[WriteVarRef<'a>],
    ext_dtypes: &BTreeMap<String, ExtendedVarOptions>,
    options: &WriteDatasetOptions,
) -> Result<WriteDatasetReport> {
    let output_path = path.as_ref();
    options.file_space.validate()?;

    if options.append_dim.is_some() && options.region.is_some() {
        return Err(OpsError::InvalidOption(
            "append_dim and region are mutually exclusive".into(),
        ));
    }
    if matches!(
        options.mode,
        WriteDatasetMode::Overwrite | WriteDatasetMode::Exclusive
    ) && (options.append_dim.is_some() || options.region.is_some())
    {
        return Err(OpsError::InvalidOption(
            "append_dim and region require mode='a'".into(),
        ));
    }

    if options.mode == WriteDatasetMode::Append {
        if !is_nc4_write_format(options.format) {
            return Err(OpsError::InvalidOption(format!(
                "incremental mode='a' requires NetCDF-4 format, got {:?}",
                options.format
            )));
        }
        if let Some(region) = &options.region {
            if !output_path.exists() {
                return Err(OpsError::Io(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!(
                        "cannot update region in missing file '{}'",
                        output_path.display()
                    ),
                )));
            }
            return write_region_update(output_path, vars, region, ext_dtypes, options);
        }
        if let Some(append_dim) = &options.append_dim {
            if output_path.exists() {
                return write_append_dim_update(output_path, vars, append_dim, ext_dtypes, options);
            }
        } else if output_path.exists() {
            return write_add_new_vars(output_path, vars, ext_dtypes, options);
        }
    }

    write_new_streaming_file(output_path, dims, vars, ext_dtypes, options)
}

fn var_has_non_reversible_chunk_filter(filters: &[netcdf_reader::NcFilterMeta]) -> bool {
    filters
        .iter()
        .any(|f| matches!(f.id, FILTER_SZIP | FILTER_NBIT | FILTER_SCALEOFFSET))
}

fn is_box_chunk_aligned(
    origin: &[u64],
    shape: &[u64],
    chunk_shape: &[u64],
    full_shape: &[u64],
) -> bool {
    for d in 0..origin.len() {
        let c = chunk_shape[d];
        let o = origin[d];
        let end = o.saturating_add(shape[d]);
        if o % c != 0 || (end % c != 0 && end != full_shape[d]) {
            return false;
        }
    }
    true
}

struct RegionExpandReq<'a> {
    var_name: &'a str,
    dtype: &'a NcType,
    origin: &'a [u64],
    shape: &'a [u64],
    chunk_shape: &'a [u64],
    full_shape: &'a [u64],
}

fn expand_region_to_chunks(
    file: &NcFile,
    req: RegionExpandReq<'_>,
    data_le: &[u8],
) -> Result<(Vec<u64>, Vec<u64>, Vec<u8>)> {
    let elem_size = req.dtype.size()?;
    let rank = req.origin.len();
    let mut aligned_origin = vec![0u64; rank];
    let mut aligned_shape = vec![0u64; rank];
    for d in 0..rank {
        let c = req.chunk_shape[d];
        let start = (req.origin[d] / c) * c;
        let end = req.origin[d]
            .saturating_add(req.shape[d])
            .div_ceil(c)
            .saturating_mul(c)
            .min(req.full_shape[d]);
        aligned_origin[d] = start;
        aligned_shape[d] = end.saturating_sub(start);
    }
    let sel = slice_for_box(&aligned_origin, &aligned_shape)?;
    let mut merged = read_var_slab_bytes_le(file, req.var_name, req.dtype, &sel)?;
    let local_dst: Vec<u64> = req
        .origin
        .iter()
        .zip(&aligned_origin)
        .map(|(&o, &ao)| o.saturating_sub(ao))
        .collect();
    let src_origin = vec![0u64; rank];
    for_each_box_row(
        req.shape,
        &src_origin,
        &aligned_shape,
        &local_dst,
        req.shape,
        elem_size,
        |s_off, d_off, row_bytes| {
            let s0 = usize::try_from(s_off)
                .map_err(|_| OpsError::InvalidOption("region src offset overflow".into()))?;
            let d0 = usize::try_from(d_off)
                .map_err(|_| OpsError::InvalidOption("region dst offset overflow".into()))?;
            let s1 = s0
                .checked_add(row_bytes)
                .ok_or_else(|| OpsError::InvalidOption("region src end overflow".into()))?;
            let d1 = d0
                .checked_add(row_bytes)
                .ok_or_else(|| OpsError::InvalidOption("region dst end overflow".into()))?;
            let src_row = data_le
                .get(s0..s1)
                .ok_or_else(|| OpsError::InvalidOption("region src row out of bounds".into()))?;
            let dst_row = merged
                .get_mut(d0..d1)
                .ok_or_else(|| OpsError::InvalidOption("region dst row out of bounds".into()))?;
            dst_row.copy_from_slice(src_row);
            Ok(())
        },
    )?;
    Ok((aligned_origin, aligned_shape, merged))
}

fn write_region_update(
    path: &Path,
    vars: &[WriteVarRef<'_>],
    region: &BTreeMap<String, RegionSliceSpec>,
    ext_dtypes: &BTreeMap<String, ExtendedVarOptions>,
    options: &WriteDatasetOptions,
) -> Result<WriteDatasetReport> {
    if region.is_empty() {
        return Err(OpsError::InvalidOption(
            "region mapping must specify at least one dimension".into(),
        ));
    }
    reject_append_packing(vars, "region update")?;
    if has_extended_vars(vars, ext_dtypes)
        && vars.iter().any(|v| {
            ext_dtypes.get(v.name).is_some_and(|e| {
                e.float_kind.is_some()
                    || e.byte_order == ByteOrder::BigEndian
                    || e.complex_storage == ComplexStorageKind::Hdf5Complex
            })
        })
    {
        return write_region_update_h5_ext(path, vars, region, ext_dtypes, options);
    }
    let mut staged: Vec<(String, NcType, Vec<u64>, Vec<u64>, Cow<'_, [u8]>)> =
        Vec::with_capacity(vars.len());
    let need_reader = vars.iter().any(|v| {
        options
            .var_encodings
            .get(v.name)
            .and_then(|e| e.quantize.as_ref())
            .is_some()
    }) || has_custom_filter_or_quantize(vars, options)
        || path.exists();
    let existing_nc = if need_reader {
        Some(NcFile::open(path)?)
    } else {
        None
    };
    for var in vars {
        validate_var_payload(var)?;
        let origin = resolve_region_origin(var, region)?;
        let mut payload: Cow<'_, [u8]> = Cow::Borrowed(var.data_le);
        let mut write_origin = origin;
        let mut write_shape = var.shape.to_vec();
        if let Some(nc) = &existing_nc {
            let meta = nc.variable(var.name)?;
            let full_shape: Vec<u64> = meta.shape();
            if let Some(qcfg) = options
                .var_encodings
                .get(var.name)
                .and_then(|e| e.quantize.as_ref())
            {
                quantize_bytes_slab(
                    var.dtype,
                    payload.to_mut(),
                    qcfg,
                    QuantizeSliceCtx {
                        full_shape: &full_shape,
                        origin: Some(&write_origin),
                        slab_shape: &write_shape,
                        fill_le: var.fill_value_le,
                        attrs: &meta.attributes,
                    },
                )?;
            }
            if let Ok(sm) = nc.variable_storage_meta(var.name) {
                if var_has_non_reversible_chunk_filter(&sm.filters) {
                    if let Some(cs) = sm.chunks.as_deref() {
                        if !is_box_chunk_aligned(&write_origin, &write_shape, cs, &full_shape) {
                            let (ao, ash, merged) = expand_region_to_chunks(
                                nc,
                                RegionExpandReq {
                                    var_name: var.name,
                                    dtype: var.dtype,
                                    origin: &write_origin,
                                    shape: &write_shape,
                                    chunk_shape: cs,
                                    full_shape: &full_shape,
                                },
                                &payload,
                            )?;
                            write_origin = ao;
                            write_shape = ash;
                            payload = Cow::Owned(merged);
                        }
                    }
                }
            }
        }
        staged.push((
            var.name.to_string(),
            var.dtype.clone(),
            write_origin,
            write_shape,
            payload,
        ));
    }
    drop(existing_nc);
    let mut appender = Nc4Appender::open_path(path)?;
    apply_appender_deflate_profiles(&mut appender, vars, options);
    for (name, dtype, origin, shape, payload) in &staged {
        appender.write_region_bytes(name, dtype.clone(), origin, shape, payload)?;
    }
    appender.finish()?;
    Ok(WriteDatasetReport {
        output_path: path.to_path_buf(),
        format: "NETCDF4".to_string(),
        windows_written: staged.len(),
        file_space_page_size: None,
        appended_dim: None,
        appended_count: 0,
    })
}

fn apply_appender_deflate_profiles(
    appender: &mut Nc4Appender<std::fs::File>,
    vars: &[WriteVarRef<'_>],
    options: &WriteDatasetOptions,
) {
    for var in vars {
        if let Some(dp) = options
            .var_encodings
            .get(var.name)
            .and_then(|e| e.deflate_profile)
        {
            let _ = appender.set_variable_deflate_profile(var.name, dp);
        }
    }
}

fn write_region_update_h5_ext(
    path: &Path,
    vars: &[WriteVarRef<'_>],
    region: &BTreeMap<String, RegionSliceSpec>,
    ext_dtypes: &BTreeMap<String, ExtendedVarOptions>,
    options: &WriteDatasetOptions,
) -> Result<WriteDatasetReport> {
    let mut appender = Hdf5Appender::open_path(path)?;
    for var in vars {
        validate_var_payload(var)?;
        let (expected_h5, byte_order) =
            resolve_extended_h5_dtype(var.name, var.dtype, ext_dtypes.get(var.name))?;
        let logical_key = var.name.trim_matches('/');
        let (key, info) = match appender.dataset_info(logical_key) {
            Some(info) if !info_is_hidden_dim_scale(info) => {
                (logical_key.to_string(), info.clone())
            }
            _ => {
                let nc_key = netcdf_reader::nc4::non_coord_h5_path(logical_key);
                let info = appender
                    .dataset_info(&nc_key)
                    .ok_or_else(|| {
                        OpsError::SchemaMismatch(format!("variable '{logical_key}' not found"))
                    })?
                    .clone();
                (nc_key, info)
            }
        };
        let exp = match expected_h5 {
            Some(dt) => dt,
            None => nc_type_to_h5(var.dtype)?,
        };
        if info.datatype != exp {
            return Err(OpsError::SchemaMismatch(format!(
                "variable '{logical_key}' on-disk datatype {:?} does not match expected {exp:?}",
                info.datatype
            )));
        }
        if let Some(dp) = options
            .var_encodings
            .get(var.name)
            .and_then(|e| e.deflate_profile)
        {
            appender.set_dataset_deflate_profile(&key, dp);
        }
        let origin = resolve_region_origin(var, region)?;
        let mut payload: Cow<'_, [u8]> = Cow::Borrowed(var.data_le);
        if byte_order == ByteOrder::BigEndian {
            swap_ext_bytes_in_place(var.dtype, payload.to_mut(), var.name)?;
        }
        appender.write_slab(&key, &origin, var.shape, &payload)?;
    }
    appender.finish()?;
    Ok(WriteDatasetReport {
        output_path: path.to_path_buf(),
        format: "NETCDF4".to_string(),
        windows_written: vars.len(),
        file_space_page_size: None,
        appended_dim: None,
        appended_count: 0,
    })
}

fn write_append_dim_update(
    path: &Path,
    vars: &[WriteVarRef<'_>],
    append_dim: &str,
    ext_dtypes: &BTreeMap<String, ExtendedVarOptions>,
    options: &WriteDatasetOptions,
) -> Result<WriteDatasetReport> {
    let dim_key = append_dim.trim_matches('/');
    reject_append_packing(vars, "append_dim update")?;
    if vars.iter().any(|v| {
        ext_dtypes.get(v.name).is_some_and(|e| {
            e.float_kind.is_some() || e.complex_storage == ComplexStorageKind::Hdf5Complex
        })
    }) {
        return Err(OpsError::Unsupported(
            "append_dim for float16/bfloat16/H5T_COMPLEX requires Nc4Appender; use region updates or add new variables".into(),
        ));
    }
    let need_quant = vars.iter().any(|v| {
        options
            .var_encodings
            .get(v.name)
            .and_then(|e| e.quantize.as_ref())
            .is_some()
    });
    let existing_nc = if need_quant {
        Some(NcFile::open(path)?)
    } else {
        None
    };
    let mut append_count: Option<u64> = None;
    let mut slice_bufs: Vec<(&str, NcType, Cow<'_, [u8]>)> = Vec::new();
    for var in vars {
        validate_var_payload(var)?;
        let Some(axis) = var
            .dim_names
            .iter()
            .position(|d| d.trim_matches('/') == dim_key)
        else {
            continue;
        };
        let count = var.shape[axis];
        if let Some(prev) = append_count {
            if prev != count {
                return Err(OpsError::SchemaMismatch(format!(
                    "variable '{}' append length {count} does not match earlier variable length {prev}",
                    var.name
                )));
            }
        } else {
            append_count = Some(count);
        }
        let mut payload: Cow<'_, [u8]> = Cow::Borrowed(var.data_le);
        if let (Some(nc), Some(qcfg)) = (
            &existing_nc,
            options
                .var_encodings
                .get(var.name)
                .and_then(|e| e.quantize.as_ref()),
        ) {
            let meta = nc.variable(var.name)?;
            let mut full_shape: Vec<u64> = meta.shape();
            let mut origin = vec![0u64; var.shape.len()];
            origin[axis] = full_shape[axis];
            full_shape[axis] = full_shape[axis].saturating_add(count);
            quantize_bytes_slab(
                var.dtype,
                payload.to_mut(),
                qcfg,
                QuantizeSliceCtx {
                    full_shape: &full_shape,
                    origin: Some(&origin),
                    slab_shape: var.shape,
                    fill_le: var.fill_value_le,
                    attrs: &meta.attributes,
                },
            )?;
        }
        slice_bufs.push((var.name, var.dtype.clone(), payload));
    }
    drop(existing_nc);
    let count = append_count.ok_or_else(|| {
        OpsError::SchemaMismatch(format!("no input variable spans append_dim '{dim_key}'"))
    })?;
    let slices: Vec<AppendVarSlice<'_>> = slice_bufs
        .iter()
        .map(|(name, dtype, bytes)| AppendVarSlice::from_le_bytes(name, dtype.clone(), bytes))
        .collect();
    let mut appender = Nc4Appender::open_path(path)?;
    apply_appender_deflate_profiles(&mut appender, vars, options);
    appender.append_along_dim(dim_key, count, &slices)?;
    appender.finish()?;
    Ok(WriteDatasetReport {
        output_path: path.to_path_buf(),
        format: "NETCDF4".to_string(),
        windows_written: slices.len(),
        file_space_page_size: None,
        appended_dim: Some(dim_key.to_string()),
        appended_count: count,
    })
}

fn reject_append_packing(vars: &[WriteVarRef<'_>], context: &str) -> Result<()> {
    for var in vars {
        if var.packing.is_some() {
            return Err(OpsError::Unsupported(format!(
                "CF packing is not supported during {context} for existing variable '{}'; pack values using the existing scale_factor/add_offset before appending",
                var.name
            )));
        }
    }
    Ok(())
}

fn add_cf_quant_container_to_appender(
    appender: &mut Hdf5Appender<std::fs::File>,
    spec: &CfQuantContainer,
) -> Result<()> {
    if appender.dataset_info(&spec.name).is_some() {
        return Ok(());
    }
    let def = StreamingDatasetDef::typed::<i8>(&spec.name, Vec::new())
        .attribute(AttributeBuilder::fixed_string("algorithm", &spec.algorithm))
        .attribute(AttributeBuilder::fixed_string(
            "implementation",
            &spec.implementation,
        ));
    let _ = appender.add_dataset(&def, Some(&[0u8]), &BTreeMap::new())?;
    Ok(())
}

fn write_add_new_vars(
    path: &Path,
    vars: &[WriteVarRef<'_>],
    ext_dtypes: &BTreeMap<String, ExtendedVarOptions>,
    options: &WriteDatasetOptions,
) -> Result<WriteDatasetReport> {
    if has_custom_filter_or_quantize(vars, options) || has_extended_vars(vars, ext_dtypes) {
        return write_add_new_vars_filtered(path, vars, ext_dtypes, options);
    }
    let mut appender = Nc4Appender::open_path(path)?;
    for raw_var in vars {
        validate_var_payload(raw_var)?;
        let (eff_dtype, eff_data, eff_fill, eff_attrs): (
            NcType,
            Cow<'_, [u8]>,
            Option<Vec<u8>>,
            Vec<NcAttribute>,
        ) = if let Some(pack) = raw_var.packing {
            let packed = apply_cf_packing_parts(
                raw_var.name,
                raw_var.dtype,
                raw_var.data_le,
                pack,
                raw_var.attributes,
            )?;
            (
                packed.dtype,
                Cow::Owned(packed.data_le),
                packed.fill_value_le,
                packed.attributes,
            )
        } else {
            (
                raw_var.dtype.clone(),
                Cow::Borrowed(raw_var.data_le),
                raw_var.fill_value_le.map(|f| f.to_vec()),
                raw_var.attributes.to_vec(),
            )
        };
        let has_fill = eff_fill.is_some();
        let mut spec = AppendVariableSpec {
            name: raw_var.name.to_string(),
            dim_names: raw_var.dim_names.to_vec(),
            dtype: eff_dtype,
            chunk_shape: raw_var.chunk_shape.map(|c| c.to_vec()),
            shuffle: raw_var.shuffle,
            deflate_level: raw_var.deflate_level,
            fletcher32: raw_var.fletcher32,
            fill_mode: netcdf_writer::NcFillMode::Fill,
            fill_time: None,
            fill_value_le: eff_fill,
            committed_datatype: None,
            attributes: eff_attrs,
        };
        if has_fill {
            spec.fill_time = Some(netcdf_writer::NcFillTime::IfSet);
        }
        if let Some(dp) = options
            .var_encodings
            .get(raw_var.name)
            .and_then(|e| e.deflate_profile)
        {
            appender.add_variable_raw_le_with_deflate_profile(
                &spec,
                Some(&eff_data),
                &[],
                NcEndianness::Little,
                Some(dp),
            )?;
        } else {
            appender.add_variable_raw_le(&spec, Some(&eff_data))?;
        }
    }
    appender.finish()?;
    Ok(WriteDatasetReport {
        output_path: path.to_path_buf(),
        format: "NETCDF4".to_string(),
        windows_written: vars.len(),
        file_space_page_size: None,
        appended_dim: None,
        appended_count: 0,
    })
}

fn info_is_hidden_dim_scale(info: &hdf5_writer::ExistingDatasetInfo) -> bool {
    let class_attr = info
        .attribute("CLASS")
        .and_then(|a| std::str::from_utf8(&a.raw_data).ok())
        .map(|s| s.trim_end_matches('\0'));
    let name_attr = info
        .attribute("NAME")
        .and_then(|a| std::str::from_utf8(&a.raw_data).ok())
        .map(|s| s.trim_end_matches('\0'));
    is_hidden_dim_scale_attr(class_attr, name_attr)
}

fn write_add_new_vars_filtered(
    path: &Path,
    vars: &[WriteVarRef<'_>],
    ext_dtypes: &BTreeMap<String, ExtendedVarOptions>,
    options: &WriteDatasetOptions,
) -> Result<WriteDatasetReport> {
    let mut appender = Hdf5Appender::open_path(path)?;
    let mut reserved_names: BTreeSet<String> = appender
        .dataset_paths()
        .into_iter()
        .map(|p| p.trim_matches('/').to_string())
        .collect();
    for raw_var in vars {
        reserved_names.insert(raw_var.name.trim_matches('/').to_string());
    }
    for raw_var in vars {
        let mut unlim_flags = Vec::with_capacity(raw_var.dim_names.len());
        let mut target_refs = Vec::with_capacity(raw_var.dim_names.len());
        let mut scale_addrs = BTreeMap::new();
        let mut scale_paths = Vec::with_capacity(raw_var.dim_names.len());
        for dname in raw_var.dim_names {
            let dkey = dname.trim_matches('/');
            let info = appender
                .dataset_info(dkey)
                .ok_or_else(|| OpsError::SchemaMismatch(format!("dimension '{dkey}' not found")))?;
            unlim_flags.push(info.is_unlimited_dim(0));
            target_refs.push(vec![info.path.clone()]);
            scale_addrs.insert(info.path.clone(), info.address);
            scale_paths.push(info.path.clone());
        }
        let has_unlimited = unlim_flags.iter().any(|&u| u);
        let prep = prepare_write_var(
            raw_var,
            options.var_encodings.get(raw_var.name),
            ext_dtypes.get(raw_var.name),
            NcWriteFormat::Nc4,
            &unlim_flags,
            true,
            &mut reserved_names,
        )?;
        if let Some(container) = &prep.cf_container {
            add_cf_quant_container_to_appender(&mut appender, container)?;
        }
        let var_key = prep.name.trim_matches('/');
        let hidden_collision = appender
            .dataset_info(var_key)
            .is_some_and(info_is_hidden_dim_scale);
        let h5_path = if hidden_collision {
            netcdf_reader::nc4::non_coord_h5_path(var_key)
        } else {
            var_key.to_string()
        };
        let var_h5_dt = match &prep.h5_datatype {
            Some(dt) => dt.clone(),
            None => nc_type_to_h5(&prep.dtype)?,
        };
        let mut def = StreamingDatasetDef::new(&h5_path, var_h5_dt, prep.shape.to_vec());
        if let Some(fv) = prep.fill_value_le.as_deref() {
            def = def.fill_value(fv.to_vec()).fill_time(FillTime::IfSet);
        }
        if has_unlimited {
            let max_shape: Vec<u64> = prep
                .dim_names
                .iter()
                .zip(prep.shape)
                .map(|(dn, &sz)| {
                    let is_u = appender
                        .dataset_info(dn.trim_matches('/'))
                        .is_some_and(|i| i.is_unlimited_dim(0));
                    if is_u {
                        UNLIMITED
                    } else {
                        sz
                    }
                })
                .collect();
            def = def.max_shape(max_shape);
        }
        if let Some(cs) = &prep.effective_chunk {
            def = def.chunked(cs.clone());
        }
        for f in &prep.filters {
            def = def.filter(f.clone());
        }
        if let Some(dp) = prep.deflate_profile {
            def = def.deflate_profile(dp);
        }
        def = def.attribute(AttributeBuilder::vlen_object_references(
            "DIMENSION_LIST",
            target_refs,
        ));
        for attr in copy_user_attrs(&prep.attributes) {
            if prep
                .raw_fill_attr
                .as_ref()
                .is_some_and(|r| r.name() == attr.name)
            {
                continue;
            }
            def = def.attribute(nc_attr_to_h5(&attr)?);
        }
        if let Some(raw_fill) = &prep.raw_fill_attr {
            def = def.attribute(raw_fill.clone());
        }
        let var_addr = appender.add_dataset(&def, Some(&prep.data_le), &scale_addrs)?;
        for (dim_idx, scale_path) in scale_paths.iter().enumerate() {
            if h5_path == scale_path.trim_matches('/') {
                continue;
            }
            let dim_idx_u32 = u32::try_from(dim_idx).map_err(|_| {
                OpsError::InvalidOption("dimension index exceeds u32 capacity".into())
            })?;
            appender.append_reference_list_entry(scale_path, var_addr, dim_idx_u32)?;
        }
    }
    appender.finish()?;
    Ok(WriteDatasetReport {
        output_path: path.to_path_buf(),
        format: "NETCDF4".to_string(),
        windows_written: vars.len(),
        file_space_page_size: None,
        appended_dim: None,
        appended_count: 0,
    })
}

fn extract_builtin_filters(filters: &[FilterDescription]) -> (Option<u8>, bool, bool) {
    let has_shuffle = filters.iter().any(|f| f.id == FILTER_SHUFFLE);
    let deflate_lvl = filters
        .iter()
        .find(|f| f.id == FILTER_DEFLATE)
        .and_then(|f| f.client_data.first().copied())
        .map(|l| l as u8);
    let has_fletcher = filters.iter().any(|f| f.id == FILTER_FLETCHER32);
    (deflate_lvl, has_shuffle, has_fletcher)
}

/// Serialize a dataset purely in memory via [`NcFileBuilder::to_vec`] with
/// zero temporary disk writes.
pub fn write_dataset_bytes(
    dims: &[(String, u64)],
    vars: &[WriteVarInput],
    options: &WriteDatasetOptions,
) -> Result<(String, Vec<u8>)> {
    write_dataset_bytes_ext(dims, vars, &BTreeMap::new(), options)
}

/// Serialize a dataset purely in memory with optional extended floating-point
/// (`float16`, `bfloat16`), complex storage, and byte-order descriptors.
pub fn write_dataset_bytes_ext(
    dims: &[(String, u64)],
    vars: &[WriteVarInput],
    ext_dtypes: &BTreeMap<String, ExtendedVarOptions>,
    options: &WriteDatasetOptions,
) -> Result<(String, Vec<u8>)> {
    let refs: Vec<WriteVarRef<'_>> = vars.iter().map(WriteVarRef::from).collect();
    write_dataset_bytes_refs_ext(dims, &refs, ext_dtypes, options)
}

/// Zero-copy borrowed-slice counterpart to [`write_dataset_bytes_ext`].
pub fn write_dataset_bytes_refs_ext<'a>(
    dims: &[(String, u64)],
    vars: &[WriteVarRef<'a>],
    ext_dtypes: &BTreeMap<String, ExtendedVarOptions>,
    options: &WriteDatasetOptions,
) -> Result<(String, Vec<u8>)> {
    options.file_space.validate()?;
    let format = options.format;
    let is_nc4 = is_nc4_write_format(format);
    if is_nc4 && has_extended_vars(vars, ext_dtypes) {
        let (prepared, session) = prepare_write_batch(vars, ext_dtypes, format, options)?;
        let mut cursor = std::io::Cursor::new(Vec::new());
        let (actual_fmt, _) =
            write_nc4_sink_to_writer(&mut cursor, dims, &prepared, format, options, &session)?;
        return Ok((format!("{actual_fmt:?}"), cursor.into_inner()));
    }
    let mut builder = NcFileBuilder::new();
    if let Some(ps) = options.file_space.page_size() {
        builder.set_file_space_page_size(ps)?;
    }
    for attr in &options.global_attrs {
        builder.add_attribute(attr.name.clone(), attr.value.clone())?;
    }
    let mut dim_ids = BTreeMap::new();
    for (dname, dsize) in dims {
        let id = if options.unlimited_dims.contains(dname) {
            builder.add_unlimited_dimension(dname.clone())?
        } else {
            builder.add_dimension(dname.clone(), *dsize)?
        };
        dim_ids.insert(dname.clone(), id);
    }
    let mut reserved_names: BTreeSet<String> = vars
        .iter()
        .map(|v| v.name.trim_matches('/').to_string())
        .collect();
    let mut cf_containers = Vec::new();
    for raw_var in vars {
        let unlim_flags: Vec<bool> = raw_var
            .dim_names
            .iter()
            .map(|d| options.unlimited_dims.contains(d))
            .collect();
        let prep = prepare_write_var(
            raw_var,
            options.var_encodings.get(raw_var.name),
            ext_dtypes.get(raw_var.name),
            format,
            &unlim_flags,
            false,
            &mut reserved_names,
        )?;
        let vdims: Vec<_> = prep
            .dim_names
            .iter()
            .map(|d| {
                dim_ids.get(d).copied().ok_or_else(|| {
                    OpsError::SchemaMismatch(format!(
                        "variable '{}' references unknown dimension '{d}'",
                        prep.name
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let vid = builder_add_var_bytes(
            &mut builder,
            prep.name,
            &prep.dtype,
            &prep.data_le,
            &vdims,
            format,
        )?;
        if let Some(cs) = &prep.effective_chunk {
            builder.set_variable_chunking(vid, cs.clone())?;
        }
        if is_nc4 {
            let has_extra = prep
                .filters
                .iter()
                .any(|f| !matches!(f.id, FILTER_SHUFFLE | FILTER_DEFLATE | FILTER_FLETCHER32));
            if has_extra {
                for f in &prep.filters {
                    builder.add_variable_filter(vid, f.clone())?;
                }
            } else {
                let (deflate_lvl, has_shuffle, has_fletcher) =
                    extract_builtin_filters(&prep.filters);
                if deflate_lvl.is_some() || has_shuffle {
                    builder.set_variable_deflate(vid, deflate_lvl, has_shuffle)?;
                }
                if has_fletcher {
                    builder.set_variable_fletcher32(vid, true)?;
                }
            }
            if let Some(dp) = prep.deflate_profile {
                builder.set_variable_deflate_profile(vid, dp)?;
            }
            if let Some(qcfg) = prep.builder_quantize {
                builder.set_variable_quantize(vid, qcfg)?;
            }
        }
        if let Some(fv) = prep.fill_value_le.as_deref() {
            set_fill_value_from_le!(&mut builder, vid, &prep.dtype, fv);
        }
        for attr in prep.attributes.as_ref() {
            if attr.name != "_FillValue" {
                builder.add_variable_attribute(vid, attr.name.clone(), attr.value.clone())?;
            }
        }
        if let Some(c) = prep.cf_container {
            cf_containers.push(c);
        }
    }
    let mut emitted_containers = BTreeSet::new();
    for c in cf_containers {
        if emitted_containers.insert(c.name.clone()) {
            let cid = builder.add_variable::<i8>(&c.name, &[])?;
            builder.write_variable_native(cid, &[0_i8])?;
            builder.add_variable_attribute(cid, "algorithm", NcAttrValue::Chars(c.algorithm))?;
            builder.add_variable_attribute(
                cid,
                "implementation",
                NcAttrValue::Chars(c.implementation),
            )?;
        }
    }
    let (actual_fmt, bytes) = builder.into_vec(NcWriteOptions { format })?;
    Ok((format!("{actual_fmt:?}"), bytes))
}

fn builder_add_var_bytes(
    builder: &mut NcFileBuilder,
    name: &str,
    dtype: &NcType,
    data_le: &[u8],
    vdims: &[netcdf_writer::DimensionId],
    format: NcWriteFormat,
) -> Result<netcdf_writer::VariableId> {
    let is_nc4 = is_nc4_write_format(format);
    let vid = match dtype {
        NcType::Byte => builder.add_variable::<i8>(name, vdims)?,
        NcType::UByte => builder.add_variable::<u8>(name, vdims)?,
        NcType::Short => builder.add_variable::<i16>(name, vdims)?,
        NcType::UShort => builder.add_variable::<u16>(name, vdims)?,
        NcType::Int => builder.add_variable::<i32>(name, vdims)?,
        NcType::UInt => builder.add_variable::<u32>(name, vdims)?,
        NcType::Int64 => builder.add_variable::<i64>(name, vdims)?,
        NcType::UInt64 => builder.add_variable::<u64>(name, vdims)?,
        NcType::Float => builder.add_variable::<f32>(name, vdims)?,
        NcType::Double => builder.add_variable::<f64>(name, vdims)?,
        NcType::Char => {
            let vid = builder.add_char_variable(name, vdims)?;
            builder.write_char_variable(vid, data_le)?;
            return Ok(vid);
        }
        other => {
            return Err(OpsError::InvalidOption(format!(
                "unsupported variable dtype {other:?} for in-memory write"
            )));
        }
    };
    builder.write_variable_le_bytes(vid, dtype, data_le, is_nc4)?;
    Ok(vid)
}

struct PackedVarParts {
    dtype: NcType,
    data_le: Vec<u8>,
    fill_value_le: Option<Vec<u8>>,
    attributes: Vec<NcAttribute>,
}

fn apply_cf_packing_parts(
    name: &str,
    dtype: &NcType,
    data_le: &[u8],
    pack: &CfPackingInput,
    attributes: &[NcAttribute],
) -> Result<PackedVarParts> {
    let (packed_bytes, cfg) = match dtype {
        NcType::Double => {
            let vals: Vec<f64> = data_le
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                .collect();
            let mut cfg =
                if pack.auto_pack || (pack.scale_factor.is_none() && pack.add_offset.is_none()) {
                    compute_packing_params(&vals, pack.target_dtype.clone(), pack.fill_value)?
                } else {
                    let mut c = CfPackingConfig::new(
                        pack.target_dtype.clone(),
                        pack.scale_factor.unwrap_or(1.0),
                        pack.add_offset.unwrap_or(0.0),
                    );
                    c.fill_value = pack.fill_value;
                    c
                };
            cfg.allow_saturate = pack.allow_saturate;
            (pack_f64_to_le_bytes(&vals, &cfg)?, cfg)
        }
        NcType::Float => {
            let vals: Vec<f32> = data_le
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let mut cfg =
                if pack.auto_pack || (pack.scale_factor.is_none() && pack.add_offset.is_none()) {
                    compute_packing_params_f32(&vals, pack.target_dtype.clone(), pack.fill_value)?
                } else {
                    let mut c = CfPackingConfig::new(
                        pack.target_dtype.clone(),
                        pack.scale_factor.unwrap_or(1.0),
                        pack.add_offset.unwrap_or(0.0),
                    );
                    c.fill_value = pack.fill_value;
                    c
                };
            cfg.allow_saturate = pack.allow_saturate;
            (pack_f32_to_le_bytes(&vals, &cfg)?, cfg)
        }
        other => {
            return Err(OpsError::InvalidOption(format!(
                "CF linear packing expects Float or Double input variable '{name}', got {other:?}"
            )))
        }
    };
    let cf_attrs = cfg.cf_attributes()?;
    let fill_value_le = cf_attrs
        .iter()
        .find(|a| a.name == "_FillValue")
        .and_then(|a| match &a.value {
            netcdf_core::NcAttrValue::Bytes(v) => Some(vec![v[0] as u8]),
            netcdf_core::NcAttrValue::UBytes(v) => Some(vec![v[0]]),
            netcdf_core::NcAttrValue::Shorts(v) => Some(v[0].to_le_bytes().to_vec()),
            netcdf_core::NcAttrValue::UShorts(v) => Some(v[0].to_le_bytes().to_vec()),
            netcdf_core::NcAttrValue::Ints(v) => Some(v[0].to_le_bytes().to_vec()),
            _ => None,
        });
    let mut attrs: Vec<NcAttribute> = attributes
        .iter()
        .filter(|a| {
            !matches!(
                a.name.as_str(),
                "scale_factor" | "add_offset" | "_FillValue"
            )
        })
        .cloned()
        .collect();
    attrs.extend(cf_attrs);
    Ok(PackedVarParts {
        dtype: pack.target_dtype.clone(),
        data_le: packed_bytes,
        fill_value_le,
        attributes: attrs,
    })
}

fn write_chunked_via_planner<F>(
    session: &PlannedSession,
    var: &PreparedWriteVar<'_>,
    chunk_shape: &[u64],
    mut write_slab: F,
) -> Result<usize>
where
    F: FnMut(&[u64], &[u64], &[u8]) -> Result<()>,
{
    let elem_bytes = u64::try_from(var.dtype.size()?.max(1)).unwrap_or(1);
    let row_elems = var.shape[1..]
        .iter()
        .try_fold(1u64, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| OpsError::InvalidOption("row element count overflow".into()))?;
    let row_bytes = usize::try_from(
        row_elems
            .checked_mul(elem_bytes)
            .ok_or_else(|| OpsError::InvalidOption("row byte count overflow".into()))?,
    )
    .map_err(|_| OpsError::InvalidOption("row bytes overflow usize".into()))?;
    let plan = session.plan_wavefront(
        &var.shape,
        elem_bytes,
        Some(chunk_shape),
        Some(chunk_shape),
        1,
        Some(0),
        None,
        None,
    )?;
    let mut cur_step = plan
        .window_shape
        .first()
        .copied()
        .unwrap_or(var.shape[0])
        .clamp(1, var.shape[0]);
    let align0 = chunk_shape
        .first()
        .copied()
        .unwrap_or(1)
        .clamp(1, var.shape[0]);
    let governor = session.governor_for(&plan, vec![align0], vec![var.shape[0]], true)?;
    let mut pos = 0u64;
    let mut windows_written = 0usize;
    while pos < var.shape[0] {
        let step = cur_step.min(var.shape[0] - pos).max(1);
        let mut sub_origin = vec![0u64; var.shape.len()];
        sub_origin[0] = pos;
        let mut sub_shape = var.shape.to_vec();
        sub_shape[0] = step;
        let start_b = usize::try_from(pos)
            .map_err(|_| OpsError::InvalidOption("window start overflow".into()))?
            .checked_mul(row_bytes)
            .ok_or_else(|| OpsError::InvalidOption("window byte start overflow".into()))?;
        let len_b = usize::try_from(step)
            .map_err(|_| OpsError::InvalidOption("window len overflow".into()))?
            .checked_mul(row_bytes)
            .ok_or_else(|| OpsError::InvalidOption("window byte len overflow".into()))?;
        let end_b = start_b
            .checked_add(len_b)
            .ok_or_else(|| OpsError::InvalidOption("window byte end overflow".into()))?;
        let slice_bytes = var.data_le.get(start_b..end_b).ok_or_else(|| {
            OpsError::SchemaMismatch(format!(
                "variable '{}' window [{start_b}..{end_b}) exceeds data length {}",
                var.name,
                var.data_le.len()
            ))
        })?;
        write_slab(&sub_origin, &sub_shape, slice_bytes)?;
        pos = pos.saturating_add(step);
        windows_written += 1;
        if pos < var.shape[0] {
            let est_ws = u128::try_from(len_b).unwrap_or(u128::MAX);
            if let Ok(adj) = session.step_governor_live(&governor, &[step], est_ws) {
                if let Some(&next) = adj.next_batch.first() {
                    cur_step = next.clamp(1, var.shape[0]);
                }
            }
        }
    }
    Ok(windows_written)
}

fn write_new_streaming_file(
    path: &Path,
    dims: &[(String, u64)],
    raw_vars: &[WriteVarRef<'_>],
    ext_dtypes: &BTreeMap<String, ExtendedVarOptions>,
    options: &WriteDatasetOptions,
) -> Result<WriteDatasetReport> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let format = options.format;
    let is_nc4 = is_nc4_write_format(format);
    let use_custom_nc4_sink = is_nc4
        && (has_custom_filter_or_quantize(raw_vars, options)
            || has_extended_vars(raw_vars, ext_dtypes));
    let (prepared, session) = prepare_write_batch(raw_vars, ext_dtypes, format, options)?;
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let stem = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    let exclusive = options.mode == WriteDatasetMode::Exclusive;
    let target_path = if options.atomic {
        unique_temp_path(parent, stem, ".tmp")
    } else {
        path.to_path_buf()
    };

    struct CleanupGuard<'a> {
        path: &'a Path,
        active: bool,
        committed: bool,
    }
    impl Drop for CleanupGuard<'_> {
        fn drop(&mut self) {
            if self.active && !self.committed {
                let _ = std::fs::remove_file(self.path);
            }
        }
    }
    let mut guard = CleanupGuard {
        path: &target_path,
        active: options.atomic,
        committed: false,
    };

    let open_exclusive_direct = exclusive && !options.atomic;
    let (actual_fmt, windows_written) = if use_custom_nc4_sink {
        write_nc4_sink_file(
            &target_path,
            dims,
            &prepared,
            format,
            options,
            &session,
            open_exclusive_direct,
        )?
    } else {
        write_classic_or_default_nc4(
            &target_path,
            dims,
            &prepared,
            format,
            options,
            &session,
            open_exclusive_direct,
        )?
    };
    if options.atomic {
        if exclusive {
            netcdf_writer::publish_exclusive_temp_file(&target_path, path)?;
        } else {
            netcdf_writer::replace_file_with_retry(
                &target_path,
                path,
                netcdf_writer::AtomicReplacePolicy::default(),
            )?;
        }
    }
    guard.committed = true;
    Ok(WriteDatasetReport {
        output_path: path.to_path_buf(),
        format: format!("{actual_fmt:?}"),
        windows_written,
        file_space_page_size: options.file_space.page_size(),
        appended_dim: None,
        appended_count: 0,
    })
}

fn write_nc4_sink_file(
    target_path: &Path,
    dims: &[(String, u64)],
    prepared: &[PreparedWriteVar],
    format: NcWriteFormat,
    options: &WriteDatasetOptions,
    session: &PlannedSession,
    exclusive: bool,
) -> Result<(NcFormat, usize)> {
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true);
    if exclusive {
        opts.create_new(true);
    } else {
        opts.create(true).truncate(true);
    }
    let file = opts.open(target_path)?;
    struct ExclusiveCleanup<'a> {
        path: &'a Path,
        active: bool,
        committed: bool,
    }
    impl Drop for ExclusiveCleanup<'_> {
        fn drop(&mut self) {
            if self.active && !self.committed {
                let _ = std::fs::remove_file(self.path);
            }
        }
    }
    let mut cleanup = ExclusiveCleanup {
        path: target_path,
        active: exclusive,
        committed: false,
    };
    let mut writer = std::io::BufWriter::new(file);
    let (actual_fmt, windows) =
        write_nc4_sink_to_writer(&mut writer, dims, prepared, format, options, session)?;
    std::io::Write::flush(&mut writer)?;
    let inner = writer
        .into_inner()
        .map_err(|e| OpsError::Io(e.into_error()))?;
    inner.sync_all()?;
    cleanup.committed = true;
    Ok((actual_fmt, windows))
}

fn write_nc4_sink_to_writer(
    writer: &mut dyn crate::nc4_sink::WriteSeek,
    dims: &[(String, u64)],
    prepared: &[PreparedWriteVar],
    format: NcWriteFormat,
    options: &WriteDatasetOptions,
    session: &PlannedSession,
) -> Result<(NcFormat, usize)> {
    let nc_fmt = match format {
        NcWriteFormat::Nc4Classic => NcFormat::Nc4Classic,
        _ => NcFormat::Nc4,
    };
    let mut sb = Nc4SinkBuilder::new(nc_fmt).with_file_space(options.file_space);
    sb.root_attrs = options.global_attrs.clone();
    let mut dim_ids = BTreeMap::new();
    for (dname, dsize) in dims {
        let is_unlim = options.unlimited_dims.contains(dname)
            || options
                .append_dim
                .as_deref()
                .is_some_and(|a| a.trim_matches('/') == dname.trim_matches('/'));
        let id = sb.add_dim(dname, *dsize, is_unlim);
        dim_ids.insert(dname.clone(), id);
    }
    let mut container_indices = Vec::new();
    let mut emitted_containers = BTreeSet::new();
    for p in prepared {
        let vdims: Vec<usize> = p
            .dim_names
            .iter()
            .map(|d| {
                dim_ids.get(d).copied().ok_or_else(|| {
                    OpsError::SchemaMismatch(format!(
                        "variable '{}' references unknown dimension '{d}'",
                        p.name
                    ))
                })
            })
            .collect::<Result<_>>()?;
        let fill_time = p.fill_value_le.as_ref().map(|_| FillTime::IfSet);
        let datatype = match &p.h5_datatype {
            Some(dt) => dt.clone(),
            None => nc_type_to_h5(&p.dtype)?,
        };
        let vidx = sb.add_var(SinkVar {
            path: p.name.to_string(),
            datatype,
            dims: vdims,
            shape: p.shape.to_vec(),
            chunk_shape: p.effective_chunk.clone(),
            filters: p.filters.clone(),
            fill_value: p.fill_value_le.as_deref().map(|f| f.to_vec()),
            fill_time,
            attributes: p.attributes.as_ref().to_vec(),
        });
        if let Some(dp) = p.deflate_profile {
            sb.set_var_deflate_profile(vidx, dp);
        }
        if let Some(raw_fill) = &p.raw_fill_attr {
            sb.add_var_raw_attr(vidx, raw_fill.clone());
        }
        if let Some(c) = &p.cf_container {
            if emitted_containers.insert(c.name.clone()) {
                let cidx = sb.add_var(SinkVar {
                    path: c.name.clone(),
                    datatype: nc_type_to_h5(&NcType::Byte)?,
                    dims: Vec::new(),
                    shape: Vec::new(),
                    chunk_shape: None,
                    filters: Vec::new(),
                    fill_value: None,
                    fill_time: None,
                    attributes: vec![
                        NcAttribute {
                            name: "algorithm".into(),
                            value: NcAttrValue::Chars(c.algorithm.clone()),
                        },
                        NcAttribute {
                            name: "implementation".into(),
                            value: NcAttrValue::Chars(c.implementation.clone()),
                        },
                    ],
                });
                container_indices.push(cidx);
            }
        }
    }
    let mut sink = sb.create_dyn(writer)?;
    let mut windows_written = 0usize;
    for (vidx, p) in prepared.iter().enumerate() {
        if p.data_le.is_empty() || p.shape.first() == Some(&0) {
            continue;
        }
        if let Some(cs) = &p.effective_chunk {
            windows_written += write_chunked_via_planner(session, p, cs, |orig, sh, slice| {
                sink.write_slab(vidx, orig, sh, slice)
            })?;
        } else {
            sink.write_contiguous_at(vidx, 0, &p.data_le)?;
            windows_written += 1;
        }
    }
    for cidx in container_indices {
        sink.write_contiguous_at(cidx, 0, &[0u8])?;
    }
    let _ = sink.finish()?;
    Ok((nc_fmt, windows_written))
}

#[cfg(test)]
mod extended_dtype_tests {
    use super::*;
    use hdf5_reader::Hdf5File;
    use netcdf_core::{nc_complex128_type, nc_complex64_type};
    use std::time::{SystemTime, UNIX_EPOCH};

    fn tmp_nc_path(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "netcdf_ops_ext_{label}_{}_{nanos}.nc",
            std::process::id()
        ))
    }

    #[test]
    fn write_dataset_ext_round_trips_f16_bf16_and_complex_bytes_and_file() {
        let dims = vec![("y".to_string(), 2u64), ("x".to_string(), 4u64)];
        let f16_bits: [u16; 8] = [
            0x0000, 0x8000, 0x0001, 0x83ff, 0x3c00, 0x7c00, 0xfc00, 0x7e5a,
        ];
        let bf16_bits: [u16; 8] = [
            0x0000, 0x8000, 0x0001, 0x807f, 0x3f80, 0x7f80, 0xff80, 0x7fc9,
        ];
        let c64_data: Vec<u8> = [
            (0.0f32, -0.0f32),
            (f32::from_bits(1), f32::INFINITY),
            (f32::NEG_INFINITY, f32::from_bits(0x7fc0_1234)),
            (1.5, -2.5),
            (2.0, 3.0),
            (-4.0, 5.0),
            (0.25, -0.5),
            (10.0, -20.0),
        ]
        .into_iter()
        .flat_map(|(r, i)| [r.to_le_bytes(), i.to_le_bytes()].concat())
        .collect();
        let c128_data: Vec<u8> = [
            (-0.0f64, 0.0f64),
            (f64::from_bits(1), f64::INFINITY),
            (f64::NEG_INFINITY, f64::from_bits(0x7ff8_0000_0000_abcd)),
            (1.25, -2.75),
            (3.0, 4.0),
            (-5.0, 6.0),
            (0.125, -0.25),
            (7.0, -8.0),
        ]
        .into_iter()
        .flat_map(|(r, i)| [r.to_le_bytes(), i.to_le_bytes()].concat())
        .collect();

        let vars = vec![
            WriteVarInput {
                name: "f16".into(),
                dim_names: vec!["y".into(), "x".into()],
                dtype: NcType::UShort,
                shape: vec![2, 4],
                data_le: f16_bits.iter().flat_map(|b| b.to_le_bytes()).collect(),
                chunk_shape: Some(vec![1, 4]),
                deflate_level: Some(2),
                shuffle: true,
                fletcher32: true,
                fill_value_le: Some(0x7e11u16.to_le_bytes().to_vec()),
                attributes: Vec::new(),
                packing: None,
            },
            WriteVarInput {
                name: "bf16".into(),
                dim_names: vec!["y".into(), "x".into()],
                dtype: NcType::UShort,
                shape: vec![2, 4],
                data_le: bf16_bits.iter().flat_map(|b| b.to_le_bytes()).collect(),
                chunk_shape: Some(vec![1, 4]),
                deflate_level: Some(2),
                shuffle: true,
                fletcher32: false,
                fill_value_le: Some(0x7fc7u16.to_le_bytes().to_vec()),
                attributes: Vec::new(),
                packing: None,
            },
            WriteVarInput {
                name: "c64".into(),
                dim_names: vec!["y".into(), "x".into()],
                dtype: nc_complex64_type(),
                shape: vec![2, 4],
                data_le: c64_data.clone(),
                chunk_shape: Some(vec![1, 4]),
                deflate_level: Some(2),
                shuffle: true,
                fletcher32: false,
                fill_value_le: Some([9.5f32.to_le_bytes(), (-9.5f32).to_le_bytes()].concat()),
                attributes: Vec::new(),
                packing: None,
            },
            WriteVarInput {
                name: "c128_h5".into(),
                dim_names: vec!["y".into(), "x".into()],
                dtype: nc_complex128_type(),
                shape: vec![2, 4],
                data_le: c128_data.clone(),
                chunk_shape: None,
                deflate_level: None,
                shuffle: false,
                fletcher32: false,
                fill_value_le: Some([1.0f64.to_le_bytes(), (-1.0f64).to_le_bytes()].concat()),
                attributes: Vec::new(),
                packing: None,
            },
        ];
        let mut ext = BTreeMap::new();
        ext.insert(
            "f16".into(),
            ExtendedVarOptions {
                float_kind: Some(ExtendedFloatKind::Float16),
                complex_storage: ComplexStorageKind::Compound,
                byte_order: ByteOrder::BigEndian,
            },
        );
        ext.insert(
            "bf16".into(),
            ExtendedVarOptions {
                float_kind: Some(ExtendedFloatKind::BFloat16),
                complex_storage: ComplexStorageKind::Compound,
                byte_order: ByteOrder::LittleEndian,
            },
        );
        ext.insert(
            "c128_h5".into(),
            ExtendedVarOptions {
                float_kind: None,
                complex_storage: ComplexStorageKind::Hdf5Complex,
                byte_order: ByteOrder::BigEndian,
            },
        );

        let opts = WriteDatasetOptions::default();
        let (_fmt, bytes) = write_dataset_bytes_ext(&dims, &vars, &ext, &opts).unwrap();
        let h5 = Hdf5File::from_bytes(&bytes).unwrap();
        let f16_ds = h5.dataset("/f16").unwrap();
        assert_eq!(f16_ds.dtype(), &ieee_float16_datatype(ByteOrder::BigEndian));
        let f16_raw: Vec<u16> = f16_ds
            .read_raw_bytes()
            .unwrap()
            .chunks_exact(2)
            .map(|c| u16::from_be_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(f16_raw, f16_bits);

        let bf16_ds = h5.dataset("/bf16").unwrap();
        assert_eq!(bf16_ds.dtype(), &bfloat16_datatype(ByteOrder::LittleEndian));
        let bf16_raw: Vec<u16> = bf16_ds
            .read_raw_bytes()
            .unwrap()
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(bf16_raw, bf16_bits);

        assert_eq!(
            h5.dataset("/c64").unwrap().read_native_bytes().unwrap(),
            c64_data
        );
        let c128_ds = h5.dataset("/c128_h5").unwrap();
        assert_eq!(
            c128_ds.dtype(),
            &Datatype::Complex {
                component_size: 8,
                byte_order: ByteOrder::BigEndian
            }
        );
        assert_eq!(c128_ds.read_native_bytes().unwrap(), c128_data);

        // File write + region update on big-endian f16.
        let path = tmp_nc_path("be_region");
        let _ = write_dataset_ext(&path, &dims, &vars, &ext, &opts).unwrap();
        let mut region = BTreeMap::new();
        region.insert("y".into(), RegionSliceSpec { start: 1, stop: 2 });
        let patch = vec![WriteVarInput {
            name: "f16".into(),
            dim_names: vec!["y".into(), "x".into()],
            dtype: NcType::UShort,
            shape: vec![1, 4],
            data_le: [0x3e00u16, 0xbe00, 0x0002, 0x7c00]
                .iter()
                .flat_map(|b| b.to_le_bytes())
                .collect(),
            chunk_shape: None,
            deflate_level: None,
            shuffle: false,
            fletcher32: false,
            fill_value_le: None,
            attributes: Vec::new(),
            packing: None,
        }];
        let mut app_opts = WriteDatasetOptions::default();
        app_opts.mode = WriteDatasetMode::Append;
        app_opts.region = Some(region);
        let _ = write_dataset_ext(&path, &dims, &patch, &ext, &app_opts).unwrap();
        let h5_file = Hdf5File::open(&path).unwrap();
        let patched: Vec<u16> = h5_file
            .dataset("/f16")
            .unwrap()
            .read_raw_bytes()
            .unwrap()
            .chunks_exact(2)
            .map(|c| u16::from_be_bytes([c[0], c[1]]))
            .collect();
        let _ = std::fs::remove_file(&path);
        assert_eq!(&patched[4..], &[0x3e00, 0xbe00, 0x0002, 0x7c00]);

        // Lossy codec must be rejected on extended float16.
        let mut bad_opts = WriteDatasetOptions::default();
        bad_opts.var_encodings.insert(
            "f16".into(),
            VarEncodingOptions {
                compression: Some("zfp".into()),
                ..Default::default()
            },
        );
        let bad_path = tmp_nc_path("bad_zfp");
        assert!(write_dataset_ext(&bad_path, &dims, &vars[..1], &ext, &bad_opts).is_err());
        let _ = std::fs::remove_file(&bad_path);
    }

    #[test]
    fn big_endian_swap_handles_array_opaque_rejects_generic_compound_vlen_and_classic() {
        let dims = vec![("n".to_string(), 2u64)];
        let f_vals: [f32; 8] = [1.0, -2.5, 3.25, 0.5, -0.0, f32::INFINITY, 7.0, 8.0];
        let opaque_bytes: Vec<u8> = vec![
            0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff,
        ];
        let arr_dtype = NcType::Array {
            base: Box::new(NcType::Float),
            dims: vec![4],
        };
        let opq_dtype = NcType::Opaque {
            size: 6,
            tag: "raw".into(),
        };
        let vars = vec![
            WriteVarInput {
                name: "arr_be".into(),
                dim_names: vec!["n".into()],
                dtype: arr_dtype.clone(),
                shape: vec![2],
                data_le: f_vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
                chunk_shape: None,
                deflate_level: None,
                shuffle: false,
                fletcher32: false,
                fill_value_le: None,
                attributes: Vec::new(),
                packing: None,
            },
            WriteVarInput {
                name: "opq_be".into(),
                dim_names: vec!["n".into()],
                dtype: opq_dtype.clone(),
                shape: vec![2],
                data_le: opaque_bytes.clone(),
                chunk_shape: None,
                deflate_level: None,
                shuffle: false,
                fletcher32: false,
                fill_value_le: None,
                attributes: Vec::new(),
                packing: None,
            },
        ];
        let be_opt = ExtendedVarOptions {
            float_kind: None,
            complex_storage: ComplexStorageKind::Compound,
            byte_order: ByteOrder::BigEndian,
        };
        let mut ext = BTreeMap::new();
        ext.insert("arr_be".into(), be_opt);
        ext.insert("opq_be".into(), be_opt);
        let opts = WriteDatasetOptions::default();
        let (_fmt, bytes) = write_dataset_bytes_ext(&dims, &vars, &ext, &opts).unwrap();
        let h5 = Hdf5File::from_bytes(&bytes).unwrap();
        let arr_raw = h5.dataset("/arr_be").unwrap().read_raw_bytes().unwrap();
        let arr_back: Vec<u32> = arr_raw
            .chunks_exact(4)
            .map(|c| u32::from_be_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let arr_expected: Vec<u32> = f_vals.iter().map(|v| v.to_bits()).collect();
        assert_eq!(arr_back, arr_expected);
        let opq_raw = h5.dataset("/opq_be").unwrap().read_raw_bytes().unwrap();
        assert_eq!(opq_raw, opaque_bytes);

        // Generic Compound and VLen are rejected under BigEndian in both write and region update.
        let generic_cmpd = NcType::Compound {
            size: 6,
            fields: vec![
                netcdf_core::NcCompoundField {
                    name: "a".into(),
                    offset: 0,
                    dtype: NcType::Short,
                },
                netcdf_core::NcCompoundField {
                    name: "b".into(),
                    offset: 2,
                    dtype: NcType::Float,
                },
            ],
        };
        let cmpd_var = WriteVarInput {
            name: "cmpd".into(),
            dim_names: vec!["n".into()],
            dtype: generic_cmpd,
            shape: vec![2],
            data_le: vec![0u8; 12],
            chunk_shape: None,
            deflate_level: None,
            shuffle: false,
            fletcher32: false,
            fill_value_le: None,
            attributes: Vec::new(),
            packing: None,
        };
        let vlen_var = WriteVarInput {
            name: "vlen".into(),
            dim_names: vec!["n".into()],
            dtype: NcType::VLen {
                base: Box::new(NcType::Int),
            },
            shape: vec![2],
            data_le: vec![0u8; 32],
            chunk_shape: None,
            deflate_level: None,
            shuffle: false,
            fletcher32: false,
            fill_value_le: None,
            attributes: Vec::new(),
            packing: None,
        };
        let mut bad_ext = BTreeMap::new();
        bad_ext.insert("cmpd".into(), be_opt);
        bad_ext.insert("vlen".into(), be_opt);
        let mut region = BTreeMap::new();
        region.insert("n".into(), RegionSliceSpec { start: 0, stop: 1 });
        let cmpd_path = tmp_nc_path("be_cmpd_region");
        let _ = write_dataset_ext(
            &cmpd_path,
            &dims,
            &[cmpd_var.clone()],
            &BTreeMap::new(),
            &opts,
        )
        .unwrap();
        assert!(matches!(
            write_dataset_bytes_ext(&dims, &[cmpd_var.clone()], &bad_ext, &opts),
            Err(OpsError::Unsupported(_))
        ));
        assert!(matches!(
            resolve_extended_h5_dtype("vlen", &vlen_var.dtype, Some(&be_opt)),
            Err(OpsError::Unsupported(_))
        ));
        assert!(write_dataset_bytes_ext(&dims, &[vlen_var], &bad_ext, &opts).is_err());
        let mut app_opts = WriteDatasetOptions::default();
        app_opts.mode = WriteDatasetMode::Append;
        app_opts.region = Some(region);
        let mut cmpd_patch = cmpd_var;
        cmpd_patch.shape = vec![1];
        cmpd_patch.data_le = vec![0u8; 6];
        assert!(matches!(
            write_dataset_ext(&cmpd_path, &dims, &[cmpd_patch], &bad_ext, &app_opts),
            Err(OpsError::Unsupported(_))
        ));
        let _ = std::fs::remove_file(&cmpd_path);

        // Classic / CDF5 reject BigEndian byte_order and Hdf5Complex in both bytes & file APIs.
        let scalar_f4 = WriteVarInput {
            name: "f4".into(),
            dim_names: vec!["n".into()],
            dtype: NcType::Float,
            shape: vec![2],
            data_le: [1.5f32, -2.5f32]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
            chunk_shape: None,
            deflate_level: None,
            shuffle: false,
            fletcher32: false,
            fill_value_le: Some(9.0f32.to_le_bytes().to_vec()),
            attributes: Vec::new(),
            packing: None,
        };
        let mut f4_ext = BTreeMap::new();
        f4_ext.insert("f4".into(), be_opt);
        let mut h5c_ext = BTreeMap::new();
        h5c_ext.insert(
            "f4".into(),
            ExtendedVarOptions {
                float_kind: None,
                complex_storage: ComplexStorageKind::Hdf5Complex,
                byte_order: ByteOrder::LittleEndian,
            },
        );
        for fmt in [NcWriteFormat::Classic, NcWriteFormat::Cdf5] {
            let mut fmt_opts = WriteDatasetOptions::default();
            fmt_opts.format = fmt;
            for ext_case in [&f4_ext, &h5c_ext] {
                assert!(matches!(
                    write_dataset_bytes_ext(&dims, &[scalar_f4.clone()], ext_case, &fmt_opts),
                    Err(OpsError::IncompatibleFormat { .. })
                ));
                let f_path = tmp_nc_path(&format!("reject_{fmt:?}"));
                assert!(matches!(
                    write_dataset_ext(&f_path, &dims, &[scalar_f4.clone()], ext_case, &fmt_opts),
                    Err(OpsError::IncompatibleFormat { .. })
                ));
                let _ = std::fs::remove_file(&f_path);
            }
        }

        // BigEndian f4 & i4 region update round-trips, and missing byte_order in h5 ext fails SchemaMismatch.
        let be_path = tmp_nc_path("be_f4_i4_region");
        let f4_init = [1.25f32, 2.5, 3.75, 4.0];
        let i4_init = [10i32, -20, 30, -40];
        let rdims = vec![("y".to_string(), 2u64), ("x".to_string(), 2u64)];
        let rvars = vec![
            WriteVarInput {
                name: "f4_be".into(),
                dim_names: vec!["y".into(), "x".into()],
                dtype: NcType::Float,
                shape: vec![2, 2],
                data_le: f4_init.iter().flat_map(|v| v.to_le_bytes()).collect(),
                chunk_shape: Some(vec![1, 2]),
                deflate_level: None,
                shuffle: false,
                fletcher32: false,
                fill_value_le: None,
                attributes: Vec::new(),
                packing: None,
            },
            WriteVarInput {
                name: "i4_be".into(),
                dim_names: vec!["y".into(), "x".into()],
                dtype: NcType::Int,
                shape: vec![2, 2],
                data_le: i4_init.iter().flat_map(|v| v.to_le_bytes()).collect(),
                chunk_shape: Some(vec![1, 2]),
                deflate_level: None,
                shuffle: false,
                fletcher32: false,
                fill_value_le: None,
                attributes: Vec::new(),
                packing: None,
            },
        ];
        let mut rext = BTreeMap::new();
        rext.insert("f4_be".into(), be_opt);
        rext.insert("i4_be".into(), be_opt);
        let _ = write_dataset_ext(&be_path, &rdims, &rvars, &rext, &opts).unwrap();

        let mut y_reg = BTreeMap::new();
        y_reg.insert("y".into(), RegionSliceSpec { start: 1, stop: 2 });
        let f4_patch = WriteVarInput {
            name: "f4_be".into(),
            dim_names: vec!["y".into(), "x".into()],
            dtype: NcType::Float,
            shape: vec![1, 2],
            data_le: [9.5f32, -11.25]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
            chunk_shape: None,
            deflate_level: None,
            shuffle: false,
            fletcher32: false,
            fill_value_le: None,
            attributes: Vec::new(),
            packing: None,
        };
        let i4_patch = WriteVarInput {
            name: "i4_be".into(),
            dim_names: vec!["y".into(), "x".into()],
            dtype: NcType::Int,
            shape: vec![1, 2],
            data_le: [99i32, -777].iter().flat_map(|v| v.to_le_bytes()).collect(),
            chunk_shape: None,
            deflate_level: None,
            shuffle: false,
            fletcher32: false,
            fill_value_le: None,
            attributes: Vec::new(),
            packing: None,
        };
        let mut r_app = WriteDatasetOptions::default();
        r_app.mode = WriteDatasetMode::Append;
        r_app.region = Some(y_reg.clone());
        let _ = write_dataset_ext(
            &be_path,
            &rdims,
            &[f4_patch.clone(), i4_patch],
            &rext,
            &r_app,
        )
        .unwrap();
        let reopened = Hdf5File::open(&be_path).unwrap();
        let f4_back: Vec<f32> = reopened
            .dataset("/f4_be")
            .unwrap()
            .read_raw_bytes()
            .unwrap()
            .chunks_exact(4)
            .map(|c| f32::from_be_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let i4_back: Vec<i32> = reopened
            .dataset("/i4_be")
            .unwrap()
            .read_raw_bytes()
            .unwrap()
            .chunks_exact(4)
            .map(|c| i32::from_be_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(f4_back, [1.25, 2.5, 9.5, -11.25]);
        assert_eq!(i4_back, [10, -20, 99, -777]);
        drop(reopened);

        // Omitting byte_order in write_region_update_h5_ext must fail SchemaMismatch.
        assert!(matches!(
            write_region_update_h5_ext(
                &be_path,
                &[WriteVarRef::from(&f4_patch)],
                &y_reg,
                &BTreeMap::new(),
                &WriteDatasetOptions::default(),
            ),
            Err(OpsError::SchemaMismatch(_))
        ));
        // Inverted region slice consistently returns InvalidOption.
        let mut bad_reg = BTreeMap::new();
        bad_reg.insert("y".into(), RegionSliceSpec { start: 2, stop: 1 });
        assert!(matches!(
            resolve_region_origin(&WriteVarRef::from(&f4_patch), &bad_reg),
            Err(OpsError::InvalidOption(_))
        ));
        let _ = std::fs::remove_file(&be_path);
    }
}

fn write_classic_or_default_nc4(
    target_path: &Path,
    dims: &[(String, u64)],
    prepared: &[PreparedWriteVar],
    format: NcWriteFormat,
    options: &WriteDatasetOptions,
    session: &PlannedSession,
    exclusive: bool,
) -> Result<(NcFormat, usize)> {
    let mut schema = StreamingNcSchema::new();
    if let Some(ps) = options.file_space.page_size() {
        schema.set_file_space_page_size(ps)?;
    }
    for attr in &options.global_attrs {
        schema.add_attribute(attr.name.clone(), attr.value.clone())?;
    }
    let mut dim_ids = BTreeMap::new();
    for (dname, dsize) in dims {
        let is_unlim = options.unlimited_dims.contains(dname)
            || options
                .append_dim
                .as_deref()
                .is_some_and(|a| a.trim_matches('/') == dname.trim_matches('/'));
        let id = if is_unlim {
            schema.add_unlimited_dimension(dname.clone())?
        } else {
            schema.add_dimension(dname.clone(), *dsize)?
        };
        dim_ids.insert(dname.clone(), id);
    }
    let mut var_ids = Vec::with_capacity(prepared.len());
    for p in prepared {
        let vdims: Vec<_> = p
            .dim_names
            .iter()
            .map(|d| {
                dim_ids.get(d).copied().ok_or_else(|| {
                    OpsError::SchemaMismatch(format!(
                        "variable '{}' references unknown dimension '{d}'",
                        p.name
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let vid = schema_add_variable(&mut schema, p.name, &p.dtype, &vdims)?;
        if let Some(cs) = p.chunk_shape {
            schema.set_variable_chunking(vid, cs.to_vec())?;
        } else if is_nc4_write_format(format) && !p.filters.is_empty() {
            if let Some(cs) = &p.effective_chunk {
                schema.set_variable_chunking(vid, cs.clone())?;
            }
        }
        let (deflate_lvl, has_shuffle, has_fletcher) = extract_builtin_filters(&p.filters);
        if deflate_lvl.is_some() || has_shuffle {
            schema.set_variable_deflate(vid, deflate_lvl, has_shuffle)?;
        }
        if has_fletcher {
            schema.set_variable_fletcher32(vid, true)?;
        }
        if let Some(dp) = p.deflate_profile {
            schema.set_variable_deflate_profile(vid, dp)?;
        }
        if let Some(fv) = p.fill_value_le.as_deref() {
            set_fill_value_from_le!(&mut schema, vid, &p.dtype, fv);
        }
        for attr in p.attributes.as_ref() {
            if attr.name != "_FillValue" {
                schema.add_variable_attribute(vid, attr.name.clone(), attr.value.clone())?;
            }
        }
        var_ids.push(vid);
    }
    let mut effective_format = format;
    if effective_format == NcWriteFormat::AutoClassic
        && (dims.iter().any(|(_, dsize)| *dsize > u64::from(u32::MAX))
            || prepared
                .iter()
                .any(|p| p.shape.first().copied().unwrap_or(0) > u64::from(u32::MAX)))
    {
        effective_format = NcWriteFormat::Cdf5;
    }
    let write_opts = NcWriteOptions {
        format: effective_format,
    };
    let mut writer = if exclusive {
        StreamingNetcdfWriter::create_path_exclusive(target_path, schema, write_opts)?
    } else {
        StreamingNetcdfWriter::create_path(target_path, schema, write_opts)?
    };
    struct ExclusiveCleanup<'a> {
        path: &'a Path,
        active: bool,
        committed: bool,
    }
    impl Drop for ExclusiveCleanup<'_> {
        fn drop(&mut self) {
            if self.active && !self.committed {
                let _ = std::fs::remove_file(self.path);
            }
        }
    }
    let mut cleanup = ExclusiveCleanup {
        path: target_path,
        active: exclusive,
        committed: false,
    };
    let mut windows_written = 0usize;
    for (p, &vid) in prepared.iter().zip(&var_ids) {
        if p.data_le.is_empty() {
            continue;
        }
        if p.shape.is_empty() {
            classic_write_scalar_bytes(&mut writer, vid, &p.dtype, &p.data_le)?;
            windows_written += 1;
            continue;
        }
        if p.shape[0] == 0 {
            continue;
        }
        if is_nc4_write_format(format) {
            if let Some(cs) = p.effective_chunk.as_deref() {
                windows_written += write_chunked_via_planner(session, p, cs, |orig, sh, slice| {
                    classic_write_slab_bytes(&mut writer, vid, &p.dtype, orig, sh, slice)
                })?;
                continue;
            }
        }
        let origin0 = vec![0u64; p.shape.len()];
        classic_write_slab_bytes(&mut writer, vid, &p.dtype, &origin0, p.shape, &p.data_le)?;
        windows_written += 1;
    }
    let actual_fmt = writer.format();
    let file = writer.finish()?;
    file.sync_all()?;
    cleanup.committed = true;
    Ok((actual_fmt, windows_written))
}
