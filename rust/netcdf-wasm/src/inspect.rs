//! Synchronous, asynchronous, and replay-driven NetCDF metadata & slice inspection.

use std::sync::Arc;

use hdf5_reader::storage::DynStorage;
use hdf5_reader::BlockCacheStorage;
use ndarray::ArrayD;
use netcdf_core::{
    NcAttrValue, NcDimension, NcFormat, NcGroup, NcSliceInfo, NcSliceInfoElem, NcType, NcVariable,
};
use netcdf_reader::{registered_filter_name, NcByteOrder, NcChunkManifest, NcFile};
use serde::{Deserialize, Serialize};

use crate::cdl::{format_cdl_file, format_cdl_summary, WasmCdlOptions};

use crate::config::WasmRangeConfig;
use crate::error::{Result, WasmError};
use crate::range::{
    AsyncByteRangeReader, BudgetedRangeStorage, ByteRangeReader, RangeBudgetStats,
    SparseRangeStorage,
};

/// Serializable dimension descriptor returned by [`WasmSummary`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WasmDimension {
    pub name: String,
    pub size: u64,
    pub is_unlimited: bool,
}

/// Serializable attribute value representation preserving numeric arrays and JSON-safe NaNs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "data", rename_all = "snake_case")]
pub enum WasmAttrValue {
    Text(String),
    StringArray(Vec<String>),
    IntArray(Vec<i64>),
    UintArray(Vec<u64>),
    FloatArray(Vec<Option<f64>>),
    UserDefined { dtype: String, count: usize },
}

/// Serializable attribute descriptor returned by [`WasmSummary`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WasmAttribute {
    pub name: String,
    pub value: WasmAttrValue,
}

/// Serializable variable schema descriptor returned by [`WasmSummary`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WasmVariable {
    pub path: String,
    pub name: String,
    pub dimensions: Vec<String>,
    pub shape: Vec<u64>,
    pub dtype: String,
    pub chunk_shape: Option<Vec<u64>>,
    pub is_record_var: bool,
    pub attributes: Vec<WasmAttribute>,
}

/// Serializable NetCDF group node returned by [`WasmSummary`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WasmGroup {
    pub path: String,
    pub name: String,
    pub dimensions: Vec<WasmDimension>,
    pub attributes: Vec<WasmAttribute>,
    pub variables: Vec<WasmVariable>,
    pub groups: Vec<WasmGroup>,
}

/// Complete remote NetCDF file inspection summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WasmSummary {
    pub format: String,
    pub total_len: u64,
    pub root: WasmGroup,
    pub stats: RangeBudgetStats,
}

impl WasmSummary {
    /// Look up a variable by name or group-qualified path inside [`Self::root`].
    pub fn variable(&self, path: &str) -> Option<&WasmVariable> {
        let normalized = path.trim_start_matches('/');
        find_variable_in_group(&self.root, normalized)
    }

    /// Collect references to all variables across the root group and nested subgroups.
    pub fn all_variables(&self) -> Vec<&WasmVariable> {
        let mut out = Vec::new();
        collect_variables_in_group(&self.root, &mut out);
        out
    }

    /// Format header-only CDL directly from this metadata summary.
    pub fn to_cdl(&self, options: &WasmCdlOptions) -> Result<String> {
        format_cdl_summary(self, options)
    }
}

fn find_variable_in_group<'a>(group: &'a WasmGroup, path: &str) -> Option<&'a WasmVariable> {
    if let Some(found) = group.variables.iter().find(|v| v.path == path) {
        return Some(found);
    }
    for sub in &group.groups {
        if let Some(found) = find_variable_in_group(sub, path) {
            return Some(found);
        }
    }
    None
}

fn collect_variables_in_group<'a>(group: &'a WasmGroup, out: &mut Vec<&'a WasmVariable>) {
    out.extend(group.variables.iter());
    for sub in &group.groups {
        collect_variables_in_group(sub, out);
    }
}

/// One axis element in a remote variable slice request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum WasmSliceElement {
    /// Select a single coordinate index (reduces rank by 1).
    Index { index: u64 },
    /// Select a strided `[start, end)` range (`end: None` selects to the axis end).
    Slice {
        #[serde(default)]
        start: u64,
        #[serde(default)]
        end: Option<u64>,
        #[serde(default = "default_step")]
        step: u64,
    },
}

const fn default_step() -> u64 {
    1
}

/// JSON slice request payload for [`RemoteNetcdfSession::step_read_slice`] and WASM ABI.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WasmSliceRequest {
    pub variable: String,
    #[serde(default)]
    pub slices: Vec<WasmSliceElement>,
    /// Apply CF `_FillValue`/`missing_value` masking and `scale_factor`/`add_offset` unpacking.
    #[serde(default)]
    pub cf_decode: bool,
    /// When `cf_decode` is true, also mask NetCDF implicit default fill values.
    #[serde(default = "default_true")]
    pub mask_default_fill: bool,
}

const fn default_true() -> bool {
    true
}

/// JSON slice request payload for [`RemoteNetcdfSession::step_read_typed_slice`] and WASM ABI.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WasmTypedSliceRequest {
    pub variable: String,
    #[serde(default)]
    pub slices: Vec<WasmSliceElement>,
    /// Apply CF `_FillValue`/`missing_value` masking and `scale_factor`/`add_offset` unpacking.
    #[serde(default)]
    pub cf_decode: bool,
    /// When `cf_decode` is true, also mask NetCDF implicit default fill values.
    #[serde(default = "default_true")]
    pub mask_default_fill: bool,
    /// Coerce numeric slices to IEEE-754 `f64` instead of preserving native dtype.
    #[serde(default)]
    pub as_float64: bool,
    /// Force raw native storage dtype without CF decoding.
    #[serde(default)]
    pub raw: bool,
}

impl From<&WasmSliceRequest> for WasmTypedSliceRequest {
    fn from(req: &WasmSliceRequest) -> Self {
        Self {
            variable: req.variable.clone(),
            slices: req.slices.clone(),
            cf_decode: req.cf_decode,
            mask_default_fill: req.mask_default_fill,
            as_float64: false,
            raw: false,
        }
    }
}

impl From<WasmSliceRequest> for WasmTypedSliceRequest {
    fn from(req: WasmSliceRequest) -> Self {
        Self::from(&req)
    }
}

/// Lossless native or decoded element buffer returned by [`WasmTypedSliceData`].
#[derive(Debug, Clone, PartialEq)]
pub enum WasmSliceValues {
    F32(Vec<f32>),
    F64(Vec<f64>),
    I8(Vec<i8>),
    U8(Vec<u8>),
    I16(Vec<i16>),
    U16(Vec<u16>),
    I32(Vec<i32>),
    U32(Vec<u32>),
    I64(Vec<i64>),
    U64(Vec<u64>),
    Char(Vec<u8>),
    Strings(Vec<String>),
}

impl WasmSliceValues {
    /// Number of logical elements in this slice buffer.
    pub fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::F64(v) => v.len(),
            Self::I8(v) => v.len(),
            Self::U8(v) | Self::Char(v) => v.len(),
            Self::I16(v) => v.len(),
            Self::U16(v) => v.len(),
            Self::I32(v) => v.len(),
            Self::U32(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::U64(v) => v.len(),
            Self::Strings(v) => v.len(),
        }
    }

    /// Whether the slice buffer contains zero elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Canonical output element dtype label matching JS TypedArray / `string[]` constructors.
    pub fn output_dtype(&self) -> &'static str {
        match self {
            Self::F32(_) => "f32",
            Self::F64(_) => "f64",
            Self::I8(_) => "i8",
            Self::U8(_) | Self::Char(_) => "u8",
            Self::I16(_) => "i16",
            Self::U16(_) => "u16",
            Self::I32(_) => "i32",
            Self::U32(_) => "u32",
            Self::I64(_) => "i64",
            Self::U64(_) => "u64",
            Self::Strings(_) => "string",
        }
    }

    /// Borrow string elements when this slice holds `NC_STRING` values.
    pub fn as_strings(&self) -> Option<&[String]> {
        match self {
            Self::Strings(v) => Some(v),
            _ => None,
        }
    }
}

/// Decoded variable slice payload preserving native storage dtypes or `NC_STRING` values.
#[derive(Debug, Clone, PartialEq)]
pub struct WasmTypedSliceData {
    pub variable: String,
    pub dtype: String,
    pub output_dtype: String,
    pub shape: Vec<u64>,
    pub values: WasmSliceValues,
    pub stats: RangeBudgetStats,
}

impl WasmTypedSliceData {
    /// Build metadata header for the binary / string WASM slice ABI.
    pub fn to_meta_json(&self) -> WasmSliceMetaJson {
        WasmSliceMetaJson {
            variable: self.variable.clone(),
            dtype: self.dtype.clone(),
            output_dtype: self.output_dtype.clone(),
            shape: self.shape.clone(),
            len: self.values.len(),
            strings: self.values.as_strings().map(<[String]>::to_vec),
            stats: self.stats,
        }
    }
}

/// Filter description in a serialized [`WasmChunkManifest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WasmManifestFilter {
    pub id: u16,
    pub name: Option<String>,
    pub client_data: Vec<u32>,
}

/// Byte span and filter mask for a single chunk or classic record slab.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WasmManifestChunk {
    pub chunk_coords: Vec<u64>,
    pub offsets: Vec<u64>,
    pub offset: u64,
    pub length: u64,
    pub filter_mask: u32,
}

/// Metadata-only chunk / byte-range manifest for one variable.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WasmChunkManifest {
    pub variable: String,
    pub dimensions: Vec<String>,
    pub dataset_shape: Vec<u64>,
    pub chunk_grid_shape: Vec<u64>,
    pub chunk_shape: Vec<u64>,
    pub dtype: String,
    pub byte_order: Option<String>,
    pub element_size: usize,
    pub fill_value: Option<Vec<u8>>,
    pub layout: String,
    pub filters: Vec<WasmManifestFilter>,
    pub chunks: Vec<WasmManifestChunk>,
    pub inline_data: Option<Vec<u8>>,
    pub record_stride: Option<u64>,
}

/// Request payload for chunk-manifest export (`variable: None` exports all variables).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct WasmChunkManifestRequest {
    pub variable: Option<String>,
    pub virtual_chunk_bytes: Option<u64>,
}

/// Dataset-level chunk-manifest export response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WasmChunkManifestReport {
    pub format: String,
    pub manifests: Vec<WasmChunkManifest>,
    pub stats: RangeBudgetStats,
}

/// Decoded variable slice payload returned to Rust/JS callers.
#[derive(Debug, Clone, PartialEq)]
pub struct WasmSliceData {
    pub variable: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub values: Vec<f64>,
    pub stats: RangeBudgetStats,
}

/// JSON-serializable slice metadata and float64 array (`null` represents `NaN`/non-finite).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WasmSliceJson {
    pub variable: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub values: Vec<Option<f64>>,
    pub stats: RangeBudgetStats,
}

fn default_f64_dtype() -> String {
    "f64".to_string()
}

/// JSON-serializable metadata header paired with binary TypedArray or `string[]` output in the WASM ABI.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WasmSliceMetaJson {
    pub variable: String,
    pub dtype: String,
    #[serde(default = "default_f64_dtype")]
    pub output_dtype: String,
    pub shape: Vec<u64>,
    pub len: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strings: Option<Vec<String>>,
    pub stats: RangeBudgetStats,
}

impl WasmSliceData {
    /// Convert to JSON-safe representation where non-finite floats map to `None`.
    pub fn to_json_value(&self) -> WasmSliceJson {
        WasmSliceJson {
            variable: self.variable.clone(),
            dtype: self.dtype.clone(),
            shape: self.shape.clone(),
            values: self
                .values
                .iter()
                .map(|&v| if v.is_finite() { Some(v) } else { None })
                .collect(),
            stats: self.stats,
        }
    }

    /// Encode `self.values` as contiguous little-endian IEEE-754 `f64` bytes.
    pub fn to_f64_le_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(self.values.len().saturating_mul(8));
        for &v in &self.values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        bytes
    }

    /// Build metadata header for the binary WASM slice ABI.
    pub fn to_meta_json(&self) -> WasmSliceMetaJson {
        WasmSliceMetaJson {
            variable: self.variable.clone(),
            dtype: self.dtype.clone(),
            output_dtype: "f64".to_string(),
            shape: self.shape.clone(),
            len: self.values.len(),
            strings: None,
            stats: self.stats,
        }
    }
}

pub(crate) fn format_label(fmt: NcFormat) -> &'static str {
    match fmt {
        NcFormat::Classic => "classic",
        NcFormat::Offset64 => "cdf2",
        NcFormat::Cdf5 => "cdf5",
        NcFormat::Nc4 => "netcdf4",
        NcFormat::Nc4Classic => "netcdf4_classic",
        NcFormat::Hdf4 => "hdf4",
    }
}

pub(crate) fn dtype_label(dtype: &NcType) -> String {
    match dtype {
        NcType::Byte => "i8".to_string(),
        NcType::UByte => "u8".to_string(),
        NcType::Char => "char".to_string(),
        NcType::Short => "i16".to_string(),
        NcType::UShort => "u16".to_string(),
        NcType::Int => "i32".to_string(),
        NcType::UInt => "u32".to_string(),
        NcType::Int64 => "i64".to_string(),
        NcType::UInt64 => "u64".to_string(),
        NcType::Float => "f32".to_string(),
        NcType::Double => "f64".to_string(),
        NcType::String => "string".to_string(),
        NcType::Enum { .. } => "enum".to_string(),
        NcType::VLen { .. } => "vlen".to_string(),
        NcType::Compound { .. } => "compound".to_string(),
        NcType::Opaque { tag, .. } => {
            if tag.is_empty() {
                "opaque".to_string()
            } else {
                format!("opaque:{tag}")
            }
        }
        NcType::Array { .. } => "array".to_string(),
    }
}

fn convert_attr_value(val: &NcAttrValue) -> WasmAttrValue {
    match val {
        NcAttrValue::Chars(s) => WasmAttrValue::Text(s.clone()),
        NcAttrValue::Strings(v) => WasmAttrValue::StringArray(v.clone()),
        NcAttrValue::Bytes(v) => WasmAttrValue::IntArray(v.iter().map(|&x| i64::from(x)).collect()),
        NcAttrValue::UBytes(v) => {
            WasmAttrValue::UintArray(v.iter().map(|&x| u64::from(x)).collect())
        }
        NcAttrValue::Shorts(v) => {
            WasmAttrValue::IntArray(v.iter().map(|&x| i64::from(x)).collect())
        }
        NcAttrValue::UShorts(v) => {
            WasmAttrValue::UintArray(v.iter().map(|&x| u64::from(x)).collect())
        }
        NcAttrValue::Ints(v) => WasmAttrValue::IntArray(v.iter().map(|&x| i64::from(x)).collect()),
        NcAttrValue::UInts(v) => {
            WasmAttrValue::UintArray(v.iter().map(|&x| u64::from(x)).collect())
        }
        NcAttrValue::Int64s(v) => WasmAttrValue::IntArray(v.clone()),
        NcAttrValue::UInt64s(v) => WasmAttrValue::UintArray(v.clone()),
        NcAttrValue::Floats(v) => WasmAttrValue::FloatArray(
            v.iter()
                .map(|&x| {
                    let f = f64::from(x);
                    if f.is_finite() {
                        Some(f)
                    } else {
                        None
                    }
                })
                .collect(),
        ),
        NcAttrValue::Doubles(v) => WasmAttrValue::FloatArray(
            v.iter()
                .map(|&x| if x.is_finite() { Some(x) } else { None })
                .collect(),
        ),
        NcAttrValue::UserDefined { dtype, values } => WasmAttrValue::UserDefined {
            dtype: dtype_label(dtype),
            count: values.len(),
        },
    }
}

fn convert_dimension(dim: &NcDimension) -> WasmDimension {
    WasmDimension {
        name: dim.name.clone(),
        size: dim.size,
        is_unlimited: dim.is_unlimited,
    }
}

fn convert_variable(var: &NcVariable, prefix: &str) -> WasmVariable {
    let path = if prefix.is_empty() {
        var.name.clone()
    } else {
        format!("{prefix}/{}", var.name)
    };
    WasmVariable {
        path,
        name: var.name.clone(),
        dimensions: var.dimensions.iter().map(|d| d.name.clone()).collect(),
        shape: var.shape(),
        dtype: dtype_label(&var.dtype),
        chunk_shape: var.chunk_shape.clone(),
        is_record_var: var.is_record_var,
        attributes: var
            .attributes
            .iter()
            .map(|a| WasmAttribute {
                name: a.name.clone(),
                value: convert_attr_value(&a.value),
            })
            .collect(),
    }
}

fn convert_group(group: &NcGroup, prefix: &str) -> WasmGroup {
    let path = if prefix.is_empty() {
        "/".to_string()
    } else {
        format!("/{prefix}")
    };
    let variables: Vec<WasmVariable> = group
        .variables
        .iter()
        .map(|v| convert_variable(v, prefix))
        .collect();
    let groups = group
        .groups
        .iter()
        .map(|sub| {
            let sub_prefix = if prefix.is_empty() {
                sub.name.clone()
            } else {
                format!("{prefix}/{}", sub.name)
            };
            convert_group(sub, &sub_prefix)
        })
        .collect();
    WasmGroup {
        path,
        name: group.name.clone(),
        dimensions: group.dimensions.iter().map(convert_dimension).collect(),
        attributes: group
            .attributes
            .iter()
            .map(|a| WasmAttribute {
                name: a.name.clone(),
                value: convert_attr_value(&a.value),
            })
            .collect(),
        variables,
        groups,
    }
}

pub(crate) fn build_slice_info(ndim: usize, slices: &[WasmSliceElement]) -> Result<NcSliceInfo> {
    if slices.is_empty() {
        return Ok(NcSliceInfo::all(ndim));
    }
    if slices.len() != ndim {
        return Err(WasmError::InvalidConfig(format!(
            "slice rank {} does not match variable rank {ndim}",
            slices.len()
        )));
    }
    let mut elems = Vec::with_capacity(slices.len());
    for item in slices {
        match item {
            WasmSliceElement::Index { index } => elems.push(NcSliceInfoElem::Index(*index)),
            WasmSliceElement::Slice { start, end, step } => {
                if *step == 0 {
                    return Err(WasmError::InvalidConfig(
                        "slice step must be >= 1".to_string(),
                    ));
                }
                elems.push(NcSliceInfoElem::Slice {
                    start: *start,
                    end: end.unwrap_or(u64::MAX),
                    step: *step,
                });
            }
        }
    }
    Ok(NcSliceInfo { selections: elems })
}

fn array_to_shape_and_vec<T: Clone>(arr: ArrayD<T>) -> (Vec<u64>, Vec<T>) {
    let shape = arr
        .shape()
        .iter()
        .map(|&d| u64::try_from(d).unwrap_or(u64::MAX))
        .collect();
    let values = if arr.is_standard_layout() {
        let len = arr.len();
        let (mut raw, offset) = arr.into_raw_vec_and_offset();
        if let Some(off) = offset {
            let end = off.saturating_add(len).min(raw.len());
            raw.truncate(end);
            if off > 0 {
                raw.drain(..off.min(raw.len()));
            }
            raw
        } else {
            Vec::new()
        }
    } else {
        arr.into_iter().collect()
    };
    (shape, values)
}

fn output_shape_for_selection(var_shape: &[u64], selection: &NcSliceInfo) -> Result<Vec<u64>> {
    if selection.selections.len() != var_shape.len() {
        return Err(WasmError::InvalidConfig(format!(
            "slice rank {} does not match variable rank {}",
            selection.selections.len(),
            var_shape.len()
        )));
    }
    let mut out = Vec::with_capacity(var_shape.len());
    for (dim, (elem, &size)) in selection
        .selections
        .iter()
        .zip(var_shape.iter())
        .enumerate()
    {
        match elem {
            NcSliceInfoElem::Index(idx) => {
                if *idx >= size {
                    return Err(WasmError::InvalidConfig(format!(
                        "slice index {idx} out of bounds for dim {dim} of size {size}"
                    )));
                }
            }
            NcSliceInfoElem::Slice { start, end, step } => {
                if *step == 0 {
                    return Err(WasmError::InvalidConfig(
                        "slice step must be >= 1".to_string(),
                    ));
                }
                if *start > size {
                    return Err(WasmError::InvalidConfig(format!(
                        "slice start {start} out of bounds for dim {dim} of size {size}"
                    )));
                }
                let actual_end = if *end == u64::MAX {
                    size
                } else {
                    (*end).min(size)
                };
                let count = if *start >= actual_end {
                    0
                } else {
                    (actual_end - *start).div_ceil(*step)
                };
                out.push(count);
            }
        }
    }
    Ok(out)
}

fn summarize_nc_file(
    file: &NcFile,
    total_len: u64,
    stats: RangeBudgetStats,
) -> Result<WasmSummary> {
    let root_group = file.root_group().map_err(WasmError::from_netcdf)?;
    let root = convert_group(root_group, "");
    Ok(WasmSummary {
        format: format_label(file.format()).to_string(),
        total_len,
        root,
        stats,
    })
}

fn read_slice_from_nc_file(
    file: &NcFile,
    req: &WasmSliceRequest,
    stats_fn: impl FnOnce() -> RangeBudgetStats,
) -> Result<WasmSliceData> {
    let var = file
        .variable(&req.variable)
        .map_err(WasmError::from_netcdf)?;
    let dtype = dtype_label(&var.dtype);
    let selection = build_slice_info(var.ndim(), &req.slices)?;
    let arr = if req.cf_decode {
        file.read_variable_slice_unpacked_masked_with_options(
            &req.variable,
            &selection,
            req.mask_default_fill,
        )
        .map_err(WasmError::from_netcdf)?
    } else {
        file.read_variable_slice_as_f64(&req.variable, &selection)
            .map_err(WasmError::from_netcdf)?
    };
    let (shape, values) = array_to_shape_and_vec(arr);
    Ok(WasmSliceData {
        variable: req.variable.clone(),
        dtype,
        shape,
        values,
        stats: stats_fn(),
    })
}

fn read_typed_slice_from_nc_file(
    file: &NcFile,
    req: &WasmTypedSliceRequest,
    stats_fn: impl FnOnce() -> RangeBudgetStats,
) -> Result<WasmTypedSliceData> {
    if req.raw && req.cf_decode {
        return Err(WasmError::InvalidConfig(
            "raw and cf_decode cannot both be true".to_string(),
        ));
    }
    let var = file
        .variable(&req.variable)
        .map_err(WasmError::from_netcdf)?;
    let dtype = dtype_label(&var.dtype);
    let selection = build_slice_info(var.ndim(), &req.slices)?;

    let (shape, values) = match &var.dtype {
        NcType::String => {
            if req.as_float64 {
                return Err(WasmError::InvalidConfig(format!(
                    "cannot coerce NC_STRING variable '{}' to Float64Array",
                    req.variable
                )));
            }
            let shape = output_shape_for_selection(&var.shape(), &selection)?;
            let strings = file
                .read_variable_strings_slice(&req.variable, &selection)
                .map_err(WasmError::from_netcdf)?;
            (shape, WasmSliceValues::Strings(strings))
        }
        NcType::Char => {
            if req.as_float64 {
                return Err(WasmError::InvalidConfig(format!(
                    "cannot coerce NC_CHAR variable '{}' to Float64Array",
                    req.variable
                )));
            }
            let arr = file
                .read_char_slice(&req.variable, &selection)
                .map_err(WasmError::from_netcdf)?;
            let (shape, bytes) = array_to_shape_and_vec(arr);
            (shape, WasmSliceValues::Char(bytes))
        }
        _ if req.cf_decode && !req.raw => {
            let arr = file
                .read_variable_slice_unpacked_masked_with_options(
                    &req.variable,
                    &selection,
                    req.mask_default_fill,
                )
                .map_err(WasmError::from_netcdf)?;
            let (shape, vals) = array_to_shape_and_vec(arr);
            (shape, WasmSliceValues::F64(vals))
        }
        _ if req.as_float64 => {
            let arr = file
                .read_variable_slice_as_f64(&req.variable, &selection)
                .map_err(WasmError::from_netcdf)?;
            let (shape, vals) = array_to_shape_and_vec(arr);
            (shape, WasmSliceValues::F64(vals))
        }
        NcType::Float => {
            let arr = file
                .read_variable_slice::<f32>(&req.variable, &selection)
                .map_err(WasmError::from_netcdf)?;
            let (shape, vals) = array_to_shape_and_vec(arr);
            (shape, WasmSliceValues::F32(vals))
        }
        NcType::Double => {
            let arr = file
                .read_variable_slice::<f64>(&req.variable, &selection)
                .map_err(WasmError::from_netcdf)?;
            let (shape, vals) = array_to_shape_and_vec(arr);
            (shape, WasmSliceValues::F64(vals))
        }
        NcType::Byte => {
            let arr = file
                .read_variable_slice::<i8>(&req.variable, &selection)
                .map_err(WasmError::from_netcdf)?;
            let (shape, vals) = array_to_shape_and_vec(arr);
            (shape, WasmSliceValues::I8(vals))
        }
        NcType::UByte => {
            let arr = file
                .read_variable_slice::<u8>(&req.variable, &selection)
                .map_err(WasmError::from_netcdf)?;
            let (shape, vals) = array_to_shape_and_vec(arr);
            (shape, WasmSliceValues::U8(vals))
        }
        NcType::Short => {
            let arr = file
                .read_variable_slice::<i16>(&req.variable, &selection)
                .map_err(WasmError::from_netcdf)?;
            let (shape, vals) = array_to_shape_and_vec(arr);
            (shape, WasmSliceValues::I16(vals))
        }
        NcType::UShort => {
            let arr = file
                .read_variable_slice::<u16>(&req.variable, &selection)
                .map_err(WasmError::from_netcdf)?;
            let (shape, vals) = array_to_shape_and_vec(arr);
            (shape, WasmSliceValues::U16(vals))
        }
        NcType::Int => {
            let arr = file
                .read_variable_slice::<i32>(&req.variable, &selection)
                .map_err(WasmError::from_netcdf)?;
            let (shape, vals) = array_to_shape_and_vec(arr);
            (shape, WasmSliceValues::I32(vals))
        }
        NcType::UInt => {
            let arr = file
                .read_variable_slice::<u32>(&req.variable, &selection)
                .map_err(WasmError::from_netcdf)?;
            let (shape, vals) = array_to_shape_and_vec(arr);
            (shape, WasmSliceValues::U32(vals))
        }
        NcType::Int64 => {
            let arr = file
                .read_variable_slice::<i64>(&req.variable, &selection)
                .map_err(WasmError::from_netcdf)?;
            let (shape, vals) = array_to_shape_and_vec(arr);
            (shape, WasmSliceValues::I64(vals))
        }
        NcType::UInt64 => {
            let arr = file
                .read_variable_slice::<u64>(&req.variable, &selection)
                .map_err(WasmError::from_netcdf)?;
            let (shape, vals) = array_to_shape_and_vec(arr);
            (shape, WasmSliceValues::U64(vals))
        }
        _ => {
            return Err(WasmError::InvalidConfig(format!(
                "typed slice reading is not supported for dtype '{dtype}' on variable '{}'",
                req.variable
            )));
        }
    };

    let output_dtype = values.output_dtype().to_string();
    Ok(WasmTypedSliceData {
        variable: req.variable.clone(),
        dtype,
        output_dtype,
        shape,
        values,
        stats: stats_fn(),
    })
}

fn convert_manifest(path: String, manifest: NcChunkManifest) -> WasmChunkManifest {
    let byte_order = manifest.byte_order.map(|bo| match bo {
        NcByteOrder::Little => "little".to_string(),
        NcByteOrder::Big => "big".to_string(),
    });
    let filters = manifest
        .filters
        .into_iter()
        .map(|f| WasmManifestFilter {
            id: f.id,
            name: f
                .name
                .or_else(|| registered_filter_name(f.id).map(str::to_string)),
            client_data: f.client_data,
        })
        .collect();
    let chunks = manifest
        .chunks
        .into_iter()
        .map(|c| WasmManifestChunk {
            chunk_coords: c.chunk_coords,
            offsets: c.offsets,
            offset: c.offset,
            length: c.length,
            filter_mask: c.filter_mask,
        })
        .collect();
    WasmChunkManifest {
        variable: path,
        dimensions: manifest.dimensions,
        dataset_shape: manifest.dataset_shape,
        chunk_grid_shape: manifest.chunk_grid_shape,
        chunk_shape: manifest.chunk_shape,
        dtype: dtype_label(&manifest.dtype),
        byte_order,
        element_size: manifest.element_size,
        fill_value: manifest.fill_value,
        layout: manifest.layout.as_str().to_string(),
        filters,
        chunks,
        inline_data: manifest.inline_data,
        record_stride: manifest.record_stride,
    }
}

fn read_chunk_manifest_from_nc_file(
    file: &NcFile,
    req: &WasmChunkManifestRequest,
    stats_fn: impl FnOnce() -> RangeBudgetStats,
) -> Result<WasmChunkManifestReport> {
    let manifests = if let Some(var) = req.variable.as_deref() {
        let normalized = var.trim_start_matches('/');
        let m = file
            .variable_manifest_with_options(normalized, req.virtual_chunk_bytes)
            .map_err(WasmError::from_netcdf)?;
        vec![convert_manifest(normalized.to_string(), m)]
    } else {
        file.all_variable_manifests_with_options(req.virtual_chunk_bytes)
            .map_err(WasmError::from_netcdf)?
            .into_iter()
            .map(|(path, m)| convert_manifest(path, m))
            .collect()
    };
    Ok(WasmChunkManifestReport {
        format: format_label(file.format()).to_string(),
        manifests,
        stats: stats_fn(),
    })
}

/// Synchronous remote NetCDF-3/Classic and NetCDF-4/HDF5 inspection reader.
pub struct RemoteNetcdfReader {
    file: NcFile,
    storage: Arc<BudgetedRangeStorage>,
    total_len: u64,
}

impl RemoteNetcdfReader {
    /// Open a remote NetCDF file over a synchronous [`ByteRangeReader`].
    pub fn open(reader: Arc<dyn ByteRangeReader>, config: WasmRangeConfig) -> Result<Self> {
        let total_len = reader.total_len();
        let budgeted = Arc::new(BudgetedRangeStorage::new(reader, config)?);
        let prefetched = budgeted.prefetch_prefix()?;
        let cached: DynStorage = match prefetched {
            Some(prefix) => Arc::new(BlockCacheStorage::with_prefetched_prefix(
                Arc::clone(&budgeted) as DynStorage,
                config.block_size,
                config.max_cached_blocks,
                prefix,
            )),
            None => Arc::new(BlockCacheStorage::new(
                Arc::clone(&budgeted) as DynStorage,
                config.block_size,
                config.max_cached_blocks,
            )),
        };
        let options = config.to_open_options();
        let file = match NcFile::from_storage_with_options(cached, options) {
            Ok(f) => f,
            Err(err) => {
                if let Some(detailed) = budgeted.take_last_error() {
                    return Err(detailed);
                }
                return Err(WasmError::from_netcdf(err));
            }
        };
        if let Err(err) = file.root_group() {
            if let Some(detailed) = budgeted.take_last_error() {
                return Err(detailed);
            }
            return Err(WasmError::from_netcdf(err));
        }
        Ok(Self {
            file,
            storage: budgeted,
            total_len,
        })
    }

    /// Extract the complete file metadata summary without loading variable data arrays.
    pub fn summary(&self) -> Result<WasmSummary> {
        summarize_nc_file(&self.file, self.total_len, self.stats())
    }

    /// Serialize [`Self::summary`] to JSON.
    pub fn summary_json(&self) -> Result<String> {
        Ok(serde_json::to_string(&self.summary()?)?)
    }

    /// Read a hyperslab of `var` promoted to `f64`.
    pub fn read_slice(&self, var: &str, slices: &[WasmSliceElement]) -> Result<WasmSliceData> {
        self.read_slice_with_request(&WasmSliceRequest {
            variable: var.to_string(),
            slices: slices.to_vec(),
            cf_decode: false,
            mask_default_fill: true,
        })
    }

    /// Read a hyperslab with explicit CF decode/masking options.
    pub fn read_slice_with_request(&self, req: &WasmSliceRequest) -> Result<WasmSliceData> {
        self.with_detailed_error(read_slice_from_nc_file(&self.file, req, || self.stats()))
    }

    /// Read a hyperslab preserving native element dtype (or `NC_STRING` values).
    pub fn read_typed_slice(
        &self,
        var: &str,
        slices: &[WasmSliceElement],
    ) -> Result<WasmTypedSliceData> {
        self.read_typed_slice_with_request(&WasmTypedSliceRequest {
            variable: var.to_string(),
            slices: slices.to_vec(),
            cf_decode: false,
            mask_default_fill: true,
            as_float64: false,
            raw: false,
        })
    }

    /// Read a hyperslab preserving native element dtype with explicit CF/raw/float64 options.
    pub fn read_typed_slice_with_request(
        &self,
        req: &WasmTypedSliceRequest,
    ) -> Result<WasmTypedSliceData> {
        self.with_detailed_error(read_typed_slice_from_nc_file(&self.file, req, || {
            self.stats()
        }))
    }

    /// Export CDL text for this opened file.
    pub fn to_cdl(&self, options: &WasmCdlOptions) -> Result<String> {
        self.with_detailed_error(format_cdl_file(&self.file, options))
    }

    /// Export metadata-only chunk / byte-range manifest(s) for one or all variables.
    pub fn chunk_manifest(
        &self,
        req: &WasmChunkManifestRequest,
    ) -> Result<WasmChunkManifestReport> {
        self.with_detailed_error(read_chunk_manifest_from_nc_file(&self.file, req, || {
            self.stats()
        }))
    }

    fn with_detailed_error<T>(&self, res: Result<T>) -> Result<T> {
        match res {
            Ok(val) => Ok(val),
            Err(err) => Err(self.storage.take_last_error().unwrap_or(err)),
        }
    }

    /// Return current HTTP Range budget and cache telemetry.
    pub fn stats(&self) -> RangeBudgetStats {
        self.storage.stats()
    }
}

/// Replay-driven remote session backing both browser WASM ABI and async Rust inspection.
pub struct RemoteNetcdfSession {
    sparse: Arc<SparseRangeStorage>,
    config: WasmRangeConfig,
    file: Option<NcFile>,
    open_started: bool,
}

/// Step outcome for [`RemoteNetcdfSession`] open or slice replay calls.
#[derive(Debug, Clone)]
pub enum SessionStep<T> {
    Ready(T),
    NeedRange { offset: u64, len: usize },
}

fn check_replay_miss_or_err<T>(
    sparse: &SparseRangeStorage,
    res: std::result::Result<T, netcdf_reader::Error>,
) -> Result<SessionStep<T>> {
    if let Some(err) = sparse.take_last_error() {
        return Err(err);
    }
    if let Some((offset, len)) = sparse.take_pending_miss() {
        return Ok(SessionStep::NeedRange { offset, len });
    }
    res.map(SessionStep::Ready).map_err(WasmError::from_netcdf)
}

impl RemoteNetcdfSession {
    /// Create a new replay session for a remote resource of `total_len` bytes.
    pub fn new(total_len: u64, config: WasmRangeConfig) -> Result<Self> {
        let sparse = Arc::new(SparseRangeStorage::new(total_len, config)?);
        Ok(Self {
            sparse,
            config,
            file: None,
            open_started: false,
        })
    }

    /// Seed an already-fetched prefix starting at byte `0` (e.g. from length probing).
    pub fn seed_prefix(&self, bytes: &[u8]) -> Result<()> {
        self.sparse.seed_prefix(bytes)
    }

    /// Feed bytes fetched for a prior `NeedRange` step into the sparse cache.
    pub fn feed_range(&self, offset: u64, bytes: &[u8]) -> Result<()> {
        self.sparse.insert_fetched_range(offset, bytes)
    }

    /// Snapshot current HTTP Range budget telemetry.
    pub fn stats(&self) -> RangeBudgetStats {
        self.sparse.stats()
    }

    /// Return the number of resident blocks in the underlying sparse cache.
    pub fn cached_block_count(&self) -> usize {
        self.sparse.cached_block_count()
    }

    /// Advance opening the NetCDF file, returning `NeedRange` whenever more bytes are required.
    pub fn step_open(&mut self) -> Result<SessionStep<()>> {
        if self.file.is_some() {
            return Ok(SessionStep::Ready(()));
        }
        if !self.open_started {
            self.open_started = true;
            if let Some((offset, len)) = self.sparse.initial_prefetch_span() {
                return Ok(SessionStep::NeedRange { offset, len });
            }
        }

        let dyn_storage: DynStorage = Arc::clone(&self.sparse) as DynStorage;
        let options = self.config.to_open_options();
        let file = match check_replay_miss_or_err(
            &self.sparse,
            NcFile::from_storage_with_options(dyn_storage, options),
        )? {
            SessionStep::Ready(file) => file,
            SessionStep::NeedRange { offset, len } => {
                return Ok(SessionStep::NeedRange { offset, len });
            }
        };
        let root_res = file.root_group().map(|_| ());
        match check_replay_miss_or_err(&self.sparse, root_res)? {
            SessionStep::Ready(()) => {
                self.file = Some(file);
                Ok(SessionStep::Ready(()))
            }
            SessionStep::NeedRange { offset, len } => Ok(SessionStep::NeedRange { offset, len }),
        }
    }

    /// Return the metadata summary once [`Self::step_open`] has returned `Ready`.
    pub fn summary(&self) -> Result<WasmSummary> {
        let file = self.file.as_ref().ok_or_else(|| {
            WasmError::InvalidConfig("session has not finished opening yet".to_string())
        })?;
        summarize_nc_file(file, self.sparse.total_len(), self.sparse.stats())
    }

    fn run_replay_step<T>(&self, op: impl FnOnce(&NcFile) -> Result<T>) -> Result<SessionStep<T>> {
        let file = self.file.as_ref().ok_or_else(|| {
            WasmError::InvalidConfig("session has not finished opening yet".to_string())
        })?;
        let res = op(file);
        if let Some(err) = self.sparse.take_last_error() {
            return Err(err);
        }
        if let Some((offset, len)) = self.sparse.take_pending_miss() {
            return Ok(SessionStep::NeedRange { offset, len });
        }
        Ok(SessionStep::Ready(res?))
    }

    /// Advance reading a variable slice, returning `NeedRange` whenever more bytes are required.
    pub fn step_read_slice(&self, req: &WasmSliceRequest) -> Result<SessionStep<WasmSliceData>> {
        self.run_replay_step(|file| read_slice_from_nc_file(file, req, || self.sparse.stats()))
    }

    /// Advance reading a typed variable slice (native TypedArray / `NC_STRING`),
    /// returning `NeedRange` whenever more bytes are required.
    pub fn step_read_typed_slice(
        &self,
        req: &WasmTypedSliceRequest,
    ) -> Result<SessionStep<WasmTypedSliceData>> {
        self.run_replay_step(|file| {
            read_typed_slice_from_nc_file(file, req, || self.sparse.stats())
        })
    }

    /// Advance CDL export, returning `NeedRange` if `data:` requires uncached bytes.
    pub fn step_to_cdl(&self, options: &WasmCdlOptions) -> Result<SessionStep<String>> {
        self.run_replay_step(|file| format_cdl_file(file, options))
    }

    /// Advance chunk-manifest export, returning `NeedRange` when B-tree chunk ranges are uncached.
    pub fn step_chunk_manifest(
        &self,
        req: &WasmChunkManifestRequest,
    ) -> Result<SessionStep<WasmChunkManifestReport>> {
        self.run_replay_step(|file| {
            read_chunk_manifest_from_nc_file(file, req, || self.sparse.stats())
        })
    }
}

/// Asynchronous remote NetCDF reader driven by any [`AsyncByteRangeReader`].
pub struct AsyncRemoteNetcdfReader<'a> {
    reader: &'a dyn AsyncByteRangeReader,
    session: RemoteNetcdfSession,
}

impl<'a> AsyncRemoteNetcdfReader<'a> {
    /// Asynchronously open a remote NetCDF file using HTTP Range fetches.
    pub async fn open(
        reader: &'a dyn AsyncByteRangeReader,
        config: WasmRangeConfig,
    ) -> Result<Self> {
        let mut session = RemoteNetcdfSession::new(reader.total_len(), config)?;
        loop {
            match session.step_open()? {
                SessionStep::Ready(()) => return Ok(Self { reader, session }),
                SessionStep::NeedRange { offset, len } => {
                    let bytes = reader.read_range(offset, len).await?;
                    session.feed_range(offset, &bytes)?;
                }
            }
        }
    }

    /// Return the parsed metadata summary.
    pub fn summary(&self) -> Result<WasmSummary> {
        self.session.summary()
    }

    /// Asynchronously read a hyperslab using incremental HTTP Range fetches.
    pub async fn read_slice(
        &self,
        var: &str,
        slices: &[WasmSliceElement],
    ) -> Result<WasmSliceData> {
        let req = WasmSliceRequest {
            variable: var.to_string(),
            slices: slices.to_vec(),
            cf_decode: false,
            mask_default_fill: true,
        };
        self.read_slice_with_request(&req).await
    }

    /// Asynchronously read a hyperslab with explicit CF decode/masking flags.
    pub async fn read_slice_with_request(&self, req: &WasmSliceRequest) -> Result<WasmSliceData> {
        self.drive_replay(|session| session.step_read_slice(req))
            .await
    }

    /// Asynchronously read a hyperslab preserving native dtype or `NC_STRING` values.
    pub async fn read_typed_slice(
        &self,
        var: &str,
        slices: &[WasmSliceElement],
    ) -> Result<WasmTypedSliceData> {
        let req = WasmTypedSliceRequest {
            variable: var.to_string(),
            slices: slices.to_vec(),
            cf_decode: false,
            mask_default_fill: true,
            as_float64: false,
            raw: false,
        };
        self.read_typed_slice_with_request(&req).await
    }

    /// Asynchronously read a typed hyperslab with explicit CF/raw/float64 options.
    pub async fn read_typed_slice_with_request(
        &self,
        req: &WasmTypedSliceRequest,
    ) -> Result<WasmTypedSliceData> {
        self.drive_replay(|session| session.step_read_typed_slice(req))
            .await
    }

    /// Asynchronously export CDL text for the remote dataset.
    pub async fn to_cdl(&self, options: &WasmCdlOptions) -> Result<String> {
        self.drive_replay(|session| session.step_to_cdl(options))
            .await
    }

    /// Asynchronously export metadata-only chunk / byte-range manifest(s).
    pub async fn chunk_manifest(
        &self,
        req: &WasmChunkManifestRequest,
    ) -> Result<WasmChunkManifestReport> {
        self.drive_replay(|session| session.step_chunk_manifest(req))
            .await
    }

    async fn drive_replay<T>(
        &self,
        mut step: impl FnMut(&RemoteNetcdfSession) -> Result<SessionStep<T>>,
    ) -> Result<T> {
        loop {
            match step(&self.session)? {
                SessionStep::Ready(val) => return Ok(val),
                SessionStep::NeedRange { offset, len } => {
                    let bytes = self.reader.read_range(offset, len).await?;
                    self.session.feed_range(offset, &bytes)?;
                }
            }
        }
    }

    /// Return current HTTP Range budget telemetry.
    pub fn stats(&self) -> RangeBudgetStats {
        self.session.stats()
    }
}
