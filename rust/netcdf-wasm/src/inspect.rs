//! Synchronous, asynchronous, and replay-driven NetCDF metadata & slice inspection.

use std::sync::Arc;

use hdf5_reader::storage::DynStorage;
use hdf5_reader::BlockCacheStorage;
use ndarray::ArrayD;
use netcdf_core::{
    NcAttrValue, NcDimension, NcFormat, NcGroup, NcSliceInfo, NcSliceInfoElem, NcType, NcVariable,
};
use netcdf_reader::NcFile;
use serde::{Deserialize, Serialize};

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

/// JSON-serializable metadata header paired with binary `Float64Array` output in the WASM ABI.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WasmSliceMetaJson {
    pub variable: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub len: usize,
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
            shape: self.shape.clone(),
            len: self.values.len(),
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

fn array_f64_to_shape_and_vec(arr: ArrayD<f64>) -> (Vec<u64>, Vec<f64>) {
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
    let (shape, values) = array_f64_to_shape_and_vec(arr);
    Ok(WasmSliceData {
        variable: req.variable.clone(),
        dtype,
        shape,
        values,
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
        match read_slice_from_nc_file(&self.file, req, || self.stats()) {
            Ok(data) => Ok(data),
            Err(err) => {
                if let Some(detailed) = self.storage.take_last_error() {
                    return Err(detailed);
                }
                Err(err)
            }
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

    /// Advance reading a variable slice, returning `NeedRange` whenever more bytes are required.
    pub fn step_read_slice(&self, req: &WasmSliceRequest) -> Result<SessionStep<WasmSliceData>> {
        let file = self.file.as_ref().ok_or_else(|| {
            WasmError::InvalidConfig("session has not finished opening yet".to_string())
        })?;
        let res = read_slice_from_nc_file(file, req, || self.sparse.stats());
        if let Some(err) = self.sparse.take_last_error() {
            return Err(err);
        }
        if let Some((offset, len)) = self.sparse.take_pending_miss() {
            return Ok(SessionStep::NeedRange { offset, len });
        }
        Ok(SessionStep::Ready(res?))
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
        loop {
            match self.session.step_read_slice(req)? {
                SessionStep::Ready(data) => return Ok(data),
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
