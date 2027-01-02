//! Out-of-core streaming NetCDF writer for Classic (CDF-1/2/5) and NetCDF-4.
//!
//! Writes metadata once on [`StreamingNetcdfWriter::create`], streams slabs,
//! records, or raw chunks straight to a seekable sink without buffering full
//! variables in memory, and finalizes record counts / B-tree indexes / headers
//! on [`StreamingNetcdfWriter::finish`].

use std::fs::File;
use std::io::{Seek, SeekFrom, Write};
use std::path::Path;

use io_guard::{FileLockingMode, WriterGuards};

#[cfg(feature = "netcdf4")]
use hdf5_writer::{
    AttributeBuilder as H5AttributeBuilder, ByteOrder as H5ByteOrder, Datatype as H5Datatype,
    FilterDescription as H5FilterDescription, GroupAttributeBuilder as H5GroupAttributeBuilder,
    StreamingDatasetDef, StreamingDatasetId, StreamingHdf5Writer,
    FILTER_DEFLATE as H5_FILTER_DEFLATE, FILTER_FLETCHER32 as H5_FILTER_FLETCHER32,
    FILTER_SHUFFLE as H5_FILTER_SHUFFLE, UNLIMITED as H5_UNLIMITED,
};

use netcdf_core::{NcAttrValue, NcFormat, NcType};

use crate::{
    checked_add, checked_mul_u64, checked_mul_usize, checked_shape_elements, effective_fill_mode,
    plan_classic_layout, promote_classic_format, require_u32, require_usize, row_major_strides,
    validate_classic_attr_value, validate_classic_type, validate_root_only_names,
    variable_fill_pattern, variable_is_record, write_count, write_fill_padding, write_zero_padding,
    ChunkPolicy, ChunkingConfig, DimensionId, Error, LayoutHints, NcFileBuilder, NcFillMode,
    NcFillValueType, NcWriteFormat, NcWriteOptions, NcWriteType, PlannedVar, Result, VariableId,
};

#[cfg(feature = "netcdf4")]
use crate::{
    collect_exempt_bits_f32, collect_exempt_bits_f64, effective_nc4_fill_time,
    empty_dimension_list_attribute, format_hidden_scale_name, hdf5_error_to_unsupported,
    insert_reserved_path_ancestors, nc4_coordinates_attribute, nc4_default_fill_bytes,
    nc_attr_to_hdf5_with_meta, nc_endianness_to_hdf5, nc_fill_time_to_hdf5,
    nc_type_to_hdf5_with_order, path_leaf_name, plan_cf_quant_container, plan_nc4_var_h5_paths,
    quantize_float_type, quantize_metadata_attrs, quantize_slab_le_in_place,
    validate_nc4_classic_strict_model, validate_nc4_var_paths, QuantizeConfig, QuantizeMode,
    StorageClass, NC_PROPERTIES_ATTR_NAME, NC_PROPERTIES_VALUE,
};

/// Default per-variable interval cap for deferred classic fixed-variable
/// prefill tracking.
pub const DEFAULT_CLASSIC_MAX_TRACKED_SPANS: usize = 4096;

/// Strategy governing how Classic (`CDF-1`/`CDF-2`/`CDF-5`) streaming writes
/// prefill fixed-size variables under `NcFillMode::Fill`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ClassicPrefillStrategy {
    /// Defer fixed-variable prefill until `finish()`, tracking written byte
    /// spans up to `max_tracked_spans` and filling only unwritten/partial
    /// regions.
    #[default]
    Deferred,
    /// Eagerly prefill every `NcFillMode::Fill` fixed-size variable during
    /// stream creation.
    Eager,
}

/// Typed configuration for Classic (`CDF-1`/`CDF-2`/`CDF-5`) streaming
/// fixed-variable prefill behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClassicPrefillConfig {
    pub strategy: ClassicPrefillStrategy,
    /// Maximum disjoint written byte intervals tracked per fixed variable
    /// before eagerly materializing prefill for the remaining unwritten spans.
    pub max_tracked_spans: usize,
}

impl Default for ClassicPrefillConfig {
    fn default() -> Self {
        Self {
            strategy: ClassicPrefillStrategy::Deferred,
            max_tracked_spans: DEFAULT_CLASSIC_MAX_TRACKED_SPANS,
        }
    }
}

/// Schema builder for [`StreamingNetcdfWriter`].
///
/// Wraps [`NcFileBuilder`] without storing variable data arrays.
#[derive(Debug, Clone, Default)]
pub struct StreamingNcSchema {
    inner: NcFileBuilder,
    classic_prefill: ClassicPrefillConfig,
}

impl StreamingNcSchema {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_dimension(&mut self, name: impl Into<String>, size: u64) -> Result<DimensionId> {
        self.inner.add_dimension(name, size)
    }

    pub fn add_dimension_path(
        &mut self,
        path: impl Into<String>,
        size: u64,
    ) -> Result<DimensionId> {
        self.inner.add_dimension_path(path, size)
    }

    pub fn add_unlimited_dimension(&mut self, name: impl Into<String>) -> Result<DimensionId> {
        self.inner.add_unlimited_dimension(name)
    }

    pub fn add_unlimited_dimension_path(&mut self, path: impl Into<String>) -> Result<DimensionId> {
        self.inner.add_unlimited_dimension_path(path)
    }

    pub fn add_attribute(&mut self, name: impl Into<String>, value: NcAttrValue) -> Result<()> {
        self.inner.add_attribute(name, value)
    }

    pub fn add_group(&mut self, group_path: impl Into<String>) -> Result<()> {
        self.inner.add_group(group_path)
    }

    pub fn builder_mut(&mut self) -> &mut NcFileBuilder {
        &mut self.inner
    }

    pub fn add_group_attribute(
        &mut self,
        group_path: impl Into<String>,
        name: impl Into<String>,
        value: NcAttrValue,
    ) -> Result<()> {
        self.inner.add_group_attribute(group_path, name, value)
    }

    pub fn add_variable<T: NcWriteType>(
        &mut self,
        name: impl Into<String>,
        dimensions: &[DimensionId],
    ) -> Result<VariableId> {
        self.inner.add_variable::<T>(name, dimensions)
    }

    pub fn add_variable_path<T: NcWriteType>(
        &mut self,
        path: impl Into<String>,
        dimensions: &[DimensionId],
    ) -> Result<VariableId> {
        self.inner.add_variable_path::<T>(path, dimensions)
    }

    pub fn add_char_variable(
        &mut self,
        name: impl Into<String>,
        dimensions: &[DimensionId],
    ) -> Result<VariableId> {
        self.inner.add_char_variable(name, dimensions)
    }

    #[cfg(feature = "netcdf4")]
    pub fn add_user_defined_variable(
        &mut self,
        name: impl Into<String>,
        dimensions: &[DimensionId],
        dtype: NcType,
    ) -> Result<VariableId> {
        self.inner
            .add_user_defined_variable(name, dimensions, dtype)
    }

    #[cfg(feature = "netcdf4")]
    pub fn add_user_defined_variable_path(
        &mut self,
        path: impl Into<String>,
        dimensions: &[DimensionId],
        dtype: NcType,
    ) -> Result<VariableId> {
        self.inner
            .add_user_defined_variable_path(path, dimensions, dtype)
    }

    pub fn add_variable_attribute(
        &mut self,
        variable: VariableId,
        name: impl Into<String>,
        value: NcAttrValue,
    ) -> Result<()> {
        self.inner.add_variable_attribute(variable, name, value)
    }

    pub fn set_fill_mode(&mut self, mode: NcFillMode) -> NcFillMode {
        self.inner.set_fill_mode(mode)
    }

    pub fn set_fill_off(&mut self) -> NcFillMode {
        self.inner.set_fill_off()
    }

    pub fn set_fill_on(&mut self) -> NcFillMode {
        self.inner.set_fill_on()
    }

    pub fn set_variable_fill_value<T: NcFillValueType>(
        &mut self,
        variable: VariableId,
        value: T,
    ) -> Result<()> {
        self.inner.set_variable_fill_value(variable, value)
    }

    pub fn set_variable_fill_mode(&mut self, variable: VariableId, mode: NcFillMode) -> Result<()> {
        self.inner.set_variable_fill_mode(variable, mode)
    }

    pub fn set_variable_no_fill(&mut self, variable: VariableId, no_fill: bool) -> Result<()> {
        self.inner.set_variable_no_fill(variable, no_fill)
    }

    pub fn set_variable_fill_time(
        &mut self,
        variable: VariableId,
        fill_time: crate::NcFillTime,
    ) -> Result<()> {
        self.inner.set_variable_fill_time(variable, fill_time)
    }

    pub fn set_variable_chunking(
        &mut self,
        variable: VariableId,
        chunk_shape: impl Into<Vec<u64>>,
    ) -> Result<()> {
        self.inner.set_variable_chunking(variable, chunk_shape)
    }

    pub fn set_variable_shuffle(&mut self, variable: VariableId, enabled: bool) -> Result<()> {
        self.inner.set_variable_shuffle(variable, enabled)
    }

    pub fn set_variable_deflate(
        &mut self,
        variable: VariableId,
        level: Option<u8>,
        shuffle: bool,
    ) -> Result<()> {
        self.inner.set_variable_deflate(variable, level, shuffle)
    }

    /// Override the [`crate::DeflateProfile`] for `variable`.
    #[cfg(feature = "netcdf4")]
    pub fn set_variable_deflate_profile(
        &mut self,
        variable: VariableId,
        profile: crate::DeflateProfile,
    ) -> Result<()> {
        self.inner.set_variable_deflate_profile(variable, profile)
    }

    /// Set the default [`crate::DeflateProfile`] on this streaming schema.
    #[cfg(feature = "netcdf4")]
    pub fn set_deflate_profile(&mut self, profile: crate::DeflateProfile) {
        self.inner.set_deflate_profile(profile);
    }

    /// Return the default [`crate::DeflateProfile`] configured on this schema.
    #[cfg(feature = "netcdf4")]
    pub fn deflate_profile(&self) -> crate::DeflateProfile {
        self.inner.deflate_profile()
    }

    pub fn set_variable_fletcher32(&mut self, variable: VariableId, enabled: bool) -> Result<()> {
        self.inner.set_variable_fletcher32(variable, enabled)
    }

    #[cfg(feature = "netcdf4")]
    pub fn add_variable_filter(
        &mut self,
        variable: VariableId,
        filter: H5FilterDescription,
    ) -> Result<()> {
        self.inner.add_variable_filter(variable, filter)
    }

    pub fn set_layout_hints(&mut self, hints: LayoutHints) {
        self.inner.set_layout_hints(hints);
    }

    #[cfg(feature = "netcdf4")]
    pub fn set_cloud_optimized(&mut self, enabled: bool) {
        self.inner.set_cloud_optimized(enabled);
    }

    #[cfg(feature = "netcdf4")]
    pub fn set_file_space_page_size(&mut self, page_size: u64) -> Result<()> {
        self.inner.set_file_space_page_size(page_size)
    }

    pub fn set_chunking_config(&mut self, config: ChunkingConfig) {
        self.inner.set_chunking_config(config);
    }

    pub fn set_chunk_policy(&mut self, policy: ChunkPolicy) {
        self.inner.set_chunk_policy(policy);
    }

    pub fn set_chunk_target_bytes(&mut self, bytes: u64) {
        self.inner.set_chunk_target_bytes(bytes);
    }

    pub fn set_variable_chunk_policy(
        &mut self,
        variable: VariableId,
        policy: ChunkPolicy,
    ) -> Result<()> {
        self.inner.set_variable_chunk_policy(variable, policy)
    }

    #[cfg(feature = "netcdf4")]
    pub fn set_variable_endianness(
        &mut self,
        variable: VariableId,
        endianness: crate::NcEndianness,
    ) -> Result<()> {
        self.inner.set_variable_endianness(variable, endianness)
    }

    #[cfg(feature = "netcdf4")]
    pub fn set_variable_quantize(
        &mut self,
        variable: VariableId,
        config: QuantizeConfig,
    ) -> Result<()> {
        self.inner.set_variable_quantize(variable, config)
    }

    /// Configure how Classic streaming writes prefill fixed-size variables.
    pub fn set_classic_prefill(&mut self, config: ClassicPrefillConfig) {
        self.classic_prefill = config;
    }

    /// Return the active Classic streaming fixed-variable prefill settings.
    pub fn classic_prefill(&self) -> ClassicPrefillConfig {
        self.classic_prefill
    }

    /// Configure an archival writer profile on the streaming schema.
    pub fn set_archival_profile(&mut self, profile: Option<crate::NcArchivalProfile>) {
        self.inner.set_archival_profile(profile);
    }

    /// Return the active archival writer profile, if any.
    pub fn archival_profile(&self) -> Option<crate::NcArchivalProfile> {
        self.inner.archival_profile()
    }

    /// Enable or disable pre-close checksum verification (`verify_on_close`).
    pub fn set_verify_on_close(&mut self, enabled: bool) {
        self.inner.set_verify_on_close(enabled);
    }
}

/// Out-of-core NetCDF writer accepting slabs, records, or chunks incrementally.
pub struct StreamingNetcdfWriter<W: Write + Seek> {
    format: NcFormat,
    backend: StreamingBackend<W>,
    guards: Option<WriterGuards>,
    #[cfg(feature = "netcdf4")]
    archival_profile: Option<crate::NcArchivalProfile>,
}

#[cfg_attr(
    feature = "netcdf4",
    expect(
        clippy::large_enum_variant,
        reason = "single live backend instance per streaming writer"
    )
)]
enum StreamingBackend<W: Write + Seek> {
    Classic(ClassicStreamingState<W>),
    #[cfg(feature = "netcdf4")]
    Nc4(Nc4StreamingState<W>),
}

const STREAM_SCRATCH_BYTES: usize = 64 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
enum FixedPrefillState {
    Done,
    Deferred {
        layout_vsize: u64,
        written_spans: Vec<(u64, u64)>,
    },
}

struct ClassicStreamingState<W: Write + Seek> {
    sink: W,
    format: NcFormat,
    num_records: u64,
    record_stride: u64,
    cursor: u64,
    file_fill_mode: NcFillMode,
    dim_sizes: Vec<(u64, bool)>,
    vars: Vec<PlannedVar<'static>>,
    fixed_prefill: Vec<FixedPrefillState>,
    classic_prefill: ClassicPrefillConfig,
    fill_buf: Vec<u8>,
    fill_buf_pattern: Vec<u8>,
    encode_scratch: Vec<u8>,
}

#[cfg(feature = "netcdf4")]
struct QuantizedStreamVar {
    config: QuantizeConfig,
    chunk_shape: Option<Vec<u64>>,
    exempt_f32: Vec<u32>,
    exempt_f64: Vec<u64>,
}

#[cfg(feature = "netcdf4")]
struct Nc4StreamingState<W: Write + Seek> {
    writer: StreamingHdf5Writer<W>,
    var_ids: Vec<StreamingDatasetId>,
    var_dtypes: Vec<NcType>,
    var_byte_orders: Vec<H5ByteOrder>,
    var_dims: Vec<Vec<DimensionId>>,
    var_chunked: Vec<bool>,
    var_quantize: Vec<Option<QuantizedStreamVar>>,
    dim_is_unlimited: Vec<bool>,
    dim_extents: Vec<u64>,
    hidden_unlimited_scales: Vec<(DimensionId, StreamingDatasetId)>,
    encode_scratch: Vec<u8>,
}

impl StreamingNetcdfWriter<File> {
    /// Create/overwrite a NetCDF file at `path` only after acquiring an
    /// exclusive in-process write lease, preventing truncation of any active
    /// reader's file.
    pub fn create_path(
        path: impl AsRef<Path>,
        schema: StreamingNcSchema,
        options: NcWriteOptions,
    ) -> Result<Self> {
        Self::create_path_with_locking(path, schema, options, None)
    }

    /// Same as [`Self::create_path`] with an explicit advisory write-locking mode.
    pub fn create_path_with_locking(
        path: impl AsRef<Path>,
        schema: StreamingNcSchema,
        options: NcWriteOptions,
        locking: Option<FileLockingMode>,
    ) -> Result<Self> {
        Self::create_path_with_mode(path.as_ref(), schema, options, locking, false)
    }

    /// Create a new NetCDF file at `path` exclusively (`create_new(true)`),
    /// failing with [`std::io::ErrorKind::AlreadyExists`] if `path` exists.
    pub fn create_path_exclusive(
        path: impl AsRef<Path>,
        schema: StreamingNcSchema,
        options: NcWriteOptions,
    ) -> Result<Self> {
        Self::create_path_exclusive_with_locking(path, schema, options, None)
    }

    /// Same as [`Self::create_path_exclusive`] with an explicit advisory write-locking mode.
    pub fn create_path_exclusive_with_locking(
        path: impl AsRef<Path>,
        schema: StreamingNcSchema,
        options: NcWriteOptions,
        locking: Option<FileLockingMode>,
    ) -> Result<Self> {
        Self::create_path_with_mode(path.as_ref(), schema, options, locking, true)
    }

    fn create_path_with_mode(
        path: &Path,
        schema: StreamingNcSchema,
        options: NcWriteOptions,
        locking: Option<FileLockingMode>,
        exclusive: bool,
    ) -> Result<Self> {
        let (file, guards) = if exclusive {
            io_guard::open_writer_for_exclusive_create(path, locking)?
        } else {
            io_guard::open_writer_for_overwrite(path, locking)?
        };
        let res = Self::create_with_guards(file, schema, options, Some(guards));
        if res.is_err() && exclusive {
            let _ = std::fs::remove_file(path);
        }
        res
    }
}

impl<W: Write + Seek> StreamingNetcdfWriter<W> {
    /// Open a streaming NetCDF writer on `sink` for the declared `schema`.
    pub fn create(sink: W, schema: StreamingNcSchema, options: NcWriteOptions) -> Result<Self> {
        Self::create_with_guards(sink, schema, options, None)
    }

    fn create_with_guards(
        sink: W,
        schema: StreamingNcSchema,
        options: NcWriteOptions,
        guards: Option<WriterGuards>,
    ) -> Result<Self> {
        let format = select_streaming_format(&schema.inner, options)?;
        #[cfg(feature = "netcdf4")]
        let archival_profile = schema.inner.archival_profile();
        match format {
            NcFormat::Classic | NcFormat::Offset64 | NcFormat::Cdf5 => {
                let state =
                    init_classic_stream(sink, &schema.inner, format, schema.classic_prefill)?;
                Ok(Self {
                    format,
                    backend: StreamingBackend::Classic(state),
                    guards,
                    #[cfg(feature = "netcdf4")]
                    archival_profile,
                })
            }
            #[cfg(feature = "netcdf4")]
            NcFormat::Nc4 | NcFormat::Nc4Classic => {
                let state = init_nc4_stream(sink, &schema.inner, format)?;
                Ok(Self {
                    format,
                    backend: StreamingBackend::Nc4(state),
                    guards,
                    archival_profile,
                })
            }
            #[cfg(not(feature = "netcdf4"))]
            NcFormat::Nc4 | NcFormat::Nc4Classic => Err(Error::UnsupportedFeature(
                "NetCDF-4 streaming writing requires the netcdf4 feature".into(),
            )),
            NcFormat::Hdf4 => Err(Error::UnsupportedFeature(
                "HDF4 files are read-only; streaming HDF4 output is not supported".into(),
            )),
        }
    }

    /// Active advisory write-locking mode, if opened via [`Self::create_path`].
    pub fn file_locking_mode(&self) -> FileLockingMode {
        self.guards
            .as_ref()
            .map_or(FileLockingMode::None, |g| g.locking_mode)
    }

    pub fn format(&self) -> NcFormat {
        self.format
    }

    pub fn bytes_written(&self) -> u64 {
        match &self.backend {
            StreamingBackend::Classic(c) => c.cursor,
            #[cfg(feature = "netcdf4")]
            StreamingBackend::Nc4(n) => n.writer.bytes_written(),
        }
    }

    /// Write an entire fixed-size variable directly to the sink.
    pub fn write_variable<T: NcWriteType>(&mut self, var: VariableId, values: &[T]) -> Result<()> {
        match &mut self.backend {
            StreamingBackend::Classic(c) => classic_write_full_var(c, var, values),
            #[cfg(feature = "netcdf4")]
            StreamingBackend::Nc4(n) => nc4_write_full_var(n, var, values),
        }
    }

    /// Write a contiguous N-D hyperslab `(origin, shape)` straight to the sink.
    pub fn write_slab<T: NcWriteType>(
        &mut self,
        var: VariableId,
        origin: &[u64],
        shape: &[u64],
        values: &[T],
    ) -> Result<()> {
        match &mut self.backend {
            StreamingBackend::Classic(c) => classic_write_slab(c, var, origin, shape, values),
            #[cfg(feature = "netcdf4")]
            StreamingBackend::Nc4(n) => nc4_write_slab(n, var, origin, shape, values),
        }
    }

    /// Write a contiguous N-D hyperslab `(origin, shape)` from raw native
    /// little-endian bytes without allocating an intermediate typed `Vec<T>`.
    pub fn write_slab_bytes(
        &mut self,
        var: VariableId,
        origin: &[u64],
        shape: &[u64],
        dtype: &NcType,
        le_bytes: &[u8],
    ) -> Result<()> {
        match &mut self.backend {
            StreamingBackend::Classic(c) => {
                classic_write_slab_bytes(c, var, origin, shape, dtype, le_bytes)
            }
            #[cfg(feature = "netcdf4")]
            StreamingBackend::Nc4(n) => {
                nc4_write_slab_bytes(n, var, origin, shape, dtype, le_bytes)
            }
        }
    }

    /// Write one record slice along leading dimension 0.
    pub fn write_record<T: NcWriteType>(
        &mut self,
        var: VariableId,
        record_index: u64,
        values: &[T],
    ) -> Result<()> {
        self.write_records(var, record_index, 1, values)
    }

    /// Write `count` consecutive records starting at `start_record` along
    /// leading dimension 0.
    pub fn write_records<T: NcWriteType>(
        &mut self,
        var: VariableId,
        start_record: u64,
        count: u64,
        values: &[T],
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let shape = self.record_slab_shape(var, count)?;
        let mut origin = vec![0u64; shape.len()];
        origin[0] = start_record;
        self.write_slab(var, &origin, &shape, values)
    }

    /// Write a single aligned HDF5 chunk directly (NetCDF-4 only).
    #[cfg(feature = "netcdf4")]
    pub fn write_chunk<T: NcWriteType>(
        &mut self,
        var: VariableId,
        chunk_coords: &[u64],
        values: &[T],
    ) -> Result<()> {
        let StreamingBackend::Nc4(n) = &mut self.backend else {
            return Err(Error::UnsupportedFeature(
                "chunk writes require NetCDF-4 format".into(),
            ));
        };
        let dtype = n
            .var_dtypes
            .get(var.0)
            .ok_or_else(|| Error::InvalidDefinition("invalid variable handle".into()))?;
        if *dtype != T::nc_type() {
            return Err(Error::TypeMismatch {
                expected: format!("{dtype:?}"),
                actual: format!("{:?}", T::nc_type()),
            });
        }
        if let Some(native_bytes) = T::native_le_bytes(values) {
            return self.write_chunk_bytes(var, chunk_coords, native_bytes);
        }
        let mut bytes = std::mem::take(&mut n.encode_scratch);
        bytes.clear();
        T::write_slice_le(values, &mut bytes);
        let res = self.write_chunk_bytes(var, chunk_coords, &bytes);
        if let StreamingBackend::Nc4(n) = &mut self.backend {
            n.encode_scratch = bytes;
        }
        res
    }

    /// Write raw native little-endian bytes for a single aligned HDF5 chunk.
    #[cfg(feature = "netcdf4")]
    pub fn write_chunk_bytes(
        &mut self,
        var: VariableId,
        chunk_coords: &[u64],
        native_le_bytes: &[u8],
    ) -> Result<()> {
        let StreamingBackend::Nc4(n) = &mut self.backend else {
            return Err(Error::UnsupportedFeature(
                "chunk writes require NetCDF-4 format".into(),
            ));
        };
        let ds_id = *n
            .var_ids
            .get(var.0)
            .ok_or_else(|| Error::InvalidDefinition("invalid variable handle".into()))?;
        let needs_transform = n.var_quantize.get(var.0).and_then(Option::as_ref).is_some()
            || n.var_byte_orders.get(var.0).copied() == Some(H5ByteOrder::BigEndian);
        if needs_transform {
            let mut buf = std::mem::take(&mut n.encode_scratch);
            let res = prepare_chunk_bytes_into(n, var.0, chunk_coords, native_le_bytes, &mut buf)
                .and_then(|()| {
                    n.writer
                        .write_chunk(ds_id, chunk_coords, &buf)
                        .map_err(hdf5_error_to_unsupported)
                });
            n.encode_scratch = buf;
            res?;
        } else {
            n.writer
                .write_chunk(ds_id, chunk_coords, native_le_bytes)
                .map_err(hdf5_error_to_unsupported)?;
        }
        sync_nc4_dim_extents_from_dataset(n, var.0, ds_id)
    }

    /// Parallel-compress and stream a batch of raw native-endian chunks.
    #[cfg(feature = "netcdf4")]
    pub fn write_chunks_bytes(
        &mut self,
        var: VariableId,
        chunks: &[(Vec<u64>, Vec<u8>)],
    ) -> Result<()> {
        let StreamingBackend::Nc4(n) = &mut self.backend else {
            return Err(Error::UnsupportedFeature(
                "chunk writes require NetCDF-4 format".into(),
            ));
        };
        let ds_id = *n
            .var_ids
            .get(var.0)
            .ok_or_else(|| Error::InvalidDefinition("invalid variable handle".into()))?;
        let needs_transform = n.var_quantize.get(var.0).and_then(Option::as_ref).is_some()
            || n.var_byte_orders.get(var.0).copied() == Some(H5ByteOrder::BigEndian);
        if needs_transform {
            let prepared = prepare_chunk_batch(n, var.0, chunks)?;
            n.writer
                .write_chunks(ds_id, &prepared)
                .map_err(hdf5_error_to_unsupported)?;
        } else {
            n.writer
                .write_chunks(ds_id, chunks)
                .map_err(hdf5_error_to_unsupported)?;
        }
        sync_nc4_dim_extents_from_dataset(n, var.0, ds_id)
    }

    /// Parallel-compress and stream raw native-endian chunks in bounded
    /// sub-batches whose uncompressed size stays at or below `max_batch_bytes`.
    /// Returns the number of flushed batches.
    #[cfg(feature = "netcdf4")]
    pub fn write_chunks_bytes_bounded(
        &mut self,
        var: VariableId,
        chunks: &[(Vec<u64>, Vec<u8>)],
        max_batch_bytes: usize,
    ) -> Result<usize> {
        let StreamingBackend::Nc4(n) = &mut self.backend else {
            return Err(Error::UnsupportedFeature(
                "chunk writes require NetCDF-4 format".into(),
            ));
        };
        let ds_id = *n
            .var_ids
            .get(var.0)
            .ok_or_else(|| Error::InvalidDefinition("invalid variable handle".into()))?;
        let needs_transform = n.var_quantize.get(var.0).and_then(Option::as_ref).is_some()
            || n.var_byte_orders.get(var.0).copied() == Some(H5ByteOrder::BigEndian);
        let batches = if needs_transform {
            if chunks.is_empty() {
                0
            } else {
                let chunk_bytes = chunks[0].1.len().max(1);
                let per_batch = (max_batch_bytes / chunk_bytes).max(1);
                let mut count = 0usize;
                for slice in chunks.chunks(per_batch) {
                    let prepared = prepare_chunk_batch(n, var.0, slice)?;
                    n.writer
                        .write_chunks(ds_id, &prepared)
                        .map_err(hdf5_error_to_unsupported)?;
                    count += 1;
                }
                count
            }
        } else {
            n.writer
                .write_chunks_bounded(ds_id, chunks, max_batch_bytes)
                .map_err(hdf5_error_to_unsupported)?
        };
        sync_nc4_dim_extents_from_dataset(n, var.0, ds_id)?;
        Ok(batches)
    }

    /// Compress and stream raw native-endian chunks in closed-loop bounded
    /// batches governed by a [`netcdf_planner::PlannedSession`].
    #[cfg(all(feature = "netcdf4", feature = "planner"))]
    pub fn write_chunks_bytes_with_session(
        &mut self,
        var: VariableId,
        chunks: &[(Vec<u64>, Vec<u8>)],
        session: &netcdf_planner::PlannedSession,
    ) -> Result<usize> {
        let StreamingBackend::Nc4(n) = &mut self.backend else {
            return Err(Error::UnsupportedFeature(
                "chunk writes require NetCDF-4 format".into(),
            ));
        };
        let ds_id = *n
            .var_ids
            .get(var.0)
            .ok_or_else(|| Error::InvalidDefinition("invalid variable handle".into()))?;
        let qvar = n.var_quantize.get(var.0).and_then(Option::as_ref);
        let byte_order = n
            .var_byte_orders
            .get(var.0)
            .copied()
            .unwrap_or(H5ByteOrder::LittleEndian);
        let batches = if qvar.is_some() || byte_order == H5ByteOrder::BigEndian {
            let dtype = &n.var_dtypes[var.0];
            let var_dims = &n.var_dims[var.0];
            let dim_extents = &n.dim_extents;
            let mut transform_err: Option<Error> = None;
            let res = n.writer.write_chunks_with_session_transform(
                ds_id,
                chunks,
                session,
                |coords, raw, out| {
                    let step = if let Some(qv) = qvar {
                        quantize_chunk_into_parts(
                            qv,
                            dtype,
                            var_dims,
                            dim_extents,
                            coords,
                            raw,
                            out,
                        )
                    } else {
                        out.clear();
                        out.extend_from_slice(raw);
                        Ok(())
                    }
                    .and_then(|()| maybe_swap_to_order(dtype, byte_order, out));
                    if let Err(err) = step {
                        transform_err = Some(err);
                        return Err(hdf5_writer::Error::InvalidDefinition(
                            "chunk encoding transform failed".into(),
                        ));
                    }
                    Ok(())
                },
            );
            if let Some(err) = transform_err {
                return Err(err);
            }
            res.map_err(hdf5_error_to_unsupported)?
        } else {
            n.writer
                .write_chunks_with_session(ds_id, chunks, session)
                .map_err(hdf5_error_to_unsupported)?
        };
        sync_nc4_dim_extents_from_dataset(n, var.0, ds_id)?;
        Ok(batches)
    }

    /// Stream an N-D hyperslab across bounded leading-axis windows governed by
    /// a [`netcdf_planner::PlannedSession`] on both Classic and NetCDF-4 sinks.
    #[cfg(feature = "planner")]
    pub fn write_slab_with_session<T: NcWriteType>(
        &mut self,
        var: VariableId,
        origin: &[u64],
        shape: &[u64],
        values: &[T],
        session: &netcdf_planner::PlannedSession,
    ) -> Result<usize> {
        if shape.is_empty() || origin.len() != shape.len() {
            return Err(Error::InvalidDefinition(
                "slab origin and shape must be non-empty and share the same rank".into(),
            ));
        }
        let expected = require_usize(
            checked_shape_elements(shape, "slab element count")?,
            "slab element count",
        )?;
        if values.len() != expected {
            return Err(Error::DataLengthMismatch {
                expected,
                actual: values.len(),
            });
        }
        if expected == 0 {
            return Ok(0);
        }
        let elem_bytes = u64::try_from(std::mem::size_of::<T>().max(1))
            .map_err(|_| Error::InvalidDefinition("element size overflow".into()))?;
        let row_elems = require_usize(
            checked_shape_elements(&shape[1..], "slab row element count")?,
            "slab row element count",
        )?;
        let plan = session
            .plan_wavefront(shape, elem_bytes, None, None, 1, Some(0), None, None)
            .map_err(|e| Error::InvalidDefinition(e.to_string()))?;
        let mut cur_step = plan
            .window_shape
            .first()
            .copied()
            .unwrap_or(shape[0])
            .clamp(1, shape[0]);
        let governor = session
            .governor_for(&plan, vec![1], vec![shape[0]], true)
            .map_err(|e| Error::InvalidDefinition(e.to_string()))?;

        let mut pos = 0u64;
        let mut windows = 0usize;
        while pos < shape[0] {
            let step = cur_step.min(shape[0] - pos).max(1);
            let mut sub_origin = origin.to_vec();
            sub_origin[0] = checked_add(origin[0], pos, "sub-slab origin")?;
            let mut sub_shape = shape.to_vec();
            sub_shape[0] = step;
            let start_idx = require_usize(pos, "sub-slab start")?
                .checked_mul(row_elems)
                .ok_or_else(|| Error::InvalidDefinition("sub-slab offset overflow".into()))?;
            let elem_count = require_usize(step, "sub-slab step")?
                .checked_mul(row_elems)
                .ok_or_else(|| Error::InvalidDefinition("sub-slab count overflow".into()))?;
            self.write_slab(
                var,
                &sub_origin,
                &sub_shape,
                &values[start_idx..start_idx + elem_count],
            )?;
            pos = checked_add(pos, step, "sub-slab advance")?;
            windows = windows.saturating_add(1);
            if pos < shape[0] {
                let est_ws = u128::from(
                    u64::try_from(elem_count)
                        .unwrap_or(u64::MAX)
                        .saturating_mul(elem_bytes),
                );
                if let Ok(adj) = session.step_governor_live(&governor, &[step], est_ws) {
                    if let Some(&next) = adj.next_batch.first() {
                        cur_step = next.clamp(1, shape[0]);
                    }
                }
            }
        }
        Ok(windows)
    }

    /// Stream an N-D NetCDF-4 hyperslab from raw native little-endian bytes
    /// using adaptive planner-governed windows.
    #[cfg(all(feature = "netcdf4", feature = "planner"))]
    pub fn write_slab_bytes_with_session(
        &mut self,
        var: VariableId,
        origin: &[u64],
        shape: &[u64],
        native_le_bytes: &[u8],
        session: &netcdf_planner::PlannedSession,
    ) -> Result<usize> {
        let StreamingBackend::Nc4(n) = &mut self.backend else {
            return Err(Error::UnsupportedFeature(
                "raw byte slab writes require NetCDF-4 format".into(),
            ));
        };
        let ds_id = *n
            .var_ids
            .get(var.0)
            .ok_or_else(|| Error::InvalidDefinition("invalid variable handle".into()))?;
        validate_nc4_slab_bounds(n, var, origin, shape, native_le_bytes.len())?;
        if shape.contains(&0) {
            return Ok(0);
        }
        let elem_size = n.var_dtypes[var.0].size()?;
        let is_chunked = n.var_chunked[var.0];
        let mut owned_bytes = prepare_nc4_slab_bytes(n, var.0, origin, shape, native_le_bytes)?;
        let bytes: &[u8] = owned_bytes.as_deref().unwrap_or(native_le_bytes);
        let result = if is_chunked {
            n.writer
                .write_slab_with_session(ds_id, origin, shape, bytes, session)
                .map_err(hdf5_error_to_unsupported)
        } else {
            let full_shape: Vec<u64> = n.var_dims[var.0]
                .iter()
                .map(|did| n.dim_extents[did.0])
                .collect();
            write_nc4_contiguous_slab(
                &mut n.writer,
                ds_id,
                elem_size,
                &full_shape,
                origin,
                shape,
                bytes,
            )
            .map(|()| 1)
        };
        if let Some(buf) = owned_bytes.take() {
            n.encode_scratch = buf;
        }
        let windows = result?;
        sync_nc4_dim_extents_from_dataset(n, var.0, ds_id)?;
        Ok(windows)
    }

    /// Stream `count` consecutive records starting at `start_record` along
    /// leading dimension 0 using adaptive planner-governed windows.
    #[cfg(feature = "planner")]
    pub fn write_records_with_session<T: NcWriteType>(
        &mut self,
        var: VariableId,
        start_record: u64,
        count: u64,
        values: &[T],
        session: &netcdf_planner::PlannedSession,
    ) -> Result<usize> {
        if count == 0 {
            return Ok(0);
        }
        let shape = self.record_slab_shape(var, count)?;
        let mut origin = vec![0u64; shape.len()];
        origin[0] = start_record;
        self.write_slab_with_session(var, &origin, &shape, values, session)
    }

    fn record_slab_shape(&self, var: VariableId, count: u64) -> Result<Vec<u64>> {
        match &self.backend {
            StreamingBackend::Classic(c) => {
                let pv = c
                    .vars
                    .get(var.0)
                    .ok_or_else(|| Error::InvalidDefinition("invalid variable handle".into()))?;
                if pv.def.dim_ids.is_empty() {
                    return Err(Error::InvalidDefinition(
                        "scalar variables cannot be written by record".into(),
                    ));
                }
                let mut s = Vec::with_capacity(pv.def.dim_ids.len());
                s.push(count);
                for &did in pv.def.dim_ids.iter().skip(1) {
                    s.push(c.dim_sizes[did.0].0);
                }
                Ok(s)
            }
            #[cfg(feature = "netcdf4")]
            StreamingBackend::Nc4(n) => {
                let dims = n
                    .var_dims
                    .get(var.0)
                    .ok_or_else(|| Error::InvalidDefinition("invalid variable handle".into()))?;
                if dims.is_empty() {
                    return Err(Error::InvalidDefinition(
                        "scalar variables cannot be written by record".into(),
                    ));
                }
                let mut s = Vec::with_capacity(dims.len());
                s.push(count);
                for &did in dims.iter().skip(1) {
                    s.push(n.dim_extents[did.0]);
                }
                Ok(s)
            }
        }
    }

    /// Finalize record counts / B-tree indexes / superblock, flush, and return `W`.
    pub fn finish(self) -> Result<W> {
        match self.backend {
            StreamingBackend::Classic(mut c) => {
                flush_deferred_classic_prefill(&mut c)?;
                let last_fixed_end =
                    c.vars
                        .iter()
                        .filter(|v| !v.is_record)
                        .try_fold(0u64, |acc, v| {
                            Ok::<u64, Error>(acc.max(checked_add(
                                v.begin,
                                v.layout_vsize,
                                "fixed variable end",
                            )?))
                        })?;
                let record_end = if let Some(record_data_start) =
                    c.vars.iter().filter(|v| v.is_record).map(|v| v.begin).min()
                {
                    checked_add(
                        record_data_start,
                        checked_mul_u64(
                            c.num_records,
                            c.record_stride,
                            "classic record byte extent",
                        )?,
                        "classic record end",
                    )?
                } else {
                    0
                };
                let required_end = c.cursor.max(last_fixed_end).max(record_end);
                let current_len = c.sink.seek(SeekFrom::End(0))?;
                if current_len < required_end {
                    write_zero_padding(&mut c.sink, required_end - current_len)?;
                    c.cursor = required_end;
                }
                if matches!(c.format, NcFormat::Classic | NcFormat::Offset64) {
                    require_u32(c.num_records, "record count")?;
                }
                c.sink.seek(SeekFrom::Start(4))?;
                let mut buf = Vec::with_capacity(8);
                write_count(&mut buf, c.format, c.num_records)?;
                c.sink.write_all(&buf)?;
                c.sink.flush()?;
                Ok(c.sink)
            }
            #[cfg(feature = "netcdf4")]
            StreamingBackend::Nc4(mut n) => {
                // Hidden unlimited dimension scales stay unallocated (`SIZE 0, OFFSET HADDR_UNDEF`):
                // update only their logical dataspace extent to match the final dimension size.
                for (dim_id, scale_id) in n.hidden_unlimited_scales {
                    let final_len = n.dim_extents[dim_id.0];
                    if final_len > 0 {
                        n.writer
                            .set_dataset_shape(scale_id, &[final_len])
                            .map_err(hdf5_error_to_unsupported)?;
                    }
                }
                // Sync all datasets that share an unlimited dimension to the max
                // observed extent along that dimension.
                for (var_idx, &ds_id) in n.var_ids.iter().enumerate() {
                    let target_shape: Vec<u64> = n.var_dims[var_idx]
                        .iter()
                        .map(|did| n.dim_extents[did.0])
                        .collect();
                    if target_shape
                        != n.writer
                            .current_shape(ds_id)
                            .map_err(hdf5_error_to_unsupported)?
                    {
                        n.writer
                            .set_dataset_shape(ds_id, &target_shape)
                            .map_err(hdf5_error_to_unsupported)?;
                    }
                }
                n.writer.finish().map_err(hdf5_error_to_unsupported)
            }
        }
    }

    /// Finalize metadata, flush, and verify superblock, object-header, and
    /// Fletcher-32 checksums before returning `W`.
    pub fn finish_verified(self) -> Result<W>
    where
        W: std::io::Read + Send + 'static,
    {
        #[cfg(feature = "netcdf4")]
        let archival_profile = self.archival_profile;
        let format = self.format;
        match self.backend {
            StreamingBackend::Classic(_) => {
                let mut sink = self.finish()?;
                sink.seek(SeekFrom::Start(0))?;
                let mut hdr = [0u8; 4];
                sink.read_exact(&mut hdr)?;
                let expected = match format {
                    NcFormat::Classic => *b"CDF\x01",
                    NcFormat::Offset64 => *b"CDF\x02",
                    NcFormat::Cdf5 => *b"CDF\x05",
                    _ => unreachable!(),
                };
                if hdr != expected {
                    return Err(Error::InvalidDefinition(format!(
                        "classic header verification failed: expected {expected:?}, got {hdr:?}"
                    )));
                }
                Ok(sink)
            }
            #[cfg(feature = "netcdf4")]
            StreamingBackend::Nc4(_) => {
                let sink = self.finish()?;
                let (sink, _report) = hdf5_writer::archival::verify_owned_read_seek(
                    sink,
                    archival_profile.as_ref().map(|p| &p.hdf5),
                )
                .map_err(hdf5_error_to_unsupported)?;
                Ok(sink)
            }
        }
    }
}

fn select_streaming_format(builder: &NcFileBuilder, options: NcWriteOptions) -> Result<NcFormat> {
    if let Some(profile) = builder.archival_profile() {
        profile.validate_write_format(options.format)?;
    }
    match options.format {
        NcWriteFormat::Nc4 => Ok(NcFormat::Nc4),
        NcWriteFormat::Nc4Classic => Ok(NcFormat::Nc4Classic),
        NcWriteFormat::Classic => Ok(NcFormat::Classic),
        NcWriteFormat::Offset64 => Ok(NcFormat::Offset64),
        NcWriteFormat::Cdf5 => Ok(NcFormat::Cdf5),
        NcWriteFormat::AutoClassic => promote_classic_format(builder.requires_cdf5(), |fmt| {
            validate_classic_schema(builder, fmt)?;
            let _ = plan_classic_layout(builder, fmt, 0)?;
            Ok(())
        }),
    }
}

fn validate_classic_schema(builder: &NcFileBuilder, format: NcFormat) -> Result<()> {
    let unlimited_count = builder.dimensions.iter().filter(|d| d.is_unlimited).count();
    if unlimited_count > 1 {
        return Err(Error::RequiresNetcdf4 {
            reason: "classic NetCDF supports at most one unlimited dimension".into(),
        });
    }
    if format != NcFormat::Cdf5 && builder.requires_cdf5() {
        return Err(Error::FormatCapacityExceeded {
            reason: "CDF-5 is required for unsigned/64-bit integer or 64-bit count schema".into(),
        });
    }
    validate_root_only_names(builder)?;
    for attr in &builder.attributes {
        validate_classic_attr_value(&attr.value)?;
    }
    for var in &builder.variables {
        if var.storage.has_nc4_options() {
            return Err(Error::RequiresNetcdf4 {
                reason: format!("variable '{}' uses NetCDF-4 storage options", var.name),
            });
        }
        for attr in &var.attributes {
            validate_classic_attr_value(&attr.value)?;
        }
        validate_classic_type(&var.dtype)?;
        if var
            .dim_ids
            .iter()
            .skip(1)
            .any(|id| builder.dimensions[id.0].is_unlimited)
        {
            return Err(Error::InvalidDefinition(format!(
                "record dimension must be first for variable '{}'",
                var.name
            )));
        }
    }
    Ok(())
}

fn init_classic_stream<W: Write + Seek>(
    mut sink: W,
    builder: &NcFileBuilder,
    format: NcFormat,
    classic_prefill: ClassicPrefillConfig,
) -> Result<ClassicStreamingState<W>> {
    validate_classic_schema(builder, format)?;
    let (vars, header) = plan_classic_layout(builder, format, 0)?;
    let record_stride = vars
        .iter()
        .filter(|v| v.is_record)
        .try_fold(0u64, |acc, v| {
            checked_add(acc, v.layout_vsize, "record stride")
        })?;
    let header_len = u64::try_from(header.len())
        .map_err(|_| Error::InvalidDefinition("classic header length overflow".into()))?;
    let data_start = builder.layout_hints.classic_data_start(header_len)?;
    sink.seek(SeekFrom::Start(0))?;
    sink.write_all(&header)?;
    if data_start > header_len {
        write_zero_padding(&mut sink, data_start - header_len)?;
    }

    let eager_prefill = classic_prefill.strategy == ClassicPrefillStrategy::Eager
        || classic_prefill.max_tracked_spans == 0;
    // Track layout offset separately from physical cursor so deferred variables
    // skip upfront full-region prefill writes without zero-filling over their
    // payloads when alignment padding precedes later variables.
    let mut cursor = data_start;
    let mut expected_end = data_start;
    let mut fill_buf = Vec::new();
    let mut fill_buf_pattern = Vec::new();
    let mut fixed_prefill = Vec::with_capacity(vars.len());
    for var in &vars {
        if !var.is_record {
            if var.begin > expected_end {
                sink.seek(SeekFrom::Start(expected_end))?;
                write_zero_padding(&mut sink, var.begin - expected_end)?;
                cursor = cursor.max(var.begin);
            }
            let var_end = checked_add(var.begin, var.layout_vsize, "fixed variable end")?;
            let needs_fill = effective_fill_mode(builder.fill_mode, &var.def) != NcFillMode::NoFill
                && var.layout_vsize > 0;
            if needs_fill && eager_prefill {
                let pattern = variable_fill_pattern(&var.def)?;
                write_classic_fill_region(
                    &mut sink,
                    var.begin,
                    var.layout_vsize,
                    &pattern,
                    &mut fill_buf,
                    &mut fill_buf_pattern,
                )?;
                cursor = cursor.max(var_end);
                fixed_prefill.push(FixedPrefillState::Done);
            } else if needs_fill {
                fixed_prefill.push(FixedPrefillState::Deferred {
                    layout_vsize: var.layout_vsize,
                    written_spans: Vec::new(),
                });
            } else {
                fixed_prefill.push(FixedPrefillState::Done);
            }
            expected_end = expected_end.max(var_end);
        } else {
            fixed_prefill.push(FixedPrefillState::Done);
        }
    }
    if let Some(first_rec) = vars.iter().find(|v| v.is_record) {
        if first_rec.begin > expected_end {
            sink.seek(SeekFrom::Start(expected_end))?;
            write_zero_padding(&mut sink, first_rec.begin - expected_end)?;
            cursor = cursor.max(first_rec.begin);
        }
    }
    let dim_sizes = builder
        .dimensions
        .iter()
        .map(|d| (d.size, d.is_unlimited))
        .collect();
    let _ = variable_is_record;
    let vars = vars.into_iter().map(PlannedVar::into_owned).collect();
    Ok(ClassicStreamingState {
        sink,
        format,
        num_records: 0,
        record_stride,
        cursor,
        file_fill_mode: builder.fill_mode,
        dim_sizes,
        vars,
        fixed_prefill,
        classic_prefill,
        fill_buf,
        fill_buf_pattern,
        encode_scratch: Vec::new(),
    })
}

fn write_classic_fill_region<W: Write + Seek>(
    sink: &mut W,
    offset: u64,
    byte_len: u64,
    pattern: &[u8],
    fill_buf: &mut Vec<u8>,
    fill_buf_pattern: &mut Vec<u8>,
) -> Result<()> {
    let unit = pattern.len().max(1);
    let block_len = (STREAM_SCRATCH_BYTES / unit).max(1).saturating_mul(unit);
    if fill_buf.len() != block_len || fill_buf_pattern.as_slice() != pattern {
        fill_buf.resize(block_len, 0);
        if pattern.is_empty() {
            fill_buf.fill(0);
        } else {
            crate::fill_slice_repeating(fill_buf, pattern);
        }
        fill_buf_pattern.clear();
        fill_buf_pattern.extend_from_slice(pattern);
    }
    sink.seek(SeekFrom::Start(offset))?;
    let mut remaining = byte_len;
    while remaining > 0 {
        let step = require_usize(
            remaining.min(u64::try_from(fill_buf.len()).unwrap_or(u64::MAX)),
            "classic fill write step",
        )?;
        sink.write_all(&fill_buf[..step])?;
        remaining -= u64::try_from(step)
            .map_err(|_| Error::InvalidDefinition("classic fill step overflow".into()))?;
    }
    Ok(())
}

fn write_raw_be_chunked<W: Write>(
    sink: &mut W,
    scratch: &mut Vec<u8>,
    elem_size: usize,
    raw_bytes: &[u8],
    is_already_be: bool,
) -> Result<()> {
    if raw_bytes.is_empty() {
        return Ok(());
    }
    if elem_size <= 1 || is_already_be {
        sink.write_all(raw_bytes)?;
        return Ok(());
    }
    let chunk_bytes = (STREAM_SCRATCH_BYTES / elem_size)
        .max(1)
        .saturating_mul(elem_size);
    for chunk in raw_bytes.chunks(chunk_bytes) {
        scratch.clear();
        scratch.reserve(chunk.len());
        let written = netcdf_core::byteswap::copy_swap_endian_uninit(
            chunk,
            &mut scratch.spare_capacity_mut()[..chunk.len()],
            elem_size,
        );
        // SAFETY: `copy_swap_endian_uninit` initializes all `written == chunk.len()` bytes.
        unsafe {
            scratch.set_len(written);
        }
        sink.write_all(scratch)?;
    }
    Ok(())
}

#[cfg(test)]
fn write_values_be_chunked<W: Write, T: NcWriteType>(
    sink: &mut W,
    scratch: &mut Vec<u8>,
    values: &[T],
) -> Result<()> {
    if values.is_empty() {
        return Ok(());
    }
    if std::mem::size_of::<T>() == 1 || cfg!(target_endian = "big") {
        // SAFETY: all `NcWriteType` implementors are primitive scalars without padding.
        let bytes = unsafe {
            std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
        };
        sink.write_all(bytes)?;
        return Ok(());
    }
    let elem_size = std::mem::size_of::<T>().max(1);
    let chunk_elems = (STREAM_SCRATCH_BYTES / elem_size).max(1);
    for chunk in values.chunks(chunk_elems) {
        scratch.clear();
        T::write_slice_be(chunk, scratch);
        sink.write_all(scratch)?;
    }
    Ok(())
}

fn classic_write_full_var<W: Write + Seek, T: NcWriteType>(
    state: &mut ClassicStreamingState<W>,
    var: VariableId,
    values: &[T],
) -> Result<()> {
    let pv = state
        .vars
        .get(var.0)
        .ok_or_else(|| Error::InvalidDefinition("invalid variable handle".into()))?;
    if pv.is_record {
        let rank = pv.def.dim_ids.len();
        let rec_elems = pv.def.dim_ids.iter().skip(1).try_fold(1u64, |acc, did| {
            checked_mul_u64(acc, state.dim_sizes[did.0].0, "rec elems")
        })?;
        if rec_elems == 0 {
            return Ok(());
        }
        let val_len = u64::try_from(values.len())
            .map_err(|_| Error::InvalidDefinition("value count overflow".into()))?;
        if val_len % rec_elems != 0 {
            return Err(Error::DataLengthMismatch {
                expected: require_usize((val_len / rec_elems + 1) * rec_elems, "record elems")?,
                actual: values.len(),
            });
        }
        let count = val_len / rec_elems;
        let mut shape = Vec::with_capacity(rank);
        shape.push(count);
        for &did in pv.def.dim_ids.iter().skip(1) {
            shape.push(state.dim_sizes[did.0].0);
        }
        let origin = vec![0u64; rank];
        return classic_write_slab(state, var, &origin, &shape, values);
    }
    let shape: Vec<u64> = pv
        .def
        .dim_ids
        .iter()
        .map(|did| state.dim_sizes[did.0].0)
        .collect();
    let origin = vec![0u64; shape.len()];
    classic_write_slab(state, var, &origin, &shape, values)
}

fn classic_write_slab<W: Write + Seek, T: NcWriteType>(
    state: &mut ClassicStreamingState<W>,
    var: VariableId,
    origin: &[u64],
    shape: &[u64],
    values: &[T],
) -> Result<()> {
    let dtype = T::nc_type();
    if let Some(le_bytes) = T::native_le_bytes(values) {
        return classic_write_slab_raw(state, var, origin, shape, &dtype, le_bytes, false);
    }
    let mut be_bytes = Vec::with_capacity(std::mem::size_of_val(values));
    T::write_slice_be(values, &mut be_bytes);
    classic_write_slab_raw(state, var, origin, shape, &dtype, &be_bytes, true)
}

fn classic_write_slab_bytes<W: Write + Seek>(
    state: &mut ClassicStreamingState<W>,
    var: VariableId,
    origin: &[u64],
    shape: &[u64],
    dtype: &NcType,
    le_bytes: &[u8],
) -> Result<()> {
    classic_write_slab_raw(state, var, origin, shape, dtype, le_bytes, false)
}

fn classic_write_slab_raw<W: Write + Seek>(
    state: &mut ClassicStreamingState<W>,
    var: VariableId,
    origin: &[u64],
    shape: &[u64],
    dtype: &NcType,
    raw_bytes: &[u8],
    is_already_be: bool,
) -> Result<()> {
    let pv = state
        .vars
        .get(var.0)
        .ok_or_else(|| Error::InvalidDefinition("invalid variable handle".into()))?
        .clone();
    if pv.def.dtype != *dtype {
        return Err(Error::TypeMismatch {
            expected: format!("{:?}", pv.def.dtype),
            actual: format!("{dtype:?}"),
        });
    }
    let rank = pv.def.dim_ids.len();
    if origin.len() != rank || shape.len() != rank {
        return Err(Error::InvalidDefinition(format!(
            "slab rank mismatch for variable '{}': expected {rank}",
            pv.def.name
        )));
    }
    let expected_elems = require_usize(
        checked_shape_elements(shape, "slab element count")?,
        "slab element count",
    )?;
    let elem_size = pv.def.dtype.size()?;
    let expected_bytes = checked_mul_usize(expected_elems, elem_size, "slab byte size")?;
    if raw_bytes.len() != expected_bytes {
        return Err(Error::DataLengthMismatch {
            expected: expected_elems,
            actual: raw_bytes.len() / elem_size.max(1),
        });
    }
    let start_axis = usize::from(pv.is_record);
    if pv.is_record {
        let _ = checked_add(origin[0], shape[0], "record end")?;
    }
    for (d, &did) in pv.def.dim_ids.iter().enumerate().skip(start_axis) {
        check_slab_axis_bound(d, origin[d], shape[d], state.dim_sizes[did.0].0)?;
    }
    if expected_elems == 0 {
        return Ok(());
    }

    let elem_u64 = u64::try_from(elem_size)
        .map_err(|_| Error::InvalidDefinition("element size overflow".into()))?;

    if pv.is_record {
        let rec_start = origin[0];
        let rec_count = shape[0];
        let rec_end = checked_add(rec_start, rec_count, "record end")?;
        let trailing_dims: Vec<u64> = pv
            .def
            .dim_ids
            .iter()
            .skip(1)
            .map(|did| state.dim_sizes[did.0].0)
            .collect();
        let slab_rec_elems = require_usize(
            checked_shape_elements(&shape[1..], "record slab elems")?,
            "record slab elems",
        )?;
        let slab_rec_bytes = checked_mul_usize(slab_rec_elems, elem_size, "record slab bytes")?;
        let full_rec_cover = origin[1..].iter().all(|&o| o == 0) && shape[1..] == trailing_dims;
        let pad_len = pv.layout_vsize - pv.record_slab_len;
        let no_fill = effective_fill_mode(state.file_fill_mode, &pv.def) == NcFillMode::NoFill;
        let fill_pat = if pad_len > 0 && !no_fill {
            variable_fill_pattern(&pv.def)?
        } else {
            Vec::new()
        };

        if rec_end > state.num_records {
            // Prefill every newly initialized record (old_num_records..rec_end)
            // across all Fill-mode record variables, skipping only full-record
            // overwrites belonging to the current variable write.
            let old_records = state.num_records;
            let fill_specs: Vec<(u64, u64, bool, Vec<u8>)> = state
                .vars
                .iter()
                .filter(|rv| {
                    rv.is_record
                        && effective_fill_mode(state.file_fill_mode, &rv.def) != NcFillMode::NoFill
                })
                .map(|rv| {
                    let is_self_full = full_rec_cover && rv.def.name == pv.def.name;
                    Ok((
                        rv.begin,
                        rv.layout_vsize,
                        is_self_full,
                        variable_fill_pattern(&rv.def)?,
                    ))
                })
                .collect::<Result<_>>()?;
            for r in old_records..rec_end {
                let rec_offset = checked_mul_u64(r, state.record_stride, "rec off")?;
                for &(begin, vsize, is_self_full, ref pat) in &fill_specs {
                    if r >= rec_start && is_self_full {
                        continue;
                    }
                    let pos = checked_add(begin, rec_offset, "rec pos")?;
                    write_classic_fill_region(
                        &mut state.sink,
                        pos,
                        vsize,
                        pat,
                        &mut state.fill_buf,
                        &mut state.fill_buf_pattern,
                    )?;
                    let end_pos = checked_add(pos, vsize, "record end")?;
                    state.cursor = state.cursor.max(end_pos);
                }
            }
            state.num_records = rec_end;
        }

        for r in 0..rec_count {
            let rec_idx = rec_start + r;
            let rec_base = checked_add(
                pv.begin,
                checked_mul_u64(rec_idx, state.record_stride, "record stride")?,
                "record address",
            )?;
            let src_start = require_usize(r, "record index")?.saturating_mul(slab_rec_bytes);
            let rec_bytes = &raw_bytes[src_start..src_start + slab_rec_bytes];
            if full_rec_cover {
                state.sink.seek(SeekFrom::Start(rec_base))?;
                write_raw_be_chunked(
                    &mut state.sink,
                    &mut state.encode_scratch,
                    elem_size,
                    rec_bytes,
                    is_already_be,
                )?;
                if pad_len > 0 {
                    write_fill_padding(&mut state.sink, pad_len, &fill_pat)?;
                }
            } else {
                write_strided_rows_raw_be(
                    &mut state.sink,
                    &mut state.encode_scratch,
                    rec_base,
                    &trailing_dims,
                    &origin[1..],
                    &shape[1..],
                    elem_u64,
                    elem_size,
                    rec_bytes,
                    is_already_be,
                )?;
            }
            let end_pos = checked_add(rec_base, pv.layout_vsize, "record end")?;
            state.cursor = state.cursor.max(end_pos);
        }
        return Ok(());
    }

    let full_shape: Vec<u64> = pv
        .def
        .dim_ids
        .iter()
        .map(|did| state.dim_sizes[did.0].0)
        .collect();
    if rank == 0 || (origin.iter().all(|&o| o == 0) && shape == full_shape) {
        state.fixed_prefill[var.0] = FixedPrefillState::Done;
        state.sink.seek(SeekFrom::Start(pv.begin))?;
        write_raw_be_chunked(
            &mut state.sink,
            &mut state.encode_scratch,
            elem_size,
            raw_bytes,
            is_already_be,
        )?;
        let pad_len = pv.layout_vsize - pv.fixed_data_len;
        if pad_len > 0 {
            let pat = if effective_fill_mode(state.file_fill_mode, &pv.def) == NcFillMode::NoFill {
                Vec::new()
            } else {
                variable_fill_pattern(&pv.def)?
            };
            write_fill_padding(&mut state.sink, pad_len, &pat)?;
        }
    } else {
        record_or_materialize_fixed_slab_prefill(
            state,
            var.0,
            &pv,
            &full_shape,
            origin,
            shape,
            elem_u64,
        )?;
        write_strided_rows_raw_be(
            &mut state.sink,
            &mut state.encode_scratch,
            pv.begin,
            &full_shape,
            origin,
            shape,
            elem_u64,
            elem_size,
            raw_bytes,
            is_already_be,
        )?;
    }
    state.cursor = state
        .cursor
        .max(checked_add(pv.begin, pv.layout_vsize, "fixed end")?);
    Ok(())
}

fn insert_written_span(
    spans: &mut Vec<(u64, u64)>,
    start: u64,
    end: u64,
    max_spans: usize,
) -> bool {
    if start >= end {
        return true;
    }
    let len = spans.len();
    if len > 0 {
        let last = spans[len - 1];
        if start > last.1 {
            if len >= max_spans {
                return false;
            }
            spans.push((start, end));
            return true;
        }
        if (len == 1 || start > spans[len - 2].1) && start <= last.1 && end >= last.0 {
            let last_mut = &mut spans[len - 1];
            last_mut.0 = last_mut.0.min(start);
            last_mut.1 = last_mut.1.max(end);
            return true;
        }
    }
    let idx = spans.partition_point(|&(s, _)| s < start);
    let merge_left = idx > 0 && spans[idx - 1].1 >= start;
    let first = if merge_left { idx - 1 } else { idx };
    let mut merged_start = if merge_left {
        spans[first].0.min(start)
    } else {
        start
    };
    let mut merged_end = end;
    let mut scan = first;
    while scan < spans.len() && spans[scan].0 <= merged_end {
        merged_start = merged_start.min(spans[scan].0);
        merged_end = merged_end.max(spans[scan].1);
        scan += 1;
    }
    let removed = scan - first;
    if removed == 0 && spans.len() >= max_spans {
        return false;
    }
    spans.splice(first..scan, std::iter::once((merged_start, merged_end)));
    true
}

fn materialize_fixed_prefill_gaps<W: Write + Seek>(
    sink: &mut W,
    fill_buf: &mut Vec<u8>,
    fill_buf_pattern: &mut Vec<u8>,
    cursor: &mut u64,
    pv: &PlannedVar<'_>,
    layout_vsize: u64,
    written_spans: &[(u64, u64)],
) -> Result<()> {
    let pattern = variable_fill_pattern(&pv.def)?;
    let mut pos = 0u64;
    for &(span_start, span_end) in written_spans {
        let clamped_start = span_start.min(layout_vsize);
        if pos < clamped_start {
            let offset = checked_add(pv.begin, pos, "prefill gap offset")?;
            let len = clamped_start - pos;
            write_classic_fill_region(sink, offset, len, &pattern, fill_buf, fill_buf_pattern)?;
            *cursor = (*cursor).max(checked_add(offset, len, "prefill gap end")?);
        }
        pos = pos.max(span_end.min(layout_vsize));
    }
    if pos < layout_vsize {
        let offset = checked_add(pv.begin, pos, "prefill tail offset")?;
        let len = layout_vsize - pos;
        write_classic_fill_region(sink, offset, len, &pattern, fill_buf, fill_buf_pattern)?;
        *cursor = (*cursor).max(checked_add(offset, len, "prefill tail end")?);
    }
    Ok(())
}

fn flush_deferred_classic_prefill<W: Write + Seek>(
    state: &mut ClassicStreamingState<W>,
) -> Result<()> {
    for (idx, pv) in state.vars.iter().enumerate() {
        let prev = std::mem::replace(&mut state.fixed_prefill[idx], FixedPrefillState::Done);
        if let FixedPrefillState::Deferred {
            layout_vsize,
            written_spans,
        } = prev
        {
            materialize_fixed_prefill_gaps(
                &mut state.sink,
                &mut state.fill_buf,
                &mut state.fill_buf_pattern,
                &mut state.cursor,
                pv,
                layout_vsize,
                &written_spans,
            )?;
        }
    }
    Ok(())
}

fn record_or_materialize_fixed_slab_prefill<W: Write + Seek>(
    state: &mut ClassicStreamingState<W>,
    var_idx: usize,
    pv: &PlannedVar<'_>,
    full_shape: &[u64],
    origin: &[u64],
    slab_shape: &[u64],
    elem_u64: u64,
) -> Result<()> {
    let max_spans = state.classic_prefill.max_tracked_spans;
    let FixedPrefillState::Deferred {
        layout_vsize,
        written_spans,
    } = &mut state.fixed_prefill[var_idx]
    else {
        return Ok(());
    };
    let rank = full_shape.len();
    let dst_strides = row_major_strides(full_shape, "classic prefill stride")?;
    // Coalesce trailing axes that cover full extent so contiguous slabs record as 1 span.
    let mut split_axis = rank;
    while split_axis > 0
        && origin[split_axis - 1] == 0
        && slab_shape[split_axis - 1] == full_shape[split_axis - 1]
    {
        split_axis -= 1;
    }
    let contig_axis = split_axis.saturating_sub(1);
    let contig_bytes = checked_mul_u64(
        checked_mul_u64(
            slab_shape[contig_axis],
            dst_strides[contig_axis],
            "classic prefill contig elems",
        )?,
        elem_u64,
        "classic prefill contig bytes",
    )?;
    let outer_elems = if contig_axis == 0 {
        1
    } else {
        require_usize(
            checked_shape_elements(&slab_shape[..contig_axis], "classic prefill outer")?,
            "classic prefill outer",
        )?
    };
    let mut coords = vec![0u64; contig_axis];
    let mut overflowed = false;
    for outer_idx in 0..outer_elems {
        let mut start_elem = checked_mul_u64(
            origin[contig_axis],
            dst_strides[contig_axis],
            "classic prefill start elem",
        )?;
        for d in 0..contig_axis {
            start_elem = checked_add(
                start_elem,
                checked_mul_u64(origin[d] + coords[d], dst_strides[d], "classic prefill off")?,
                "classic prefill off",
            )?;
        }
        let start_byte = checked_mul_u64(start_elem, elem_u64, "classic prefill start byte")?;
        let end_byte = checked_add(start_byte, contig_bytes, "classic prefill end byte")?;
        if !insert_written_span(written_spans, start_byte, end_byte, max_spans) {
            overflowed = true;
            break;
        }
        if outer_idx + 1 < outer_elems {
            for d in (0..contig_axis).rev() {
                coords[d] += 1;
                if coords[d] < slab_shape[d] {
                    break;
                }
                coords[d] = 0;
            }
        }
    }
    if overflowed {
        let layout_vsize = *layout_vsize;
        let spans = std::mem::take(written_spans);
        state.fixed_prefill[var_idx] = FixedPrefillState::Done;
        materialize_fixed_prefill_gaps(
            &mut state.sink,
            &mut state.fill_buf,
            &mut state.fill_buf_pattern,
            &mut state.cursor,
            pv,
            layout_vsize,
            &spans,
        )?;
    }
    Ok(())
}

fn check_slab_axis_bound(d: usize, origin: u64, len: u64, dim_size: u64) -> Result<()> {
    let end = checked_add(origin, len, "slab end")?;
    if end > dim_size {
        return Err(Error::InvalidDefinition(format!(
            "slab range {origin}..{end} exceeds dimension {d} size {dim_size}"
        )));
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal classic strided row writer"
)]
fn write_strided_rows_raw_be<W: Write + Seek>(
    sink: &mut W,
    scratch: &mut Vec<u8>,
    base_addr: u64,
    full_shape: &[u64],
    origin: &[u64],
    slab_shape: &[u64],
    elem_u64: u64,
    elem_size: usize,
    raw_bytes: &[u8],
    is_already_be: bool,
) -> Result<()> {
    let rank = full_shape.len();
    for d in 0..rank {
        check_slab_axis_bound(d, origin[d], slab_shape[d], full_shape[d])?;
    }
    if rank == 0 {
        sink.seek(SeekFrom::Start(base_addr))?;
        return write_raw_be_chunked(sink, scratch, elem_size, raw_bytes, is_already_be);
    }
    let dst_strides = row_major_strides(full_shape, "classic dst stride")?;
    let src_strides = row_major_strides(slab_shape, "classic src stride")?;
    let row_elems = require_usize(slab_shape[rank - 1], "row elems")?;
    let row_bytes = checked_mul_usize(row_elems, elem_size, "row bytes")?;
    let outer = require_usize(
        checked_shape_elements(&slab_shape[..rank - 1], "outer rows")?,
        "outer rows",
    )?;
    let mut coords = vec![0u64; rank - 1];
    for row_idx in 0..outer {
        let mut src_elem = 0u64;
        let mut dst_elem = origin[rank - 1];
        for d in 0..rank - 1 {
            src_elem = checked_add(
                src_elem,
                checked_mul_u64(coords[d], src_strides[d], "src off")?,
                "src off",
            )?;
            dst_elem = checked_add(
                dst_elem,
                checked_mul_u64(origin[d] + coords[d], dst_strides[d], "dst off")?,
                "dst off",
            )?;
        }
        let src_byte = require_usize(src_elem, "src elem")
            .and_then(|e| checked_mul_usize(e, elem_size, "src byte"))?;
        let dst_addr = checked_add(
            base_addr,
            checked_mul_u64(dst_elem, elem_u64, "dst byte")?,
            "dst addr",
        )?;
        sink.seek(SeekFrom::Start(dst_addr))?;
        write_raw_be_chunked(
            sink,
            scratch,
            elem_size,
            &raw_bytes[src_byte..src_byte + row_bytes],
            is_already_be,
        )?;
        if row_idx + 1 < outer {
            netcdf_core::advance_row_major_coords(&mut coords, &slab_shape[..rank - 1]);
        }
    }
    Ok(())
}

#[cfg(feature = "netcdf4")]
pub(crate) fn hidden_dimension_scale_def(
    name: &str,
    size: u64,
    dim_id: i32,
    is_unlimited: bool,
) -> Result<StreamingDatasetDef> {
    let mut def = StreamingDatasetDef::typed::<i32>(name, vec![size])
        .unallocated()
        .fill_time(hdf5_writer::FillTime::Never)
        .attribute(H5AttributeBuilder::fixed_string("CLASS", "DIMENSION_SCALE"))
        .attribute(H5AttributeBuilder::fixed_string(
            "NAME",
            format_hidden_scale_name(size),
        ))
        .attribute(
            H5AttributeBuilder::scalar("_Netcdf4Dimid", dim_id)
                .map_err(hdf5_error_to_unsupported)?,
        );
    if is_unlimited {
        def = def.max_shape(vec![H5_UNLIMITED]).chunked(vec![1]);
    }
    Ok(def)
}

#[cfg(feature = "netcdf4")]
struct PreparedNc4Stream {
    h5_defs: Vec<StreamingDatasetDef>,
    root_attrs: Vec<H5AttributeBuilder>,
    group_attrs: Vec<H5GroupAttributeBuilder>,
    groups: Vec<String>,
    write_options: hdf5_writer::WriteOptions,
    ds_names: Vec<String>,
    hidden_scale_indices: Vec<(DimensionId, usize)>,
    var_ds_indices: Vec<usize>,
    var_dtypes: Vec<NcType>,
    var_byte_orders: Vec<H5ByteOrder>,
    var_dims: Vec<Vec<DimensionId>>,
    var_chunked: Vec<bool>,
    var_quantize: Vec<Option<QuantizedStreamVar>>,
    dim_is_unlimited: Vec<bool>,
    dim_extents: Vec<u64>,
}

#[cfg(feature = "netcdf4")]
#[inline(never)]
fn prepare_nc4_stream_plan(builder: &NcFileBuilder, format: NcFormat) -> Result<PreparedNc4Stream> {
    if let Some(profile) = builder.archival_profile() {
        profile.validate_builder(builder, format)?;
    } else if format == NcFormat::Nc4Classic {
        validate_nc4_classic_strict_model(builder)?;
    }

    let var_h5_paths = plan_nc4_var_h5_paths(builder)?;
    validate_nc4_var_paths(builder, &var_h5_paths)?;

    let mut root_attrs = Vec::new();
    if !builder
        .attributes
        .iter()
        .any(|attr| attr.name == NC_PROPERTIES_ATTR_NAME)
    {
        root_attrs.push(H5AttributeBuilder::fixed_string(
            NC_PROPERTIES_ATTR_NAME,
            NC_PROPERTIES_VALUE,
        ));
    }
    if format == NcFormat::Nc4Classic {
        root_attrs.push(
            H5AttributeBuilder::scalar("_nc3_strict", 1_i32).map_err(hdf5_error_to_unsupported)?,
        );
    }
    for attr in &builder.attributes {
        root_attrs.push(nc_attr_to_hdf5_with_meta(
            attr,
            builder.attribute_metas.get(&attr.name),
        )?);
    }
    let mut group_attrs = Vec::new();
    for ga in &builder.group_attributes {
        let meta = builder
            .group_attribute_metas
            .get(&(ga.group_path.clone(), ga.attribute.name.clone()));
        group_attrs.push(H5GroupAttributeBuilder::new(
            ga.group_path.as_str(),
            nc_attr_to_hdf5_with_meta(&ga.attribute, meta)?,
        ));
    }

    let mut reserved_paths = std::collections::BTreeSet::<String>::new();
    for group_path in &builder.groups {
        insert_reserved_path_ancestors(&mut reserved_paths, group_path);
    }
    for dim in &builder.dimensions {
        insert_reserved_path_ancestors(&mut reserved_paths, &dim.name);
    }
    for h5_path in &var_h5_paths {
        insert_reserved_path_ancestors(&mut reserved_paths, h5_path);
    }
    let mut cf_quant_containers: crate::CfQuantContainerMap = std::collections::BTreeMap::new();
    let mut cf_container_defs = Vec::new();

    let mut h5_defs = Vec::new();
    let mut hidden_scale_indices: Vec<(DimensionId, usize)> = Vec::new();

    for (dim_id, dim) in builder.dimensions.iter().enumerate() {
        if builder
            .coordinate_variable_for_dimension(DimensionId(dim_id))
            .is_some()
        {
            continue;
        }
        let init_size = if dim.is_unlimited { 0 } else { dim.size };
        let mut def =
            hidden_dimension_scale_def(&dim.name, init_size, dim_id as i32, dim.is_unlimited)?;
        if let Some(ref_list) =
            builder.reference_list_attribute_with_paths(DimensionId(dim_id), &var_h5_paths)?
        {
            def = def.attribute(ref_list);
        }
        let ds_idx = h5_defs.len();
        if dim.is_unlimited {
            hidden_scale_indices.push((DimensionId(dim_id), ds_idx));
        }
        h5_defs.push(def);
    }

    let mut var_ds_indices = Vec::with_capacity(builder.variables.len());
    let mut var_dtypes = Vec::with_capacity(builder.variables.len());
    let mut var_byte_orders = Vec::with_capacity(builder.variables.len());
    let mut var_dims = Vec::with_capacity(builder.variables.len());
    let mut var_chunked = Vec::with_capacity(builder.variables.len());
    let mut var_quantize = Vec::with_capacity(builder.variables.len());

    for (var_idx, variable) in builder.variables.iter().enumerate() {
        let h5_path = &var_h5_paths[var_idx];
        if matches!(variable.dtype, NcType::String | NcType::VLen { .. }) {
            return Err(Error::UnsupportedFeature(format!(
                "streaming writer does not yet support heap-backed variable '{}' ({:?})",
                variable.name, variable.dtype
            )));
        }
        if let Some(ref q) = variable.storage.quantize {
            let qtype = quantize_float_type(&variable.dtype)?;
            q.validate(qtype).map_err(hdf5_error_to_unsupported)?;
        }
        let init_shape: Vec<u64> = variable
            .dim_ids
            .iter()
            .map(|id| {
                let d = &builder.dimensions[id.0];
                if d.is_unlimited {
                    0
                } else {
                    d.size
                }
            })
            .collect();
        let max_shape = builder.nc4_variable_max_shape(variable);
        let eff_fill_time = effective_nc4_fill_time(builder.fill_mode, variable);
        let fill_time = nc_fill_time_to_hdf5(eff_fill_time);

        let target_order = nc_endianness_to_hdf5(variable.storage.endianness);
        let mut def = StreamingDatasetDef::new(
            h5_path,
            nc_type_to_hdf5_with_order(&variable.dtype, target_order)?,
            init_shape.clone(),
        )
        .fill_time(fill_time);
        if let Some(fill_bytes) =
            nc4_default_fill_bytes(&variable.dtype, eff_fill_time, variable.fill_value.as_ref())?
        {
            let ordered_fill =
                crate::swap_nc4_le_to_order(&variable.dtype, target_order, &fill_bytes)?
                    .into_owned();
            def = def.fill_value(ordered_fill);
        }
        let storage_plan = builder.plan_nc4_storage_for_shape(variable, &init_shape, false)?;
        let chunk_shape = match storage_plan.storage {
            StorageClass::Chunked(cs) => Some(cs),
            StorageClass::Compact | StorageClass::Contiguous => None,
        };
        if let Some(ms) = max_shape {
            def = def.max_shape(ms);
        }
        let is_chunked = chunk_shape.is_some();
        if let Some(cs) = chunk_shape.clone() {
            def = def.chunked(cs);
        }
        for filter in streaming_nc4_filters(variable) {
            def = def.filter(filter);
        }
        def = def.deflate_profile_opt(variable.storage.deflate_profile);

        if builder.variable_is_coordinate_scale(variable)? {
            let dim_id = variable.dim_ids[0];
            def = def
                .attribute(H5AttributeBuilder::fixed_string("CLASS", "DIMENSION_SCALE"))
                .attribute(H5AttributeBuilder::fixed_string(
                    "NAME",
                    path_leaf_name(&builder.dimensions[dim_id.0].name),
                ))
                .attribute(
                    H5AttributeBuilder::scalar("_Netcdf4Dimid", dim_id.0 as i32)
                        .map_err(hdf5_error_to_unsupported)?,
                );
            if variable.dim_ids.len() > 1 {
                def = def.attribute(nc4_coordinates_attribute(&variable.dim_ids)?);
            }
            if let Some(ref_list) =
                builder.reference_list_attribute_with_paths(dim_id, &var_h5_paths)?
            {
                def = def.attribute(ref_list);
            }
        } else if variable.dim_ids.is_empty() {
            def = def.attribute(empty_dimension_list_attribute());
        } else {
            def = def.attribute(builder.dimension_list_attribute(variable)?);
            if h5_path != &variable.name {
                def = def.attribute(nc4_coordinates_attribute(&variable.dim_ids)?);
            }
        }
        let qstate = if let Some(ref q) = variable.storage.quantize {
            q.validate(crate::quantize_float_type(&variable.dtype)?)
                .map_err(hdf5_error_to_unsupported)?;
            if q.mode == QuantizeMode::BitGroom
                && variable
                    .dim_ids
                    .iter()
                    .skip(1)
                    .any(|d| builder.dimensions[d.0].is_unlimited)
            {
                return Err(Error::UnsupportedFeature(
                    "streaming BitGroom does not support non-leading unlimited dimensions".into(),
                ));
            }
            for attr in quantize_metadata_attrs(variable, q)? {
                def = def.attribute(attr);
            }
            let (container_opt, cf_attrs) = plan_cf_quant_container(
                variable,
                q,
                &mut reserved_paths,
                &mut cf_quant_containers,
            )?;
            if let Some(spec) = container_opt {
                cf_container_defs.push(
                    StreamingDatasetDef::new(
                        &spec.path,
                        H5Datatype::FixedPoint {
                            size: 1,
                            signed: true,
                            byte_order: H5ByteOrder::LittleEndian,
                        },
                        Vec::new(),
                    )
                    .unallocated()
                    .attribute(empty_dimension_list_attribute())
                    .attribute(H5AttributeBuilder::fixed_string(
                        "algorithm",
                        &spec.algorithm,
                    ))
                    .attribute(H5AttributeBuilder::fixed_string(
                        "implementation",
                        &spec.implementation,
                    )),
                );
            }
            for attr in cf_attrs {
                def = def.attribute(attr);
            }
            Some(QuantizedStreamVar {
                config: q.clone(),
                chunk_shape,
                exempt_f32: collect_exempt_bits_f32(variable),
                exempt_f64: collect_exempt_bits_f64(variable),
            })
        } else {
            None
        };
        for attr in &variable.attributes {
            def = def.attribute(nc_attr_to_hdf5_with_meta(
                attr,
                variable.attribute_metas.get(&attr.name),
            )?);
        }

        var_ds_indices.push(h5_defs.len());
        var_dtypes.push(variable.dtype.clone());
        var_byte_orders.push(target_order);
        var_dims.push(variable.dim_ids.clone());
        var_chunked.push(is_chunked);
        var_quantize.push(qstate);
        h5_defs.push(def);
    }
    h5_defs.extend(cf_container_defs);

    let ds_names: Vec<String> = h5_defs.iter().map(|d| d.name().to_string()).collect();
    let dim_is_unlimited = builder.dimensions.iter().map(|d| d.is_unlimited).collect();
    let dim_extents = builder
        .dimensions
        .iter()
        .map(|d| if d.is_unlimited { 0 } else { d.size })
        .collect();
    Ok(PreparedNc4Stream {
        h5_defs,
        root_attrs,
        group_attrs,
        groups: builder.groups.clone(),
        write_options: builder.hdf5_write_options(),
        ds_names,
        hidden_scale_indices,
        var_ds_indices,
        var_dtypes,
        var_byte_orders,
        var_dims,
        var_chunked,
        var_quantize,
        dim_is_unlimited,
        dim_extents,
    })
}

#[cfg(feature = "netcdf4")]
fn init_nc4_stream<W: Write + Seek>(
    sink: W,
    builder: &NcFileBuilder,
    format: NcFormat,
) -> Result<Nc4StreamingState<W>> {
    let plan = prepare_nc4_stream_plan(builder, format)?;
    let writer = StreamingHdf5Writer::create_with_groups(
        sink,
        plan.h5_defs,
        plan.root_attrs,
        plan.group_attrs,
        plan.groups,
        plan.write_options,
    )
    .map_err(hdf5_error_to_unsupported)?;

    // Resolve handles by dataset name so order cannot drift.
    let mut all_ids = Vec::with_capacity(plan.ds_names.len());
    for name in &plan.ds_names {
        let id = writer.dataset_id(name).ok_or_else(|| {
            Error::InvalidDefinition(format!("missing streaming dataset handle for '{name}'"))
        })?;
        all_ids.push(id);
    }

    let hidden_unlimited_scales = plan
        .hidden_scale_indices
        .into_iter()
        .map(|(did, idx)| (did, all_ids[idx]))
        .collect();
    let var_ids = plan
        .var_ds_indices
        .into_iter()
        .map(|idx| all_ids[idx])
        .collect();

    Ok(Nc4StreamingState {
        writer,
        var_ids,
        var_dtypes: plan.var_dtypes,
        var_byte_orders: plan.var_byte_orders,
        var_dims: plan.var_dims,
        var_chunked: plan.var_chunked,
        var_quantize: plan.var_quantize,
        dim_is_unlimited: plan.dim_is_unlimited,
        dim_extents: plan.dim_extents,
        hidden_unlimited_scales,
        encode_scratch: Vec::new(),
    })
}

#[cfg(feature = "netcdf4")]
fn streaming_nc4_filters(variable: &crate::VariableDef) -> Vec<H5FilterDescription> {
    crate::nc4_variable_filters(variable)
}

#[cfg(feature = "netcdf4")]
fn nc4_write_full_var<W: Write + Seek, T: NcWriteType>(
    state: &mut Nc4StreamingState<W>,
    var: VariableId,
    values: &[T],
) -> Result<()> {
    let dtype = state
        .var_dtypes
        .get(var.0)
        .ok_or_else(|| Error::InvalidDefinition("invalid variable handle".into()))?;
    if *dtype != T::nc_type() {
        return Err(Error::TypeMismatch {
            expected: format!("{dtype:?}"),
            actual: format!("{:?}", T::nc_type()),
        });
    }
    let dims = &state.var_dims[var.0];
    let unlimited_positions: Vec<usize> = dims
        .iter()
        .enumerate()
        .filter_map(|(pos, did)| state.dim_is_unlimited[did.0].then_some(pos))
        .collect();
    let mut shape: Vec<u64> = dims.iter().map(|did| state.dim_extents[did.0]).collect();
    if unlimited_positions.len() == 1 {
        let u_pos = unlimited_positions[0];
        let known = dims
            .iter()
            .enumerate()
            .filter(|&(p, _)| p != u_pos)
            .try_fold(1u64, |acc, (_, did)| {
                checked_mul_u64(acc, state.dim_extents[did.0], "known dim product")
            })?;
        let val_len = u64::try_from(values.len())
            .map_err(|_| Error::InvalidDefinition("value count overflow".into()))?;
        if known == 0 || val_len % known != 0 {
            return Err(Error::DataLengthMismatch {
                expected: require_usize(known, "slab product")?,
                actual: values.len(),
            });
        }
        shape[u_pos] = val_len / known;
    }
    let origin = vec![0u64; shape.len()];
    nc4_write_slab(state, var, &origin, &shape, values)
}

#[cfg(feature = "netcdf4")]
fn nc4_write_slab<W: Write + Seek, T: NcWriteType>(
    state: &mut Nc4StreamingState<W>,
    var: VariableId,
    origin: &[u64],
    shape: &[u64],
    values: &[T],
) -> Result<()> {
    let dtype = T::nc_type();
    if let Some(native) = T::native_le_bytes(values) {
        return nc4_write_slab_bytes(state, var, origin, shape, &dtype, native);
    }
    let mut tmp = Vec::with_capacity(std::mem::size_of_val(values));
    T::write_slice_le(values, &mut tmp);
    nc4_write_slab_bytes(state, var, origin, shape, &dtype, &tmp)
}

#[cfg(feature = "netcdf4")]
fn validate_nc4_slab_bounds<W: Write + Seek>(
    state: &Nc4StreamingState<W>,
    var: VariableId,
    origin: &[u64],
    shape: &[u64],
    byte_len: usize,
) -> Result<()> {
    let var_dims = state
        .var_dims
        .get(var.0)
        .ok_or_else(|| Error::InvalidDefinition("invalid variable handle".into()))?;
    let var_dtype = &state.var_dtypes[var.0];
    let elem_size = var_dtype.size()?;
    let rank = var_dims.len();
    validate_stream_slab_bounds(origin, shape, rank, elem_size, byte_len)?;
    let is_chunked = state.var_chunked[var.0];
    for (d, &did) in var_dims.iter().enumerate() {
        if !is_chunked || !state.dim_is_unlimited[did.0] {
            check_slab_axis_bound(d, origin[d], shape[d], state.dim_extents[did.0])?;
        } else {
            let _ = checked_add(origin[d], shape[d], "slab end")?;
        }
    }
    Ok(())
}

#[cfg(feature = "netcdf4")]
fn prepare_nc4_slab_bytes<W: Write + Seek>(
    state: &mut Nc4StreamingState<W>,
    var_idx: usize,
    origin: &[u64],
    shape: &[u64],
    le_bytes: &[u8],
) -> Result<Option<Vec<u8>>> {
    let var_dtype = &state.var_dtypes[var_idx];
    let elem_size = var_dtype.size()?;
    let qstate = state.var_quantize.get(var_idx).and_then(|q| q.as_ref());
    let byte_order = state
        .var_byte_orders
        .get(var_idx)
        .copied()
        .unwrap_or(H5ByteOrder::LittleEndian);
    if let Some(q) = qstate {
        let mut buf = std::mem::take(&mut state.encode_scratch);
        buf.clear();
        buf.extend_from_slice(le_bytes);
        let qres = quantize_stream_slab(
            var_dtype,
            q,
            &mut buf,
            elem_size,
            &state.var_dims[var_idx],
            &state.dim_extents,
            origin,
            shape,
        )
        .and_then(|()| maybe_swap_to_order(var_dtype, byte_order, &mut buf));
        if let Err(err) = qres {
            state.encode_scratch = buf;
            return Err(err);
        }
        Ok(Some(buf))
    } else if byte_order == H5ByteOrder::BigEndian && crate::dtype_needs_endian_swap(var_dtype) {
        let mut buf = std::mem::take(&mut state.encode_scratch);
        if let Err(err) = copy_swap_le_to_order_into(var_dtype, byte_order, le_bytes, &mut buf) {
            state.encode_scratch = buf;
            return Err(err);
        }
        Ok(Some(buf))
    } else {
        Ok(None)
    }
}

#[cfg(feature = "netcdf4")]
fn write_nc4_contiguous_slab<W: Write + Seek>(
    writer: &mut StreamingHdf5Writer<W>,
    ds_id: hdf5_writer::StreamingDatasetId,
    elem_size: usize,
    full_shape: &[u64],
    origin: &[u64],
    shape: &[u64],
    bytes: &[u8],
) -> Result<()> {
    let rank = full_shape.len();
    if rank == 0 || (origin.iter().all(|&o| o == 0) && shape == full_shape) {
        return writer
            .write_contiguous_at(ds_id, 0, bytes)
            .map_err(hdf5_error_to_unsupported);
    }
    let elem_u64 = u64::try_from(elem_size)
        .map_err(|_| Error::InvalidDefinition("element size overflow".into()))?;
    let dst_strides = row_major_strides(full_shape, "nc4 contig dst stride")?;
    let src_strides = row_major_strides(shape, "nc4 contig src stride")?;
    let row_bytes = require_usize(
        checked_mul_u64(shape[rank - 1], elem_u64, "row bytes")?,
        "row bytes",
    )?;
    let outer = require_usize(
        checked_shape_elements(&shape[..rank - 1], "outer rows")?,
        "outer rows",
    )?;
    let mut coords = vec![0u64; rank - 1];
    for row_idx in 0..outer {
        let mut src_elem = 0u64;
        let mut dst_elem = origin[rank - 1];
        for d in 0..rank - 1 {
            src_elem = checked_add(
                src_elem,
                checked_mul_u64(coords[d], src_strides[d], "src off")?,
                "src off",
            )?;
            dst_elem = checked_add(
                dst_elem,
                checked_mul_u64(origin[d] + coords[d], dst_strides[d], "dst off")?,
                "dst off",
            )?;
        }
        let src_byte = require_usize(checked_mul_u64(src_elem, elem_u64, "src byte")?, "src byte")?;
        let dst_byte = checked_mul_u64(dst_elem, elem_u64, "dst byte")?;
        writer
            .write_contiguous_at(ds_id, dst_byte, &bytes[src_byte..src_byte + row_bytes])
            .map_err(hdf5_error_to_unsupported)?;
        if row_idx + 1 < outer {
            for d in (0..rank - 1).rev() {
                coords[d] += 1;
                if coords[d] < shape[d] {
                    break;
                }
                coords[d] = 0;
            }
        }
    }
    Ok(())
}

#[cfg(feature = "netcdf4")]
fn nc4_write_slab_bytes<W: Write + Seek>(
    state: &mut Nc4StreamingState<W>,
    var: VariableId,
    origin: &[u64],
    shape: &[u64],
    dtype: &NcType,
    le_bytes: &[u8],
) -> Result<()> {
    let var_dtype = state
        .var_dtypes
        .get(var.0)
        .ok_or_else(|| Error::InvalidDefinition("invalid variable handle".into()))?;
    if var_dtype != dtype {
        return Err(Error::TypeMismatch {
            expected: format!("{var_dtype:?}"),
            actual: format!("{dtype:?}"),
        });
    }
    validate_nc4_slab_bounds(state, var, origin, shape, le_bytes.len())?;
    if shape.contains(&0) {
        return Ok(());
    }
    let ds_id = state.var_ids[var.0];
    let elem_size = state.var_dtypes[var.0].size()?;
    let mut owned_bytes = prepare_nc4_slab_bytes(state, var.0, origin, shape, le_bytes)?;
    let bytes: &[u8] = owned_bytes.as_deref().unwrap_or(le_bytes);

    let result = if state.var_chunked[var.0] {
        state
            .writer
            .write_slab(ds_id, origin, shape, bytes)
            .map_err(hdf5_error_to_unsupported)
            .and_then(|()| sync_nc4_dim_extents_from_dataset(state, var.0, ds_id))
    } else {
        let full_shape: Vec<u64> = state.var_dims[var.0]
            .iter()
            .map(|did| state.dim_extents[did.0])
            .collect();
        write_nc4_contiguous_slab(
            &mut state.writer,
            ds_id,
            elem_size,
            &full_shape,
            origin,
            shape,
            bytes,
        )
    };
    if let Some(buf) = owned_bytes.take() {
        state.encode_scratch = buf;
    }
    let _ = (H5_FILTER_SHUFFLE, H5_FILTER_DEFLATE, H5_FILTER_FLETCHER32);
    result
}

#[cfg(feature = "netcdf4")]
fn validate_stream_slab_bounds(
    origin: &[u64],
    shape: &[u64],
    rank: usize,
    elem_size: usize,
    byte_len: usize,
) -> Result<()> {
    if origin.len() != rank || shape.len() != rank {
        return Err(Error::InvalidDefinition(format!(
            "slab origin/shape rank mismatch: expected {rank}, got origin={} shape={}",
            origin.len(),
            shape.len()
        )));
    }
    let expected_elems = checked_shape_elements(shape, "slab element count")?;
    let elem_u64 = u64::try_from(elem_size)
        .map_err(|_| Error::InvalidDefinition("element size overflow".into()))?;
    let expected_bytes = checked_mul_u64(expected_elems, elem_u64, "slab byte size")?;
    let expected_usize = require_usize(expected_bytes, "slab byte size")?;
    if byte_len != expected_usize {
        return Err(Error::DataLengthMismatch {
            expected: require_usize(expected_elems, "slab element count")?,
            actual: byte_len / elem_size.max(1),
        });
    }
    Ok(())
}

#[cfg(feature = "netcdf4")]
fn quantize_chunk_into_parts(
    qstate: &QuantizedStreamVar,
    dtype: &NcType,
    var_dims: &[DimensionId],
    dim_extents: &[u64],
    chunk_coords: &[u64],
    raw_bytes: &[u8],
    out_buf: &mut Vec<u8>,
) -> Result<()> {
    let chunk_shape = qstate.chunk_shape.as_deref().ok_or_else(|| {
        Error::InvalidDefinition("chunk write requires a chunked variable".into())
    })?;
    let elem_size = dtype.size()?;
    let rank = chunk_shape.len();
    if chunk_coords.len() != rank {
        return Err(Error::InvalidDefinition(format!(
            "chunk coordinate rank mismatch: expected {rank}, got {}",
            chunk_coords.len()
        )));
    }
    validate_stream_slab_bounds(chunk_coords, chunk_shape, rank, elem_size, raw_bytes.len())?;
    let mut origin = Vec::with_capacity(rank);
    for (&coord, &csize) in chunk_coords.iter().zip(chunk_shape) {
        origin.push(checked_mul_u64(coord, csize, "chunk element origin")?);
    }
    out_buf.clear();
    out_buf.extend_from_slice(raw_bytes);
    quantize_stream_slab(
        dtype,
        qstate,
        out_buf,
        elem_size,
        var_dims,
        dim_extents,
        &origin,
        chunk_shape,
    )
}

#[cfg(feature = "netcdf4")]
fn copy_swap_le_to_order_into(
    dtype: &NcType,
    order: H5ByteOrder,
    src_le: &[u8],
    out_buf: &mut Vec<u8>,
) -> Result<()> {
    out_buf.clear();
    if order != H5ByteOrder::BigEndian
        || src_le.is_empty()
        || !crate::dtype_needs_endian_swap(dtype)
    {
        out_buf.extend_from_slice(src_le);
        return Ok(());
    }
    let primitive_width = match dtype {
        NcType::Short | NcType::UShort => Some(2usize),
        NcType::Int | NcType::UInt | NcType::Float => Some(4usize),
        NcType::Int64 | NcType::UInt64 | NcType::Double => Some(8usize),
        _ => None,
    };
    if let Some(width) = primitive_width {
        if src_le.len() % width != 0 {
            return Err(Error::InvalidDefinition(format!(
                "variable data length {} is not a multiple of element size {width}",
                src_le.len()
            )));
        }
        out_buf.reserve(src_le.len());
        let written = netcdf_core::byteswap::copy_swap_endian_uninit(
            src_le,
            &mut out_buf.spare_capacity_mut()[..src_le.len()],
            width,
        );
        // SAFETY: `copy_swap_endian_uninit` initializes all `written == src_le.len()` bytes.
        unsafe {
            out_buf.set_len(written);
        }
        return Ok(());
    }
    out_buf.extend_from_slice(src_le);
    crate::swap_nc4_bytes_in_place(dtype, out_buf)
}

#[cfg(feature = "netcdf4")]
fn maybe_swap_to_order(dtype: &NcType, order: H5ByteOrder, bytes: &mut [u8]) -> Result<()> {
    if order != H5ByteOrder::BigEndian || bytes.is_empty() {
        return Ok(());
    }
    crate::swap_nc4_bytes_in_place(dtype, bytes)
}

#[cfg(feature = "netcdf4")]
fn prepare_chunk_bytes_into<W: Write + Seek>(
    state: &Nc4StreamingState<W>,
    var_idx: usize,
    chunk_coords: &[u64],
    raw_bytes: &[u8],
    out_buf: &mut Vec<u8>,
) -> Result<()> {
    if let Some(qstate) = state.var_quantize.get(var_idx).and_then(Option::as_ref) {
        quantize_chunk_into_parts(
            qstate,
            &state.var_dtypes[var_idx],
            &state.var_dims[var_idx],
            &state.dim_extents,
            chunk_coords,
            raw_bytes,
            out_buf,
        )?;
        return maybe_swap_to_order(
            &state.var_dtypes[var_idx],
            state.var_byte_orders[var_idx],
            out_buf,
        );
    }
    copy_swap_le_to_order_into(
        &state.var_dtypes[var_idx],
        state.var_byte_orders[var_idx],
        raw_bytes,
        out_buf,
    )
}

#[cfg(feature = "netcdf4")]
fn prepare_chunk_batch<W: Write + Seek>(
    state: &Nc4StreamingState<W>,
    var_idx: usize,
    chunks: &[(Vec<u64>, Vec<u8>)],
) -> Result<Vec<(Vec<u64>, Vec<u8>)>> {
    let mut out = Vec::with_capacity(chunks.len());
    for (coords, raw) in chunks {
        let mut buf = Vec::with_capacity(raw.len());
        prepare_chunk_bytes_into(state, var_idx, coords, raw, &mut buf)?;
        out.push((coords.clone(), buf));
    }
    Ok(out)
}

#[cfg(feature = "netcdf4")]
#[expect(
    clippy::too_many_arguments,
    reason = "row-major BitGroom parity offset depends on slab origin, shape, and full dataset extents"
)]
fn quantize_stream_slab(
    dtype: &NcType,
    qstate: &QuantizedStreamVar,
    le_bytes: &mut [u8],
    _elem_size: usize,
    dim_ids: &[DimensionId],
    dim_extents: &[u64],
    origin: &[u64],
    slab_shape: &[u64],
) -> Result<()> {
    let full_shape: Vec<u64> = dim_ids
        .iter()
        .map(|did| dim_extents[did.0].max(1))
        .collect();
    quantize_slab_le_in_place(
        dtype,
        &qstate.config,
        &qstate.exempt_f32,
        &qstate.exempt_f64,
        le_bytes,
        &full_shape,
        origin,
        slab_shape,
    )
}

#[cfg(feature = "netcdf4")]
fn sync_nc4_dim_extents_from_dataset<W: Write + Seek>(
    state: &mut Nc4StreamingState<W>,
    var_idx: usize,
    ds_id: StreamingDatasetId,
) -> Result<()> {
    let cur = state
        .writer
        .current_shape(ds_id)
        .map_err(hdf5_error_to_unsupported)?;
    for (did, &extent) in state.var_dims[var_idx].iter().zip(cur) {
        if state.dim_is_unlimited[did.0] && extent > state.dim_extents[did.0] {
            state.dim_extents[did.0] = extent;
        }
    }
    Ok(())
}

#[cfg(test)]
mod be_chunked_tests {
    use super::{write_values_be_chunked, NcWriteType, STREAM_SCRATCH_BYTES};

    fn check_chunked_be<T: NcWriteType>(values: &[T]) {
        assert_eq!(
            (values.as_ptr() as usize) % std::mem::align_of::<T>(),
            0,
            "input slice must satisfy element alignment"
        );
        let mut expected = Vec::new();
        for &v in values {
            v.write_one_be(&mut expected);
        }
        let mut got = Vec::new();
        let mut scratch = Vec::new();
        write_values_be_chunked(&mut got, &mut scratch, values).unwrap();
        assert_eq!(got, expected);
    }

    #[test]
    fn write_values_be_chunked_covers_empty_all_scalars_and_chunk_boundary() {
        check_chunked_be::<i8>(&[]);
        check_chunked_be::<u8>(&[]);
        check_chunked_be::<i16>(&[]);
        check_chunked_be::<u16>(&[]);
        check_chunked_be::<i32>(&[]);
        check_chunked_be::<u32>(&[]);
        check_chunked_be::<i64>(&[]);
        check_chunked_be::<u64>(&[]);
        check_chunked_be::<f32>(&[]);
        check_chunked_be::<f64>(&[]);

        check_chunked_be::<i8>(&[i8::MIN, -1, 0, 1, i8::MAX]);
        check_chunked_be::<u8>(&[0, 1, 127, 255]);
        check_chunked_be::<i16>(&[i16::MIN, -42, 0, i16::MAX]);
        check_chunked_be::<u16>(&[0, 0x1234, u16::MAX]);
        check_chunked_be::<i32>(&[i32::MIN, -1, 0x0102_0304, i32::MAX]);
        check_chunked_be::<u32>(&[0, 0xDEAD_BEEF, u32::MAX]);
        check_chunked_be::<i64>(&[i64::MIN, -1, 0x0102_0304_0506_0708, i64::MAX]);
        check_chunked_be::<u64>(&[0, 0x0123_4567_89AB_CDEF, u64::MAX]);
        check_chunked_be::<f32>(&[-1.5, -0.0, 0.0, f32::INFINITY, f32::NAN]);
        check_chunked_be::<f64>(&[-1.5, -0.0, 0.0, std::f64::consts::PI, f64::NAN]);

        let boundary = STREAM_SCRATCH_BYTES / std::mem::size_of::<u32>() + 7;
        let big: Vec<u32> = (0..boundary)
            .map(|i| (i as u32).wrapping_mul(2654435761))
            .collect();
        check_chunked_be(&big);
    }

    #[test]
    fn insert_written_span_bridges_out_of_order_intervals_without_corrupting_order() {
        let mut spans = Vec::new();
        assert!(super::insert_written_span(&mut spans, 20, 30, 64));
        assert!(super::insert_written_span(&mut spans, 10, 15, 64));
        assert_eq!(spans, vec![(10, 15), (20, 30)]);
        // Bridge interval [0, 25) spans across [10, 15) and merges into [20, 30).
        assert!(super::insert_written_span(&mut spans, 0, 25, 64));
        assert_eq!(spans, vec![(0, 30)]);

        // Touching boundary start == prev.1 must also merge both intervals.
        let mut touching = vec![(10, 15), (20, 30)];
        assert!(super::insert_written_span(&mut touching, 15, 22, 64));
        assert_eq!(touching, vec![(10, 30)]);
    }
}
