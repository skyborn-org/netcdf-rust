//! Pure-Rust NetCDF writer.
//!
//! The current implementation writes CDF-1, CDF-2, and CDF-5 classic-family
//! files, plus a conservative NetCDF-4/HDF5 subset backed by `hdf5-writer`.
//! NetCDF-4 emission is intentionally strict about metadata it cannot yet
//! represent losslessly.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::io::{Seek, Write};

pub mod archival;
pub mod chunking;
pub mod classic_lifecycle;
pub mod layout;
pub mod packing;
mod streaming;
pub use archival::{NcArchivalPreset, NcArchivalProfile};
pub use chunking::{
    ChunkPlanSummary, ChunkPolicy, ChunkingConfig, NcoChunkMap, NcoChunkPolicy, StorageClass,
};
pub use classic_lifecycle::{
    ClassicEditOutcome, ClassicEditorConfig, ClassicEnddefParams, ClassicFileEditor,
    ClassicRecordSlice, ClassicVarEntry, DEFAULT_CLASSIC_COPY_BUFFER_BYTES,
};
pub use io_guard::{publish_exclusive_temp_file, replace_file_with_retry, AtomicReplacePolicy};
pub use layout::{LayoutHints, LayoutPaddingReport};
pub use packing::{
    cf_packed_bounds, compute_packing_params, compute_packing_params_f32, pack_f32_to_le_bytes,
    pack_f64_to_le_bytes, CfPackingConfig, DEFAULT_PACK_PARALLEL_CHUNK_ELEMS,
    DEFAULT_PACK_PARALLEL_THRESHOLD_ELEMS,
};
pub use streaming::{
    ClassicPrefillConfig, ClassicPrefillStrategy, StreamingNcSchema, StreamingNetcdfWriter,
    DEFAULT_CLASSIC_MAX_TRACKED_SPANS,
};

#[cfg(feature = "netcdf4")]
mod append;
#[cfg(feature = "netcdf4")]
mod swmr;
#[cfg(feature = "netcdf4")]
mod vds;
#[cfg(feature = "netcdf4")]
pub use append::{AppendVarSlice, AppendVariableSpec, Nc4Appender};
#[cfg(feature = "netcdf4")]
pub use hdf5_writer::{
    verify_hdf5_bytes, verify_hdf5_file, verify_hdf5_path, verify_hdf5_storage,
    ArchivalProfile as H5ArchivalProfile, DeflateProfile, Error as Hdf5WriterError,
    VerificationReport, DEFAULT_DEFLATE_BALANCED_LEVEL_MAP, DEFAULT_DEFLATE_COMPACT_LEVEL_MAP,
    DEFAULT_DEFLATE_FAST_LEVEL_MAP,
};
#[cfg(feature = "netcdf4")]
pub use hdf5_writer::{Hdf5SwmrWriter, LinkBuilder, OnionWriter, OnionWriterOptions};
#[cfg(feature = "netcdf4")]
pub use swmr::{Nc4OnionWriter, Nc4SwmrWriter};
#[cfg(feature = "netcdf4")]
pub use vds::{VirtualSourceSpec, VirtualVariableOptions};

#[cfg(feature = "netcdf4")]
pub use hdf5_writer::alignment::{
    alignment_from_env, parse_alignment_spec, probe_filesystem_stripe_size, AlignmentHint,
};
#[cfg(feature = "netcdf4")]
pub use hdf5_writer::dense::{
    DenseStorageConfig, DEFAULT_BTREE_V2_NODE_SIZE, DEFAULT_FRHP_MAX_DIRECT_BLOCK_SIZE,
    DEFAULT_FRHP_STARTING_BLOCK_SIZE, DEFAULT_MAX_COMPACT_ATTRS, DEFAULT_MAX_COMPACT_LINKS,
    DEFAULT_MIN_DENSE_ATTRS, DEFAULT_MIN_DENSE_LINKS,
};
#[cfg(feature = "netcdf4")]
pub use hdf5_writer::file_space::{
    FileSpaceStrategy, DEFAULT_CLOUD_OPTIMIZED_PAGE_SIZE, MAX_FILE_SPACE_PAGE_SIZE,
    MIN_FILE_SPACE_PAGE_SIZE,
};
#[cfg(feature = "netcdf4")]
pub use hdf5_writer::layout_v4::{ChunkIndexFormat, ExtArrayParams};
#[cfg(feature = "netcdf4")]
pub use hdf5_writer::quantize::{
    quantize_f32_le_in_place, quantize_f64_le_in_place, QuantizeConfig, QuantizeFloatType,
    QuantizeMode,
};
#[cfg(feature = "netcdf4")]
pub use hdf5_writer::vds::{
    MissingSourcePolicy, VdsView, VirtualConcatSource, VirtualLayoutSpec, VirtualMapping,
    VirtualSelection,
};

#[cfg(feature = "netcdf4")]
pub(crate) const NON_COORD_PREPEND: &str = "_nc4_non_coord_";

#[cfg(feature = "netcdf4")]
pub(crate) const NC_PROPERTIES_ATTR_NAME: &str = "_NCProperties";

#[cfg(feature = "netcdf4")]
pub(crate) const NC_PROPERTIES_VALUE: &str = concat!(
    "version=2,netcdf=4.9.2,hdf5=1.14.0,netcdf-rust=",
    env!("CARGO_PKG_VERSION")
);

#[cfg(feature = "netcdf4")]
pub use hdf5_writer::{
    format_filter_id, registered_filter_name, supported_filters, FilterCapability,
    FilterDescription as H5FilterDescription, FILTER_BITSHUFFLE as H5_FILTER_BITSHUFFLE,
    FILTER_BLOSC as H5_FILTER_BLOSC, FILTER_BLOSC2 as H5_FILTER_BLOSC2,
    FILTER_BZIP2 as H5_FILTER_BZIP2, FILTER_DEFLATE as H5_FILTER_DEFLATE,
    FILTER_FCIDECOMP as H5_FILTER_FCIDECOMP, FILTER_FLETCHER32 as H5_FILTER_FLETCHER32,
    FILTER_LZ4 as H5_FILTER_LZ4, FILTER_LZF as H5_FILTER_LZF, FILTER_NBIT as H5_FILTER_NBIT,
    FILTER_SCALEOFFSET as H5_FILTER_SCALEOFFSET, FILTER_SHUFFLE as H5_FILTER_SHUFFLE,
    FILTER_SZ as H5_FILTER_SZ, FILTER_SZ3 as H5_FILTER_SZ3, FILTER_SZIP as H5_FILTER_SZIP,
    FILTER_ZFP as H5_FILTER_ZFP, FILTER_ZSTD as H5_FILTER_ZSTD,
};
#[cfg(feature = "netcdf4")]
use hdf5_writer::{
    AttributeBuilder as H5AttributeBuilder, ByteOrder as H5ByteOrder,
    CommittedDatatypeBuilder as H5CommittedDatatypeBuilder, CompoundField as H5CompoundField,
    DatasetBuilder as H5DatasetBuilder, Datatype as H5Datatype, EnumMember as H5EnumMember,
    FillTime as H5FillTime, Hdf5Builder, Hdf5Writer as H5FileWriter,
    ReferenceType as H5ReferenceType, StringEncoding as H5StringEncoding,
    StringPadding as H5StringPadding, StringSize as H5StringSize, VarLenKind as H5VarLenKind,
    WriteOptions as H5WriteOptions, UNLIMITED as H5_UNLIMITED,
};

#[cfg(feature = "netcdf4")]
pub use hdf5_writer::{
    default_promoted_chunk_shape, promote_dataset_layout, LayoutPromotionConfig,
    LayoutPromotionInput, LayoutPromotionPolicy, DEFAULT_COMPACT_MAX_BYTES,
    DEFAULT_PROMOTION_CHUNK_TARGET_BYTES, DEFAULT_PROMOTION_UNLIM_1D_BYTES,
};
pub use io_guard::{FileLockingMode, GuardError, WriterGuards};
pub use netcdf_core::{
    NcAttrMeta, NcAttrValue, NcAttribute, NcCompoundField, NcDimension, NcEnumMember, NcFormat,
    NcGroup, NcIntegerValue, NcSliceInfo, NcSliceInfoElem, NcStringCharset, NcStringPadding,
    NcType, NcVariable, NC_FILL_BYTE, NC_FILL_CHAR, NC_FILL_DOUBLE, NC_FILL_FLOAT, NC_FILL_INT,
    NC_FILL_INT64, NC_FILL_SHORT, NC_FILL_UBYTE, NC_FILL_UINT, NC_FILL_UINT64, NC_FILL_USHORT,
};

pub(crate) const ABSENT: u32 = 0x0000_0000;
pub(crate) const NC_DIMENSION: u32 = 0x0000_000A;
pub(crate) const NC_VARIABLE: u32 = 0x0000_000B;
pub(crate) const NC_ATTRIBUTE: u32 = 0x0000_000C;

/// NetCDF writer errors.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("NetCDF core error: {0}")]
    Core(#[from] netcdf_core::Error),

    #[error("invalid definition: {0}")]
    InvalidDefinition(String),

    #[error("type mismatch: expected {expected}, got {actual}")]
    TypeMismatch { expected: String, actual: String },

    #[error("data length mismatch: expected {expected}, got {actual}")]
    DataLengthMismatch { expected: usize, actual: usize },

    /// The schema needs the NetCDF-4 data model (e.g. a type, name, or
    /// structure the requested classic format cannot represent). Callers can
    /// match on this and retry with [`NcWriteFormat::Nc4`].
    #[error("requires the NetCDF-4 data model: {reason}")]
    RequiresNetcdf4 { reason: String },

    /// A value exceeds the capacity of the requested classic format (for
    /// example a 32-bit offset or size field). Callers can match on this and
    /// retry with a larger classic format such as CDF-5.
    #[error("exceeds the capacity of the requested classic format: {reason}")]
    FormatCapacityExceeded { reason: String },

    #[error("unsupported write feature: {0}")]
    UnsupportedFeature(String),

    #[error(transparent)]
    Guard(#[from] io_guard::GuardError),
}

pub type Result<T> = std::result::Result<T, Error>;

/// Requested NetCDF output format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NcWriteFormat {
    /// Pick CDF-1, CDF-2, or CDF-5 from the exact schema and layout.
    AutoClassic,
    Classic,
    Offset64,
    Cdf5,
    Nc4,
    Nc4Classic,
}

/// NetCDF write options.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NcWriteOptions {
    pub format: NcWriteFormat,
}

impl Default for NcWriteOptions {
    fn default() -> Self {
        Self {
            format: NcWriteFormat::AutoClassic,
        }
    }
}

impl NcWriteOptions {
    pub fn classic() -> Self {
        Self {
            format: NcWriteFormat::Classic,
        }
    }

    pub fn offset64() -> Self {
        Self {
            format: NcWriteFormat::Offset64,
        }
    }

    pub fn cdf5() -> Self {
        Self {
            format: NcWriteFormat::Cdf5,
        }
    }
}

/// File- and variable-level fill-value prefill policy (`NC_FILL` / `NC_NOFILL`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NcFillMode {
    /// Prefill unwritten regions with `_FillValue` or the NetCDF default fill
    /// value (`NC_FILL`, `H5D_FILL_TIME_IFSET`).
    #[default]
    Fill,
    /// Skip prefill passes on write (`NC_NOFILL`, `H5D_FILL_TIME_NEVER`).
    ///
    /// In NetCDF-4, unwritten chunks are lazily omitted from the B-tree so
    /// readers still return the fill value. In Classic formats, unwritten gaps
    /// are left zero-initialized rather than rewritten with fill bytes.
    NoFill,
}

/// NetCDF-4/HDF5 fill-value write timing (`H5Pset_fill_time`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NcFillTime {
    #[default]
    IfSet,
    Always,
    Never,
}

/// Dimension handle returned by [`NcFileBuilder::add_dimension`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DimensionId(usize);

/// Variable handle returned by [`NcFileBuilder::add_variable`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VariableId(usize);

mod private {
    pub trait Sealed {}
}

/// Rust types that can be written as NetCDF classic-family variable data.
pub trait NcWriteType: private::Sealed + Copy {
    fn nc_type() -> NcType;
    fn write_one_be(self, dst: &mut Vec<u8>);

    fn write_one_le(self, dst: &mut Vec<u8>) {
        let start = dst.len();
        self.write_one_be(dst);
        dst[start..].reverse();
    }

    /// Borrow `values` directly as little-endian bytes when the host byte order
    /// matches and the type has no padding.
    fn native_le_bytes(_values: &[Self]) -> Option<&[u8]> {
        None
    }

    /// Bulk-encode `values` in big-endian byte order, appending to `dst`.
    fn write_slice_be(values: &[Self], dst: &mut Vec<u8>) {
        dst.reserve(std::mem::size_of_val(values));
        for &value in values {
            value.write_one_be(dst);
        }
    }

    /// Bulk-encode `values` in little-endian byte order, appending to `dst`.
    fn write_slice_le(values: &[Self], dst: &mut Vec<u8>) {
        dst.reserve(std::mem::size_of_val(values));
        for &value in values {
            value.write_one_le(dst);
        }
    }
}

/// Rust primitive types that can be used as a NetCDF variable fill value.
///
/// Setting a fill value writes the canonical `_FillValue` variable attribute.
/// NetCDF-4 output also records the value as an HDF5 dataset fill value, which
/// allows fixed-size datasets to be represented without eagerly materializing
/// every element.
pub trait NcFillValueType: NcWriteType {
    fn fill_attr_value(self) -> NcAttrValue;
}

macro_rules! impl_write_type {
    ($ty:ty, $nc_type:expr, $write_be:expr, $write_le:expr) => {
        impl private::Sealed for $ty {}

        impl NcWriteType for $ty {
            fn nc_type() -> NcType {
                $nc_type
            }

            fn write_one_be(self, dst: &mut Vec<u8>) {
                $write_be(self, dst)
            }

            fn write_one_le(self, dst: &mut Vec<u8>) {
                $write_le(self, dst)
            }

            fn native_le_bytes(values: &[Self]) -> Option<&[u8]> {
                if std::mem::size_of::<Self>() == 1 || cfg!(target_endian = "little") {
                    // SAFETY: all implementors are primitive numeric scalars with no
                    // padding bytes, and on little-endian hosts (or 1-byte types) their
                    // in-memory representation equals little-endian wire format.
                    let bytes = unsafe {
                        std::slice::from_raw_parts(
                            values.as_ptr().cast::<u8>(),
                            std::mem::size_of_val(values),
                        )
                    };
                    Some(bytes)
                } else {
                    None
                }
            }

            fn write_slice_be(values: &[Self], dst: &mut Vec<u8>) {
                if std::mem::size_of::<Self>() == 1 || cfg!(target_endian = "big") {
                    // SAFETY: primitive numeric scalar with no padding bytes; host
                    // representation matches big-endian wire format.
                    let bytes = unsafe {
                        std::slice::from_raw_parts(
                            values.as_ptr().cast::<u8>(),
                            std::mem::size_of_val(values),
                        )
                    };
                    dst.extend_from_slice(bytes);
                } else if let Some(le_bytes) = Self::native_le_bytes(values) {
                    if le_bytes.is_empty() {
                        return;
                    }
                    let byte_len = le_bytes.len();
                    dst.reserve(byte_len);
                    let old_len = dst.len();
                    let written = netcdf_core::byteswap::copy_swap_endian_uninit(
                        le_bytes,
                        &mut dst.spare_capacity_mut()[..byte_len],
                        std::mem::size_of::<Self>(),
                    );
                    // SAFETY: `copy_swap_endian_uninit` initializes all `written == byte_len` bytes.
                    unsafe {
                        dst.set_len(old_len + written);
                    }
                } else {
                    dst.reserve(std::mem::size_of_val(values));
                    for &value in values {
                        $write_be(value, dst);
                    }
                }
            }

            fn write_slice_le(values: &[Self], dst: &mut Vec<u8>) {
                if let Some(bytes) = Self::native_le_bytes(values) {
                    dst.extend_from_slice(bytes);
                } else {
                    dst.reserve(std::mem::size_of_val(values));
                    for &value in values {
                        $write_le(value, dst);
                    }
                }
            }
        }
    };
}

macro_rules! impl_fill_value_type {
    ($ty:ty, $attr:ident) => {
        impl NcFillValueType for $ty {
            fn fill_attr_value(self) -> NcAttrValue {
                NcAttrValue::$attr(vec![self])
            }
        }
    };
}

impl_write_type!(
    i8,
    NcType::Byte,
    |value: i8, dst: &mut Vec<u8>| dst.push(value as u8),
    |value: i8, dst: &mut Vec<u8>| dst.push(value as u8)
);
impl_write_type!(
    u8,
    NcType::UByte,
    |value: u8, dst: &mut Vec<u8>| dst.push(value),
    |value: u8, dst: &mut Vec<u8>| dst.push(value)
);
impl_write_type!(
    i16,
    NcType::Short,
    |value: i16, dst: &mut Vec<u8>| dst.extend_from_slice(&value.to_be_bytes()),
    |value: i16, dst: &mut Vec<u8>| dst.extend_from_slice(&value.to_le_bytes())
);
impl_write_type!(
    u16,
    NcType::UShort,
    |value: u16, dst: &mut Vec<u8>| dst.extend_from_slice(&value.to_be_bytes()),
    |value: u16, dst: &mut Vec<u8>| dst.extend_from_slice(&value.to_le_bytes())
);
impl_write_type!(
    i32,
    NcType::Int,
    |value: i32, dst: &mut Vec<u8>| dst.extend_from_slice(&value.to_be_bytes()),
    |value: i32, dst: &mut Vec<u8>| dst.extend_from_slice(&value.to_le_bytes())
);
impl_write_type!(
    u32,
    NcType::UInt,
    |value: u32, dst: &mut Vec<u8>| dst.extend_from_slice(&value.to_be_bytes()),
    |value: u32, dst: &mut Vec<u8>| dst.extend_from_slice(&value.to_le_bytes())
);
impl_write_type!(
    i64,
    NcType::Int64,
    |value: i64, dst: &mut Vec<u8>| dst.extend_from_slice(&value.to_be_bytes()),
    |value: i64, dst: &mut Vec<u8>| dst.extend_from_slice(&value.to_le_bytes())
);
impl_write_type!(
    u64,
    NcType::UInt64,
    |value: u64, dst: &mut Vec<u8>| dst.extend_from_slice(&value.to_be_bytes()),
    |value: u64, dst: &mut Vec<u8>| dst.extend_from_slice(&value.to_le_bytes())
);
impl_write_type!(
    f32,
    NcType::Float,
    |value: f32, dst: &mut Vec<u8>| dst.extend_from_slice(&value.to_be_bytes()),
    |value: f32, dst: &mut Vec<u8>| dst.extend_from_slice(&value.to_le_bytes())
);
impl_write_type!(
    f64,
    NcType::Double,
    |value: f64, dst: &mut Vec<u8>| dst.extend_from_slice(&value.to_be_bytes()),
    |value: f64, dst: &mut Vec<u8>| dst.extend_from_slice(&value.to_le_bytes())
);

impl_fill_value_type!(i8, Bytes);
impl_fill_value_type!(u8, UBytes);
impl_fill_value_type!(i16, Shorts);
impl_fill_value_type!(u16, UShorts);
impl_fill_value_type!(i32, Ints);
impl_fill_value_type!(u32, UInts);
impl_fill_value_type!(i64, Int64s);
impl_fill_value_type!(u64, UInt64s);
impl_fill_value_type!(f32, Floats);
impl_fill_value_type!(f64, Doubles);

pub(crate) const FILL_VALUE_ATTR_NAME: &str = "_FillValue";

#[derive(Debug, Clone)]
struct DimensionDef {
    name: String,
    size: u64,
    is_unlimited: bool,
    current_size: u64,
    /// Multiset of non-zero extents contributed by variables referencing only
    /// this unlimited dimension, enabling O(1) max lookup without scanning all
    /// variables on every write.
    single_var_extents: BTreeMap<u64, usize>,
    /// Number of variables referencing this dimension that also reference at
    /// least one other unlimited dimension.
    multi_unlimited_var_count: usize,
}

#[derive(Debug, Clone)]
struct GroupAttributeDef {
    group_path: String,
    attribute: NcAttribute,
}

/// Per-variable byte order (`NC_ENDIAN_NATIVE` / `NC_ENDIAN_LITTLE` / `NC_ENDIAN_BIG`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NcEndianness {
    Native,
    #[default]
    Little,
    Big,
}

#[derive(Debug, Clone)]
struct VariableDef {
    name: String,
    dim_ids: Vec<DimensionId>,
    dtype: NcType,
    attributes: Vec<NcAttribute>,
    attribute_metas: BTreeMap<String, NcAttrMeta>,
    data: Vec<u8>,
    data_encoding: VariableDataEncoding,
    string_values: Option<Vec<String>>,
    vlen_values: Option<Vec<Vec<u8>>>,
    vlen_nested_strings: Option<Vec<Vec<String>>>,
    vlen_nested_sequences: Option<Vec<Vec<Vec<u8>>>>,
    storage: VariableStorageDef,
    fill_value: Option<VariableFillValue>,
    fill_value_string: Option<String>,
    #[cfg(feature = "netcdf4")]
    virtual_layout: Option<VirtualLayoutSpec>,
    #[cfg(feature = "netcdf4")]
    committed_datatype: Option<String>,
    /// Last `(dim_id, extent)` registered in `DimensionDef::single_var_extents`.
    tracked_unlimited_contribution: Option<(DimensionId, u64)>,
    /// Per-variable shape of the slice-allocated payload buffer, tracked
    /// independently from shared `DimensionDef::current_size` updates.
    buffered_shape: Option<Vec<u64>>,
}

impl VariableDef {
    fn clear_vlen_payloads(&mut self) {
        self.vlen_values = None;
        self.vlen_nested_strings = None;
        self.vlen_nested_sequences = None;
    }

    fn reset_for_hdf5_vlen_write(&mut self) {
        self.data.clear();
        self.data_encoding = VariableDataEncoding::Hdf5Native;
        self.string_values = None;
        self.clear_vlen_payloads();
        self.buffered_shape = None;
    }
}

fn nested_row_count(len: usize, what: &str) -> Result<u64> {
    u64::try_from(len).map_err(|_| Error::InvalidDefinition(format!("{what} exceeds u64 capacity")))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VariableDataEncoding {
    ClassicBigEndian,
    Hdf5Native,
}

#[derive(Debug, Clone)]
pub(crate) struct VariableFillValue {
    classic_bytes: Vec<u8>,
    hdf5_bytes: Vec<u8>,
}

#[derive(Debug, Clone, Default)]
struct VariableStorageDef {
    chunk_shape: Option<Vec<u64>>,
    chunk_policy: Option<ChunkPolicy>,
    shuffle: bool,
    deflate_level: Option<u8>,
    #[cfg(feature = "netcdf4")]
    deflate_profile: Option<DeflateProfile>,
    fletcher32: bool,
    #[cfg(feature = "netcdf4")]
    extra_filters: Vec<H5FilterDescription>,
    fill_mode: Option<NcFillMode>,
    fill_time: Option<NcFillTime>,
    endianness: NcEndianness,
    #[cfg(feature = "netcdf4")]
    quantize: Option<QuantizeConfig>,
    #[cfg(feature = "netcdf4")]
    chunk_index_format: Option<ChunkIndexFormat>,
}

impl VariableStorageDef {
    fn has_filters(&self) -> bool {
        #[cfg(feature = "netcdf4")]
        let has_extra = !self.extra_filters.is_empty();
        #[cfg(not(feature = "netcdf4"))]
        let has_extra = false;
        self.shuffle || self.deflate_level.is_some() || self.fletcher32 || has_extra
    }

    fn has_nc4_options(&self) -> bool {
        #[cfg(feature = "netcdf4")]
        let has_quant = self.quantize.is_some();
        #[cfg(not(feature = "netcdf4"))]
        let has_quant = false;
        self.chunk_shape.is_some() || self.has_filters() || has_quant
    }
}

/// Builder for a single NetCDF file.
#[derive(Debug, Clone, Default)]
pub struct NcFileBuilder {
    dimensions: Vec<DimensionDef>,
    attributes: Vec<NcAttribute>,
    attribute_metas: BTreeMap<String, NcAttrMeta>,
    groups: Vec<String>,
    group_attributes: Vec<GroupAttributeDef>,
    group_attribute_metas: BTreeMap<(String, String), NcAttrMeta>,
    variables: Vec<VariableDef>,
    fill_mode: NcFillMode,
    layout_hints: LayoutHints,
    chunking_config: ChunkingConfig,
    archival_profile: Option<NcArchivalProfile>,
    verify_on_close: bool,
    #[cfg(feature = "netcdf4")]
    deflate_profile: DeflateProfile,
    #[cfg(feature = "netcdf4")]
    dense_storage: Option<DenseStorageConfig>,
    #[cfg(feature = "netcdf4")]
    chunk_index_format: ChunkIndexFormat,
    #[cfg(feature = "netcdf4")]
    explicit_committed_types: Vec<(String, NcType)>,
    #[cfg(feature = "netcdf4")]
    links: Vec<hdf5_writer::LinkBuilder>,
    #[cfg(feature = "netcdf4")]
    userblock_size: u64,
}

impl NcFileBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Configure an archival writer profile (for example [`NcArchivalProfile::archival_nc4_classic`]).
    pub fn set_archival_profile(&mut self, profile: Option<NcArchivalProfile>) -> &mut Self {
        self.archival_profile = profile;
        self
    }

    /// Set the default [`DeflateProfile`] used for NetCDF-4 `FILTER_DEFLATE` chunks.
    #[cfg(feature = "netcdf4")]
    pub fn set_deflate_profile(&mut self, profile: DeflateProfile) -> &mut Self {
        self.deflate_profile = profile;
        self
    }

    /// Return the default [`DeflateProfile`] configured on this builder.
    #[cfg(feature = "netcdf4")]
    pub fn deflate_profile(&self) -> DeflateProfile {
        self.deflate_profile
    }

    /// Fluent setter for [`Self::set_archival_profile`].
    pub fn with_archival_profile(mut self, profile: NcArchivalProfile) -> Self {
        self.archival_profile = Some(profile);
        self
    }

    /// Return the active archival writer profile, if any.
    pub fn archival_profile(&self) -> Option<NcArchivalProfile> {
        self.archival_profile
    }

    /// Enable or disable pre-close checksum verification (`verify_on_close`).
    pub fn set_verify_on_close(&mut self, enabled: bool) -> &mut Self {
        self.verify_on_close = enabled;
        self
    }

    /// Fluent setter for [`Self::set_verify_on_close`].
    pub fn with_verify_on_close(mut self, enabled: bool) -> Self {
        self.verify_on_close = enabled;
        self
    }

    /// Return `true` when post-write verification is enabled directly or by `archival_profile`.
    pub fn effective_verify_on_close(&self) -> bool {
        self.verify_on_close || self.archival_profile.is_some_and(|p| p.verify_on_close)
    }

    /// Add an explicit HDF5 hard, soft, or external link (NetCDF-4 only).
    #[cfg(feature = "netcdf4")]
    pub fn add_link(&mut self, link: hdf5_writer::LinkBuilder) -> Result<()> {
        link.validate().map_err(hdf5_error_to_unsupported)?;
        self.links.push(link);
        Ok(())
    }

    /// Configure the HDF5 userblock byte size (`0`, or power of 2 `>= 512`).
    #[cfg(feature = "netcdf4")]
    pub fn set_userblock_size(&mut self, userblock_size: u64) -> Result<()> {
        hdf5_writer::validate_userblock_size(userblock_size).map_err(hdf5_error_to_unsupported)?;
        self.userblock_size = userblock_size;
        Ok(())
    }

    pub fn add_dimension(&mut self, name: impl Into<String>, size: u64) -> Result<DimensionId> {
        let name = name.into();
        validate_name(&name, "dimension")?;
        self.add_dimension_def(name, size, false)
    }

    pub fn add_dimension_path(
        &mut self,
        path: impl Into<String>,
        size: u64,
    ) -> Result<DimensionId> {
        let path = validate_path_name(path.into(), "dimension")?;
        self.add_dimension_def(path, size, false)
    }

    /// Add a 0-sized fixed dimension path for HDF5/NetCDF-4 empty datasets.
    #[cfg(feature = "netcdf4")]
    pub fn add_zero_sized_fixed_dimension_path(
        &mut self,
        path: impl Into<String>,
    ) -> Result<DimensionId> {
        let path = validate_path_name(path.into(), "dimension")?;
        self.add_dimension_def_unchecked(path, 0, false)
    }

    pub fn add_unlimited_dimension(&mut self, name: impl Into<String>) -> Result<DimensionId> {
        let name = name.into();
        validate_name(&name, "dimension")?;
        self.add_dimension_def(name, 0, true)
    }

    pub fn add_unlimited_dimension_path(&mut self, path: impl Into<String>) -> Result<DimensionId> {
        let path = validate_path_name(path.into(), "dimension")?;
        self.add_dimension_def(path, 0, true)
    }

    pub fn add_attribute(&mut self, name: impl Into<String>, value: NcAttrValue) -> Result<()> {
        self.add_attribute_inner(name, value, None)
    }

    /// Add a global attribute with explicit [`NcAttrMeta`] provenance (e.g. raw
    /// non-UTF-8 `NC_CHAR` bytes).
    pub fn add_attribute_with_meta(
        &mut self,
        name: impl Into<String>,
        value: NcAttrValue,
        meta: NcAttrMeta,
    ) -> Result<()> {
        self.add_attribute_inner(name, value, Some(meta))
    }

    fn add_attribute_inner(
        &mut self,
        name: impl Into<String>,
        value: NcAttrValue,
        meta: Option<NcAttrMeta>,
    ) -> Result<()> {
        let name = name.into();
        validate_name(&name, "attribute")?;
        ensure_unique_attr(&self.attributes, &name)?;
        if let Some(meta) = meta {
            self.attribute_metas.insert(name.clone(), meta);
        }
        self.attributes.push(NcAttribute { name, value });
        Ok(())
    }

    /// Add or replace a global attribute on the builder.
    pub fn set_attribute(&mut self, name: impl Into<String>, value: NcAttrValue) -> Result<()> {
        let name = name.into();
        validate_name(&name, "attribute")?;
        self.attribute_metas.remove(&name);
        if let Some(existing) = self.attributes.iter_mut().find(|a| a.name == name) {
            existing.value = value;
        } else {
            self.attributes.push(NcAttribute { name, value });
        }
        Ok(())
    }

    pub fn add_group(&mut self, group_path: impl Into<String>) -> Result<()> {
        let group_path = validate_path_name(group_path.into(), "group")?;
        if !self.groups.iter().any(|g| g == &group_path) {
            self.groups.push(group_path);
        }
        Ok(())
    }

    pub fn add_group_attribute(
        &mut self,
        group_path: impl Into<String>,
        name: impl Into<String>,
        value: NcAttrValue,
    ) -> Result<()> {
        self.add_group_attribute_inner(group_path, name, value, None)
    }

    /// Add a group attribute with explicit [`NcAttrMeta`] provenance (e.g. raw
    /// non-UTF-8 `NC_CHAR` bytes).
    pub fn add_group_attribute_with_meta(
        &mut self,
        group_path: impl Into<String>,
        name: impl Into<String>,
        value: NcAttrValue,
        meta: NcAttrMeta,
    ) -> Result<()> {
        self.add_group_attribute_inner(group_path, name, value, Some(meta))
    }

    fn add_group_attribute_inner(
        &mut self,
        group_path: impl Into<String>,
        name: impl Into<String>,
        value: NcAttrValue,
        meta: Option<NcAttrMeta>,
    ) -> Result<()> {
        let group_path = validate_path_name(group_path.into(), "group")?;
        let name = name.into();
        validate_name(&name, "attribute")?;
        if self
            .group_attributes
            .iter()
            .any(|attr| attr.group_path == group_path && attr.attribute.name == name)
        {
            return Err(Error::InvalidDefinition(format!(
                "duplicate attribute '{name}' on group '{group_path}'"
            )));
        }
        if let Some(meta) = meta {
            self.group_attribute_metas
                .insert((group_path.clone(), name.clone()), meta);
        }
        self.group_attributes.push(GroupAttributeDef {
            group_path,
            attribute: NcAttribute { name, value },
        });
        Ok(())
    }

    /// Add or replace an attribute on a named group.
    pub fn set_group_attribute(
        &mut self,
        group_path: impl Into<String>,
        name: impl Into<String>,
        value: NcAttrValue,
    ) -> Result<()> {
        let group_path = validate_path_name(group_path.into(), "group")?;
        let name = name.into();
        validate_name(&name, "attribute")?;
        self.group_attribute_metas
            .remove(&(group_path.clone(), name.clone()));
        if let Some(existing) = self
            .group_attributes
            .iter_mut()
            .find(|attr| attr.group_path == group_path && attr.attribute.name == name)
        {
            existing.attribute.value = value;
        } else {
            self.group_attributes.push(GroupAttributeDef {
                group_path,
                attribute: NcAttribute { name, value },
            });
        }
        Ok(())
    }

    pub fn add_variable<T: NcWriteType>(
        &mut self,
        name: impl Into<String>,
        dimensions: &[DimensionId],
    ) -> Result<VariableId> {
        self.add_variable_with_type(name, dimensions, T::nc_type())
    }

    pub fn add_variable_path<T: NcWriteType>(
        &mut self,
        path: impl Into<String>,
        dimensions: &[DimensionId],
    ) -> Result<VariableId> {
        self.add_variable_path_with_type(path, dimensions, T::nc_type())
    }

    pub fn add_char_variable(
        &mut self,
        name: impl Into<String>,
        dimensions: &[DimensionId],
    ) -> Result<VariableId> {
        self.add_variable_with_type(name, dimensions, NcType::Char)
    }

    pub fn add_char_variable_path(
        &mut self,
        path: impl Into<String>,
        dimensions: &[DimensionId],
    ) -> Result<VariableId> {
        self.add_variable_path_with_type(path, dimensions, NcType::Char)
    }

    pub fn add_string_variable(
        &mut self,
        name: impl Into<String>,
        dimensions: &[DimensionId],
    ) -> Result<VariableId> {
        self.add_variable_with_type(name, dimensions, NcType::String)
    }

    pub fn add_string_variable_path(
        &mut self,
        path: impl Into<String>,
        dimensions: &[DimensionId],
    ) -> Result<VariableId> {
        self.add_variable_path_with_type(path, dimensions, NcType::String)
    }

    pub fn add_user_defined_variable(
        &mut self,
        name: impl Into<String>,
        dimensions: &[DimensionId],
        dtype: NcType,
    ) -> Result<VariableId> {
        validate_supported_user_defined_type(&dtype)?;
        self.add_variable_with_type(name, dimensions, dtype)
    }

    pub fn add_user_defined_variable_path(
        &mut self,
        path: impl Into<String>,
        dimensions: &[DimensionId],
        dtype: NcType,
    ) -> Result<VariableId> {
        validate_supported_user_defined_type(&dtype)?;
        self.add_variable_path_with_type(path, dimensions, dtype)
    }

    pub fn add_variable_attribute(
        &mut self,
        variable: VariableId,
        name: impl Into<String>,
        value: NcAttrValue,
    ) -> Result<()> {
        self.add_variable_attribute_inner(variable, name, value, None)
    }

    /// Add a variable attribute with explicit [`NcAttrMeta`] provenance (e.g. raw
    /// non-UTF-8 `NC_CHAR` bytes).
    pub fn add_variable_attribute_with_meta(
        &mut self,
        variable: VariableId,
        name: impl Into<String>,
        value: NcAttrValue,
        meta: NcAttrMeta,
    ) -> Result<()> {
        self.add_variable_attribute_inner(variable, name, value, Some(meta))
    }

    fn add_variable_attribute_inner(
        &mut self,
        variable: VariableId,
        name: impl Into<String>,
        value: NcAttrValue,
        meta: Option<NcAttrMeta>,
    ) -> Result<()> {
        let name = name.into();
        validate_name(&name, "attribute")?;
        let variable = self.variable_mut(variable)?;
        ensure_unique_attr(&variable.attributes, &name)?;
        if name == FILL_VALUE_ATTR_NAME {
            let fv = fill_value_from_attr_with_meta(&variable.dtype, &value, meta.as_ref())?;
            variable.fill_value = Some(fv);
        }
        if let Some(meta) = meta {
            variable.attribute_metas.insert(name.clone(), meta);
        }
        variable.attributes.push(NcAttribute { name, value });
        Ok(())
    }

    /// Add or replace an attribute on a variable.
    pub fn set_variable_attribute(
        &mut self,
        variable: VariableId,
        name: impl Into<String>,
        value: NcAttrValue,
    ) -> Result<()> {
        let name = name.into();
        validate_name(&name, "attribute")?;
        let variable = self.variable_mut(variable)?;
        variable.attribute_metas.remove(&name);
        if name == FILL_VALUE_ATTR_NAME {
            let fv = fill_value_from_attr(&variable.dtype, &value)?;
            variable.fill_value = Some(fv);
        }
        if let Some(existing) = variable.attributes.iter_mut().find(|a| a.name == name) {
            existing.value = value;
        } else {
            variable.attributes.push(NcAttribute { name, value });
        }
        Ok(())
    }

    pub fn set_variable_fill_value<T: NcFillValueType>(
        &mut self,
        variable: VariableId,
        value: T,
    ) -> Result<()> {
        let variable = self.variable_mut(variable)?;
        let expected = T::nc_type();
        let dtype_matches = variable.dtype == expected
            || matches!(&variable.dtype, NcType::Enum { base, .. } if base.as_ref() == &expected);
        if !dtype_matches {
            return Err(Error::TypeMismatch {
                expected: format!("{:?}", variable.dtype),
                actual: format!("{expected:?}"),
            });
        }

        let mut classic_bytes = Vec::with_capacity(expected.size()?);
        value.write_one_be(&mut classic_bytes);
        let mut hdf5_bytes = Vec::with_capacity(expected.size()?);
        value.write_one_le(&mut hdf5_bytes);
        set_variable_fill_value_metadata(
            variable,
            value.fill_attr_value(),
            classic_bytes,
            hdf5_bytes,
        )
    }

    pub fn set_variable_chunking(
        &mut self,
        variable: VariableId,
        chunk_shape: impl Into<Vec<u64>>,
    ) -> Result<()> {
        let variable = self.variable_mut(variable)?;
        let chunk_shape = chunk_shape.into();
        validate_chunk_shape_for_variable(variable, &chunk_shape)?;
        variable.storage.chunk_shape = Some(chunk_shape);
        Ok(())
    }

    pub fn set_variable_shuffle(&mut self, variable: VariableId, enabled: bool) -> Result<()> {
        let variable = self.variable_mut(variable)?;
        reject_scalar_filtered_variable(variable)?;
        variable.storage.shuffle = enabled;
        Ok(())
    }

    pub fn set_variable_deflate(
        &mut self,
        variable: VariableId,
        level: Option<u8>,
        shuffle: bool,
    ) -> Result<()> {
        if let Some(level) = level {
            if level > 9 {
                return Err(Error::InvalidDefinition(
                    "deflate level must be in 0..=9".into(),
                ));
            }
        }
        let variable = self.variable_mut(variable)?;
        reject_scalar_filtered_variable(variable)?;
        variable.storage.deflate_level = level;
        variable.storage.shuffle = shuffle;
        Ok(())
    }

    /// Override the [`DeflateProfile`] used when encoding `FILTER_DEFLATE` chunks
    /// for `variable`.
    #[cfg(feature = "netcdf4")]
    pub fn set_variable_deflate_profile(
        &mut self,
        variable: VariableId,
        profile: DeflateProfile,
    ) -> Result<()> {
        let variable = self.variable_mut(variable)?;
        variable.storage.deflate_profile = Some(profile);
        Ok(())
    }

    pub fn set_fill_mode(&mut self, mode: NcFillMode) -> NcFillMode {
        std::mem::replace(&mut self.fill_mode, mode)
    }

    /// Equivalent to `nc_set_fill(ncid, NC_NOFILL, &old)`.
    pub fn set_fill_off(&mut self) -> NcFillMode {
        self.set_fill_mode(NcFillMode::NoFill)
    }

    /// Equivalent to `nc_set_fill(ncid, NC_FILL, &old)`.
    pub fn set_fill_on(&mut self) -> NcFillMode {
        self.set_fill_mode(NcFillMode::Fill)
    }

    pub fn fill_mode(&self) -> NcFillMode {
        self.fill_mode
    }

    pub fn set_variable_fill_mode(&mut self, variable: VariableId, mode: NcFillMode) -> Result<()> {
        let variable = self.variable_mut(variable)?;
        variable.storage.fill_mode = Some(mode);
        Ok(())
    }

    /// Equivalent to `nc_def_var_fill(..., no_fill, ...)`.
    pub fn set_variable_no_fill(&mut self, variable: VariableId, no_fill: bool) -> Result<()> {
        let mode = if no_fill {
            NcFillMode::NoFill
        } else {
            NcFillMode::Fill
        };
        self.set_variable_fill_mode(variable, mode)
    }

    pub fn set_variable_fill_time(
        &mut self,
        variable: VariableId,
        fill_time: NcFillTime,
    ) -> Result<()> {
        let variable = self.variable_mut(variable)?;
        variable.storage.fill_time = Some(fill_time);
        Ok(())
    }

    pub fn set_variable_fletcher32(&mut self, variable: VariableId, enabled: bool) -> Result<()> {
        let variable = self.variable_mut(variable)?;
        reject_scalar_filtered_variable(variable)?;
        variable.storage.fletcher32 = enabled;
        Ok(())
    }

    /// Attach an arbitrary HDF5 filter (e.g., Zstd, LZ4, BZip2, Blosc, Blosc2,
    /// Bitshuffle, SZIP, N-Bit, ScaleOffset) to a NetCDF-4 variable. Fails early
    /// with [`Error::UnsupportedFeature`] for unwritable filters.
    #[cfg(feature = "netcdf4")]
    pub fn add_variable_filter(
        &mut self,
        variable: VariableId,
        filter: H5FilterDescription,
    ) -> Result<()> {
        let supported = supported_filters();
        if !supported.iter().any(|c| c.id == filter.id && c.can_write) {
            return Err(Error::UnsupportedFeature(format!(
                "{} is not supported for writing",
                format_filter_id(filter.id)
            )));
        }
        let variable = self.variable_mut(variable)?;
        reject_scalar_filtered_variable(variable)?;
        variable.storage.extra_filters.push(filter);
        Ok(())
    }

    /// Write typed `NcType::Compound` records using [`netcdf_core::NcValue::Compound`],
    /// validating every field name, offset, size, and nested value before encoding.
    pub fn write_compound_variable(
        &mut self,
        variable: VariableId,
        records: &[netcdf_core::NcValue],
    ) -> Result<()> {
        let dtype = {
            let var = self.variable(variable)?;
            if !matches!(var.dtype, NcType::Compound { .. }) {
                return Err(Error::TypeMismatch {
                    expected: "Compound".into(),
                    actual: format!("{:?}", var.dtype),
                });
            }
            validate_fixed_width_user_defined_type(&var.dtype)?;
            var.dtype.clone()
        };
        let record_size = dtype.size()?;
        let mut encoded =
            Vec::with_capacity(records.len().checked_mul(record_size).ok_or_else(|| {
                Error::InvalidDefinition("compound variable byte size overflow".into())
            })?);
        for rec in records {
            let mut slot = vec![0u8; record_size];
            encode_typed_nc_value(&dtype, rec, &mut slot)?;
            encoded.extend_from_slice(&slot);
        }
        self.write_user_defined_variable_bytes(variable, &encoded)
    }

    /// Set per-variable NetCDF-4 on-disk byte order (`NC_ENDIAN_LITTLE` / `NC_ENDIAN_BIG`).
    pub fn set_variable_endianness(
        &mut self,
        variable: VariableId,
        endianness: NcEndianness,
    ) -> Result<()> {
        self.variable_mut(variable)?.storage.endianness = endianness;
        Ok(())
    }

    /// Set an explicit `_FillValue` string for an `NC_STRING` variable.
    pub fn set_variable_fill_value_string(
        &mut self,
        variable: VariableId,
        value: impl Into<String>,
    ) -> Result<()> {
        let val = value.into();
        if val.as_bytes().contains(&0) {
            return Err(Error::InvalidDefinition(
                "NC_STRING _FillValue cannot contain NUL bytes".into(),
            ));
        }
        let var = self.variable_mut(variable)?;
        if var.dtype != NcType::String {
            return Err(Error::TypeMismatch {
                expected: "String".into(),
                actual: format!("{:?}", var.dtype),
            });
        }
        var.fill_value_string = Some(val.clone());
        var.attributes.retain(|a| a.name != FILL_VALUE_ATTR_NAME);
        var.attributes.push(NcAttribute {
            name: FILL_VALUE_ATTR_NAME.to_string(),
            value: NcAttrValue::Strings(vec![val]),
        });
        Ok(())
    }

    /// Write nested `VLen<String>` sequences into a NetCDF-4 variable.
    pub fn write_vlen_string_sequences<S: AsRef<str>>(
        &mut self,
        variable: VariableId,
        rows: &[Vec<S>],
    ) -> Result<()> {
        let row_count = nested_row_count(rows.len(), "vlen string sequence count")?;
        {
            let var = self.variable_mut(variable)?;
            let NcType::VLen { base } = &var.dtype else {
                return Err(Error::TypeMismatch {
                    expected: "VLen<String>".into(),
                    actual: format!("{:?}", var.dtype),
                });
            };
            if base.as_ref() != &NcType::String {
                return Err(Error::TypeMismatch {
                    expected: "VLen<String>".into(),
                    actual: format!("{:?}", var.dtype),
                });
            }
            let mut owned = Vec::with_capacity(rows.len());
            for row in rows {
                owned.push(row.iter().map(|s| s.as_ref().to_string()).collect());
            }
            var.reset_for_hdf5_vlen_write();
            var.vlen_nested_strings = Some(owned);
        }
        self.update_unlimited_extents_from_element_count(variable, row_count)
    }

    /// Write nested `VLen<VLen<T>>` byte sequences into a NetCDF-4 variable.
    pub fn write_vlen_nested_sequences(
        &mut self,
        variable: VariableId,
        rows: Vec<Vec<Vec<u8>>>,
    ) -> Result<()> {
        let row_count = nested_row_count(rows.len(), "vlen nested sequence count")?;
        {
            let var = self.variable_mut(variable)?;
            let NcType::VLen { base } = &var.dtype else {
                return Err(Error::TypeMismatch {
                    expected: "VLen<VLen<T>>".into(),
                    actual: format!("{:?}", var.dtype),
                });
            };
            if !matches!(base.as_ref(), NcType::VLen { .. }) {
                return Err(Error::TypeMismatch {
                    expected: "VLen<VLen<T>>".into(),
                    actual: format!("{:?}", var.dtype),
                });
            }
            var.reset_for_hdf5_vlen_write();
            var.vlen_nested_sequences = Some(rows);
        }
        self.update_unlimited_extents_from_element_count(variable, row_count)
    }

    /// Register an explicit HDF5 committed (named) datatype path (`H5Tcommit`).
    #[cfg(feature = "netcdf4")]
    pub fn commit_datatype_path(&mut self, path: impl Into<String>, dtype: NcType) -> Result<()> {
        let p = validate_path_name(path.into(), "committed datatype")?;
        let _ = nc_type_to_hdf5(&dtype)?;
        if let Some((_, existing)) = self
            .explicit_committed_types
            .iter()
            .find(|(ep, _)| ep == &p)
        {
            if existing == &dtype {
                return Ok(());
            }
            return Err(Error::InvalidDefinition(format!(
                "committed datatype '{p}' already exists with a different definition"
            )));
        }
        self.explicit_committed_types.push((p, dtype));
        Ok(())
    }

    /// Bind a NetCDF-4 variable to an explicitly committed datatype path.
    #[cfg(feature = "netcdf4")]
    pub fn set_variable_committed_datatype(
        &mut self,
        variable: VariableId,
        path: impl Into<String>,
    ) -> Result<()> {
        let p = validate_path_name(path.into(), "committed datatype")?;
        self.variable_mut(variable)?.committed_datatype = Some(p);
        Ok(())
    }

    /// Configure dense group-link / dense attribute storage thresholds for NetCDF-4 output.
    #[cfg(feature = "netcdf4")]
    pub fn set_dense_storage(&mut self, config: Option<DenseStorageConfig>) -> Result<()> {
        if let Some(cfg) = config {
            cfg.validate().map_err(hdf5_error_to_unsupported)?;
        }
        self.dense_storage = config;
        Ok(())
    }

    /// Configure default HDF5 layout v3/v4/v5 chunk index format for NetCDF-4 output.
    #[cfg(feature = "netcdf4")]
    pub fn set_chunk_index_format(&mut self, format: ChunkIndexFormat) {
        self.chunk_index_format = format;
    }

    /// Override HDF5 layout v3/v4/v5 chunk index format for a single variable.
    #[cfg(feature = "netcdf4")]
    pub fn set_variable_chunk_index_format(
        &mut self,
        variable: VariableId,
        format: ChunkIndexFormat,
    ) -> Result<()> {
        self.variable_mut(variable)?.storage.chunk_index_format = Some(format);
        Ok(())
    }

    /// Configure file-level Classic / NetCDF-4 alignment layout hints.
    pub fn set_layout_hints(&mut self, hints: LayoutHints) {
        self.layout_hints = hints;
    }

    /// Enable or disable cloud-optimized paged file-space layout (1 MiB pages).
    #[cfg(feature = "netcdf4")]
    pub fn set_cloud_optimized(&mut self, enabled: bool) {
        self.layout_hints = self.layout_hints.cloud_optimized(enabled);
    }

    /// Configure an explicit HDF5 paged file-space page size (power of two).
    #[cfg(feature = "netcdf4")]
    pub fn set_file_space_page_size(&mut self, page_size: u64) -> Result<()> {
        self.layout_hints = self.layout_hints.file_space_page_size(page_size)?;
        Ok(())
    }

    /// Return the configured layout hints.
    pub fn layout_hints(&self) -> &LayoutHints {
        &self.layout_hints
    }

    /// Configure the default NetCDF-4 chunking policy and thresholds.
    pub fn set_chunking_config(&mut self, config: ChunkingConfig) {
        self.chunking_config = config;
    }

    /// Set the default NetCDF-4 chunking policy (`NetcdfC`, `GreedyLastDim`, or NCO).
    pub fn set_chunk_policy(&mut self, policy: ChunkPolicy) {
        self.chunking_config.policy = policy;
    }

    /// Set the default target chunk size in bytes for N-D NetCDF-4 variables.
    pub fn set_chunk_target_bytes(&mut self, bytes: u64) {
        self.chunking_config.target_bytes = bytes.max(1);
    }

    /// Override the chunking policy for a single variable.
    pub fn set_variable_chunk_policy(
        &mut self,
        variable: VariableId,
        policy: ChunkPolicy,
    ) -> Result<()> {
        let variable = self.variable_mut(variable)?;
        variable.storage.chunk_policy = Some(policy);
        Ok(())
    }

    /// Configure lossy IEEE-754 quantization (`BitGroom`, `GranularBitRound`, or `BitRound`).
    ///
    /// Only `NcType::Float` (`f32`) and `NcType::Double` (`f64`) variables are
    /// accepted; other types return [`Error::InvalidDefinition`].
    #[cfg(feature = "netcdf4")]
    pub fn set_variable_quantize(
        &mut self,
        variable: VariableId,
        config: QuantizeConfig,
    ) -> Result<()> {
        let variable = self.variable_mut(variable)?;
        let qtype = quantize_float_type(&variable.dtype)?;
        config.validate(qtype).map_err(hdf5_error_to_unsupported)?;
        variable.storage.quantize = Some(config);
        Ok(())
    }

    /// Inspect the planned NetCDF-4 storage class, policy, and chunk count for a variable.
    pub fn plan_variable_storage(
        &self,
        variable: VariableId,
        allow_compact: bool,
    ) -> Result<ChunkPlanSummary> {
        let var = self.variable(variable)?;
        let shape: Vec<u64> = var
            .dim_ids
            .iter()
            .map(|id| {
                let d = &self.dimensions[id.0];
                if d.is_unlimited {
                    d.current_size
                } else {
                    d.size
                }
            })
            .collect();
        let is_unlimited: Vec<bool> = var
            .dim_ids
            .iter()
            .map(|id| self.dimensions[id.0].is_unlimited)
            .collect();
        let dim_names: Vec<&str> = var
            .dim_ids
            .iter()
            .map(|id| self.dimensions[id.0].name.as_str())
            .collect();
        let mut cfg = self.chunking_config.clone();
        if let Some(p) = var.storage.chunk_policy {
            cfg.policy = p;
        }
        chunking::plan_storage(
            &shape,
            &is_unlimited,
            &dim_names,
            var.dtype.size()?,
            var.storage.has_filters(),
            var.storage.chunk_shape.as_deref(),
            allow_compact,
            &cfg,
        )
    }

    /// Compute the alignment padding overhead for a Classic-family layout.
    pub fn classic_padding_report(&self, format: NcFormat) -> Result<LayoutPaddingReport> {
        let num_records = infer_num_records(self)?;
        let (planned, header) =
            plan_classic_layout_with_hints(self, format, num_records, &self.layout_hints)?;
        let header_len = u64::try_from(header.len())
            .map_err(|_| Error::InvalidDefinition("classic header length overflow".into()))?;
        let data_start = self.layout_hints.classic_data_start(header_len)?;
        let header_padding_bytes = data_start.saturating_sub(header_len);
        let mut cursor = data_start;
        let mut var_padding_bytes = 0u64;
        for var in planned.iter().filter(|v| !v.is_record) {
            if var.begin > cursor {
                var_padding_bytes = var_padding_bytes.saturating_add(var.begin - cursor);
            }
            cursor = checked_add(var.begin, var.layout_vsize, "fixed variable end")?;
        }
        let record_padding_bytes = planned
            .iter()
            .find(|v| v.is_record)
            .map_or(0, |first| first.begin.saturating_sub(cursor));
        Ok(LayoutPaddingReport {
            header_padding_bytes,
            var_padding_bytes,
            record_padding_bytes,
            total_padding_bytes: header_padding_bytes
                .saturating_add(var_padding_bytes)
                .saturating_add(record_padding_bytes),
        })
    }

    /// Write typed values in native little-endian HDF5 byte order directly,
    /// avoiding an intermediate big-endian conversion pass for NetCDF-4 files.
    /// Write raw little-endian bytes for a primitive or `Char` variable without
    /// allocating an intermediate typed `Vec<T>`.
    pub fn write_variable_le_bytes(
        &mut self,
        variable: VariableId,
        dtype: &NcType,
        le_bytes: &[u8],
        native_nc4: bool,
    ) -> Result<()> {
        let elem_count = {
            let variable = self.variable_mut(variable)?;
            if variable.dtype != *dtype {
                return Err(Error::TypeMismatch {
                    expected: format!("{:?}", variable.dtype),
                    actual: format!("{dtype:?}"),
                });
            }
            let elem_size = dtype.size()?;
            if elem_size == 0 || le_bytes.len() % elem_size != 0 {
                return Err(Error::InvalidDefinition(format!(
                    "variable '{}' data byte length {} is not divisible by element size {elem_size}",
                    variable.name,
                    le_bytes.len()
                )));
            }
            let count = le_bytes.len() / elem_size;
            if native_nc4 || elem_size == 1 {
                variable.data = le_bytes.to_vec();
                variable.data_encoding = if native_nc4 {
                    VariableDataEncoding::Hdf5Native
                } else {
                    VariableDataEncoding::ClassicBigEndian
                };
            } else {
                let mut data = Vec::with_capacity(le_bytes.len());
                let written = netcdf_core::byteswap::copy_swap_endian_uninit(
                    le_bytes,
                    &mut data.spare_capacity_mut()[..le_bytes.len()],
                    elem_size,
                );
                // SAFETY: `copy_swap_endian_uninit` initializes all `written == le_bytes.len()` bytes.
                unsafe {
                    data.set_len(written);
                }
                variable.data = data;
                variable.data_encoding = VariableDataEncoding::ClassicBigEndian;
            }
            variable.string_values = None;
            variable.vlen_values = None;
            count as u64
        };
        self.update_unlimited_extents_from_element_count(variable, elem_count)
    }

    pub fn write_variable_native<T: NcWriteType>(
        &mut self,
        variable: VariableId,
        values: &[T],
    ) -> Result<()> {
        {
            let variable = self.variable_mut(variable)?;
            let expected = T::nc_type();
            if variable.dtype != expected {
                return Err(Error::TypeMismatch {
                    expected: format!("{:?}", variable.dtype),
                    actual: format!("{expected:?}"),
                });
            }
            let mut data = Vec::with_capacity(std::mem::size_of_val(values));
            T::write_slice_le(values, &mut data);
            variable.data = data;
            variable.data_encoding = VariableDataEncoding::Hdf5Native;
            variable.string_values = None;
            variable.vlen_values = None;
        }
        self.update_unlimited_extents_from_element_count(variable, values.len() as u64)
    }

    pub fn write_variable<T: NcWriteType>(
        &mut self,
        variable: VariableId,
        values: &[T],
    ) -> Result<()> {
        {
            let variable = self.variable_mut(variable)?;
            let expected = T::nc_type();
            if variable.dtype != expected {
                return Err(Error::TypeMismatch {
                    expected: format!("{:?}", variable.dtype),
                    actual: format!("{:?}", expected),
                });
            }
            let mut data = Vec::with_capacity(std::mem::size_of_val(values));
            T::write_slice_be(values, &mut data);
            variable.data = data;
            variable.data_encoding = VariableDataEncoding::ClassicBigEndian;
            variable.string_values = None;
            variable.vlen_values = None;
        }
        self.update_unlimited_extents_from_element_count(variable, values.len() as u64)
    }

    pub fn write_variable_slice<T: NcWriteType>(
        &mut self,
        variable: VariableId,
        selection: &NcSliceInfo,
        values: &[T],
    ) -> Result<()> {
        let variable_def = self.variable(variable)?;
        let expected = T::nc_type();
        if variable_def.dtype != expected {
            return Err(Error::TypeMismatch {
                expected: format!("{:?}", variable_def.dtype),
                actual: format!("{expected:?}"),
            });
        }
        let resolved =
            self.resolve_variable_write_selection(variable_def, selection, expected.size()?)?;
        if values.len() != resolved.elements {
            return Err(Error::DataLengthMismatch {
                expected: resolved.elements,
                actual: values.len(),
            });
        }

        let elem_size = expected.size()?;
        let mut encoded = Vec::with_capacity(checked_mul_usize(
            values.len(),
            elem_size,
            "variable slice byte size",
        )?);
        T::write_slice_be(values, &mut encoded);

        let strides = row_major_strides(&resolved.shape, "writer slice stride")?;
        let total_elements =
            checked_shape_elements(&resolved.shape, "writer variable element count")?;
        {
            let file_fill_mode = self.fill_mode;
            let variable_def = self.variable_mut(variable)?;
            ensure_variable_slice_buffer(
                variable_def,
                &resolved.old_shape,
                &resolved.shape,
                total_elements,
                elem_size,
                resolved.can_grow,
                file_fill_mode,
            )?;
            scatter_slice_bytes(
                &mut variable_def.data,
                elem_size,
                &resolved.dims,
                &strides,
                &encoded,
            )?;
        }
        self.update_unlimited_extents_from_shape(variable, &resolved.shape)
    }

    pub fn write_char_variable(&mut self, variable: VariableId, bytes: &[u8]) -> Result<()> {
        {
            let variable = self.variable_mut(variable)?;
            if variable.dtype != NcType::Char {
                return Err(Error::TypeMismatch {
                    expected: "Char".into(),
                    actual: format!("{:?}", variable.dtype),
                });
            }
            variable.data = bytes.to_vec();
            variable.data_encoding = VariableDataEncoding::ClassicBigEndian;
            variable.string_values = None;
            variable.vlen_values = None;
        }
        self.update_unlimited_extents_from_element_count(variable, bytes.len() as u64)
    }

    pub fn write_char_variable_slice(
        &mut self,
        variable: VariableId,
        selection: &NcSliceInfo,
        bytes: &[u8],
    ) -> Result<()> {
        let variable_def = self.variable(variable)?;
        if variable_def.dtype != NcType::Char {
            return Err(Error::TypeMismatch {
                expected: "Char".into(),
                actual: format!("{:?}", variable_def.dtype),
            });
        }
        let resolved = self.resolve_variable_write_selection(variable_def, selection, 1)?;
        if bytes.len() != resolved.elements {
            return Err(Error::DataLengthMismatch {
                expected: resolved.elements,
                actual: bytes.len(),
            });
        }

        let strides = row_major_strides(&resolved.shape, "writer char slice stride")?;
        let total_elements =
            checked_shape_elements(&resolved.shape, "writer char variable element count")?;
        {
            let file_fill_mode = self.fill_mode;
            let variable_def = self.variable_mut(variable)?;
            ensure_variable_slice_buffer(
                variable_def,
                &resolved.old_shape,
                &resolved.shape,
                total_elements,
                1,
                resolved.can_grow,
                file_fill_mode,
            )?;
            scatter_slice_bytes(&mut variable_def.data, 1, &resolved.dims, &strides, bytes)?;
        }
        self.update_unlimited_extents_from_shape(variable, &resolved.shape)
    }

    pub fn write_char_variable_strings<S: AsRef<str>>(
        &mut self,
        variable: VariableId,
        values: &[S],
    ) -> Result<()> {
        let (name, width, inferred_unlimited) = {
            let variable_def = self.variable(variable)?;
            if variable_def.dtype != NcType::Char {
                return Err(Error::TypeMismatch {
                    expected: "Char".into(),
                    actual: format!("{:?}", variable_def.dtype),
                });
            }
            let inferred_unlimited =
                self.validate_char_string_value_count(variable_def, values.len())?;
            (
                variable_def.name.clone(),
                self.char_string_axis_width(variable_def)?,
                inferred_unlimited,
            )
        };
        let encoded = encode_char_string_values(&name, width, values)?;
        self.write_char_variable(variable, &encoded)?;
        if let Some((dimension, size)) = inferred_unlimited {
            if size > self.dimensions[dimension.0].current_size {
                self.dimensions[dimension.0].current_size = size;
            }
        }
        Ok(())
    }

    pub fn write_char_variable_strings_slice<S: AsRef<str>>(
        &mut self,
        variable: VariableId,
        selection: &NcSliceInfo,
        values: &[S],
    ) -> Result<()> {
        let (name, width, resolved) = {
            let variable_def = self.variable(variable)?;
            if variable_def.dtype != NcType::Char {
                return Err(Error::TypeMismatch {
                    expected: "Char".into(),
                    actual: format!("{:?}", variable_def.dtype),
                });
            }
            (
                variable_def.name.clone(),
                self.char_string_axis_width(variable_def)?,
                self.resolve_char_string_write_selection(variable_def, selection)?,
            )
        };
        if values.len() != resolved.elements {
            return Err(Error::DataLengthMismatch {
                expected: resolved.elements,
                actual: values.len(),
            });
        }

        let encoded = encode_char_string_values(&name, width, values)?;
        let mut selections = selection.selections.clone();
        selections.push(NcSliceInfoElem::Slice {
            start: 0,
            end: u64::try_from(width).map_err(|_| {
                Error::InvalidDefinition("char string width exceeds u64 capacity".into())
            })?,
            step: 1,
        });
        self.write_char_variable_slice(variable, &NcSliceInfo { selections }, &encoded)
    }

    pub fn write_user_defined_variable_bytes(
        &mut self,
        variable: VariableId,
        bytes: &[u8],
    ) -> Result<()> {
        let elem_size = {
            let variable = self.variable_mut(variable)?;
            validate_fixed_width_user_defined_type(&variable.dtype)?;
            let elem_size = variable.dtype.size()?;
            variable.data = bytes.to_vec();
            variable.data_encoding = VariableDataEncoding::Hdf5Native;
            variable.string_values = None;
            variable.vlen_values = None;
            elem_size
        };
        if bytes.len() % elem_size != 0 {
            return Err(Error::DataLengthMismatch {
                expected: bytes.len() + (elem_size - bytes.len() % elem_size),
                actual: bytes.len(),
            });
        }
        self.update_unlimited_extents_from_element_count(variable, (bytes.len() / elem_size) as u64)
    }

    pub fn write_user_defined_variable_slice_bytes(
        &mut self,
        variable: VariableId,
        selection: &NcSliceInfo,
        bytes: &[u8],
    ) -> Result<()> {
        let elem_size = {
            let variable = self.variable(variable)?;
            validate_fixed_width_user_defined_type(&variable.dtype)?;
            variable.dtype.size()?
        };
        self.write_native_variable_slice_bytes(variable, selection, bytes, elem_size)
    }

    pub fn write_enum_variable(
        &mut self,
        variable: VariableId,
        values: &[NcIntegerValue],
    ) -> Result<()> {
        {
            let variable = self.variable_mut(variable)?;
            let NcType::Enum { base, .. } = &variable.dtype else {
                return Err(Error::TypeMismatch {
                    expected: "Enum".into(),
                    actual: format!("{:?}", variable.dtype),
                });
            };
            let mut data = Vec::with_capacity(values.len() * base.size()?);
            for &value in values {
                data.extend_from_slice(&nc_enum_value_to_le_bytes(base, value)?);
            }
            variable.data = data;
            variable.data_encoding = VariableDataEncoding::Hdf5Native;
            variable.string_values = None;
            variable.vlen_values = None;
        }
        self.update_unlimited_extents_from_element_count(variable, values.len() as u64)
    }

    pub fn write_enum_variable_slice(
        &mut self,
        variable: VariableId,
        selection: &NcSliceInfo,
        values: &[NcIntegerValue],
    ) -> Result<()> {
        let base = {
            let variable = self.variable(variable)?;
            let NcType::Enum { base, .. } = &variable.dtype else {
                return Err(Error::TypeMismatch {
                    expected: "Enum".into(),
                    actual: format!("{:?}", variable.dtype),
                });
            };
            base.clone()
        };
        let elem_size = base.size()?;
        let mut data = Vec::with_capacity(checked_mul_usize(
            values.len(),
            elem_size,
            "enum slice byte size",
        )?);
        for &value in values {
            data.extend_from_slice(&nc_enum_value_to_le_bytes(&base, value)?);
        }
        self.write_native_variable_slice_bytes(variable, selection, &data, elem_size)
    }

    pub fn write_opaque_variable<S: AsRef<[u8]>>(
        &mut self,
        variable: VariableId,
        values: &[S],
    ) -> Result<()> {
        {
            let variable = self.variable_mut(variable)?;
            let NcType::Opaque { size, .. } = &variable.dtype else {
                return Err(Error::TypeMismatch {
                    expected: "Opaque".into(),
                    actual: format!("{:?}", variable.dtype),
                });
            };
            let size = usize::try_from(*size).map_err(|_| {
                Error::InvalidDefinition("opaque element size exceeds platform usize".into())
            })?;
            let mut data = Vec::with_capacity(values.len() * size);
            for value in values {
                let value = value.as_ref();
                if value.len() != size {
                    return Err(Error::DataLengthMismatch {
                        expected: size,
                        actual: value.len(),
                    });
                }
                data.extend_from_slice(value);
            }
            variable.data = data;
            variable.data_encoding = VariableDataEncoding::Hdf5Native;
            variable.string_values = None;
            variable.vlen_values = None;
        }
        self.update_unlimited_extents_from_element_count(variable, values.len() as u64)
    }

    pub fn write_opaque_variable_slice<S: AsRef<[u8]>>(
        &mut self,
        variable: VariableId,
        selection: &NcSliceInfo,
        values: &[S],
    ) -> Result<()> {
        let size = {
            let variable = self.variable(variable)?;
            let NcType::Opaque { size, .. } = &variable.dtype else {
                return Err(Error::TypeMismatch {
                    expected: "Opaque".into(),
                    actual: format!("{:?}", variable.dtype),
                });
            };
            usize::try_from(*size).map_err(|_| {
                Error::InvalidDefinition("opaque element size exceeds platform usize".into())
            })?
        };
        let mut data = Vec::with_capacity(checked_mul_usize(
            values.len(),
            size,
            "opaque slice byte size",
        )?);
        for value in values {
            let value = value.as_ref();
            if value.len() != size {
                return Err(Error::DataLengthMismatch {
                    expected: size,
                    actual: value.len(),
                });
            }
            data.extend_from_slice(value);
        }
        self.write_native_variable_slice_bytes(variable, selection, &data, size)
    }

    pub fn write_array_variable<T: NcWriteType>(
        &mut self,
        variable: VariableId,
        values: &[T],
    ) -> Result<()> {
        let variable_elements = {
            let variable = self.variable_mut(variable)?;
            let NcType::Array { base, .. } = &variable.dtype else {
                return Err(Error::TypeMismatch {
                    expected: "Array".into(),
                    actual: format!("{:?}", variable.dtype),
                });
            };
            let expected = T::nc_type();
            if base.as_ref() != &expected {
                return Err(Error::TypeMismatch {
                    expected: format!("{:?}", base),
                    actual: format!("{expected:?}"),
                });
            }
            let mut data = Vec::with_capacity(std::mem::size_of_val(values));
            T::write_slice_le(values, &mut data);
            let elem_size = variable.dtype.size()?;
            if data.len() % elem_size != 0 {
                return Err(Error::DataLengthMismatch {
                    expected: data.len() + (elem_size - data.len() % elem_size),
                    actual: data.len(),
                });
            }
            let variable_elements = (data.len() / elem_size) as u64;
            variable.data = data;
            variable.data_encoding = VariableDataEncoding::Hdf5Native;
            variable.string_values = None;
            variable.vlen_values = None;
            variable_elements
        };
        self.update_unlimited_extents_from_element_count(variable, variable_elements)
    }

    pub fn write_array_variable_slice<T: NcWriteType>(
        &mut self,
        variable: VariableId,
        selection: &NcSliceInfo,
        values: &[T],
    ) -> Result<()> {
        let elem_size = {
            let variable = self.variable(variable)?;
            let NcType::Array { base, .. } = &variable.dtype else {
                return Err(Error::TypeMismatch {
                    expected: "Array".into(),
                    actual: format!("{:?}", variable.dtype),
                });
            };
            let expected = T::nc_type();
            if base.as_ref() != &expected {
                return Err(Error::TypeMismatch {
                    expected: format!("{:?}", base),
                    actual: format!("{expected:?}"),
                });
            }
            variable.dtype.size()?
        };
        let mut data = Vec::with_capacity(checked_mul_usize(
            values.len(),
            T::nc_type().size()?,
            "array slice byte size",
        )?);
        T::write_slice_le(values, &mut data);
        self.write_native_variable_slice_bytes(variable, selection, &data, elem_size)
    }

    pub fn write_vlen_variable_bytes<S: AsRef<[u8]>>(
        &mut self,
        variable: VariableId,
        values: &[S],
    ) -> Result<()> {
        {
            let variable = self.variable_mut(variable)?;
            let NcType::VLen { base } = &variable.dtype else {
                return Err(Error::TypeMismatch {
                    expected: "VLen".into(),
                    actual: format!("{:?}", variable.dtype),
                });
            };
            validate_vlen_base_nc4_type(base)?;
            let base_size = base.size()?;
            let mut sequences = Vec::with_capacity(values.len());
            for value in values {
                let value = value.as_ref();
                if value.len() % base_size != 0 {
                    return Err(Error::InvalidDefinition(format!(
                        "vlen sequence byte length {} is not a multiple of base element size {base_size}",
                        value.len()
                    )));
                }
                sequences.push(value.to_vec());
            }
            variable.reset_for_hdf5_vlen_write();
            variable.vlen_values = Some(sequences);
        }
        let row_count = nested_row_count(values.len(), "vlen sequence count")?;
        self.update_unlimited_extents_from_element_count(variable, row_count)
    }

    pub fn write_vlen_variable<T: NcWriteType>(
        &mut self,
        variable: VariableId,
        values: &[Vec<T>],
    ) -> Result<()> {
        {
            let variable_def = self.variable_mut(variable)?;
            let NcType::VLen { base } = &variable_def.dtype else {
                return Err(Error::TypeMismatch {
                    expected: "VLen".into(),
                    actual: format!("{:?}", variable_def.dtype),
                });
            };
            let expected = T::nc_type();
            if base.as_ref() != &expected {
                return Err(Error::TypeMismatch {
                    expected: format!("{:?}", base),
                    actual: format!("{expected:?}"),
                });
            }

            let mut sequences = Vec::with_capacity(values.len());
            for sequence in values {
                let mut bytes = Vec::with_capacity(std::mem::size_of_val(sequence.as_slice()));
                T::write_slice_le(sequence.as_slice(), &mut bytes);
                sequences.push(bytes);
            }
            variable_def.reset_for_hdf5_vlen_write();
            variable_def.vlen_values = Some(sequences);
        }
        let row_count = nested_row_count(values.len(), "vlen sequence count")?;
        self.update_unlimited_extents_from_element_count(variable, row_count)
    }

    pub fn write_vlen_variable_slice_bytes<S: AsRef<[u8]>>(
        &mut self,
        variable: VariableId,
        selection: &NcSliceInfo,
        values: &[S],
    ) -> Result<()> {
        let (resolved, base_size) = {
            let variable_def = self.variable(variable)?;
            let NcType::VLen { base } = &variable_def.dtype else {
                return Err(Error::TypeMismatch {
                    expected: "VLen".into(),
                    actual: format!("{:?}", variable_def.dtype),
                });
            };
            validate_vlen_base_nc4_type(base)?;
            (
                self.resolve_variable_write_selection(variable_def, selection, 1)?,
                base.size()?,
            )
        };
        if values.len() != resolved.elements {
            return Err(Error::DataLengthMismatch {
                expected: resolved.elements,
                actual: values.len(),
            });
        }

        let mut sequences = Vec::with_capacity(values.len());
        for value in values {
            let value = value.as_ref();
            if value.len() % base_size != 0 {
                return Err(Error::InvalidDefinition(format!(
                    "vlen sequence byte length {} is not a multiple of base element size {base_size}",
                    value.len()
                )));
            }
            sequences.push(value.to_vec());
        }

        let strides = row_major_strides(&resolved.shape, "writer vlen slice stride")?;
        let total_elements =
            checked_shape_elements(&resolved.shape, "writer vlen variable element count")?;
        {
            let variable_def = self.variable_mut(variable)?;
            ensure_variable_vlen_slice_buffer(
                variable_def,
                &resolved.old_shape,
                &resolved.shape,
                total_elements,
                resolved.can_grow,
            )?;
            let vlen_values = variable_def.vlen_values.as_mut().ok_or_else(|| {
                Error::InvalidDefinition(format!(
                    "vlen variable '{}' has no initialized sequence data",
                    variable_def.name
                ))
            })?;
            scatter_slice_values(vlen_values, &resolved.dims, &strides, &sequences)?;
        }
        self.update_unlimited_extents_from_shape(variable, &resolved.shape)
    }

    pub fn write_vlen_variable_slice<T: NcWriteType>(
        &mut self,
        variable: VariableId,
        selection: &NcSliceInfo,
        values: &[Vec<T>],
    ) -> Result<()> {
        let resolved = {
            let variable_def = self.variable(variable)?;
            let NcType::VLen { base } = &variable_def.dtype else {
                return Err(Error::TypeMismatch {
                    expected: "VLen".into(),
                    actual: format!("{:?}", variable_def.dtype),
                });
            };
            let expected = T::nc_type();
            if base.as_ref() != &expected {
                return Err(Error::TypeMismatch {
                    expected: format!("{:?}", base),
                    actual: format!("{expected:?}"),
                });
            }
            self.resolve_variable_write_selection(variable_def, selection, 1)?
        };
        if values.len() != resolved.elements {
            return Err(Error::DataLengthMismatch {
                expected: resolved.elements,
                actual: values.len(),
            });
        }

        let mut sequences = Vec::with_capacity(values.len());
        for sequence in values {
            let mut bytes = Vec::with_capacity(std::mem::size_of_val(sequence.as_slice()));
            T::write_slice_le(sequence.as_slice(), &mut bytes);
            sequences.push(bytes);
        }

        let strides = row_major_strides(&resolved.shape, "writer vlen slice stride")?;
        let total_elements =
            checked_shape_elements(&resolved.shape, "writer vlen variable element count")?;
        {
            let variable_def = self.variable_mut(variable)?;
            ensure_variable_vlen_slice_buffer(
                variable_def,
                &resolved.old_shape,
                &resolved.shape,
                total_elements,
                resolved.can_grow,
            )?;
            let vlen_values = variable_def.vlen_values.as_mut().ok_or_else(|| {
                Error::InvalidDefinition(format!(
                    "vlen variable '{}' has no initialized sequence data",
                    variable_def.name
                ))
            })?;
            scatter_slice_values(vlen_values, &resolved.dims, &strides, &sequences)?;
        }
        self.update_unlimited_extents_from_shape(variable, &resolved.shape)
    }

    pub fn write_string_variable<S: AsRef<str>>(
        &mut self,
        variable: VariableId,
        values: &[S],
    ) -> Result<()> {
        {
            let variable = self.variable_mut(variable)?;
            if variable.dtype != NcType::String {
                return Err(Error::TypeMismatch {
                    expected: "String".into(),
                    actual: format!("{:?}", variable.dtype),
                });
            }

            let mut strings = Vec::with_capacity(values.len());
            for value in values {
                let value = value.as_ref();
                if value.as_bytes().contains(&0) {
                    return Err(Error::InvalidDefinition(
                        "NC_STRING variable values cannot contain NUL bytes".into(),
                    ));
                }
                strings.push(value.to_string());
            }
            variable.data.clear();
            variable.data_encoding = VariableDataEncoding::Hdf5Native;
            variable.string_values = Some(strings);
            variable.vlen_values = None;
        }
        self.update_unlimited_extents_from_element_count(variable, values.len() as u64)
    }

    pub fn write_string_variable_slice<S: AsRef<str>>(
        &mut self,
        variable: VariableId,
        selection: &NcSliceInfo,
        values: &[S],
    ) -> Result<()> {
        let variable_def = self.variable(variable)?;
        if variable_def.dtype != NcType::String {
            return Err(Error::TypeMismatch {
                expected: "String".into(),
                actual: format!("{:?}", variable_def.dtype),
            });
        }
        let resolved = self.resolve_variable_write_selection(variable_def, selection, 1)?;
        if values.len() != resolved.elements {
            return Err(Error::DataLengthMismatch {
                expected: resolved.elements,
                actual: values.len(),
            });
        }

        let mut strings = Vec::with_capacity(values.len());
        for value in values {
            let value = value.as_ref();
            if value.as_bytes().contains(&0) {
                return Err(Error::InvalidDefinition(
                    "NC_STRING variable values cannot contain NUL bytes".into(),
                ));
            }
            strings.push(value.to_string());
        }

        let strides = row_major_strides(&resolved.shape, "writer string slice stride")?;
        let total_elements =
            checked_shape_elements(&resolved.shape, "writer string variable element count")?;
        {
            let variable_def = self.variable_mut(variable)?;
            ensure_variable_string_slice_buffer(
                variable_def,
                &resolved.old_shape,
                &resolved.shape,
                total_elements,
                resolved.can_grow,
            )?;
            let string_values = variable_def.string_values.as_mut().ok_or_else(|| {
                Error::InvalidDefinition(format!(
                    "NC_STRING variable '{}' has no initialized string data",
                    variable_def.name
                ))
            })?;
            scatter_slice_values(string_values, &resolved.dims, &strides, &strings)?;
        }
        self.update_unlimited_extents_from_shape(variable, &resolved.shape)
    }

    pub fn write<W: Write>(&self, mut writer: W, options: NcWriteOptions) -> Result<NcFormat> {
        if let Some(profile) = self.archival_profile {
            profile.validate_write_format(options.format)?;
        }
        if options.format == NcWriteFormat::AutoClassic {
            return self.write_auto_classic(&mut writer);
        }

        let format = self.select_format(options)?;
        match format {
            NcFormat::Classic | NcFormat::Offset64 | NcFormat::Cdf5 => {
                self.write_classic_with_promotion(&mut writer, format)
            }
            NcFormat::Nc4 | NcFormat::Nc4Classic => self.write_nc4(&mut writer, format),
            NcFormat::Hdf4 => Err(Error::UnsupportedFeature(
                "HDF4 files are read-only; writing HDF4 format is not supported".into(),
            )),
        }
    }

    /// Write directly to a seekable sink. For NetCDF-4 files this streams the
    /// HDF5 sections directly to `writer` without buffering the whole file in
    /// one allocation.
    pub fn write_seek<W: Write + Seek>(
        &self,
        mut writer: W,
        options: NcWriteOptions,
    ) -> Result<NcFormat> {
        if let Some(profile) = self.archival_profile {
            profile.validate_write_format(options.format)?;
        }
        if options.format == NcWriteFormat::AutoClassic {
            return self.write_auto_classic(&mut writer);
        }
        let format = self.select_format(options)?;
        match format {
            NcFormat::Classic | NcFormat::Offset64 | NcFormat::Cdf5 => {
                self.write_classic_with_promotion(&mut writer, format)
            }
            NcFormat::Nc4 | NcFormat::Nc4Classic => self.write_nc4_seek(writer, format),
            NcFormat::Hdf4 => Err(Error::UnsupportedFeature(
                "HDF4 files are read-only; writing HDF4 format is not supported".into(),
            )),
        }
    }

    /// Write to `path` with optional same-directory atomic temp-file replacement
    /// (`temp file + verify_on_close + fsync + atomic rename`).
    pub fn write_path(
        &self,
        path: impl AsRef<std::path::Path>,
        options: NcWriteOptions,
        atomic: bool,
    ) -> Result<NcFormat> {
        self.write_path_with_mode(path.as_ref(), options, atomic, false)
    }

    /// Write to `path` exclusively (`create_new(true)` when `atomic=false`,
    /// non-overwriting publish when `atomic=true`), failing with
    /// [`std::io::ErrorKind::AlreadyExists`] if `path` already exists.
    pub fn write_path_exclusive(
        &self,
        path: impl AsRef<std::path::Path>,
        options: NcWriteOptions,
        atomic: bool,
    ) -> Result<NcFormat> {
        self.write_path_with_mode(path.as_ref(), options, atomic, true)
    }

    fn write_path_with_mode(
        &self,
        target: &std::path::Path,
        options: NcWriteOptions,
        atomic: bool,
        exclusive: bool,
    ) -> Result<NcFormat> {
        use std::fs::OpenOptions;

        if let Some(parent) = target.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let verify = self.effective_verify_on_close();
        struct RemoveGuard<'a> {
            path: &'a std::path::Path,
            active: bool,
            committed: bool,
        }
        impl Drop for RemoveGuard<'_> {
            fn drop(&mut self) {
                if self.active && !self.committed {
                    let _ = std::fs::remove_file(self.path);
                }
            }
        }

        if !atomic {
            let mut guard = RemoveGuard {
                path: target,
                active: false,
                committed: false,
            };
            let mut opts = OpenOptions::new();
            opts.read(true).write(true);
            if exclusive {
                opts.create_new(true);
            } else {
                opts.create(true).truncate(true);
            }
            let mut file = opts.open(target)?;
            // Arm cleanup only after `create_new(true)` succeeds so a pre-existing
            // target on `AlreadyExists` is never unlinked, and drop `file` before
            // `guard` on error (required on Windows).
            guard.active = exclusive;
            let format = self.write_seek_streaming_file(&mut file, options)?;
            file.flush()?;
            if verify {
                self.verify_written_file(&mut file, format)?;
            }
            file.sync_all()?;
            guard.committed = true;
            return Ok(format);
        }

        let parent = target
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| std::path::Path::new("."));
        let stem = target
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("output");
        let tmp_path = crate::classic_lifecycle::unique_sibling_temp_path(parent, stem);
        let mut guard = RemoveGuard {
            path: &tmp_path,
            active: true,
            committed: false,
        };
        let mut tmp_file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        let format = self.write_seek_streaming_file(&mut tmp_file, options)?;
        tmp_file.flush()?;
        if verify {
            self.verify_written_file(&mut tmp_file, format)?;
        }
        tmp_file.sync_all()?;
        drop(tmp_file);
        if exclusive {
            publish_exclusive_temp_file(&tmp_path, target)?;
        } else {
            replace_file_with_retry(&tmp_path, target, AtomicReplacePolicy::default())?;
        }
        guard.committed = true;
        Ok(format)
    }

    fn write_seek_streaming_file(
        &self,
        file: &mut std::fs::File,
        options: NcWriteOptions,
    ) -> Result<NcFormat> {
        if let Some(profile) = self.archival_profile {
            profile.validate_write_format(options.format)?;
        }
        if options.format == NcWriteFormat::AutoClassic {
            return self.write_auto_classic(file);
        }
        let format = self.select_format(options)?;
        match format {
            NcFormat::Classic | NcFormat::Offset64 | NcFormat::Cdf5 => {
                self.write_classic_with_promotion(file, format)
            }
            NcFormat::Nc4 | NcFormat::Nc4Classic => {
                #[cfg(feature = "netcdf4")]
                {
                    self.validate_for_nc4_bridge(format)?;
                    let hdf5_plan = self.build_hdf5_plan(format)?;
                    let _ = H5FileWriter::new(file, self.hdf5_write_options())
                        .finish(hdf5_plan)
                        .map_err(hdf5_error_to_unsupported)?;
                    Ok(format)
                }
                #[cfg(not(feature = "netcdf4"))]
                {
                    let _ = file;
                    Err(Error::UnsupportedFeature(
                        "NetCDF-4 writing requires the netcdf4 feature".into(),
                    ))
                }
            }
            NcFormat::Hdf4 => Err(Error::UnsupportedFeature(
                "HDF4 files are read-only; writing HDF4 format is not supported".into(),
            )),
        }
    }

    fn verify_written_file(&self, file: &mut std::fs::File, format: NcFormat) -> Result<()> {
        use std::io::{Read as _, SeekFrom};
        match format {
            NcFormat::Nc4 | NcFormat::Nc4Classic => {
                #[cfg(feature = "netcdf4")]
                {
                    let h5_profile = self.archival_profile.as_ref().map(|p| &p.hdf5);
                    let _ = hdf5_writer::verify_hdf5_file(file, h5_profile)
                        .map_err(hdf5_error_to_unsupported)?;
                    Ok(())
                }
                #[cfg(not(feature = "netcdf4"))]
                {
                    let _ = file;
                    Err(Error::UnsupportedFeature(
                        "NetCDF-4 verification requires the netcdf4 feature".into(),
                    ))
                }
            }
            NcFormat::Classic | NcFormat::Offset64 | NcFormat::Cdf5 => {
                file.seek(SeekFrom::Start(0))?;
                let mut hdr = [0u8; 4];
                file.read_exact(&mut hdr)?;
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
                Ok(())
            }
            NcFormat::Hdf4 => Err(Error::UnsupportedFeature(
                "HDF4 files are read-only; writing HDF4 format is not supported".into(),
            )),
        }
    }

    fn write_classic_with_promotion<W: Write>(
        &self,
        writer: &mut W,
        format: NcFormat,
    ) -> Result<NcFormat> {
        let (actual, plan) =
            if format == NcFormat::Classic && self.layout_hints.auto_promote_classic {
                self.build_promoted_classic_plan(NcFormat::Classic)?
            } else {
                (format, ClassicWritePlan::build(self, format)?)
            };
        plan.write(writer)?;
        Ok(actual)
    }

    fn build_promoted_classic_plan(
        &self,
        start_format: NcFormat,
    ) -> Result<(NcFormat, ClassicWritePlan<'_>)> {
        let chain: &[NcFormat] = match start_format {
            NcFormat::Classic => &[NcFormat::Classic, NcFormat::Offset64, NcFormat::Cdf5],
            NcFormat::Offset64 => &[NcFormat::Offset64, NcFormat::Cdf5],
            NcFormat::Cdf5 => &[NcFormat::Cdf5],
            _ => &[start_format],
        };
        let mut last_err = None;
        for &fmt in chain {
            match ClassicWritePlan::build(self, fmt) {
                Ok(plan) => return Ok((fmt, plan)),
                Err(err @ Error::FormatCapacityExceeded { .. }) => {
                    last_err = Some(err);
                }
                Err(err) => return Err(err),
            }
        }
        Err(last_err.unwrap_or_else(|| Error::FormatCapacityExceeded {
            reason: "schema exceeds all classic format capacity limits".into(),
        }))
    }

    pub fn to_vec(&self, options: NcWriteOptions) -> Result<(NcFormat, Vec<u8>)> {
        let mut data = Vec::new();
        let format = self.write(&mut data, options)?;
        Ok((format, data))
    }

    /// Consume the builder and serialize directly to bytes, moving variable
    /// buffers into the writer plan without cloning large payloads.
    pub fn into_vec(mut self, options: NcWriteOptions) -> Result<(NcFormat, Vec<u8>)> {
        if let Some(profile) = self.archival_profile {
            profile.validate_write_format(options.format)?;
        }
        let mut data = Vec::new();
        if options.format == NcWriteFormat::AutoClassic {
            let format = self.write_auto_classic(&mut data)?;
            return Ok((format, data));
        }
        let format = self.select_format(options)?;
        match format {
            NcFormat::Classic | NcFormat::Offset64 | NcFormat::Cdf5 => {
                let fmt = self.write_classic_with_promotion(&mut data, format)?;
                Ok((fmt, data))
            }
            NcFormat::Nc4 | NcFormat::Nc4Classic => {
                #[cfg(feature = "netcdf4")]
                {
                    self.validate_for_nc4_bridge(format)?;
                    let hdf5_plan = self.build_hdf5_plan_with_mode(format, true)?;
                    let bytes = hdf5_plan
                        .encode(self.hdf5_write_options())
                        .map_err(hdf5_error_to_unsupported)?;
                    Ok((format, bytes))
                }
                #[cfg(not(feature = "netcdf4"))]
                {
                    let _ = &mut self;
                    Err(Error::UnsupportedFeature(
                        "NetCDF-4 writing requires the netcdf4 feature".into(),
                    ))
                }
            }
            NcFormat::Hdf4 => Err(Error::UnsupportedFeature(
                "HDF4 files are read-only; writing HDF4 format is not supported".into(),
            )),
        }
    }

    #[cfg(feature = "netcdf4")]
    fn hdf5_write_options(&self) -> H5WriteOptions {
        H5WriteOptions::default()
            .with_alignment(self.layout_hints.hdf5_alignment)
            .with_meta_block_size(self.layout_hints.meta_block_size)
            .with_creation_order(true)
            .with_file_space(self.layout_hints.file_space)
            .with_dense_storage(self.dense_storage)
            .with_chunk_index_format(self.chunk_index_format)
            .with_archival_profile(self.archival_profile.map(|p| p.hdf5))
            .with_verify_on_close(self.effective_verify_on_close())
            .with_userblock_size(self.userblock_size)
            .with_deflate_profile(self.deflate_profile)
    }

    #[cfg(feature = "netcdf4")]
    fn write_nc4_seek<W: Write + Seek>(&self, mut writer: W, format: NcFormat) -> Result<NcFormat> {
        self.validate_for_nc4_bridge(format)?;
        let hdf5_plan = self.build_hdf5_plan(format)?;
        let opts = self.hdf5_write_options();
        if opts.effective_verify_on_close() {
            let bytes = hdf5_plan.encode(opts).map_err(hdf5_error_to_unsupported)?;
            writer.write_all(&bytes)?;
        } else {
            let _ = H5FileWriter::new(writer, opts)
                .finish(hdf5_plan)
                .map_err(hdf5_error_to_unsupported)?;
        }
        Ok(format)
    }

    #[cfg(not(feature = "netcdf4"))]
    fn write_nc4_seek<W: Write + Seek>(&self, _writer: W, _format: NcFormat) -> Result<NcFormat> {
        Err(Error::UnsupportedFeature(
            "NetCDF-4 writing requires the netcdf4 feature".into(),
        ))
    }

    fn write_auto_classic(&self, writer: &mut impl Write) -> Result<NcFormat> {
        let start = if self.requires_cdf5() {
            NcFormat::Cdf5
        } else {
            NcFormat::Classic
        };
        let (format, plan) = self.build_promoted_classic_plan(start)?;
        plan.write(writer)?;
        Ok(format)
    }

    #[cfg(feature = "netcdf4")]
    fn write_nc4(&self, writer: &mut impl Write, format: NcFormat) -> Result<NcFormat> {
        self.validate_for_nc4_bridge(format)?;
        let hdf5_plan = self.build_hdf5_plan(format)?;
        // Encode straight to bytes and write them to the caller's sink, rather
        // than routing through an intermediate seekable in-memory writer.
        let bytes = hdf5_plan
            .encode(self.hdf5_write_options())
            .map_err(hdf5_error_to_unsupported)?;
        writer.write_all(&bytes)?;
        Ok(format)
    }

    #[cfg(not(feature = "netcdf4"))]
    fn write_nc4(&self, _writer: &mut impl Write, _format: NcFormat) -> Result<NcFormat> {
        Err(Error::UnsupportedFeature(
            "NetCDF-4 writing requires the netcdf4 feature".into(),
        ))
    }

    #[cfg(feature = "netcdf4")]
    fn validate_for_nc4_bridge(&self, format: NcFormat) -> Result<()> {
        if let Some(profile) = self.archival_profile {
            profile.validate_builder(self, format)?;
        } else if format == NcFormat::Nc4Classic {
            validate_nc4_classic_strict_model(self)?;
        }
        let dimension_sizes = self.nc4_dimension_sizes()?;
        for variable in &self.variables {
            validate_nc4_variable_data(variable, &dimension_sizes, self.fill_mode)?;
            if let Some(ref q) = variable.storage.quantize {
                let qtype = quantize_float_type(&variable.dtype)?;
                q.validate(qtype).map_err(hdf5_error_to_unsupported)?;
            }
        }
        let var_h5_paths = plan_nc4_var_h5_paths(self)?;
        validate_nc4_var_paths(self, &var_h5_paths)
    }

    #[cfg(feature = "netcdf4")]
    fn build_hdf5_plan(&self, format: NcFormat) -> Result<hdf5_writer::Hdf5WritePlan> {
        self.build_hdf5_plan_inner(format, None)
    }

    #[cfg(feature = "netcdf4")]
    fn build_hdf5_plan_with_mode(
        &mut self,
        format: NcFormat,
        consume_data: bool,
    ) -> Result<hdf5_writer::Hdf5WritePlan> {
        if consume_data {
            let taken: Vec<Vec<u8>> = self
                .variables
                .iter_mut()
                .map(|v| std::mem::take(&mut v.data))
                .collect();
            self.build_hdf5_plan_inner(format, Some(taken))
        } else {
            self.build_hdf5_plan_inner(format, None)
        }
    }

    #[cfg(feature = "netcdf4")]
    fn build_hdf5_plan_inner(
        &self,
        format: NcFormat,
        mut consumed_data: Option<Vec<Vec<u8>>>,
    ) -> Result<hdf5_writer::Hdf5WritePlan> {
        let mut builder = Hdf5Builder::new();
        let dimension_sizes = self.nc4_dimension_sizes()?;
        if !self
            .attributes
            .iter()
            .any(|attr| attr.name == NC_PROPERTIES_ATTR_NAME)
        {
            builder = builder.attribute(H5AttributeBuilder::fixed_string(
                NC_PROPERTIES_ATTR_NAME,
                NC_PROPERTIES_VALUE,
            ));
        }
        if format == NcFormat::Nc4Classic {
            builder = builder.attribute(
                H5AttributeBuilder::scalar("_nc3_strict", 1_i32)
                    .map_err(hdf5_error_to_unsupported)?,
            );
        }
        for attr in &self.attributes {
            builder = builder.attribute(nc_attr_to_hdf5_with_meta(
                attr,
                self.attribute_metas.get(&attr.name),
            )?);
        }
        for group_path in &self.groups {
            builder = builder.group(group_path.as_str());
        }
        for group_attr in &self.group_attributes {
            let meta = self.group_attribute_metas.get(&(
                group_attr.group_path.clone(),
                group_attr.attribute.name.clone(),
            ));
            builder = builder.group_attribute(
                group_attr.group_path.as_str(),
                nc_attr_to_hdf5_with_meta(&group_attr.attribute, meta)?,
            );
        }

        // Reserve all existing group, dimension, and variable HDF5 paths so
        // generated committed datatype or CF quantization container names never collide.
        let mut reserved_paths = std::collections::BTreeSet::<String>::new();
        let var_h5_paths = plan_nc4_var_h5_paths(self)?;
        for group_path in &self.groups {
            insert_reserved_path_ancestors(&mut reserved_paths, group_path);
        }
        for dim in &self.dimensions {
            insert_reserved_path_ancestors(&mut reserved_paths, &dim.name);
        }
        for h5_path in &var_h5_paths {
            insert_reserved_path_ancestors(&mut reserved_paths, h5_path);
        }
        let mut committed_cache: Vec<(String, H5Datatype, String)> = Vec::new();
        for (dt_path, dt) in &self.explicit_committed_types {
            let h5_dt = nc_type_to_hdf5(dt)?;
            reserved_paths.insert(dt_path.clone());
            builder = builder.committed_datatype(H5CommittedDatatypeBuilder::new(
                dt_path.clone(),
                h5_dt.clone(),
            ));
            let parent = parent_group_path(dt_path).unwrap_or("");
            committed_cache.push((parent.to_string(), h5_dt, dt_path.clone()));
        }
        let mut cf_quant_containers: CfQuantContainerMap = std::collections::BTreeMap::new();

        for (dim_id, dimension) in self.dimensions.iter().enumerate() {
            if self
                .coordinate_variable_for_dimension(DimensionId(dim_id))
                .is_some()
            {
                continue;
            }
            let size = dimension_sizes[dim_id];
            // Hidden NetCDF-4 dimension scales carry metadata only (`SIZE 0, OFFSET HADDR_UNDEF`).
            let mut dataset = H5DatasetBuilder::new(
                &dimension.name,
                H5Datatype::FixedPoint {
                    size: 4,
                    signed: true,
                    byte_order: H5ByteOrder::LittleEndian,
                },
                vec![size],
            )
            .fill_time(H5FillTime::Never)
            .attribute(H5AttributeBuilder::fixed_string("CLASS", "DIMENSION_SCALE"))
            .attribute(H5AttributeBuilder::fixed_string(
                "NAME",
                format_hidden_scale_name(size),
            ))
            .attribute(
                H5AttributeBuilder::scalar("_Netcdf4Dimid", dim_id as i32)
                    .map_err(hdf5_error_to_unsupported)?,
            );
            if let Some(reference_list) =
                self.reference_list_attribute_with_paths(DimensionId(dim_id), &var_h5_paths)?
            {
                dataset = dataset.attribute(reference_list);
            }
            if dimension.is_unlimited {
                dataset = dataset.max_shape(vec![H5_UNLIMITED]).chunked(vec![1]);
            }
            builder = builder.dataset(dataset);
        }

        for (var_idx, variable) in self.variables.iter().enumerate() {
            let has_numeric_data = !variable.data.is_empty()
                || consumed_data
                    .as_ref()
                    .and_then(|v| v.get(var_idx))
                    .is_some_and(|d| !d.is_empty());
            let h5_path = &var_h5_paths[var_idx];
            let shape = variable
                .dim_ids
                .iter()
                .map(|id| dimension_sizes[id.0])
                .collect::<Vec<_>>();
            let effective_fill = effective_nc4_fill_time(self.fill_mode, variable);
            let is_virtual = variable.virtual_layout.is_some();
            let target_order = nc_endianness_to_hdf5(variable.storage.endianness);
            let mut dataset = if let Some(vds_spec) = &variable.virtual_layout {
                H5DatasetBuilder::new(h5_path, nc_type_to_hdf5(&variable.dtype)?, shape.clone())
                    .virtual_layout(vds_spec.clone())
            } else if variable.dtype == NcType::String {
                let empty = Vec::new();
                let values = match variable.string_values.as_ref() {
                    Some(values) => {
                        let fill_value = variable.fill_value_string.clone().unwrap_or_default();
                        maybe_resize_variable_values(
                            values,
                            variable.buffered_shape.as_deref(),
                            &shape,
                            fill_value,
                        )?
                    }
                    None if shape.contains(&0) => Cow::Borrowed(empty.as_slice()),
                    None => {
                        return Err(Error::InvalidDefinition(format!(
                            "NC_STRING variable '{}' has no string data",
                            variable.name
                        )))
                    }
                };
                H5DatasetBuilder::vlen_string_data(h5_path, shape.clone(), values.as_ref())
                    .map_err(hdf5_error_to_unsupported)?
            } else if let NcType::VLen { base } = &variable.dtype {
                if let Some(rows) = variable.vlen_nested_strings.as_ref() {
                    H5DatasetBuilder::vlen_string_sequences(h5_path, shape.clone(), rows)
                        .map_err(hdf5_error_to_unsupported)?
                } else if let Some(rows) = variable.vlen_nested_sequences.as_ref() {
                    let NcType::VLen { base: inner_base } = base.as_ref() else {
                        return Err(Error::InvalidDefinition(format!(
                            "nested vlen variable '{}' requires VLen<VLen<T>>",
                            variable.name
                        )));
                    };
                    H5DatasetBuilder::vlen_nested_sequences(
                        h5_path,
                        nc_type_to_hdf5_with_order(inner_base, target_order)?,
                        shape.clone(),
                        rows.clone(),
                    )
                    .map_err(hdf5_error_to_unsupported)?
                } else {
                    let values = match variable.vlen_values.as_ref() {
                        Some(values) => maybe_resize_variable_values(
                            values,
                            variable.buffered_shape.as_deref(),
                            &shape,
                            Vec::new(),
                        )?
                        .into_owned(),
                        None if shape.contains(&0) => Vec::new(),
                        None => {
                            return Err(Error::InvalidDefinition(format!(
                                "NC_VLEN variable '{}' has no sequence data",
                                variable.name
                            )))
                        }
                    };
                    H5DatasetBuilder::vlen_sequence_data(
                        h5_path,
                        nc_type_to_hdf5_with_order(base, target_order)?,
                        shape.clone(),
                        values,
                    )
                    .map_err(hdf5_error_to_unsupported)?
                }
            } else {
                let mut raw_src = consumed_data
                    .as_mut()
                    .and_then(|v| v.get_mut(var_idx))
                    .map(std::mem::take);
                if let Some(buf_shape) =
                    needs_buffered_resize(variable.buffered_shape.as_deref(), &shape)
                {
                    let elem_size = variable.dtype.size()?;
                    let fill_pattern = slice_fill_pattern(
                        variable,
                        elem_size,
                        variable.data_encoding,
                        self.fill_mode,
                    )?;
                    let mut padded = raw_src.unwrap_or_else(|| variable.data.clone());
                    resize_variable_data(&mut padded, buf_shape, &shape, elem_size, &fill_pattern)?;
                    raw_src = Some(padded);
                }
                let data = if let Some(ref q) = variable.storage.quantize {
                    let mut le_data = match (variable.data_encoding, raw_src) {
                        (VariableDataEncoding::ClassicBigEndian, Some(mut owned)) => {
                            swap_nc4_bytes_in_place(&variable.dtype, &mut owned)?;
                            owned
                        }
                        (VariableDataEncoding::ClassicBigEndian, None) => {
                            convert_classic_be_data_to_hdf5_le(&variable.dtype, &variable.data)?
                        }
                        (VariableDataEncoding::Hdf5Native, Some(owned)) => owned,
                        (VariableDataEncoding::Hdf5Native, None) => variable.data.clone(),
                    };
                    apply_nc4_quantize_in_place(variable, q, &mut le_data, 0)?;
                    if target_order == H5ByteOrder::BigEndian {
                        swap_nc4_bytes_in_place(&variable.dtype, &mut le_data)?;
                    }
                    le_data
                } else {
                    match (variable.data_encoding, target_order, raw_src) {
                        (
                            VariableDataEncoding::ClassicBigEndian,
                            H5ByteOrder::LittleEndian,
                            Some(mut owned),
                        )
                        | (
                            VariableDataEncoding::Hdf5Native,
                            H5ByteOrder::BigEndian,
                            Some(mut owned),
                        ) => {
                            swap_nc4_bytes_in_place(&variable.dtype, &mut owned)?;
                            owned
                        }
                        (
                            VariableDataEncoding::ClassicBigEndian,
                            H5ByteOrder::LittleEndian,
                            None,
                        )
                        | (VariableDataEncoding::Hdf5Native, H5ByteOrder::BigEndian, None) => {
                            swap_nc4_le_to_order(
                                &variable.dtype,
                                H5ByteOrder::BigEndian,
                                &variable.data,
                            )?
                            .into_owned()
                        }
                        (
                            VariableDataEncoding::ClassicBigEndian,
                            H5ByteOrder::BigEndian,
                            Some(owned),
                        )
                        | (
                            VariableDataEncoding::Hdf5Native,
                            H5ByteOrder::LittleEndian,
                            Some(owned),
                        ) => owned,
                        (VariableDataEncoding::ClassicBigEndian, H5ByteOrder::BigEndian, None)
                        | (VariableDataEncoding::Hdf5Native, H5ByteOrder::LittleEndian, None) => {
                            variable.data.clone()
                        }
                    }
                };
                let dataset = H5DatasetBuilder::new(
                    h5_path,
                    nc_type_to_hdf5_with_order(&variable.dtype, target_order)?,
                    shape.clone(),
                );
                if data.is_empty()
                    && (variable.fill_value.is_some() || effective_fill == NcFillTime::Never)
                {
                    dataset
                } else {
                    dataset.raw_data(data)
                }
            };
            dataset = dataset.fill_time(nc_fill_time_to_hdf5(effective_fill));
            if let Some(ref sfill) = variable.fill_value_string {
                dataset = dataset.fill_value(sfill.as_bytes().to_vec());
            } else if let Some(fill_bytes) = nc4_default_fill_bytes(
                &variable.dtype,
                effective_fill,
                variable.fill_value.as_ref(),
            )? {
                let ordered_fill =
                    swap_nc4_le_to_order(&variable.dtype, target_order, &fill_bytes)?.into_owned();
                dataset = dataset.fill_value(ordered_fill);
            }
            if let Some(idx_fmt) = variable.storage.chunk_index_format {
                dataset = dataset.chunk_index_format(idx_fmt);
            }
            if matches!(
                variable.dtype,
                NcType::Enum { .. }
                    | NcType::Compound { .. }
                    | NcType::Opaque { .. }
                    | NcType::VLen { .. }
            ) {
                let h5_dt = dataset.datatype().clone();
                let parent = parent_group_path(h5_path).unwrap_or("");
                let dt_path = if let Some(explicit_path) = variable.committed_datatype.as_ref() {
                    let matched = committed_cache
                        .iter()
                        .find(|(_, dt, p)| p == explicit_path && dt == &h5_dt);
                    if matched.is_none() {
                        return Err(Error::InvalidDefinition(format!(
                            "variable '{}' references unknown or mismatched committed datatype '{explicit_path}'",
                            variable.name
                        )));
                    }
                    explicit_path.clone()
                } else if let Some((_, _, existing_path)) = committed_cache
                    .iter()
                    .find(|(grp, dt, _)| grp == parent && dt == &h5_dt)
                {
                    existing_path.clone()
                } else {
                    let leaf = path_leaf_name(h5_path);
                    let mut suffix = 0usize;
                    let candidate = loop {
                        let base_name = if suffix == 0 {
                            format!("{leaf}_type")
                        } else {
                            format!("{leaf}_type_{suffix}")
                        };
                        let full = if parent.is_empty() {
                            base_name
                        } else {
                            format!("{parent}/{base_name}")
                        };
                        if reserved_paths.insert(full.clone()) {
                            break full;
                        }
                        suffix += 1;
                    };
                    builder = builder.committed_datatype(H5CommittedDatatypeBuilder::new(
                        candidate.clone(),
                        h5_dt.clone(),
                    ));
                    committed_cache.push((parent.to_string(), h5_dt, candidate.clone()));
                    candidate
                };
                dataset = dataset.committed_datatype(dt_path);
            }
            let max_shape = self.nc4_variable_max_shape(variable);
            if let Some(max_shape) = max_shape.clone() {
                dataset = dataset.max_shape(max_shape);
            }
            if !is_virtual {
                let allow_compact = max_shape.is_none()
                    && (has_numeric_data
                        || variable.string_values.is_some()
                        || variable.vlen_values.is_some()
                        || variable.vlen_nested_strings.is_some()
                        || variable.vlen_nested_sequences.is_some()
                        || variable.fill_value.is_some()
                        || variable.fill_value_string.is_some());
                let storage_plan =
                    self.plan_nc4_storage_for_shape(variable, &shape, allow_compact)?;
                match storage_plan.storage {
                    StorageClass::Chunked(chunk_shape) => {
                        dataset = dataset.chunked(chunk_shape);
                    }
                    StorageClass::Compact => {
                        dataset = dataset.compact();
                    }
                    StorageClass::Contiguous => {}
                }
                for filter in nc4_variable_filters(variable) {
                    dataset = dataset.filter(filter);
                }
                dataset = dataset.deflate_profile_opt(variable.storage.deflate_profile);
            }

            if self.variable_is_coordinate_scale(variable)? {
                let dim_id = variable.dim_ids[0];
                dataset = dataset
                    .attribute(H5AttributeBuilder::fixed_string("CLASS", "DIMENSION_SCALE"))
                    .attribute(H5AttributeBuilder::fixed_string(
                        "NAME",
                        path_leaf_name(&self.dimensions[dim_id.0].name),
                    ))
                    .attribute(
                        H5AttributeBuilder::scalar("_Netcdf4Dimid", dim_id.0 as i32)
                            .map_err(hdf5_error_to_unsupported)?,
                    );
                if variable.dim_ids.len() > 1 {
                    dataset = dataset.attribute(nc4_coordinates_attribute(&variable.dim_ids)?);
                }
                if let Some(reference_list) =
                    self.reference_list_attribute_with_paths(dim_id, &var_h5_paths)?
                {
                    dataset = dataset.attribute(reference_list);
                }
            } else if variable.dim_ids.is_empty() {
                dataset = dataset.attribute(empty_dimension_list_attribute());
            } else {
                dataset = dataset.attribute(self.dimension_list_attribute(variable)?);
                if h5_path != &variable.name {
                    dataset = dataset.attribute(nc4_coordinates_attribute(&variable.dim_ids)?);
                }
            }

            if let Some(ref q) = variable.storage.quantize {
                dataset = append_quantize_attrs(
                    dataset,
                    &mut builder,
                    variable,
                    q,
                    &mut reserved_paths,
                    &mut cf_quant_containers,
                )?;
            }

            for attr in &variable.attributes {
                dataset = dataset.attribute(nc_attr_to_hdf5_with_meta(
                    attr,
                    variable.attribute_metas.get(&attr.name),
                )?);
            }

            builder = builder.dataset(dataset);
        }
        for link in &self.links {
            builder = builder.link(link.clone());
        }

        builder.into_plan().map_err(hdf5_error_to_unsupported)
    }

    #[cfg(feature = "netcdf4")]
    fn nc4_dimension_sizes(&self) -> Result<Vec<u64>> {
        infer_nc4_dimension_sizes(self)
    }

    #[cfg(feature = "netcdf4")]
    fn nc4_variable_max_shape(&self, variable: &VariableDef) -> Option<Vec<u64>> {
        variable
            .dim_ids
            .iter()
            .any(|id| self.dimensions[id.0].is_unlimited)
            .then(|| {
                variable
                    .dim_ids
                    .iter()
                    .map(|id| {
                        let dimension = &self.dimensions[id.0];
                        if dimension.is_unlimited {
                            H5_UNLIMITED
                        } else {
                            dimension.size
                        }
                    })
                    .collect()
            })
    }

    #[cfg(feature = "netcdf4")]
    fn variable_is_coordinate_scale(&self, variable: &VariableDef) -> Result<bool> {
        // netCDF-C makes any variable named after its first dimension that
        // dimension's scale (multi-dimensional ones record `_Netcdf4Coordinates`).
        Ok(match variable.dim_ids.first() {
            Some(dim_id) => self.dimension(*dim_id)?.name == variable.name,
            None => false,
        })
    }

    #[cfg(feature = "netcdf4")]
    fn coordinate_variable_for_dimension(&self, dimension: DimensionId) -> Option<&VariableDef> {
        let dim = self.dimensions.get(dimension.0)?;
        self.variables.iter().find(|variable| {
            variable.name == dim.name && variable.dim_ids.first() == Some(&dimension)
        })
    }

    #[cfg(feature = "netcdf4")]
    pub(crate) fn nc4_hdf5_dataset_path(&self, variable: &VariableDef) -> Result<String> {
        if self.variable_is_coordinate_scale(variable)? {
            return Ok(variable.name.clone());
        }
        let var_parent = parent_group_path(&variable.name);
        let var_leaf = path_leaf_name(&variable.name);
        let collides_with_dim = self.dimensions.iter().any(|dim| {
            parent_group_path(&dim.name) == var_parent && path_leaf_name(&dim.name) == var_leaf
        });
        if collides_with_dim {
            Ok(match var_parent {
                Some(parent) => format!("{parent}/{NON_COORD_PREPEND}{var_leaf}"),
                None => format!("{NON_COORD_PREPEND}{var_leaf}"),
            })
        } else {
            Ok(variable.name.clone())
        }
    }

    #[cfg(feature = "netcdf4")]
    pub(crate) fn plan_nc4_storage_for_shape(
        &self,
        variable: &VariableDef,
        shape: &[u64],
        allow_compact: bool,
    ) -> Result<ChunkPlanSummary> {
        let is_unlimited: Vec<bool> = variable
            .dim_ids
            .iter()
            .map(|id| self.dimensions[id.0].is_unlimited)
            .collect();
        let dim_names: Vec<&str> = variable
            .dim_ids
            .iter()
            .map(|id| self.dimensions[id.0].name.as_str())
            .collect();
        let mut cfg = self.chunking_config.clone();
        if let Some(p) = variable.storage.chunk_policy {
            cfg.policy = p;
        }
        chunking::plan_storage(
            shape,
            &is_unlimited,
            &dim_names,
            nc4_hdf5_element_size(&variable.dtype)?,
            variable.storage.has_filters(),
            variable.storage.chunk_shape.as_deref(),
            allow_compact,
            &cfg,
        )
    }

    /// Build the `REFERENCE_LIST` back-reference attribute for a dimension
    /// scale: one entry per (variable, dimension position) that references the
    /// dimension, excluding the scale's own coordinate variable. Returns `None`
    /// when no data variable references the dimension (netcdf-c omits the
    /// attribute in that case).
    #[cfg(feature = "netcdf4")]
    fn reference_list_attribute_with_paths(
        &self,
        dim_id: DimensionId,
        var_h5_paths: &[String],
    ) -> Result<Option<H5AttributeBuilder>> {
        let mut entries = Vec::new();
        for (idx, variable) in self.variables.iter().enumerate() {
            // A coordinate variable is itself a dimension scale and carries no
            // `DIMENSION_LIST`, so it is never back-referenced.
            if self.variable_is_coordinate_scale(variable)? {
                continue;
            }
            for (position, vid) in variable.dim_ids.iter().enumerate() {
                if *vid == dim_id {
                    entries.push((var_h5_paths[idx].clone(), position as u32));
                }
            }
        }
        Ok((!entries.is_empty())
            .then(|| H5AttributeBuilder::object_reference_list("REFERENCE_LIST", entries)))
    }

    #[cfg(feature = "netcdf4")]
    fn dimension_list_attribute(&self, variable: &VariableDef) -> Result<H5AttributeBuilder> {
        let target_sequences = variable
            .dim_ids
            .iter()
            .map(|dimension| Ok(vec![self.dimension(*dimension)?.name.clone()]))
            .collect::<Result<Vec<_>>>()?;
        Ok(H5AttributeBuilder::vlen_object_references(
            "DIMENSION_LIST",
            target_sequences,
        ))
    }

    fn add_dimension_def(
        &mut self,
        name: String,
        size: u64,
        is_unlimited: bool,
    ) -> Result<DimensionId> {
        if !is_unlimited && size == 0 {
            return Err(Error::InvalidDefinition(
                "fixed dimensions must have non-zero size; use add_unlimited_dimension".into(),
            ));
        }
        self.add_dimension_def_unchecked(name, size, is_unlimited)
    }

    fn add_dimension_def_unchecked(
        &mut self,
        name: String,
        size: u64,
        is_unlimited: bool,
    ) -> Result<DimensionId> {
        self.ensure_unique_dimension(&name)?;
        let id = DimensionId(self.dimensions.len());
        self.dimensions.push(DimensionDef {
            name,
            size,
            is_unlimited,
            current_size: if is_unlimited { 0 } else { size },
            single_var_extents: BTreeMap::new(),
            multi_unlimited_var_count: 0,
        });
        Ok(id)
    }

    fn add_variable_with_type(
        &mut self,
        name: impl Into<String>,
        dimensions: &[DimensionId],
        dtype: NcType,
    ) -> Result<VariableId> {
        let name = name.into();
        validate_name(&name, "variable")?;
        self.add_variable_def(name, dimensions, dtype)
    }

    fn add_variable_path_with_type(
        &mut self,
        path: impl Into<String>,
        dimensions: &[DimensionId],
        dtype: NcType,
    ) -> Result<VariableId> {
        let path = validate_path_name(path.into(), "variable")?;
        self.add_variable_def(path, dimensions, dtype)
    }

    fn add_variable_def(
        &mut self,
        name: String,
        dimensions: &[DimensionId],
        dtype: NcType,
    ) -> Result<VariableId> {
        if self.variables.iter().any(|v| v.name == name) {
            return Err(Error::InvalidDefinition(format!(
                "duplicate variable '{name}'"
            )));
        }
        for dim in dimensions {
            self.dimension(*dim)?;
        }
        let unlimited_count = dimensions
            .iter()
            .filter(|id| self.dimensions[id.0].is_unlimited)
            .count();
        if unlimited_count > 1 {
            for dim in dimensions {
                if self.dimensions[dim.0].is_unlimited {
                    self.dimensions[dim.0].multi_unlimited_var_count += 1;
                }
            }
        }
        let id = VariableId(self.variables.len());
        self.variables.push(VariableDef {
            name,
            dim_ids: dimensions.to_vec(),
            dtype,
            attributes: Vec::new(),
            attribute_metas: BTreeMap::new(),
            data: Vec::new(),
            data_encoding: VariableDataEncoding::ClassicBigEndian,
            string_values: None,
            vlen_values: None,
            vlen_nested_strings: None,
            vlen_nested_sequences: None,
            storage: VariableStorageDef::default(),
            fill_value: None,
            fill_value_string: None,
            #[cfg(feature = "netcdf4")]
            virtual_layout: None,
            #[cfg(feature = "netcdf4")]
            committed_datatype: None,
            tracked_unlimited_contribution: None,
            buffered_shape: None,
        });
        Ok(id)
    }

    fn dimension(&self, id: DimensionId) -> Result<&DimensionDef> {
        self.dimensions
            .get(id.0)
            .ok_or_else(|| Error::InvalidDefinition("invalid dimension handle".into()))
    }

    fn variable(&self, id: VariableId) -> Result<&VariableDef> {
        self.variables
            .get(id.0)
            .ok_or_else(|| Error::InvalidDefinition("invalid variable handle".into()))
    }

    fn variable_mut(&mut self, id: VariableId) -> Result<&mut VariableDef> {
        self.variables
            .get_mut(id.0)
            .ok_or_else(|| Error::InvalidDefinition("invalid variable handle".into()))
    }

    fn resolve_variable_write_selection(
        &self,
        variable: &VariableDef,
        selection: &NcSliceInfo,
        elem_size: usize,
    ) -> Result<ResolvedWriteSelection> {
        let extents = self.variable_write_extents(variable, elem_size)?;
        resolve_write_selection(&variable.name, &extents, selection)
    }

    fn resolve_char_string_write_selection(
        &self,
        variable: &VariableDef,
        selection: &NcSliceInfo,
    ) -> Result<ResolvedWriteSelection> {
        if variable.dim_ids.is_empty() {
            return Err(Error::InvalidDefinition(format!(
                "char variable '{}' must have a string-width dimension",
                variable.name
            )));
        }
        let extents = self.variable_write_extents(variable, 1)?;
        resolve_write_selection(&variable.name, &extents[..extents.len() - 1], selection)
    }

    fn variable_write_extents(
        &self,
        variable: &VariableDef,
        _elem_size: usize,
    ) -> Result<Vec<WriteDimensionExtent>> {
        if let Some(buffered_shape) = &variable.buffered_shape {
            if buffered_shape.len() == variable.dim_ids.len() {
                return variable
                    .dim_ids
                    .iter()
                    .enumerate()
                    .map(|(position, id)| {
                        let dimension = &self.dimensions[id.0];
                        Ok(WriteDimensionExtent {
                            current: if dimension.is_unlimited {
                                buffered_shape[position]
                            } else {
                                dimension.size
                            },
                            is_unlimited: dimension.is_unlimited,
                            position,
                        })
                    })
                    .collect();
            }
        }
        let own_extent = self.variable_own_unlimited_extent(variable);
        variable
            .dim_ids
            .iter()
            .enumerate()
            .map(|(position, id)| {
                let dimension = &self.dimensions[id.0];
                Ok(WriteDimensionExtent {
                    current: if dimension.is_unlimited {
                        own_extent
                            .filter(|(own_position, _)| *own_position == position)
                            .map_or(dimension.current_size, |(_, extent)| extent)
                    } else {
                        dimension.size
                    },
                    is_unlimited: dimension.is_unlimited,
                    position,
                })
            })
            .collect()
    }

    fn char_string_axis_width(&self, variable: &VariableDef) -> Result<usize> {
        let width_dim_id = variable.dim_ids.last().ok_or_else(|| {
            Error::InvalidDefinition(format!(
                "char variable '{}' must have a string-width dimension",
                variable.name
            ))
        })?;
        let dimension = &self.dimensions[width_dim_id.0];
        let width = if dimension.is_unlimited {
            dimension.current_size
        } else {
            dimension.size
        };
        if dimension.is_unlimited && width == 0 {
            return Err(Error::InvalidDefinition(format!(
                "char variable '{}' string-width dimension cannot be inferred from string values",
                variable.name
            )));
        }
        require_usize(width, "char string width")
    }

    fn validate_char_string_value_count(
        &self,
        variable: &VariableDef,
        value_count: usize,
    ) -> Result<Option<(DimensionId, u64)>> {
        if variable.dim_ids.is_empty() {
            return Err(Error::InvalidDefinition(format!(
                "char variable '{}' must have a string-width dimension",
                variable.name
            )));
        }

        let value_count = u64::try_from(value_count).map_err(|_| {
            Error::InvalidDefinition("char string value count exceeds u64 capacity".into())
        })?;
        let mut known_product = 1u64;
        let mut unknown = Vec::new();
        let leading = &variable.dim_ids[..variable.dim_ids.len() - 1];
        let mut leading_unlimited: Vec<DimensionId> = Vec::new();
        for dim_id in leading {
            if self.dimensions[dim_id.0].is_unlimited && !leading_unlimited.contains(dim_id) {
                leading_unlimited.push(*dim_id);
            }
        }
        // With a single unlimited leading dimension the string count alone
        // determines its length, so a previously recorded size must not freeze it.
        let single_unlimited = leading_unlimited.len() == 1;
        for dim_id in leading {
            let dimension = &self.dimensions[dim_id.0];
            let size = if dimension.is_unlimited {
                dimension.current_size
            } else {
                dimension.size
            };
            if dimension.is_unlimited && (size == 0 || single_unlimited) {
                if !unknown.contains(dim_id) {
                    unknown.push(*dim_id);
                }
                continue;
            }
            known_product = checked_mul_u64(known_product, size, "char string value count shape")?;
        }

        let mut inferred_unlimited = None;
        if unknown.is_empty() {
            if value_count != known_product {
                return Err(Error::DataLengthMismatch {
                    expected: require_usize(known_product, "char string value count")?,
                    actual: require_usize(value_count, "char string value count")?,
                });
            }
        } else if unknown.len() == 1 {
            if known_product == 0 {
                if value_count != 0 {
                    return Err(Error::DataLengthMismatch {
                        expected: 0,
                        actual: require_usize(value_count, "char string value count")?,
                    });
                }
            } else if value_count % known_product != 0 {
                return Err(Error::InvalidDefinition(format!(
                    "char string value count {value_count} is not divisible by known leading dimension product {known_product}"
                )));
            } else {
                inferred_unlimited = Some((unknown[0], value_count / known_product));
            }
        } else {
            let names = unknown
                .iter()
                .map(|id| self.dimensions[id.0].name.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            return Err(Error::InvalidDefinition(format!(
                "cannot infer multiple unlimited char string dimensions {names} for variable '{}'",
                variable.name
            )));
        }

        Ok(inferred_unlimited)
    }

    fn update_unlimited_extents_from_element_count(
        &mut self,
        variable: VariableId,
        elements: u64,
    ) -> Result<()> {
        self.variables[variable.0].buffered_shape = None;
        let variable_def = self.variable(variable)?;
        if let Some((position, own)) = self.variable_own_unlimited_extent(variable_def) {
            let dim_id = variable_def.dim_ids[position];
            self.update_single_unlimited_contribution(variable, Some((dim_id, own)));
            return Ok(());
        }
        if variable_buffer_elements(variable_def).unwrap_or(0) == 0 {
            // An emptied single-unlimited variable no longer contributes.
            let unlimited: Vec<DimensionId> = variable_def
                .dim_ids
                .iter()
                .copied()
                .filter(|id| self.dimensions[id.0].is_unlimited)
                .collect();
            if unlimited.len() == 1 {
                self.update_single_unlimited_contribution(variable, None);
                return Ok(());
            }
        }
        let variable_def = self.variable(variable)?;
        let mut known_product = 1u64;
        let mut unknown = Vec::new();
        for dim_id in &variable_def.dim_ids {
            let dimension = &self.dimensions[dim_id.0];
            let size = if dimension.is_unlimited {
                dimension.current_size
            } else {
                dimension.size
            };
            if dimension.is_unlimited && size == 0 {
                if !unknown.contains(dim_id) {
                    unknown.push(*dim_id);
                }
                continue;
            }
            known_product = match known_product.checked_mul(size) {
                Some(product) => product,
                None => return Ok(()),
            };
        }

        if unknown.len() != 1 || known_product == 0 {
            return Ok(());
        }
        if elements % known_product != 0 {
            return Ok(());
        }
        self.dimensions[unknown[0].0].current_size = elements / known_product;
        Ok(())
    }

    /// Written length of the variable's only unlimited dimension, derived from
    /// its own buffer (`None` for variables with zero or several unlimited
    /// dimensions, an empty buffer, or a buffer that is not a whole number of
    /// slabs).
    fn variable_own_unlimited_extent(&self, variable: &VariableDef) -> Option<(usize, u64)> {
        let mut position = None;
        let mut known = 1u64;
        for (index, id) in variable.dim_ids.iter().enumerate() {
            let dimension = &self.dimensions[id.0];
            if dimension.is_unlimited {
                if position.is_some() {
                    return None;
                }
                position = Some(index);
            } else {
                known = known.checked_mul(dimension.size)?;
            }
        }
        let position = position?;
        let elements = variable_buffer_elements(variable)?;
        if elements == 0 || known == 0 || elements % known != 0 {
            return None;
        }
        Some((position, elements / known))
    }

    /// Incrementally update a single-unlimited variable's extent contribution
    /// in O(1) amortized (O(log K) distinct extents) without scanning all
    /// variables on every write.
    fn update_single_unlimited_contribution(
        &mut self,
        variable: VariableId,
        new_contribution: Option<(DimensionId, u64)>,
    ) {
        let old = self.variables[variable.0].tracked_unlimited_contribution;
        if old == new_contribution {
            return;
        }
        let mut affected_dim = None;
        if let Some((old_dim, old_extent)) = old {
            let dim = &mut self.dimensions[old_dim.0];
            if let Some(count) = dim.single_var_extents.get_mut(&old_extent) {
                *count = count.saturating_sub(1);
                if *count == 0 {
                    dim.single_var_extents.remove(&old_extent);
                }
            }
            affected_dim = Some(old_dim);
        }
        if let Some((new_dim, new_extent)) = new_contribution {
            if new_extent > 0 {
                let dim = &mut self.dimensions[new_dim.0];
                *dim.single_var_extents.entry(new_extent).or_insert(0) += 1;
            }
            affected_dim = Some(new_dim);
        }
        self.variables[variable.0].tracked_unlimited_contribution = new_contribution;
        if let Some(dim_id) = affected_dim {
            let dim = &mut self.dimensions[dim_id.0];
            let tracked_max = dim
                .single_var_extents
                .last_key_value()
                .map_or(0, |(&extent, _)| extent);
            dim.current_size = if dim.multi_unlimited_var_count > 0 {
                dim.current_size.max(tracked_max)
            } else {
                tracked_max
            };
        }
    }

    fn update_unlimited_extents_from_shape(
        &mut self,
        variable: VariableId,
        shape: &[u64],
    ) -> Result<()> {
        let dim_ids = self.variable(variable)?.dim_ids.clone();
        if dim_ids.len() != shape.len() {
            return Err(Error::InvalidDefinition(format!(
                "resolved shape rank {} does not match variable '{}' rank {}",
                shape.len(),
                self.variable(variable)?.name,
                dim_ids.len()
            )));
        }
        let own = {
            let variable_def = self.variable(variable)?;
            self.variable_own_unlimited_extent(variable_def)
        };
        if let Some((position, extent)) = own {
            let dim_id = dim_ids[position];
            self.update_single_unlimited_contribution(variable, Some((dim_id, extent)));
        }
        self.variables[variable.0].buffered_shape = Some(shape.to_vec());
        for (dim_id, &size) in dim_ids.iter().zip(shape) {
            let dimension = &mut self.dimensions[dim_id.0];
            if dimension.is_unlimited && size > dimension.current_size {
                dimension.current_size = size;
            }
        }
        Ok(())
    }

    fn write_native_variable_slice_bytes(
        &mut self,
        variable: VariableId,
        selection: &NcSliceInfo,
        bytes: &[u8],
        elem_size: usize,
    ) -> Result<()> {
        let variable_def = self.variable(variable)?;
        let resolved = self.resolve_variable_write_selection(variable_def, selection, elem_size)?;
        let expected = checked_mul_usize(
            resolved.elements,
            elem_size,
            "native variable slice byte size",
        )?;
        if bytes.len() != expected {
            return Err(Error::DataLengthMismatch {
                expected,
                actual: bytes.len(),
            });
        }

        let strides = row_major_strides(&resolved.shape, "writer native slice stride")?;
        let total_elements =
            checked_shape_elements(&resolved.shape, "writer native variable element count")?;
        {
            let file_fill_mode = self.fill_mode;
            let variable_def = self.variable_mut(variable)?;
            ensure_variable_native_slice_buffer(
                variable_def,
                &resolved.old_shape,
                &resolved.shape,
                total_elements,
                elem_size,
                resolved.can_grow,
                file_fill_mode,
            )?;
            scatter_slice_bytes(
                &mut variable_def.data,
                elem_size,
                &resolved.dims,
                &strides,
                bytes,
            )?;
        }
        self.update_unlimited_extents_from_shape(variable, &resolved.shape)
    }

    fn ensure_unique_dimension(&self, name: &str) -> Result<()> {
        if self.dimensions.iter().any(|d| d.name == name) {
            return Err(Error::InvalidDefinition(format!(
                "duplicate dimension '{name}'"
            )));
        }
        Ok(())
    }

    fn select_format(&self, options: NcWriteOptions) -> Result<NcFormat> {
        if let Some(profile) = self.archival_profile {
            profile.validate_write_format(options.format)?;
        }
        match options.format {
            NcWriteFormat::Classic if self.layout_hints.auto_promote_classic => {
                promote_classic_format(self.requires_cdf5(), |fmt| self.validate_for_format(fmt))
            }
            NcWriteFormat::Classic => {
                self.validate_for_format(NcFormat::Classic)?;
                Ok(NcFormat::Classic)
            }
            NcWriteFormat::Offset64 => {
                self.validate_for_format(NcFormat::Offset64)?;
                Ok(NcFormat::Offset64)
            }
            NcWriteFormat::Cdf5 => {
                self.validate_for_format(NcFormat::Cdf5)?;
                Ok(NcFormat::Cdf5)
            }
            NcWriteFormat::Nc4 => Ok(NcFormat::Nc4),
            NcWriteFormat::Nc4Classic => Ok(NcFormat::Nc4Classic),
            NcWriteFormat::AutoClassic => {
                promote_classic_format(self.requires_cdf5(), |fmt| self.validate_for_format(fmt))
            }
        }
    }

    fn requires_cdf5(&self) -> bool {
        self.dimensions.iter().any(|d| d.size > u32::MAX as u64)
            || self.variables.iter().any(|v| {
                matches!(
                    v.dtype,
                    NcType::UByte | NcType::UShort | NcType::UInt | NcType::Int64 | NcType::UInt64
                )
            })
            || self.attributes.iter().any(|a| attr_requires_cdf5(&a.value))
            || self
                .group_attributes
                .iter()
                .any(|a| attr_requires_cdf5(&a.attribute.value))
            || self
                .variables
                .iter()
                .flat_map(|v| &v.attributes)
                .any(|a| attr_requires_cdf5(&a.value))
    }

    fn validate_for_format(&self, format: NcFormat) -> Result<()> {
        if !matches!(
            format,
            NcFormat::Classic | NcFormat::Offset64 | NcFormat::Cdf5
        ) {
            return Err(Error::UnsupportedFeature(
                "only classic-family NetCDF formats are implemented".into(),
            ));
        }
        let unlimited_count = self.dimensions.iter().filter(|d| d.is_unlimited).count();
        if unlimited_count > 1 {
            return Err(Error::RequiresNetcdf4 {
                reason: "classic NetCDF supports at most one unlimited dimension".into(),
            });
        }
        if self
            .dimensions
            .iter()
            .any(|d| !d.is_unlimited && d.size == 0)
        {
            return Err(Error::InvalidDefinition(
                "fixed dimensions must have non-zero size in classic NetCDF formats".into(),
            ));
        }
        if format != NcFormat::Cdf5 && self.requires_cdf5() {
            return Err(Error::FormatCapacityExceeded {
                reason: "CDF-5 or NetCDF-4 is required for unsigned integer, 64-bit integer, or \
                         64-bit count data (use NcWriteFormat::Cdf5, NcWriteFormat::AutoClassic, \
                         or NcWriteFormat::Nc4)"
                    .into(),
            });
        }
        validate_root_only_names(self)?;
        for attribute in &self.attributes {
            validate_classic_attr_value(&attribute.value)?;
        }
        for group_attribute in &self.group_attributes {
            validate_classic_attr_value(&group_attribute.attribute.value)?;
        }
        for variable in &self.variables {
            if variable.storage.has_nc4_options() {
                return Err(Error::RequiresNetcdf4 {
                    reason: format!("variable '{}' uses NetCDF-4 storage options", variable.name),
                });
            }
            for attribute in &variable.attributes {
                validate_classic_attr_value(&attribute.value)?;
            }
            validate_classic_type(&variable.dtype)?;
            let is_record = variable_is_record(self, variable)?;
            if variable
                .dim_ids
                .iter()
                .skip(1)
                .any(|id| self.dimensions[id.0].is_unlimited)
            {
                return Err(Error::InvalidDefinition(format!(
                    "record dimension must be first for variable '{}'",
                    variable.name
                )));
            }
            let expected = expected_variable_bytes(self, variable, is_record)?;
            if variable.data.len() != expected {
                return Err(Error::DataLengthMismatch {
                    expected,
                    actual: variable.data.len(),
                });
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct PlannedVar<'a> {
    def: Cow<'a, VariableDef>,
    is_record: bool,
    /// Header `vsize` field: the per-record (or fixed) byte size, always
    /// rounded up to a multiple of 4 as the classic spec requires.
    header_vsize: u64,
    /// Bytes this variable actually occupies per record (or in total for
    /// fixed variables) in the data layout. Equal to `header_vsize` except
    /// for the spec's lone-record-variable case, where records are packed
    /// without padding.
    layout_vsize: u64,
    begin: u64,
    fixed_data_len: u64,
    record_slab_len: u64,
}

impl PlannedVar<'_> {
    fn into_owned(self) -> PlannedVar<'static> {
        PlannedVar {
            def: Cow::Owned(self.def.into_owned()),
            is_record: self.is_record,
            header_vsize: self.header_vsize,
            layout_vsize: self.layout_vsize,
            begin: self.begin,
            fixed_data_len: self.fixed_data_len,
            record_slab_len: self.record_slab_len,
        }
    }
}

#[derive(Debug, Clone)]
struct ClassicWritePlan<'a> {
    num_records: u64,
    header: Vec<u8>,
    data_start: u64,
    fixed_vars: Vec<PlannedVar<'a>>,
    record_vars: Vec<PlannedVar<'a>>,
    file_fill_mode: NcFillMode,
}

impl<'a> ClassicWritePlan<'a> {
    fn build(builder: &'a NcFileBuilder, format: NcFormat) -> Result<Self> {
        builder.validate_for_format(format)?;
        let num_records = infer_num_records(builder)?;
        let (planned, header) =
            plan_classic_layout_with_hints(builder, format, num_records, &builder.layout_hints)?;
        if matches!(format, NcFormat::Classic | NcFormat::Offset64) {
            require_u32(num_records, "record count")?;
        }
        let header_len = u64::try_from(header.len())
            .map_err(|_| Error::InvalidDefinition("classic header length overflow".into()))?;
        let data_start = builder.layout_hints.classic_data_start(header_len)?;
        let mut fixed_vars = Vec::new();
        let mut record_vars = Vec::new();
        for v in planned {
            if v.is_record {
                record_vars.push(v);
            } else {
                fixed_vars.push(v);
            }
        }
        Ok(Self {
            num_records,
            header,
            data_start,
            fixed_vars,
            record_vars,
            file_fill_mode: builder.fill_mode,
        })
    }

    fn write(&self, writer: &mut impl Write) -> Result<()> {
        writer.write_all(&self.header)?;
        let mut written = u64::try_from(self.header.len())
            .map_err(|_| Error::InvalidDefinition("classic header length overflow".into()))?;
        if self.data_start > written {
            write_zero_padding(writer, self.data_start - written)?;
            written = self.data_start;
        }
        for var in &self.fixed_vars {
            if var.begin > written {
                write_zero_padding(writer, var.begin - written)?;
                written = var.begin;
            }
            writer.write_all(&var.def.data)?;
            let pad_len = var.layout_vsize - var.fixed_data_len;
            if pad_len > 0 {
                let pattern =
                    if effective_fill_mode(self.file_fill_mode, &var.def) == NcFillMode::NoFill {
                        Vec::new()
                    } else {
                        variable_fill_pattern(&var.def)?
                    };
                write_fill_padding(writer, pad_len, &pattern)?;
            }
            written = checked_add(written, var.layout_vsize, "classic fixed var end")?;
        }
        if let Some(first_rec) = self.record_vars.first() {
            if first_rec.begin > written {
                write_zero_padding(writer, first_rec.begin - written)?;
            }
        }
        for record in 0..self.num_records {
            for var in &self.record_vars {
                let start = usize::try_from(record * var.record_slab_len).map_err(|_| {
                    Error::InvalidDefinition("record byte offset exceeds platform usize".into())
                })?;
                let slab_len = usize::try_from(var.record_slab_len).map_err(|_| {
                    Error::InvalidDefinition("record slab length exceeds platform usize".into())
                })?;
                let needs_tail_fill = start
                    .checked_add(slab_len)
                    .is_none_or(|end| end > var.def.data.len());
                let pad_len = var.layout_vsize - var.record_slab_len;
                let pattern = if needs_tail_fill || pad_len > 0 {
                    if effective_fill_mode(self.file_fill_mode, &var.def) == NcFillMode::NoFill {
                        Vec::new()
                    } else {
                        variable_fill_pattern(&var.def)?
                    }
                } else {
                    Vec::new()
                };
                if needs_tail_fill {
                    write_fill_padding(writer, var.record_slab_len, &pattern)?;
                } else {
                    writer.write_all(&var.def.data[start..start + slab_len])?;
                }
                if pad_len > 0 {
                    write_fill_padding(writer, pad_len, &pattern)?;
                }
            }
        }
        Ok(())
    }
}

fn effective_fill_mode(file_mode: NcFillMode, def: &VariableDef) -> NcFillMode {
    if def.storage.fill_time == Some(NcFillTime::Never) {
        return NcFillMode::NoFill;
    }
    def.storage.fill_mode.unwrap_or(file_mode)
}

#[cfg(feature = "netcdf4")]
fn effective_nc4_fill_time(file_mode: NcFillMode, def: &VariableDef) -> NcFillTime {
    if let Some(ft) = def.storage.fill_time {
        return ft;
    }
    match def.storage.fill_mode.unwrap_or(file_mode) {
        NcFillMode::NoFill => NcFillTime::Never,
        NcFillMode::Fill => NcFillTime::IfSet,
    }
}

#[cfg(feature = "netcdf4")]
pub(crate) fn nc_fill_time_to_hdf5(fill_time: NcFillTime) -> H5FillTime {
    match fill_time {
        NcFillTime::IfSet => H5FillTime::IfSet,
        NcFillTime::Always => H5FillTime::Always,
        NcFillTime::Never => H5FillTime::Never,
    }
}

/// The classic-encoded fill pattern used to pad a variable's data out to its
/// padded size, matching netcdf-c (which fills the slack with fill values).
/// The HDF5-native (little-endian) fill pattern used to initialize gaps when a
/// native-encoded variable buffer is created or grown, mirroring netcdf-c. An
/// explicit fill value wins; otherwise primitive types use their default fill
/// and user-defined types (which have no primitive default) use zeros.
fn native_fill_pattern(def: &VariableDef, elem_size: usize) -> Result<Vec<u8>> {
    if let Some(fill_value) = &def.fill_value {
        return Ok(fill_value.hdf5_bytes.clone());
    }
    match default_classic_fill_bytes(&def.dtype) {
        Ok(classic) => convert_classic_be_data_to_hdf5_le(&def.dtype, &classic),
        Err(_) => Ok(vec![0; elem_size]),
    }
}

#[cfg(feature = "netcdf4")]
pub(crate) fn nc4_default_fill_bytes(
    dtype: &NcType,
    fill_time: NcFillTime,
    explicit: Option<&VariableFillValue>,
) -> Result<Option<Vec<u8>>> {
    if let Some(fv) = explicit {
        return Ok(Some(fv.hdf5_bytes.clone()));
    }
    if fill_time == NcFillTime::Never {
        return Ok(None);
    }
    match default_classic_fill_bytes(dtype) {
        Ok(be) => Ok(Some(convert_classic_be_data_to_hdf5_le(dtype, &be)?)),
        Err(_) => Ok(None),
    }
}

pub(crate) fn variable_fill_pattern(def: &VariableDef) -> Result<Vec<u8>> {
    match &def.fill_value {
        Some(fill_value) => Ok(fill_value.classic_bytes.clone()),
        None => default_classic_fill_bytes(&def.dtype),
    }
}

pub(crate) fn plan_classic_layout(
    builder: &NcFileBuilder,
    format: NcFormat,
    num_records: u64,
) -> Result<(Vec<PlannedVar<'_>>, Vec<u8>)> {
    plan_classic_layout_with_hints(builder, format, num_records, &builder.layout_hints)
}

pub(crate) fn plan_classic_layout_with_hints<'a>(
    builder: &'a NcFileBuilder,
    format: NcFormat,
    num_records: u64,
    hints: &LayoutHints,
) -> Result<(Vec<PlannedVar<'a>>, Vec<u8>)> {
    let mut planned = plan_variables_with_hints(builder, 0, hints)?;
    let header_without_offsets = encode_header(builder, format, num_records, &planned)?;
    let data_start_1 = hints.classic_data_start(header_without_offsets.len() as u64)?;
    planned = plan_variables_with_hints(builder, data_start_1, hints)?;
    let header = encode_header(builder, format, num_records, &planned)?;
    let data_start_2 = hints.classic_data_start(header.len() as u64)?;
    let planned = plan_variables_with_hints(builder, data_start_2, hints)?;
    let header = encode_header(builder, format, num_records, &planned)?;
    if matches!(format, NcFormat::Classic | NcFormat::Offset64) {
        for var in &planned {
            if var.header_vsize > u64::from(u32::MAX) {
                let (fmt_name, upgrade_hint) = match format {
                    NcFormat::Classic => (
                        "CDF-1",
                        "use NcWriteFormat::Offset64, NcWriteFormat::Cdf5, NcWriteFormat::AutoClassic, or NcWriteFormat::Nc4",
                    ),
                    NcFormat::Offset64 => (
                        "CDF-2",
                        "use NcWriteFormat::Cdf5, NcWriteFormat::AutoClassic, or NcWriteFormat::Nc4",
                    ),
                    _ => unreachable!(),
                };
                return Err(Error::FormatCapacityExceeded {
                    reason: format!(
                        "variable '{}' size ({} bytes) exceeds the 4 GiB {fmt_name} 32-bit vsize limit; {upgrade_hint}",
                        var.def.name, var.header_vsize
                    ),
                });
            }
        }
    }
    if format == NcFormat::Classic {
        require_cdf1_offset(data_start_2, "CDF-1 data section offset")?;
        for var in &planned {
            require_cdf1_offset(var.begin, "CDF-1 variable offset")?;
        }
    }
    Ok((planned, header))
}

fn plan_variables_with_hints<'a>(
    builder: &'a NcFileBuilder,
    data_start: u64,
    hints: &LayoutHints,
) -> Result<Vec<PlannedVar<'a>>> {
    let mut fixed_offset = data_start;
    let mut planned = Vec::with_capacity(builder.variables.len());
    for def in &builder.variables {
        let is_record = variable_is_record(builder, def)?;
        let elem_size = def.dtype.size()? as u64;
        let record_slab_len = if is_record {
            variable_shape_elements(builder, def, 1)? * elem_size
        } else {
            0
        };
        let fixed_data_len = if is_record {
            0
        } else {
            variable_shape_elements(builder, def, 0)? * elem_size
        };
        let vsize = if is_record {
            record_slab_len
        } else {
            fixed_data_len
        };
        let header_vsize = pad4_u64(vsize)?;
        let begin = if is_record {
            0
        } else {
            let aligned = hints.align_classic_var_begin(fixed_offset)?;
            fixed_offset = checked_add(aligned, header_vsize, "fixed data offset")?;
            aligned
        };
        planned.push(PlannedVar {
            def: Cow::Borrowed(def),
            is_record,
            header_vsize,
            layout_vsize: header_vsize,
            begin,
            fixed_data_len,
            record_slab_len,
        });
    }

    // The classic spec packs records without padding when the file has
    // exactly one record variable; the header vsize stays padded.
    let record_var_count = planned.iter().filter(|var| var.is_record).count();
    if record_var_count == 1 {
        for var in &mut planned {
            if var.is_record {
                var.layout_vsize = var.record_slab_len;
            }
        }
    }

    let record_start_base = checked_add(
        fixed_offset,
        hints.var_min_free,
        "variable section min free",
    )?;
    let record_data_start = hints.align_classic_record_start(record_start_base)?;
    let mut record_offset = record_data_start;
    for var in &mut planned {
        if var.is_record {
            var.begin = record_offset;
            record_offset = checked_add(record_offset, var.layout_vsize, "record offset")?;
        }
    }
    Ok(planned)
}

fn encode_header(
    builder: &NcFileBuilder,
    format: NcFormat,
    num_records: u64,
    planned: &[PlannedVar<'_>],
) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    out.extend_from_slice(match format {
        NcFormat::Classic => b"CDF\x01",
        NcFormat::Offset64 => b"CDF\x02",
        NcFormat::Cdf5 => b"CDF\x05",
        _ => unreachable!("classic header only"),
    });
    write_count(&mut out, format, num_records)?;
    encode_dimensions(&mut out, builder, format)?;
    encode_attributes_with_metas(
        &mut out,
        format,
        &builder.attributes,
        Some(&builder.attribute_metas),
    )?;
    encode_variables(&mut out, builder, format, planned)?;
    Ok(out)
}

fn encode_dimensions(out: &mut Vec<u8>, builder: &NcFileBuilder, format: NcFormat) -> Result<()> {
    if builder.dimensions.is_empty() {
        out.extend_from_slice(&ABSENT.to_be_bytes());
        write_count(out, format, 0)?;
        return Ok(());
    }
    out.extend_from_slice(&NC_DIMENSION.to_be_bytes());
    write_count(out, format, builder.dimensions.len() as u64)?;
    for dim in &builder.dimensions {
        write_name(out, format, &dim.name)?;
        write_count(out, format, if dim.is_unlimited { 0 } else { dim.size })?;
    }
    Ok(())
}

pub(crate) fn write_classic_raw_attr(
    out: &mut Vec<u8>,
    format: NcFormat,
    raw_name: &[u8],
    raw_char_bytes: Option<&[u8]>,
    value: &NcAttrValue,
) -> Result<()> {
    write_raw_name(out, format, raw_name)?;
    if let (Some(raw), NcAttrValue::Chars(_)) = (raw_char_bytes, value) {
        write_u32(out, netcdf_core::NC_CHAR);
        write_count(out, format, raw.len() as u64)?;
        out.extend_from_slice(raw);
        pad_vec_to_4(out);
        return Ok(());
    }
    let (dtype, nelems, bytes) = encode_attr_value(value)?;
    write_u32(
        out,
        dtype.classic_type_code().ok_or_else(|| {
            Error::InvalidDefinition(format!("{dtype:?} is not valid in classic attributes"))
        })?,
    );
    write_count(out, format, nelems)?;
    out.extend_from_slice(&bytes);
    pad_vec_to_4(out);
    Ok(())
}

pub(crate) fn encode_classic_attr_iter_with_metas<'a>(
    out: &mut Vec<u8>,
    format: NcFormat,
    attrs: impl Iterator<Item = &'a NcAttribute>,
    count: usize,
    metas: Option<&BTreeMap<String, NcAttrMeta>>,
) -> Result<()> {
    if count == 0 {
        out.extend_from_slice(&ABSENT.to_be_bytes());
        write_count(out, format, 0)?;
        return Ok(());
    }
    out.extend_from_slice(&NC_ATTRIBUTE.to_be_bytes());
    write_count(out, format, count as u64)?;
    for attr in attrs {
        let raw_char = metas
            .and_then(|m| m.get(&attr.name))
            .and_then(|meta| meta.raw_bytes.as_deref());
        write_classic_raw_attr(out, format, attr.name.as_bytes(), raw_char, &attr.value)?;
    }
    Ok(())
}

fn encode_attributes_with_metas(
    out: &mut Vec<u8>,
    format: NcFormat,
    attrs: &[NcAttribute],
    metas: Option<&BTreeMap<String, NcAttrMeta>>,
) -> Result<()> {
    encode_classic_attr_iter_with_metas(out, format, attrs.iter(), attrs.len(), metas)
}

/// Raw `(name_bytes, optional_char_value_bytes)` pair preserved across classic header rewrites.
pub(crate) type RawAttrBytesEntry = (Vec<u8>, Option<Vec<u8>>);

#[expect(
    clippy::too_many_arguments,
    reason = "single shared classic CDF variable header entry encoder used by builder and lifecycle editor"
)]
pub(crate) fn encode_classic_var_entry_raw(
    out: &mut Vec<u8>,
    format: NcFormat,
    raw_name: &[u8],
    dim_ids: impl ExactSizeIterator<Item = u64>,
    attrs: &[NcAttribute],
    raw_attrs: Option<&[RawAttrBytesEntry]>,
    dtype: &NcType,
    vsize: u64,
    begin: u64,
) -> Result<()> {
    write_raw_name(out, format, raw_name)?;
    write_count(out, format, dim_ids.len() as u64)?;
    for dim_id in dim_ids {
        write_count(out, format, dim_id)?;
    }
    if let Some(raw_attrs) = raw_attrs {
        if attrs.is_empty() {
            out.extend_from_slice(&ABSENT.to_be_bytes());
            write_count(out, format, 0)?;
        } else {
            out.extend_from_slice(&NC_ATTRIBUTE.to_be_bytes());
            write_count(out, format, attrs.len() as u64)?;
            for (attr, (raw_attr_name, raw_char)) in attrs.iter().zip(raw_attrs.iter()) {
                write_classic_raw_attr(
                    out,
                    format,
                    raw_attr_name,
                    raw_char.as_deref(),
                    &attr.value,
                )?;
            }
        }
    } else {
        encode_attributes_with_metas(out, format, attrs, None)?;
    }
    write_u32(
        out,
        dtype.classic_type_code().ok_or_else(|| {
            Error::InvalidDefinition(format!("{dtype:?} is not valid in classic variables"))
        })?,
    );
    // CDF-1/2 store vsize as a 32-bit field; the spec reserves 2^32 - 1
    // as the marker for sizes that exceed it (readers recompute from the
    // dimensions anyway).
    let header_vsize = match format {
        NcFormat::Classic | NcFormat::Offset64 if vsize > u64::from(u32::MAX) => {
            u64::from(u32::MAX)
        }
        _ => vsize,
    };
    write_count(out, format, header_vsize)?;
    match format {
        NcFormat::Classic => write_u32(out, require_cdf1_offset(begin, "CDF-1 begin")?),
        NcFormat::Offset64 | NcFormat::Cdf5 => write_u64(out, begin),
        _ => unreachable!("classic header only"),
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "single shared classic CDF variable header entry encoder used by builder and lifecycle editor"
)]
pub(crate) fn encode_classic_var_entry(
    out: &mut Vec<u8>,
    format: NcFormat,
    name: &str,
    dim_ids: impl ExactSizeIterator<Item = u64>,
    attrs: &[NcAttribute],
    dtype: &NcType,
    vsize: u64,
    begin: u64,
) -> Result<()> {
    encode_classic_var_entry_raw(
        out,
        format,
        name.as_bytes(),
        dim_ids,
        attrs,
        None,
        dtype,
        vsize,
        begin,
    )
}

fn encode_variables(
    out: &mut Vec<u8>,
    builder: &NcFileBuilder,
    format: NcFormat,
    planned: &[PlannedVar<'_>],
) -> Result<()> {
    if planned.is_empty() {
        out.extend_from_slice(&ABSENT.to_be_bytes());
        write_count(out, format, 0)?;
        return Ok(());
    }
    out.extend_from_slice(&NC_VARIABLE.to_be_bytes());
    write_count(out, format, planned.len() as u64)?;
    for var in planned {
        if var.def.attribute_metas.is_empty() {
            encode_classic_var_entry(
                out,
                format,
                &var.def.name,
                var.def.dim_ids.iter().map(|d| d.0 as u64),
                &var.def.attributes,
                &var.def.dtype,
                var.header_vsize,
                var.begin,
            )?;
        } else {
            let raw_attrs: Vec<RawAttrBytesEntry> = var
                .def
                .attributes
                .iter()
                .map(|a| {
                    let raw = var
                        .def
                        .attribute_metas
                        .get(&a.name)
                        .and_then(|m| m.raw_bytes.clone());
                    (a.name.as_bytes().to_vec(), raw)
                })
                .collect();
            encode_classic_var_entry_raw(
                out,
                format,
                var.def.name.as_bytes(),
                var.def.dim_ids.iter().map(|d| d.0 as u64),
                &var.def.attributes,
                Some(&raw_attrs),
                &var.def.dtype,
                var.header_vsize,
                var.begin,
            )?;
        }
        let _ = builder;
    }
    Ok(())
}

pub(crate) fn encode_attr_value(value: &NcAttrValue) -> Result<(NcType, u64, Vec<u8>)> {
    let mut out = Vec::new();
    let (dtype, count) = match value {
        NcAttrValue::Bytes(values) => {
            out.extend(values.iter().map(|v| *v as u8));
            (NcType::Byte, values.len() as u64)
        }
        NcAttrValue::Chars(value) => {
            out.extend_from_slice(value.as_bytes());
            (NcType::Char, value.len() as u64)
        }
        NcAttrValue::Shorts(values) => {
            for value in values {
                out.extend_from_slice(&value.to_be_bytes());
            }
            (NcType::Short, values.len() as u64)
        }
        NcAttrValue::Ints(values) => {
            for value in values {
                out.extend_from_slice(&value.to_be_bytes());
            }
            (NcType::Int, values.len() as u64)
        }
        NcAttrValue::Floats(values) => {
            for value in values {
                out.extend_from_slice(&value.to_be_bytes());
            }
            (NcType::Float, values.len() as u64)
        }
        NcAttrValue::Doubles(values) => {
            for value in values {
                out.extend_from_slice(&value.to_be_bytes());
            }
            (NcType::Double, values.len() as u64)
        }
        NcAttrValue::UBytes(values) => {
            out.extend_from_slice(values);
            (NcType::UByte, values.len() as u64)
        }
        NcAttrValue::UShorts(values) => {
            for value in values {
                out.extend_from_slice(&value.to_be_bytes());
            }
            (NcType::UShort, values.len() as u64)
        }
        NcAttrValue::UInts(values) => {
            for value in values {
                out.extend_from_slice(&value.to_be_bytes());
            }
            (NcType::UInt, values.len() as u64)
        }
        NcAttrValue::Int64s(values) => {
            for value in values {
                out.extend_from_slice(&value.to_be_bytes());
            }
            (NcType::Int64, values.len() as u64)
        }
        NcAttrValue::UInt64s(values) => {
            for value in values {
                out.extend_from_slice(&value.to_be_bytes());
            }
            (NcType::UInt64, values.len() as u64)
        }
        NcAttrValue::Strings(_) => {
            return Err(Error::RequiresNetcdf4 {
                reason: "NC_STRING attributes require NetCDF-4".into(),
            });
        }
        NcAttrValue::UserDefined { .. } => {
            return Err(Error::RequiresNetcdf4 {
                reason: "user-defined attributes require NetCDF-4".into(),
            });
        }
    };
    Ok((dtype, count, out))
}

#[cfg(feature = "netcdf4")]
pub(crate) fn nc_endianness_to_hdf5(endianness: NcEndianness) -> H5ByteOrder {
    match endianness {
        NcEndianness::Big => H5ByteOrder::BigEndian,
        NcEndianness::Little => H5ByteOrder::LittleEndian,
        NcEndianness::Native => {
            if cfg!(target_endian = "big") {
                H5ByteOrder::BigEndian
            } else {
                H5ByteOrder::LittleEndian
            }
        }
    }
}

#[cfg(feature = "netcdf4")]
pub fn nc_type_to_hdf5(dtype: &NcType) -> Result<H5Datatype> {
    nc_type_to_hdf5_with_order(dtype, H5ByteOrder::LittleEndian)
}

#[cfg(feature = "netcdf4")]
pub fn nc_type_to_hdf5_with_order(dtype: &NcType, byte_order: H5ByteOrder) -> Result<H5Datatype> {
    match dtype {
        NcType::Byte => Ok(H5Datatype::FixedPoint {
            size: 1,
            signed: true,
            byte_order,
        }),
        NcType::UByte => Ok(H5Datatype::FixedPoint {
            size: 1,
            signed: false,
            byte_order,
        }),
        NcType::Short => Ok(H5Datatype::FixedPoint {
            size: 2,
            signed: true,
            byte_order,
        }),
        NcType::UShort => Ok(H5Datatype::FixedPoint {
            size: 2,
            signed: false,
            byte_order,
        }),
        NcType::Int => Ok(H5Datatype::FixedPoint {
            size: 4,
            signed: true,
            byte_order,
        }),
        NcType::UInt => Ok(H5Datatype::FixedPoint {
            size: 4,
            signed: false,
            byte_order,
        }),
        NcType::Int64 => Ok(H5Datatype::FixedPoint {
            size: 8,
            signed: true,
            byte_order,
        }),
        NcType::UInt64 => Ok(H5Datatype::FixedPoint {
            size: 8,
            signed: false,
            byte_order,
        }),
        NcType::Float => Ok(H5Datatype::FloatingPoint {
            size: 4,
            byte_order,
        }),
        NcType::Double => Ok(H5Datatype::FloatingPoint {
            size: 8,
            byte_order,
        }),
        NcType::Char => Ok(H5Datatype::String {
            size: H5StringSize::Fixed(1),
            encoding: H5StringEncoding::Ascii,
            padding: H5StringPadding::NullPad,
        }),
        NcType::String => Ok(H5Datatype::String {
            size: H5StringSize::Variable,
            encoding: H5StringEncoding::Utf8,
            padding: H5StringPadding::NullTerminate,
        }),
        NcType::Enum { base, members } => {
            let h5_base = nc_type_to_hdf5_with_order(base, byte_order)?;
            let members = members
                .iter()
                .map(|member| {
                    let mut val = nc_enum_value_to_hdf5(base, member.value)?;
                    if byte_order == H5ByteOrder::BigEndian {
                        val.reverse();
                    }
                    Ok(H5EnumMember {
                        name: member.name.clone(),
                        value: val,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(H5Datatype::Enum {
                base: Box::new(h5_base),
                members,
            })
        }
        NcType::Compound { size, fields } => {
            let fields = fields
                .iter()
                .map(|field| {
                    let byte_offset = u32::try_from(field.offset).map_err(|_| {
                        Error::UnsupportedFeature(format!(
                            "compound field '{}' offset exceeds HDF5 u32 capacity",
                            field.name
                        ))
                    })?;
                    Ok(H5CompoundField {
                        name: field.name.clone(),
                        byte_offset,
                        datatype: nc_type_to_hdf5_with_order(&field.dtype, byte_order)?,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(H5Datatype::Compound {
                size: *size,
                fields,
            })
        }
        NcType::Opaque { size, tag } => Ok(H5Datatype::Opaque {
            size: *size,
            tag: tag.clone(),
        }),
        NcType::Array { base, dims } => Ok(H5Datatype::Array {
            base: Box::new(nc_type_to_hdf5_with_order(base, byte_order)?),
            dims: dims.clone(),
        }),
        NcType::VLen { base } => {
            validate_vlen_base_nc4_type(base)?;
            Ok(H5Datatype::VarLen {
                base: Box::new(nc_type_to_hdf5_with_order(base, byte_order)?),
                kind: H5VarLenKind::Sequence,
                encoding: H5StringEncoding::Ascii,
                padding: H5StringPadding::NullTerminate,
            })
        }
    }
}

#[cfg(feature = "netcdf4")]
fn nc_enum_value_to_hdf5(base: &NcType, value: NcIntegerValue) -> Result<Vec<u8>> {
    nc_enum_value_to_le_bytes(base, value)
}

fn nc_enum_value_to_le_bytes(base: &NcType, value: NcIntegerValue) -> Result<Vec<u8>> {
    match (base, value) {
        (NcType::Byte, NcIntegerValue::I8(value)) => Ok(vec![value as u8]),
        (NcType::UByte, NcIntegerValue::U8(value)) => Ok(vec![value]),
        (NcType::Short, NcIntegerValue::I16(value)) => Ok(value.to_le_bytes().to_vec()),
        (NcType::UShort, NcIntegerValue::U16(value)) => Ok(value.to_le_bytes().to_vec()),
        (NcType::Int, NcIntegerValue::I32(value)) => Ok(value.to_le_bytes().to_vec()),
        (NcType::UInt, NcIntegerValue::U32(value)) => Ok(value.to_le_bytes().to_vec()),
        (NcType::Int64, NcIntegerValue::I64(value)) => Ok(value.to_le_bytes().to_vec()),
        (NcType::UInt64, NcIntegerValue::U64(value)) => Ok(value.to_le_bytes().to_vec()),
        (base, value) => Err(Error::InvalidDefinition(format!(
            "enum value {value:?} is incompatible with base type {base:?}"
        ))),
    }
}

#[cfg(feature = "netcdf4")]
pub(crate) fn nc4_hdf5_element_size(dtype: &NcType) -> Result<usize> {
    match dtype {
        NcType::String | NcType::VLen { .. } => Ok(16),
        other => other.size().map_err(Error::Core),
    }
}

pub(crate) fn convert_classic_be_data_to_hdf5_le(dtype: &NcType, data: &[u8]) -> Result<Vec<u8>> {
    let width = dtype.size()?;
    if width == 1 {
        return Ok(data.to_vec());
    }
    if data.len() % width != 0 {
        return Err(Error::InvalidDefinition(format!(
            "variable data length {} is not a multiple of element size {width}",
            data.len()
        )));
    }

    match dtype {
        NcType::Short
        | NcType::UShort
        | NcType::Int
        | NcType::UInt
        | NcType::Float
        | NcType::Int64
        | NcType::UInt64
        | NcType::Double => {
            let mut out = Vec::with_capacity(data.len());
            if !data.is_empty() {
                let written = netcdf_core::byteswap::copy_swap_endian_uninit(
                    data,
                    &mut out.spare_capacity_mut()[..data.len()],
                    width,
                );
                // SAFETY: `copy_swap_endian_uninit` initializes all `written == data.len()` bytes.
                unsafe {
                    out.set_len(written);
                }
            }
            Ok(out)
        }
        other => Err(Error::UnsupportedFeature(format!(
            "NetCDF-4 data conversion is not implemented for {other:?}"
        ))),
    }
}

#[cfg(feature = "netcdf4")]
pub fn nc_attr_to_hdf5(attribute: &NcAttribute) -> Result<H5AttributeBuilder> {
    nc_attr_to_hdf5_with_meta(attribute, None)
}

/// Convert a NetCDF attribute to an HDF5 attribute builder while preserving
/// optional [`NcAttrMeta`] provenance (`NC_STRING` scalar vs 1-element array,
/// charset, padding, and raw NUL-containing `NC_CHAR` bytes).
#[cfg(feature = "netcdf4")]
pub fn nc_attr_to_hdf5_with_meta(
    attribute: &NcAttribute,
    meta: Option<&NcAttrMeta>,
) -> Result<H5AttributeBuilder> {
    match &attribute.value {
        NcAttrValue::Chars(value) => {
            let forced_encoding = meta.and_then(|m| m.charset).map(|c| match c {
                NcStringCharset::Ascii => H5StringEncoding::Ascii,
                NcStringCharset::Utf8 => H5StringEncoding::Utf8,
            });
            let padding =
                meta.and_then(|m| m.padding)
                    .map_or(H5StringPadding::NullPad, |p| match p {
                        NcStringPadding::NullTerminate => H5StringPadding::NullTerminate,
                        NcStringPadding::NullPad => H5StringPadding::NullPad,
                        NcStringPadding::SpacePad => H5StringPadding::SpacePad,
                    });
            if let Some(raw_bytes) = meta.and_then(|m| m.raw_bytes.as_deref()) {
                let size = u32::try_from(raw_bytes.len().max(1)).map_err(|_| {
                    Error::InvalidDefinition(format!(
                        "attribute '{}' text is too long",
                        attribute.name
                    ))
                })?;
                let payload = if raw_bytes.is_empty() {
                    &[0u8][..]
                } else {
                    raw_bytes
                };
                return Ok(H5AttributeBuilder::new(
                    &attribute.name,
                    H5Datatype::String {
                        size: H5StringSize::Fixed(size),
                        encoding: forced_encoding.unwrap_or(H5StringEncoding::Ascii),
                        padding,
                    },
                    Vec::new(),
                    payload,
                ));
            }
            let bytes = value.as_bytes();
            if bytes.contains(&0) {
                return Err(Error::InvalidDefinition(format!(
                    "attribute '{}' text cannot contain NUL bytes",
                    attribute.name
                )));
            }
            if bytes.is_empty() {
                return Ok(H5AttributeBuilder::null_fixed_string(
                    &attribute.name,
                    forced_encoding.unwrap_or(H5StringEncoding::Ascii),
                ));
            }
            let size = u32::try_from(bytes.len().max(1)).map_err(|_| {
                Error::InvalidDefinition(format!("attribute '{}' text is too long", attribute.name))
            })?;
            let encoding = forced_encoding.unwrap_or(if value.is_ascii() {
                H5StringEncoding::Ascii
            } else {
                H5StringEncoding::Utf8
            });
            Ok(H5AttributeBuilder::new(
                &attribute.name,
                H5Datatype::String {
                    size: H5StringSize::Fixed(size),
                    encoding,
                    padding,
                },
                Vec::new(),
                bytes,
            ))
        }
        NcAttrValue::Bytes(values) => hdf5_numeric_attr(&attribute.name, NcType::Byte, values),
        NcAttrValue::UBytes(values) => hdf5_numeric_attr(&attribute.name, NcType::UByte, values),
        NcAttrValue::Shorts(values) => hdf5_numeric_attr(&attribute.name, NcType::Short, values),
        NcAttrValue::UShorts(values) => hdf5_numeric_attr(&attribute.name, NcType::UShort, values),
        NcAttrValue::Ints(values) => hdf5_numeric_attr(&attribute.name, NcType::Int, values),
        NcAttrValue::UInts(values) => hdf5_numeric_attr(&attribute.name, NcType::UInt, values),
        NcAttrValue::Int64s(values) => hdf5_numeric_attr(&attribute.name, NcType::Int64, values),
        NcAttrValue::UInt64s(values) => hdf5_numeric_attr(&attribute.name, NcType::UInt64, values),
        NcAttrValue::Floats(values) => hdf5_numeric_attr(&attribute.name, NcType::Float, values),
        NcAttrValue::Doubles(values) => hdf5_numeric_attr(&attribute.name, NcType::Double, values),
        NcAttrValue::Strings(values) => {
            if meta.and_then(|m| m.is_scalar) == Some(true) && values.len() == 1 {
                let forced_encoding = meta.and_then(|m| m.charset).map(|c| match c {
                    NcStringCharset::Ascii => H5StringEncoding::Ascii,
                    NcStringCharset::Utf8 => H5StringEncoding::Utf8,
                });
                let padding = meta.and_then(|m| m.padding).map_or(
                    H5StringPadding::NullTerminate,
                    |p| match p {
                        NcStringPadding::NullTerminate => H5StringPadding::NullTerminate,
                        NcStringPadding::NullPad => H5StringPadding::NullPad,
                        NcStringPadding::SpacePad => H5StringPadding::SpacePad,
                    },
                );
                H5AttributeBuilder::vlen_string_scalar(
                    &attribute.name,
                    &values[0],
                    forced_encoding,
                    padding,
                )
                .map_err(hdf5_error_to_unsupported)
            } else {
                H5AttributeBuilder::vlen_strings(&attribute.name, values)
                    .map_err(hdf5_error_to_unsupported)
            }
        }
        NcAttrValue::UserDefined { dtype, values } => {
            let h5_dt = nc_type_to_hdf5(dtype)?;
            let mut raw = Vec::new();
            for val in values {
                encode_nc_value_le(dtype, val, &mut raw)?;
            }
            Ok(H5AttributeBuilder::new(
                &attribute.name,
                h5_dt,
                vec![values.len() as u64],
                raw,
            ))
        }
    }
}

#[cfg(feature = "netcdf4")]
fn encode_nc_value_le(
    dtype: &NcType,
    value: &netcdf_core::NcValue,
    dst: &mut Vec<u8>,
) -> Result<()> {
    use netcdf_core::NcValue;
    match (dtype, value) {
        (NcType::Byte, NcValue::Byte(v)) => dst.push(*v as u8),
        (NcType::Char, NcValue::Char(v)) => dst.push(*v),
        (NcType::UByte, NcValue::UByte(v)) => dst.push(*v),
        (NcType::Short, NcValue::Short(v)) => dst.extend_from_slice(&v.to_le_bytes()),
        (NcType::UShort, NcValue::UShort(v)) => dst.extend_from_slice(&v.to_le_bytes()),
        (NcType::Int, NcValue::Int(v)) => dst.extend_from_slice(&v.to_le_bytes()),
        (NcType::UInt, NcValue::UInt(v)) => dst.extend_from_slice(&v.to_le_bytes()),
        (NcType::Int64, NcValue::Int64(v)) => dst.extend_from_slice(&v.to_le_bytes()),
        (NcType::UInt64, NcValue::UInt64(v)) => dst.extend_from_slice(&v.to_le_bytes()),
        (NcType::Float, NcValue::Float(v)) => dst.extend_from_slice(&v.to_le_bytes()),
        (NcType::Double, NcValue::Double(v)) => dst.extend_from_slice(&v.to_le_bytes()),
        (NcType::Enum { base, .. }, NcValue::Enum(ev)) => {
            dst.extend_from_slice(&nc_enum_value_to_le_bytes(base, ev.value)?);
        }
        (NcType::Opaque { size, .. }, NcValue::Opaque(bytes)) => {
            if bytes.len() != *size as usize {
                return Err(Error::DataLengthMismatch {
                    expected: *size as usize,
                    actual: bytes.len(),
                });
            }
            dst.extend_from_slice(bytes);
        }
        (NcType::Compound { size, fields }, NcValue::Compound(vals)) => {
            let start = dst.len();
            dst.resize(start + *size as usize, 0);
            for field in fields {
                let Some(entry) = vals.iter().find(|f| f.name == field.name) else {
                    return Err(Error::InvalidDefinition(format!(
                        "compound attribute value missing field '{}'",
                        field.name
                    )));
                };
                let mut fbuf = Vec::new();
                encode_nc_value_le(&field.dtype, &entry.value, &mut fbuf)?;
                let off = start
                    + usize::try_from(field.offset).map_err(|_| {
                        Error::InvalidDefinition("compound field offset overflows usize".into())
                    })?;
                if off + fbuf.len() > start + *size as usize {
                    return Err(Error::InvalidDefinition(format!(
                        "compound field '{}' exceeds struct size {size}",
                        field.name
                    )));
                }
                dst[off..off + fbuf.len()].copy_from_slice(&fbuf);
            }
        }
        (NcType::Array { base, .. }, NcValue::Array(arr)) => {
            for elem in &arr.values {
                encode_nc_value_le(base, elem, dst)?;
            }
        }
        (NcType::VLen { .. } | NcType::String, _) => {
            return Err(Error::UnsupportedFeature(
                "heap-backed VLen/String inside UserDefined attribute values requires explicit heap encoding".into(),
            ));
        }
        (dt, val) => {
            return Err(Error::TypeMismatch {
                expected: format!("{dt:?}"),
                actual: format!("{val:?}"),
            });
        }
    }
    Ok(())
}

#[cfg(feature = "netcdf4")]
trait NcAttrElement {
    fn write_le(&self, dst: &mut Vec<u8>);
}

#[cfg(feature = "netcdf4")]
macro_rules! impl_attr_element_bytes {
    ($ty:ty) => {
        impl NcAttrElement for $ty {
            fn write_le(&self, dst: &mut Vec<u8>) {
                dst.push(*self as u8);
            }
        }
    };
}

#[cfg(feature = "netcdf4")]
macro_rules! impl_attr_element_le {
    ($ty:ty) => {
        impl NcAttrElement for $ty {
            fn write_le(&self, dst: &mut Vec<u8>) {
                dst.extend_from_slice(&self.to_le_bytes());
            }
        }
    };
}

#[cfg(feature = "netcdf4")]
impl_attr_element_bytes!(i8);
#[cfg(feature = "netcdf4")]
impl_attr_element_bytes!(u8);
#[cfg(feature = "netcdf4")]
impl_attr_element_le!(i16);
#[cfg(feature = "netcdf4")]
impl_attr_element_le!(u16);
#[cfg(feature = "netcdf4")]
impl_attr_element_le!(i32);
#[cfg(feature = "netcdf4")]
impl_attr_element_le!(u32);
#[cfg(feature = "netcdf4")]
impl_attr_element_le!(i64);
#[cfg(feature = "netcdf4")]
impl_attr_element_le!(u64);
#[cfg(feature = "netcdf4")]
impl_attr_element_le!(f32);
#[cfg(feature = "netcdf4")]
impl_attr_element_le!(f64);

#[cfg(feature = "netcdf4")]
fn hdf5_numeric_attr<T: NcAttrElement>(
    name: &str,
    dtype: NcType,
    values: &[T],
) -> Result<H5AttributeBuilder> {
    let mut raw = Vec::with_capacity(values.len() * dtype.size()?);
    for value in values {
        value.write_le(&mut raw);
    }
    Ok(H5AttributeBuilder::new(
        name,
        nc_type_to_hdf5(&dtype)?,
        vec![values.len() as u64],
        raw,
    ))
}

#[cfg(feature = "netcdf4")]
pub(crate) fn empty_dimension_list_attribute() -> H5AttributeBuilder {
    H5AttributeBuilder::new(
        "DIMENSION_LIST",
        H5Datatype::VarLen {
            base: Box::new(H5Datatype::Reference {
                ref_type: H5ReferenceType::Object,
                size: 8,
            }),
            kind: H5VarLenKind::Sequence,
            encoding: H5StringEncoding::Ascii,
            padding: H5StringPadding::NullTerminate,
        },
        vec![0],
        Vec::new(),
    )
}

#[cfg(feature = "netcdf4")]
pub(crate) fn hdf5_error_to_unsupported(err: hdf5_writer::Error) -> Error {
    match err {
        hdf5_writer::Error::Guard(guard) => Error::Guard(guard),
        hdf5_writer::Error::Io(io_err) => Error::Io(io_err),
        other => Error::UnsupportedFeature(format!("HDF5 writer error: {other}")),
    }
}

#[cfg(feature = "netcdf4")]
pub(crate) fn checked_usize(value: u64, context: &str) -> Result<usize> {
    usize::try_from(value).map_err(|_| {
        Error::InvalidDefinition(format!(
            "{context} value {value} exceeds platform usize capacity"
        ))
    })
}

fn expected_variable_bytes(
    builder: &NcFileBuilder,
    variable: &VariableDef,
    is_record: bool,
) -> Result<usize> {
    let elements = if is_record {
        let records = infer_num_records_for_var(builder, variable)?;
        records
            .checked_mul(variable_shape_elements(builder, variable, 1)?)
            .ok_or_else(|| Error::InvalidDefinition("variable element count overflow".into()))?
    } else {
        variable_shape_elements(builder, variable, 0)?
    };
    let bytes = elements
        .checked_mul(variable.dtype.size()? as u64)
        .ok_or_else(|| Error::InvalidDefinition("variable byte size overflow".into()))?;
    usize::try_from(bytes)
        .map_err(|_| Error::InvalidDefinition("variable byte size exceeds platform usize".into()))
}

#[derive(Debug, Clone)]
struct ResolvedWriteSelection {
    dims: Vec<ResolvedWriteSelectionDim>,
    elements: usize,
    old_shape: Vec<u64>,
    shape: Vec<u64>,
    can_grow: bool,
}

#[derive(Debug, Clone)]
enum ResolvedWriteSelectionDim {
    Index(u64),
    Slice { start: u64, step: u64, count: usize },
}

#[derive(Debug, Clone, Copy)]
struct WriteDimensionExtent {
    current: u64,
    is_unlimited: bool,
    position: usize,
}

fn resolve_write_selection(
    variable_name: &str,
    extents: &[WriteDimensionExtent],
    selection: &NcSliceInfo,
) -> Result<ResolvedWriteSelection> {
    if selection.selections.len() != extents.len() {
        return Err(Error::InvalidDefinition(format!(
            "selection has {} dimensions but variable '{}' has {}",
            selection.selections.len(),
            variable_name,
            extents.len()
        )));
    }

    let mut dims = Vec::with_capacity(extents.len());
    let mut old_shape = Vec::with_capacity(extents.len());
    let mut shape = Vec::with_capacity(extents.len());
    let mut elements = 1usize;
    let mut can_grow = false;
    for (selection, extent) in selection.selections.iter().zip(extents) {
        let dim_size = extent.current;
        old_shape.push(dim_size);
        let mut target_dim_size = dim_size;
        match selection {
            NcSliceInfoElem::Index(index) => {
                if extent.is_unlimited {
                    target_dim_size = checked_add(*index, 1, "unlimited slice extent")?;
                } else if *index >= dim_size {
                    return Err(Error::InvalidDefinition(format!(
                        "index {index} out of bounds for dimension {} (size {dim_size})",
                        extent.position
                    )));
                }
                dims.push(ResolvedWriteSelectionDim::Index(*index));
            }
            NcSliceInfoElem::Slice { start, end, step } => {
                if *step == 0 {
                    return Err(Error::InvalidDefinition("slice step cannot be 0".into()));
                }
                if !extent.is_unlimited && *start > dim_size {
                    return Err(Error::InvalidDefinition(format!(
                        "slice start {start} out of bounds for dimension {} (size {dim_size})",
                        extent.position
                    )));
                }
                let actual_end = if extent.is_unlimited {
                    if *end == u64::MAX {
                        dim_size
                    } else {
                        *end
                    }
                } else if *end == u64::MAX {
                    dim_size
                } else {
                    (*end).min(dim_size)
                };
                if extent.is_unlimited && *start > actual_end {
                    return Err(Error::InvalidDefinition(format!(
                        "slice start {start} exceeds end {actual_end} for unlimited dimension {}",
                        extent.position
                    )));
                }
                let count_u64 = if *start >= actual_end {
                    0
                } else {
                    (actual_end - *start).div_ceil(*step)
                };
                let count = require_usize(count_u64, "slice result dimension")?;
                if extent.is_unlimited && count > 0 {
                    let last_index = checked_add(
                        *start,
                        checked_mul_u64((count - 1) as u64, *step, "slice coordinate step")?,
                        "slice coordinate",
                    )?;
                    target_dim_size = checked_add(last_index, 1, "unlimited slice extent")?;
                }
                elements = elements.checked_mul(count).ok_or_else(|| {
                    Error::InvalidDefinition(
                        "slice result element count exceeds platform usize".into(),
                    )
                })?;
                dims.push(ResolvedWriteSelectionDim::Slice {
                    start: *start,
                    step: *step,
                    count,
                });
            }
        }
        if extent.is_unlimited && target_dim_size > dim_size {
            can_grow = true;
        }
        shape.push(target_dim_size.max(dim_size));
    }

    Ok(ResolvedWriteSelection {
        dims,
        elements,
        old_shape,
        shape,
        can_grow,
    })
}

fn vlen_buffer_len(variable: &VariableDef) -> usize {
    if let Some(rows) = &variable.vlen_nested_strings {
        return rows.len();
    }
    if let Some(rows) = &variable.vlen_nested_sequences {
        return rows.len();
    }
    variable.vlen_values.as_ref().map_or(0, Vec::len)
}

/// Number of elements held by a variable's own buffer.
fn variable_buffer_elements(variable: &VariableDef) -> Option<u64> {
    let count = match &variable.dtype {
        NcType::String => variable.string_values.as_ref().map_or(0, Vec::len),
        NcType::VLen { .. } => vlen_buffer_len(variable),
        dtype => {
            let elem_size = dtype.size().ok().filter(|size| *size > 0)?;
            variable.data.len() / elem_size
        }
    };
    u64::try_from(count).ok()
}

fn ensure_variable_slice_buffer(
    variable: &mut VariableDef,
    old_shape: &[u64],
    new_shape: &[u64],
    total_elements: u64,
    elem_size: usize,
    can_grow: bool,
    file_fill_mode: NcFillMode,
) -> Result<()> {
    ensure_variable_byte_slice_buffer(
        variable,
        old_shape,
        new_shape,
        total_elements,
        elem_size,
        can_grow,
        VariableDataEncoding::ClassicBigEndian,
        file_fill_mode,
    )
}

fn ensure_variable_native_slice_buffer(
    variable: &mut VariableDef,
    old_shape: &[u64],
    new_shape: &[u64],
    total_elements: u64,
    elem_size: usize,
    can_grow: bool,
    file_fill_mode: NcFillMode,
) -> Result<()> {
    ensure_variable_byte_slice_buffer(
        variable,
        old_shape,
        new_shape,
        total_elements,
        elem_size,
        can_grow,
        VariableDataEncoding::Hdf5Native,
        file_fill_mode,
    )
}

/// Create or grow a variable's byte payload for a slice write, in either the
/// classic big-endian or HDF5 native little-endian encoding. Gaps are filled
/// with the encoding-appropriate fill pattern (the variable's fill value, or
/// the type default).
#[expect(
    clippy::too_many_arguments,
    reason = "single shared slice buffer helper for classic and native encodings"
)]
fn ensure_variable_byte_slice_buffer(
    variable: &mut VariableDef,
    old_shape: &[u64],
    new_shape: &[u64],
    total_elements: u64,
    elem_size: usize,
    can_grow: bool,
    encoding: VariableDataEncoding,
    file_fill_mode: NcFillMode,
) -> Result<()> {
    if variable.data_encoding != encoding && !variable.data.is_empty() {
        return Err(Error::UnsupportedFeature(format!(
            "slice writes cannot change the payload encoding of variable '{}'",
            variable.name
        )));
    }

    let expected = checked_mul_usize(
        require_usize(total_elements, "variable element count")?,
        elem_size,
        "variable byte size",
    )?;
    if variable.data.is_empty() {
        let fill_pattern = slice_fill_pattern(variable, elem_size, encoding, file_fill_mode)?;
        variable.data = filled_data_buffer(expected, elem_size, &fill_pattern)?;
    } else if variable.data.len() < expected && can_grow {
        let fill_pattern = slice_fill_pattern(variable, elem_size, encoding, file_fill_mode)?;
        resize_variable_data(
            &mut variable.data,
            old_shape,
            new_shape,
            elem_size,
            &fill_pattern,
        )?;
    } else if variable.data.len() != expected {
        return Err(Error::DataLengthMismatch {
            expected,
            actual: variable.data.len(),
        });
    }

    variable.data_encoding = encoding;
    variable.string_values = None;
    variable.clear_vlen_payloads();
    Ok(())
}

fn slice_fill_pattern(
    variable: &VariableDef,
    elem_size: usize,
    encoding: VariableDataEncoding,
    file_fill_mode: NcFillMode,
) -> Result<Vec<u8>> {
    if effective_fill_mode(file_fill_mode, variable) == NcFillMode::NoFill {
        return Ok(vec![0u8; elem_size]);
    }
    match encoding {
        VariableDataEncoding::Hdf5Native => native_fill_pattern(variable, elem_size),
        VariableDataEncoding::ClassicBigEndian => match &variable.fill_value {
            Some(fill_value) => Ok(fill_value.classic_bytes.clone()),
            None => default_classic_fill_bytes(&variable.dtype),
        },
    }
}

fn encode_char_string_values<S: AsRef<str>>(
    variable_name: &str,
    width: usize,
    values: &[S],
) -> Result<Vec<u8>> {
    let mut encoded = Vec::with_capacity(checked_mul_usize(
        values.len(),
        width,
        "char string byte count",
    )?);
    for value in values {
        let value = value.as_ref();
        let bytes = value.as_bytes();
        if bytes.contains(&0) {
            return Err(Error::InvalidDefinition(format!(
                "char variable '{variable_name}' string values cannot contain NUL bytes"
            )));
        }
        if bytes.len() > width {
            return Err(Error::InvalidDefinition(format!(
                "char variable '{variable_name}' string value is {} bytes, exceeding fixed width {width}",
                bytes.len()
            )));
        }
        encoded.extend_from_slice(bytes);
        encoded.resize(encoded.len() + (width - bytes.len()), 0);
    }
    Ok(encoded)
}

fn ensure_variable_string_slice_buffer(
    variable: &mut VariableDef,
    old_shape: &[u64],
    new_shape: &[u64],
    total_elements: u64,
    can_grow: bool,
) -> Result<()> {
    if variable.dtype != NcType::String {
        return Err(Error::TypeMismatch {
            expected: "String".into(),
            actual: format!("{:?}", variable.dtype),
        });
    }
    let expected = require_usize(total_elements, "string variable element count")?;
    let fill_value = variable.fill_value_string.clone().unwrap_or_default();
    let values = variable.string_values.get_or_insert_with(Vec::new);
    if values.is_empty() {
        values.resize(expected, fill_value);
    } else if values.len() < expected && can_grow {
        resize_variable_values(values, old_shape, new_shape, fill_value)?;
    } else if values.len() != expected {
        return Err(Error::DataLengthMismatch {
            expected,
            actual: values.len(),
        });
    }

    variable.data.clear();
    variable.data_encoding = VariableDataEncoding::Hdf5Native;
    variable.clear_vlen_payloads();
    Ok(())
}

fn ensure_variable_vlen_slice_buffer(
    variable: &mut VariableDef,
    old_shape: &[u64],
    new_shape: &[u64],
    total_elements: u64,
    can_grow: bool,
) -> Result<()> {
    if !matches!(&variable.dtype, NcType::VLen { .. }) {
        return Err(Error::TypeMismatch {
            expected: "VLen".into(),
            actual: format!("{:?}", variable.dtype),
        });
    }
    let expected = require_usize(total_elements, "vlen variable element count")?;
    let values = variable.vlen_values.get_or_insert_with(Vec::new);
    if values.is_empty() {
        values.resize(expected, Vec::new());
    } else if values.len() < expected && can_grow {
        resize_variable_values(values, old_shape, new_shape, Vec::new())?;
    } else if values.len() != expected {
        return Err(Error::DataLengthMismatch {
            expected,
            actual: values.len(),
        });
    }

    variable.data.clear();
    variable.data_encoding = VariableDataEncoding::Hdf5Native;
    variable.string_values = None;
    Ok(())
}

fn resize_variable_data(
    data: &mut Vec<u8>,
    old_shape: &[u64],
    new_shape: &[u64],
    elem_size: usize,
    fill_pattern: &[u8],
) -> Result<()> {
    if old_shape.len() != new_shape.len() {
        return Err(Error::InvalidDefinition(format!(
            "cannot resize variable data from rank {} to rank {}",
            old_shape.len(),
            new_shape.len()
        )));
    }
    let old_elements = checked_shape_elements(old_shape, "old variable shape element count")?;
    let old_expected = checked_mul_usize(
        require_usize(old_elements, "old variable element count")?,
        elem_size,
        "old variable byte size",
    )?;
    if data.len() != old_expected {
        return Err(Error::DataLengthMismatch {
            expected: old_expected,
            actual: data.len(),
        });
    }

    let new_elements = checked_shape_elements(new_shape, "new variable shape element count")?;
    let new_len = checked_mul_usize(
        require_usize(new_elements, "new variable element count")?,
        elem_size,
        "new variable byte size",
    )?;
    if old_shape.get(1..) == new_shape.get(1..) {
        let additional = new_len.checked_sub(data.len()).ok_or_else(|| {
            Error::InvalidDefinition("new variable byte size is smaller than old size".into())
        })?;
        data.extend(filled_data_buffer(additional, elem_size, fill_pattern)?);
        return Ok(());
    }

    let old = std::mem::take(data);
    let mut resized = filled_data_buffer(new_len, elem_size, fill_pattern)?;
    copy_reshaped_variable_data(&old, &mut resized, old_shape, new_shape, elem_size)?;
    *data = resized;
    Ok(())
}

fn resize_variable_values<T: Clone>(
    values: &mut Vec<T>,
    old_shape: &[u64],
    new_shape: &[u64],
    fill_value: T,
) -> Result<()> {
    if old_shape.len() != new_shape.len() {
        return Err(Error::InvalidDefinition(format!(
            "cannot resize variable values from rank {} to rank {}",
            old_shape.len(),
            new_shape.len()
        )));
    }
    let old_elements = require_usize(
        checked_shape_elements(old_shape, "old variable value shape element count")?,
        "old variable value element count",
    )?;
    if values.len() != old_elements {
        return Err(Error::DataLengthMismatch {
            expected: old_elements,
            actual: values.len(),
        });
    }

    let new_len = require_usize(
        checked_shape_elements(new_shape, "new variable value shape element count")?,
        "new variable value element count",
    )?;
    if old_shape.get(1..) == new_shape.get(1..) {
        values.resize(new_len, fill_value);
        return Ok(());
    }

    let old = std::mem::take(values);
    let mut resized = vec![fill_value; new_len];
    copy_reshaped_values(&old, &mut resized, old_shape, new_shape)?;
    *values = resized;
    Ok(())
}

fn copy_reshaped_variable_data(
    old: &[u8],
    new: &mut [u8],
    old_shape: &[u64],
    new_shape: &[u64],
    elem_size: usize,
) -> Result<()> {
    let old_elements = checked_shape_elements(old_shape, "old variable copy element count")?;
    if old_elements == 0 {
        return Ok(());
    }
    if old_shape.is_empty() {
        if old.len() != elem_size || new.len() != elem_size {
            return Err(Error::DataLengthMismatch {
                expected: elem_size,
                actual: old.len().max(new.len()),
            });
        }
        new.copy_from_slice(old);
        return Ok(());
    }

    let old_strides = row_major_strides(old_shape, "old variable copy stride")?;
    let new_strides = row_major_strides(new_shape, "new variable copy stride")?;
    let rank = old_shape.len();
    let mut coords = vec![0u64; rank];
    for old_index in 0..old_elements {
        let mut remainder = old_index;
        for dim in 0..rank {
            let stride = old_strides[dim];
            coords[dim] = remainder / stride;
            remainder %= stride;
        }
        if coords
            .iter()
            .zip(new_shape)
            .any(|(&coord, &extent)| coord >= extent)
        {
            continue;
        }
        let new_index =
            coords
                .iter()
                .zip(&new_strides)
                .try_fold(0u64, |acc, (&coord, &stride)| {
                    checked_add(
                        acc,
                        checked_mul_u64(coord, stride, "new variable copy coordinate")?,
                        "new variable copy element index",
                    )
                })?;
        let old_start = checked_mul_usize(
            require_usize(old_index, "old variable copy element")?,
            elem_size,
            "old variable copy byte offset",
        )?;
        let new_start = checked_mul_usize(
            require_usize(new_index, "new variable copy element")?,
            elem_size,
            "new variable copy byte offset",
        )?;
        let old_end = old_start.checked_add(elem_size).ok_or_else(|| {
            Error::InvalidDefinition("old variable copy byte range exceeds usize".into())
        })?;
        let new_end = new_start.checked_add(elem_size).ok_or_else(|| {
            Error::InvalidDefinition("new variable copy byte range exceeds usize".into())
        })?;
        new[new_start..new_end].copy_from_slice(&old[old_start..old_end]);
    }
    Ok(())
}

fn copy_reshaped_values<T: Clone>(
    old: &[T],
    new: &mut [T],
    old_shape: &[u64],
    new_shape: &[u64],
) -> Result<()> {
    let old_elements = checked_shape_elements(old_shape, "old variable value copy element count")?;
    if old_elements == 0 {
        return Ok(());
    }
    if old_shape.is_empty() {
        if old.len() != 1 || new.len() != 1 {
            return Err(Error::DataLengthMismatch {
                expected: 1,
                actual: old.len().max(new.len()),
            });
        }
        new[0] = old[0].clone();
        return Ok(());
    }

    let old_strides = row_major_strides(old_shape, "old variable value copy stride")?;
    let new_strides = row_major_strides(new_shape, "new variable value copy stride")?;
    let rank = old_shape.len();
    let mut coords = vec![0u64; rank];
    for old_index in 0..old_elements {
        let mut remainder = old_index;
        for dim in 0..rank {
            let stride = old_strides[dim];
            coords[dim] = remainder / stride;
            remainder %= stride;
        }
        if coords
            .iter()
            .zip(new_shape)
            .any(|(&coord, &extent)| coord >= extent)
        {
            continue;
        }
        let new_index =
            coords
                .iter()
                .zip(&new_strides)
                .try_fold(0u64, |acc, (&coord, &stride)| {
                    checked_add(
                        acc,
                        checked_mul_u64(coord, stride, "new variable value copy coordinate")?,
                        "new variable value copy element index",
                    )
                })?;
        let old_index = require_usize(old_index, "old variable value copy element")?;
        let new_index = require_usize(new_index, "new variable value copy element")?;
        new[new_index] = old[old_index].clone();
    }
    Ok(())
}

pub(crate) fn fill_slice_repeating(buf: &mut [u8], pattern: &[u8]) {
    if pattern.is_empty() || buf.is_empty() {
        return;
    }
    if pattern.len() == 1 {
        buf.fill(pattern[0]);
        return;
    }
    let plen = pattern.len();
    let first = buf.len().min(plen);
    buf[..first].copy_from_slice(&pattern[..first]);
    let mut filled = first;
    while filled < buf.len() {
        let step = filled.min(buf.len() - filled);
        buf.copy_within(..step, filled);
        filled += step;
    }
}

fn filled_data_buffer(len: usize, elem_size: usize, fill_pattern: &[u8]) -> Result<Vec<u8>> {
    if elem_size == 0 {
        return if len == 0 {
            Ok(Vec::new())
        } else {
            Err(Error::InvalidDefinition(
                "non-empty variable data requires a non-zero element size".into(),
            ))
        };
    }
    if len % elem_size != 0 {
        return Err(Error::InvalidDefinition(format!(
            "variable byte length {len} is not a multiple of element size {elem_size}"
        )));
    }
    if fill_pattern.len() != elem_size {
        return Err(Error::InvalidDefinition(format!(
            "fill value byte length must match datatype element size: expected {elem_size}, got {}",
            fill_pattern.len()
        )));
    }
    if len == 0 {
        return Ok(Vec::new());
    }
    if fill_pattern.len() == 1 {
        return Ok(vec![fill_pattern[0]; len]);
    }
    let mut data = vec![0u8; len];
    fill_slice_repeating(&mut data, fill_pattern);
    Ok(data)
}

pub(crate) fn default_classic_fill_bytes(dtype: &NcType) -> Result<Vec<u8>> {
    match dtype {
        NcType::Byte => Ok(vec![NC_FILL_BYTE as u8]),
        NcType::Char => Ok(vec![NC_FILL_CHAR]),
        NcType::Short => Ok(NC_FILL_SHORT.to_be_bytes().to_vec()),
        NcType::Int => Ok(NC_FILL_INT.to_be_bytes().to_vec()),
        NcType::Float => Ok(NC_FILL_FLOAT.to_be_bytes().to_vec()),
        NcType::Double => Ok(NC_FILL_DOUBLE.to_be_bytes().to_vec()),
        NcType::UByte => Ok(vec![NC_FILL_UBYTE]),
        NcType::UShort => Ok(NC_FILL_USHORT.to_be_bytes().to_vec()),
        NcType::UInt => Ok(NC_FILL_UINT.to_be_bytes().to_vec()),
        NcType::Int64 => Ok(NC_FILL_INT64.to_be_bytes().to_vec()),
        NcType::UInt64 => Ok(NC_FILL_UINT64.to_be_bytes().to_vec()),
        other => Err(Error::UnsupportedFeature(format!(
            "{other:?} does not have a primitive NetCDF default fill value"
        ))),
    }
}

fn scatter_slice_bytes(
    data: &mut [u8],
    elem_size: usize,
    dims: &[ResolvedWriteSelectionDim],
    strides: &[u64],
    encoded: &[u8],
) -> Result<()> {
    let mut src_elem = 0usize;
    scatter_slice_bytes_recursive(data, elem_size, dims, strides, encoded, 0, 0, &mut src_elem)?;
    let expected = encoded.len() / elem_size.max(1);
    if src_elem != expected {
        return Err(Error::InvalidDefinition(format!(
            "slice scatter wrote {src_elem} elements but expected {expected}"
        )));
    }
    Ok(())
}

fn scatter_slice_values<T: Clone>(
    data: &mut [T],
    dims: &[ResolvedWriteSelectionDim],
    strides: &[u64],
    values: &[T],
) -> Result<()> {
    let mut src_elem = 0usize;
    scatter_slice_values_recursive(data, dims, strides, values, 0, 0, &mut src_elem)?;
    if src_elem != values.len() {
        return Err(Error::InvalidDefinition(format!(
            "slice scatter wrote {src_elem} elements but expected {}",
            values.len()
        )));
    }
    Ok(())
}

fn scatter_slice_values_recursive<T: Clone>(
    data: &mut [T],
    dims: &[ResolvedWriteSelectionDim],
    strides: &[u64],
    values: &[T],
    dim: usize,
    dst_elem: u64,
    src_elem: &mut usize,
) -> Result<()> {
    if dim == dims.len() {
        let dst = require_usize(dst_elem, "slice destination element")?;
        if dst >= data.len() || *src_elem >= values.len() {
            return Err(Error::InvalidDefinition(
                "slice write exceeded planned value bounds".into(),
            ));
        }
        data[dst] = values[*src_elem].clone();
        *src_elem += 1;
        return Ok(());
    }

    match dims[dim] {
        ResolvedWriteSelectionDim::Index(index) => {
            let next = checked_add(
                dst_elem,
                checked_mul_u64(index, strides[dim], "slice index stride")?,
                "slice destination element",
            )?;
            scatter_slice_values_recursive(data, dims, strides, values, dim + 1, next, src_elem)
        }
        ResolvedWriteSelectionDim::Slice { start, step, count } => {
            for offset in 0..count {
                let coord = checked_add(
                    start,
                    checked_mul_u64(offset as u64, step, "slice coordinate step")?,
                    "slice coordinate",
                )?;
                let next = checked_add(
                    dst_elem,
                    checked_mul_u64(coord, strides[dim], "slice coordinate stride")?,
                    "slice destination element",
                )?;
                scatter_slice_values_recursive(
                    data,
                    dims,
                    strides,
                    values,
                    dim + 1,
                    next,
                    src_elem,
                )?;
            }
            Ok(())
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "recursive slice write scatter helper"
)]
fn scatter_slice_bytes_recursive(
    data: &mut [u8],
    elem_size: usize,
    dims: &[ResolvedWriteSelectionDim],
    strides: &[u64],
    encoded: &[u8],
    dim: usize,
    dst_elem: u64,
    src_elem: &mut usize,
) -> Result<()> {
    if dim == dims.len() {
        let dst_start = checked_mul_usize(
            require_usize(dst_elem, "slice destination element")?,
            elem_size,
            "slice destination byte offset",
        )?;
        let dst_end = dst_start.checked_add(elem_size).ok_or_else(|| {
            Error::InvalidDefinition("slice destination byte range exceeds usize".into())
        })?;
        let src_start = checked_mul_usize(*src_elem, elem_size, "slice source byte offset")?;
        let src_end = src_start.checked_add(elem_size).ok_or_else(|| {
            Error::InvalidDefinition("slice source byte range exceeds usize".into())
        })?;
        if dst_end > data.len() || src_end > encoded.len() {
            return Err(Error::InvalidDefinition(
                "slice write exceeded planned data bounds".into(),
            ));
        }
        data[dst_start..dst_end].copy_from_slice(&encoded[src_start..src_end]);
        *src_elem += 1;
        return Ok(());
    }

    match dims[dim] {
        ResolvedWriteSelectionDim::Index(index) => {
            let offset = checked_add(
                dst_elem,
                checked_mul_u64(index, strides[dim], "slice index stride")?,
                "slice destination element",
            )?;
            scatter_slice_bytes_recursive(
                data,
                elem_size,
                dims,
                strides,
                encoded,
                dim + 1,
                offset,
                src_elem,
            )
        }
        ResolvedWriteSelectionDim::Slice { start, step, count } => {
            for i in 0..count {
                let coord = checked_add(
                    start,
                    checked_mul_u64(i as u64, step, "slice coordinate step")?,
                    "slice coordinate",
                )?;
                let offset = checked_add(
                    dst_elem,
                    checked_mul_u64(coord, strides[dim], "slice coordinate stride")?,
                    "slice destination element",
                )?;
                scatter_slice_bytes_recursive(
                    data,
                    elem_size,
                    dims,
                    strides,
                    encoded,
                    dim + 1,
                    offset,
                    src_elem,
                )?;
            }
            Ok(())
        }
    }
}

pub(crate) fn row_major_strides(shape: &[u64], context: &str) -> Result<Vec<u64>> {
    netcdf_core::row_major_strides(shape)
        .map_err(|_| Error::InvalidDefinition(format!("{context} overflows u64")))
}

pub(crate) fn checked_shape_elements(shape: &[u64], context: &str) -> Result<u64> {
    shape
        .iter()
        .try_fold(1u64, |acc, &dim| checked_mul_u64(acc, dim, context))
}

#[cfg(feature = "netcdf4")]
fn validate_nc4_variable_data(
    variable: &VariableDef,
    dimension_sizes: &[u64],
    file_fill_mode: NcFillMode,
) -> Result<()> {
    let elements = if let Some(buffered_shape) = &variable.buffered_shape {
        if buffered_shape.len() != variable.dim_ids.len() {
            return Err(Error::InvalidDefinition(format!(
                "buffered shape rank {} does not match variable '{}' rank {}",
                buffered_shape.len(),
                variable.name,
                variable.dim_ids.len()
            )));
        }
        for (&dim_id, &buffered) in variable.dim_ids.iter().zip(buffered_shape) {
            if buffered > dimension_sizes[dim_id.0] {
                return Err(Error::InvalidDefinition(format!(
                    "variable '{}' buffered extent {buffered} exceeds dimension size {}",
                    variable.name, dimension_sizes[dim_id.0]
                )));
            }
        }
        buffered_shape.iter().try_fold(1u64, |acc, &size| {
            checked_mul_u64(acc, size, "NetCDF-4 buffered variable element count")
        })?
    } else {
        nc4_variable_elements(variable, dimension_sizes)?
    };
    validate_nc4_variable_storage(variable)?;
    validate_nc4_variable_fill_value(variable)?;
    if variable.virtual_layout.is_some() {
        return Ok(());
    }
    if variable.dtype == NcType::String {
        let expected = checked_usize(elements, "NetCDF-4 string variable element count")?;
        if expected == 0 && variable.string_values.is_none() {
            return Ok(());
        }
        let values = variable.string_values.as_ref().ok_or_else(|| {
            Error::InvalidDefinition(format!(
                "NC_STRING variable '{}' has no string data",
                variable.name
            ))
        })?;
        if values.len() != expected {
            return Err(Error::DataLengthMismatch {
                expected,
                actual: values.len(),
            });
        }
        return Ok(());
    }
    if let NcType::VLen { base } = &variable.dtype {
        validate_vlen_base_nc4_type(base)?;
        let expected = checked_usize(elements, "NetCDF-4 vlen variable element count")?;
        if let Some(rows) = &variable.vlen_nested_strings {
            if rows.len() != expected {
                return Err(Error::DataLengthMismatch {
                    expected,
                    actual: rows.len(),
                });
            }
            return Ok(());
        }
        if let Some(rows) = &variable.vlen_nested_sequences {
            if rows.len() != expected {
                return Err(Error::DataLengthMismatch {
                    expected,
                    actual: rows.len(),
                });
            }
            return Ok(());
        }
        if expected == 0 && variable.vlen_values.is_none() {
            return Ok(());
        }
        let values = variable.vlen_values.as_ref().ok_or_else(|| {
            Error::InvalidDefinition(format!(
                "NC_VLEN variable '{}' has no sequence data",
                variable.name
            ))
        })?;
        if values.len() != expected {
            return Err(Error::DataLengthMismatch {
                expected,
                actual: values.len(),
            });
        }
        let base_size = base.size()?;
        for value in values {
            if value.len() % base_size != 0 {
                return Err(Error::InvalidDefinition(format!(
                    "NC_VLEN variable '{}' sequence byte length {} is not a multiple of base element size {base_size}",
                    variable.name,
                    value.len()
                )));
            }
        }
        return Ok(());
    }

    let bytes = checked_mul_u64(
        elements,
        variable.dtype.size()? as u64,
        "NetCDF-4 variable byte size",
    )?;
    let expected = usize::try_from(bytes).map_err(|_| {
        Error::InvalidDefinition("NetCDF-4 variable byte size exceeds platform usize".into())
    })?;
    if variable.data.is_empty()
        && (variable.fill_value.is_some()
            || effective_nc4_fill_time(file_fill_mode, variable) == NcFillTime::Never)
    {
        return Ok(());
    }
    if variable.data.len() != expected {
        return Err(Error::DataLengthMismatch {
            expected,
            actual: variable.data.len(),
        });
    }
    Ok(())
}

#[cfg(feature = "netcdf4")]
fn validate_nc4_variable_fill_value(variable: &VariableDef) -> Result<()> {
    let Some(fill_value) = &variable.fill_value else {
        return Ok(());
    };
    if matches!(&variable.dtype, NcType::String) {
        return Ok(());
    }
    if let NcType::VLen { base } = &variable.dtype {
        let base_size = nc4_hdf5_element_size(base)?;
        if fill_value.hdf5_bytes.len() % base_size != 0 {
            return Err(Error::InvalidDefinition(format!(
                "variable '{}' vlen fill value byte length {} is not a multiple of base size {base_size}",
                variable.name,
                fill_value.hdf5_bytes.len()
            )));
        }
        return Ok(());
    }
    let expected = nc4_hdf5_element_size(&variable.dtype)?;
    if fill_value.hdf5_bytes.len() != expected {
        return Err(Error::InvalidDefinition(format!(
            "variable '{}' fill value byte length must match datatype element size: expected {expected}, got {}",
            variable.name,
            fill_value.hdf5_bytes.len()
        )));
    }
    Ok(())
}

#[cfg(feature = "netcdf4")]
fn nc4_variable_elements(variable: &VariableDef, dimension_sizes: &[u64]) -> Result<u64> {
    let elements = variable.dim_ids.iter().try_fold(1u64, |acc, id| {
        checked_mul_u64(
            acc,
            dimension_sizes[id.0],
            "NetCDF-4 variable element count",
        )
    })?;
    Ok(elements)
}

#[cfg(feature = "netcdf4")]
fn infer_nc4_dimension_sizes(builder: &NcFileBuilder) -> Result<Vec<u64>> {
    let mut sizes = builder
        .dimensions
        .iter()
        .map(|dimension| {
            if dimension.is_unlimited {
                (dimension.current_size > 0).then_some(dimension.current_size)
            } else {
                Some(dimension.size)
            }
        })
        .collect::<Vec<_>>();

    loop {
        let mut changed = false;
        for variable in &builder.variables {
            changed |= infer_nc4_dimension_size_from_variable(builder, variable, &mut sizes)?;
        }
        if !changed {
            break;
        }
    }

    for variable in &builder.variables {
        let unresolved = variable
            .dim_ids
            .iter()
            .copied()
            .filter(|id| sizes[id.0].is_none())
            .collect::<Vec<_>>();
        if !unresolved.is_empty() && variable_has_data(variable) {
            let names = unresolved
                .iter()
                .map(|id| builder.dimensions[id.0].name.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            return Err(Error::InvalidDefinition(format!(
                "cannot infer current size for NetCDF-4 unlimited dimension(s) {names} from variable '{}'",
                variable.name
            )));
        }
    }

    Ok(sizes.into_iter().map(|size| size.unwrap_or(0)).collect())
}

#[cfg(feature = "netcdf4")]
fn infer_nc4_dimension_size_from_variable(
    builder: &NcFileBuilder,
    variable: &VariableDef,
    sizes: &mut [Option<u64>],
) -> Result<bool> {
    if variable.virtual_layout.is_some() {
        return Ok(false);
    }
    let (elements, elem_size, actual_bytes) = variable_payload_element_count(variable)?;
    let mut known_product = 1u64;
    let mut unknown = Vec::new();
    for dim_id in &variable.dim_ids {
        match sizes[dim_id.0] {
            Some(size) => {
                known_product =
                    checked_mul_u64(known_product, size, "NetCDF-4 known dimension product")?;
            }
            None if !unknown.contains(dim_id) => unknown.push(*dim_id),
            None => {
                return Err(Error::UnsupportedFeature(format!(
                    "NetCDF-4 variable '{}' repeats unlimited dimension '{}'",
                    variable.name, builder.dimensions[dim_id.0].name
                )));
            }
        }
    }

    if unknown.len() != 1 || known_product == 0 {
        return Ok(false);
    }
    if elements % known_product != 0 {
        return Err(Error::DataLengthMismatch {
            expected: usize::try_from((elements / known_product + 1) * known_product * elem_size)
                .unwrap_or(usize::MAX),
            actual: actual_bytes,
        });
    }
    let inferred = elements / known_product;
    sizes[unknown[0].0] = Some(inferred);
    Ok(true)
}

#[cfg(feature = "netcdf4")]
fn variable_has_data(variable: &VariableDef) -> bool {
    match &variable.dtype {
        NcType::String => variable
            .string_values
            .as_ref()
            .is_some_and(|values| !values.is_empty()),
        NcType::VLen { .. } => vlen_buffer_len(variable) > 0,
        _ => !variable.data.is_empty(),
    }
}

#[cfg(feature = "netcdf4")]
fn variable_payload_element_count(variable: &VariableDef) -> Result<(u64, u64, usize)> {
    if variable.dtype == NcType::String {
        let values = variable.string_values.as_ref().map_or(0usize, Vec::len);
        return Ok((
            u64::try_from(values).map_err(|_| {
                Error::InvalidDefinition(
                    "NC_STRING variable element count exceeds u64 capacity".into(),
                )
            })?,
            1,
            values,
        ));
    }
    if matches!(&variable.dtype, NcType::VLen { .. }) {
        let values = vlen_buffer_len(variable);
        return Ok((
            u64::try_from(values).map_err(|_| {
                Error::InvalidDefinition(
                    "NC_VLEN variable element count exceeds u64 capacity".into(),
                )
            })?,
            1,
            values,
        ));
    }

    let elem_size = variable.dtype.size()? as u64;
    let data_len = variable.data.len() as u64;
    if data_len % elem_size != 0 {
        return Err(Error::DataLengthMismatch {
            expected: usize::try_from((data_len / elem_size + 1) * elem_size).unwrap_or(usize::MAX),
            actual: variable.data.len(),
        });
    }
    Ok((data_len / elem_size, elem_size, variable.data.len()))
}

fn variable_shape_elements(
    builder: &NcFileBuilder,
    variable: &VariableDef,
    skip_dims: usize,
) -> Result<u64> {
    variable
        .dim_ids
        .iter()
        .skip(skip_dims)
        .try_fold(1u64, |acc, id| {
            let dim = &builder.dimensions[id.0];
            acc.checked_mul(dim.size).ok_or_else(|| {
                Error::InvalidDefinition(format!(
                    "variable '{}' element count overflows u64",
                    variable.name
                ))
            })
        })
}

fn variable_is_record(builder: &NcFileBuilder, variable: &VariableDef) -> Result<bool> {
    Ok(variable
        .dim_ids
        .first()
        .is_some_and(|id| builder.dimensions[id.0].is_unlimited))
}

fn infer_num_records(builder: &NcFileBuilder) -> Result<u64> {
    let mut fixed_records: Option<u64> = None;
    let mut max_buffered_records: u64 = 0;
    for variable in &builder.variables {
        if !variable_is_record(builder, variable)? {
            continue;
        }
        let current = infer_num_records_for_var(builder, variable)?;
        if variable.buffered_shape.is_some() {
            max_buffered_records = max_buffered_records.max(current);
        } else {
            match fixed_records {
                Some(existing) if existing != current => {
                    return Err(Error::InvalidDefinition(
                        "all record variables must contain the same record count".into(),
                    ));
                }
                Some(_) => {}
                None => fixed_records = Some(current),
            }
        }
    }
    if let Some(fixed) = fixed_records {
        if max_buffered_records > fixed {
            return Err(Error::InvalidDefinition(
                "all record variables must contain the same record count".into(),
            ));
        }
        return Ok(fixed);
    }
    Ok(max_buffered_records)
}

fn infer_num_records_for_var(builder: &NcFileBuilder, variable: &VariableDef) -> Result<u64> {
    let record_elems = variable_shape_elements(builder, variable, 1)?;
    let elem_size = variable.dtype.size()? as u64;
    let record_bytes = record_elems
        .checked_mul(elem_size)
        .ok_or_else(|| Error::InvalidDefinition("record byte size overflow".into()))?;
    if record_bytes == 0 {
        return Ok(0);
    }
    let data_len = variable.data.len() as u64;
    if data_len % record_bytes != 0 {
        return Err(Error::DataLengthMismatch {
            expected: usize::try_from((data_len / record_bytes + 1) * record_bytes)
                .unwrap_or(usize::MAX),
            actual: variable.data.len(),
        });
    }
    Ok(data_len / record_bytes)
}

fn validate_classic_attr_value(value: &NcAttrValue) -> Result<()> {
    match value {
        NcAttrValue::Strings(_) => Err(Error::RequiresNetcdf4 {
            reason: "NC_STRING attributes require NetCDF-4".into(),
        }),
        NcAttrValue::UserDefined { .. } => Err(Error::RequiresNetcdf4 {
            reason: "user-defined attributes require NetCDF-4".into(),
        }),
        _ => Ok(()),
    }
}

fn validate_classic_type(dtype: &NcType) -> Result<()> {
    if dtype.classic_type_code().is_none() {
        return Err(Error::RequiresNetcdf4 {
            reason: format!("the {dtype:?} datatype is not representable in classic NetCDF"),
        });
    }
    Ok(())
}

fn validate_chunk_shape_for_variable(variable: &VariableDef, chunk_shape: &[u64]) -> Result<()> {
    if variable.dim_ids.is_empty() {
        return Err(Error::InvalidDefinition(format!(
            "chunked NetCDF-4 scalar variables are not supported: '{}'",
            variable.name
        )));
    }
    if chunk_shape.len() != variable.dim_ids.len() {
        return Err(Error::InvalidDefinition(format!(
            "variable '{}' chunk rank must match variable rank: expected {}, got {}",
            variable.name,
            variable.dim_ids.len(),
            chunk_shape.len()
        )));
    }
    if chunk_shape.contains(&0) {
        return Err(Error::InvalidDefinition(format!(
            "variable '{}' chunk dimensions must be non-zero",
            variable.name
        )));
    }
    Ok(())
}

fn reject_scalar_filtered_variable(variable: &VariableDef) -> Result<()> {
    if variable.dim_ids.is_empty() {
        return Err(Error::InvalidDefinition(format!(
            "filtered NetCDF-4 scalar variables are not supported: '{}'",
            variable.name
        )));
    }
    Ok(())
}

#[cfg(feature = "netcdf4")]
fn validate_nc4_variable_storage(variable: &VariableDef) -> Result<()> {
    if let Some(chunk_shape) = &variable.storage.chunk_shape {
        validate_chunk_shape_for_variable(variable, chunk_shape)?;
    }
    if variable.storage.has_filters() {
        reject_scalar_filtered_variable(variable)?;
    }
    Ok(())
}

#[cfg(feature = "netcdf4")]
fn validate_nc4_var_paths(builder: &NcFileBuilder, var_h5_paths: &[String]) -> Result<()> {
    let mut h5_paths = std::collections::BTreeMap::<String, &str>::new();
    for (dim_id, dimension) in builder.dimensions.iter().enumerate() {
        if builder
            .coordinate_variable_for_dimension(DimensionId(dim_id))
            .is_none()
        {
            h5_paths.insert(dimension.name.clone(), "dimension scale");
        }
    }
    for (variable, h5_path) in builder.variables.iter().zip(var_h5_paths) {
        if let Some(existing) = h5_paths.insert(h5_path.clone(), "variable") {
            return Err(Error::InvalidDefinition(format!(
                "HDF5 dataset path '{h5_path}' for variable '{}' collides with an existing {existing}",
                variable.name
            )));
        }
    }
    Ok(())
}

#[cfg(feature = "netcdf4")]
fn plan_nc4_var_h5_paths(builder: &NcFileBuilder) -> Result<Vec<String>> {
    builder
        .variables
        .iter()
        .map(|v| builder.nc4_hdf5_dataset_path(v))
        .collect()
}

#[cfg(feature = "netcdf4")]
pub(crate) fn build_canonical_nc4_filters(
    shuffle: bool,
    deflate_level: Option<u8>,
    fletcher32: bool,
    extra_filters: &[H5FilterDescription],
) -> Vec<H5FilterDescription> {
    let mut filters = Vec::new();
    let mut has_fletcher32 = fletcher32;
    if shuffle {
        filters.push(H5FilterDescription {
            id: H5_FILTER_SHUFFLE,
            name: None,
            client_data: Vec::new(),
        });
    }
    if let Some(level) = deflate_level {
        filters.push(H5FilterDescription {
            id: H5_FILTER_DEFLATE,
            name: None,
            client_data: vec![u32::from(level)],
        });
    }
    for filter in extra_filters {
        if filter.id == H5_FILTER_FLETCHER32 {
            has_fletcher32 = true;
            continue;
        }
        filters.push(filter.clone());
    }
    if has_fletcher32 {
        filters.push(H5FilterDescription {
            id: H5_FILTER_FLETCHER32,
            name: None,
            client_data: Vec::new(),
        });
    }
    filters
}

#[cfg(feature = "netcdf4")]
fn nc4_variable_filters(variable: &VariableDef) -> Vec<H5FilterDescription> {
    build_canonical_nc4_filters(
        variable.storage.shuffle,
        variable.storage.deflate_level,
        variable.storage.fletcher32,
        &variable.storage.extra_filters,
    )
}

fn encode_typed_nc_value(
    dtype: &NcType,
    value: &netcdf_core::NcValue,
    out: &mut [u8],
) -> Result<()> {
    use netcdf_core::NcValue;
    match (dtype, value) {
        (NcType::Byte, NcValue::Byte(v)) => out[0] = *v as u8,
        (NcType::UByte, NcValue::UByte(v)) | (NcType::Char, NcValue::Char(v)) => out[0] = *v,
        (NcType::Short, NcValue::Short(v)) => out[..2].copy_from_slice(&v.to_le_bytes()),
        (NcType::UShort, NcValue::UShort(v)) => out[..2].copy_from_slice(&v.to_le_bytes()),
        (NcType::Int, NcValue::Int(v)) => out[..4].copy_from_slice(&v.to_le_bytes()),
        (NcType::UInt, NcValue::UInt(v)) => out[..4].copy_from_slice(&v.to_le_bytes()),
        (NcType::Int64, NcValue::Int64(v)) => out[..8].copy_from_slice(&v.to_le_bytes()),
        (NcType::UInt64, NcValue::UInt64(v)) => out[..8].copy_from_slice(&v.to_le_bytes()),
        (NcType::Float, NcValue::Float(v)) => out[..4].copy_from_slice(&v.to_le_bytes()),
        (NcType::Double, NcValue::Double(v)) => out[..8].copy_from_slice(&v.to_le_bytes()),
        (NcType::Opaque { size, .. }, NcValue::Opaque(bytes)) => {
            if bytes.len() != *size as usize {
                return Err(Error::DataLengthMismatch {
                    expected: *size as usize,
                    actual: bytes.len(),
                });
            }
            out[..bytes.len()].copy_from_slice(bytes);
        }
        (NcType::Enum { base, .. }, NcValue::Enum(ev)) => {
            let encoded = nc_enum_value_to_le_bytes(base, ev.value)?;
            out[..encoded.len()].copy_from_slice(&encoded);
        }
        (NcType::Array { base, dims }, NcValue::Array(arr)) => {
            if arr.dims != *dims {
                return Err(Error::InvalidDefinition(format!(
                    "compound array dims mismatch: expected {dims:?}, got {:?}",
                    arr.dims
                )));
            }
            let expected_elems = dims
                .iter()
                .try_fold(1usize, |acc, &d| {
                    let d_usize = usize::try_from(d).ok()?;
                    acc.checked_mul(d_usize)
                })
                .ok_or_else(|| {
                    Error::InvalidDefinition("compound array element count overflow".into())
                })?;
            if arr.values.len() != expected_elems {
                return Err(Error::DataLengthMismatch {
                    expected: expected_elems,
                    actual: arr.values.len(),
                });
            }
            let elem_size = base.size()?;
            for (i, item) in arr.values.iter().enumerate() {
                let start = i.checked_mul(elem_size).ok_or_else(|| {
                    Error::InvalidDefinition("compound array offset overflow".into())
                })?;
                let end = start.checked_add(elem_size).ok_or_else(|| {
                    Error::InvalidDefinition("compound array end overflow".into())
                })?;
                let out_len = out.len();
                let dst = out.get_mut(start..end).ok_or(Error::DataLengthMismatch {
                    expected: end,
                    actual: out_len,
                })?;
                encode_typed_nc_value(base, item, dst)?;
            }
        }
        (NcType::Compound { size, fields }, NcValue::Compound(vals)) => {
            if vals.len() != fields.len() {
                return Err(Error::InvalidDefinition(format!(
                    "compound field count mismatch: expected {}, got {}",
                    fields.len(),
                    vals.len()
                )));
            }
            let rec_size = *size as usize;
            for f in fields {
                let Some(v) = vals.iter().find(|entry| entry.name == f.name) else {
                    return Err(Error::InvalidDefinition(format!(
                        "missing compound field '{}'",
                        f.name
                    )));
                };
                let start = usize::try_from(f.offset).map_err(|_| {
                    Error::InvalidDefinition("compound field offset overflow".into())
                })?;
                let len = f.dtype.size()?;
                let end = start.checked_add(len).ok_or_else(|| {
                    Error::InvalidDefinition("compound field end overflow".into())
                })?;
                if end > rec_size || end > out.len() {
                    return Err(Error::InvalidDefinition(format!(
                        "compound field '{}' exceeds record size {rec_size}",
                        f.name
                    )));
                }
                encode_typed_nc_value(&f.dtype, &v.value, &mut out[start..end])?;
            }
        }
        (expected, actual) => {
            return Err(Error::TypeMismatch {
                expected: format!("{expected:?}"),
                actual: format!("{actual:?}"),
            });
        }
    }
    Ok(())
}

fn validate_supported_user_defined_type(dtype: &NcType) -> Result<()> {
    if let NcType::VLen { base } = dtype {
        return validate_vlen_base_nc4_type(base);
    }
    if !matches!(
        dtype,
        NcType::Enum { .. }
            | NcType::Compound { .. }
            | NcType::Opaque { .. }
            | NcType::Array { .. }
    ) {
        return Err(Error::InvalidDefinition(format!(
            "user-defined variables require enum, compound, opaque, fixed-size array, or vlen type, got {dtype:?}"
        )));
    }
    validate_fixed_width_nc4_type(dtype)
}

fn validate_fixed_width_user_defined_type(dtype: &NcType) -> Result<()> {
    if !matches!(
        dtype,
        NcType::Enum { .. }
            | NcType::Compound { .. }
            | NcType::Opaque { .. }
            | NcType::Array { .. }
    ) {
        return Err(Error::InvalidDefinition(format!(
            "raw user-defined variable bytes require enum, compound, opaque, or fixed-size array type, got {dtype:?}"
        )));
    }
    validate_fixed_width_nc4_type(dtype)
}

fn validate_fixed_width_nc4_type(dtype: &NcType) -> Result<()> {
    match dtype {
        NcType::Byte
        | NcType::Char
        | NcType::Short
        | NcType::Int
        | NcType::Float
        | NcType::Double
        | NcType::UByte
        | NcType::UShort
        | NcType::UInt
        | NcType::Int64
        | NcType::UInt64
        | NcType::Opaque { .. } => Ok(()),
        NcType::Enum { base, .. } => match base.as_ref() {
            NcType::Byte
            | NcType::UByte
            | NcType::Short
            | NcType::UShort
            | NcType::Int
            | NcType::UInt
            | NcType::Int64
            | NcType::UInt64 => Ok(()),
            other => Err(Error::InvalidDefinition(format!(
                "enum base type must be fixed-width integer, got {other:?}"
            ))),
        },
        NcType::Compound { fields, .. } => {
            for field in fields {
                validate_fixed_width_nc4_type(&field.dtype)?;
            }
            Ok(())
        }
        NcType::Array { base, .. } => validate_fixed_width_nc4_type(base),
        NcType::String | NcType::VLen { .. } => Err(Error::UnsupportedFeature(format!(
            "{dtype:?} user-defined variable payloads require heap-backed sequence writing"
        ))),
    }
}

fn validate_vlen_base_nc4_type(dtype: &NcType) -> Result<()> {
    if dtype.size()? == 0 {
        return Err(Error::InvalidDefinition(
            "vlen base type must have non-zero byte size".into(),
        ));
    }
    match dtype {
        NcType::Byte
        | NcType::Char
        | NcType::Short
        | NcType::Int
        | NcType::Float
        | NcType::Double
        | NcType::UByte
        | NcType::UShort
        | NcType::UInt
        | NcType::Int64
        | NcType::UInt64
        | NcType::Opaque { .. } => Ok(()),
        NcType::Enum { .. } => validate_fixed_width_nc4_type(dtype),
        NcType::Compound { fields, .. } => {
            for field in fields {
                validate_vlen_base_nc4_type(&field.dtype)?;
            }
            Ok(())
        }
        NcType::Array { base, .. } => validate_vlen_base_nc4_type(base),
        NcType::String => Ok(()),
        NcType::VLen { base } => validate_vlen_base_nc4_type(base),
    }
}

#[cfg(feature = "netcdf4")]
fn validate_nc4_classic_attr_value(value: &NcAttrValue) -> Result<()> {
    validate_classic_attr_value(value)?;
    if attr_requires_cdf5(value) {
        return Err(Error::UnsupportedFeature(
            "CDF-5 extended attribute types require full NetCDF-4".into(),
        ));
    }
    Ok(())
}

#[cfg(feature = "netcdf4")]
pub(crate) fn validate_nc4_classic_strict_model(builder: &NcFileBuilder) -> Result<()> {
    validate_nc4_classic_model(builder)?;
    for variable in &builder.variables {
        crate::archival::validate_nc4_classic_strict_type(&variable.dtype)?;
        for attr in &variable.attributes {
            validate_nc4_classic_attr_value(&attr.value)?;
        }
    }
    for attr in &builder.attributes {
        validate_nc4_classic_attr_value(&attr.value)?;
    }
    Ok(())
}

#[cfg(feature = "netcdf4")]
fn validate_nc4_classic_model(builder: &NcFileBuilder) -> Result<()> {
    validate_root_only_names(builder)?;
    let unlimited_count = builder
        .dimensions
        .iter()
        .filter(|dimension| dimension.is_unlimited)
        .count();
    if unlimited_count > 1 {
        return Err(Error::InvalidDefinition(
            "classic NetCDF supports at most one unlimited dimension".into(),
        ));
    }
    for variable in &builder.variables {
        if variable
            .dim_ids
            .iter()
            .skip(1)
            .any(|id| builder.dimensions[id.0].is_unlimited)
        {
            return Err(Error::InvalidDefinition(format!(
                "record dimension must be first for variable '{}'",
                variable.name
            )));
        }
    }
    Ok(())
}

#[cfg(feature = "netcdf4")]
pub(crate) fn format_hidden_scale_name(size: u64) -> String {
    format!("This is a netCDF dimension but not a netCDF variable.{size:>10}")
}

#[cfg(feature = "netcdf4")]
pub(crate) fn parent_group_path(path: &str) -> Option<&str> {
    path.rsplit_once('/').map(|(parent, _)| parent)
}

#[cfg(feature = "netcdf4")]
pub(crate) fn insert_reserved_path_ancestors(
    reserved: &mut std::collections::BTreeSet<String>,
    path: &str,
) {
    reserved.insert(path.to_string());
    let mut parent = parent_group_path(path);
    while let Some(p) = parent {
        reserved.insert(p.to_string());
        parent = parent_group_path(p);
    }
}

#[cfg(feature = "netcdf4")]
pub(crate) fn nc4_coordinates_attribute(dim_ids: &[DimensionId]) -> Result<H5AttributeBuilder> {
    let coordinates = dim_ids
        .iter()
        .map(|id| i32::try_from(id.0))
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|_| {
            Error::InvalidDefinition("NetCDF-4 dimension id exceeds i32 capacity".into())
        })?;
    H5AttributeBuilder::vector("_Netcdf4Coordinates", &coordinates)
        .map_err(hdf5_error_to_unsupported)
}

#[cfg(feature = "netcdf4")]
pub(crate) fn quantize_float_type(dtype: &NcType) -> Result<QuantizeFloatType> {
    match dtype {
        NcType::Float => Ok(QuantizeFloatType::F32),
        NcType::Double => Ok(QuantizeFloatType::F64),
        other => Err(Error::InvalidDefinition(format!(
            "quantization requires float or double variable, got {other:?}"
        ))),
    }
}

#[cfg(feature = "netcdf4")]
pub(crate) fn collect_exempt_bits_f32(variable: &VariableDef) -> Vec<u32> {
    let mut out = Vec::new();
    if let Some(fv) = &variable.fill_value {
        if fv.hdf5_bytes.len() == 4 {
            out.push(u32::from_le_bytes([
                fv.hdf5_bytes[0],
                fv.hdf5_bytes[1],
                fv.hdf5_bytes[2],
                fv.hdf5_bytes[3],
            ]));
        }
    } else {
        out.push(NC_FILL_FLOAT.to_bits());
    }
    for attr in &variable.attributes {
        if attr.name == FILL_VALUE_ATTR_NAME || attr.name == "missing_value" {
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

#[cfg(feature = "netcdf4")]
pub(crate) fn collect_exempt_bits_f64(variable: &VariableDef) -> Vec<u64> {
    let mut out = Vec::new();
    if let Some(fv) = &variable.fill_value {
        if fv.hdf5_bytes.len() == 8 {
            out.push(u64::from_le_bytes([
                fv.hdf5_bytes[0],
                fv.hdf5_bytes[1],
                fv.hdf5_bytes[2],
                fv.hdf5_bytes[3],
                fv.hdf5_bytes[4],
                fv.hdf5_bytes[5],
                fv.hdf5_bytes[6],
                fv.hdf5_bytes[7],
            ]));
        }
    } else {
        out.push(NC_FILL_DOUBLE.to_bits());
    }
    for attr in &variable.attributes {
        if attr.name == FILL_VALUE_ATTR_NAME || attr.name == "missing_value" {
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

#[cfg(feature = "netcdf4")]
pub(crate) fn apply_nc4_quantize_in_place(
    variable: &VariableDef,
    config: &QuantizeConfig,
    le_bytes: &mut [u8],
    element_offset: u64,
) -> Result<()> {
    match variable.dtype {
        NcType::Float => {
            let exempt = collect_exempt_bits_f32(variable);
            quantize_f32_le_in_place(le_bytes, config, element_offset, &exempt)
                .map_err(hdf5_error_to_unsupported)
        }
        NcType::Double => {
            let exempt = collect_exempt_bits_f64(variable);
            quantize_f64_le_in_place(le_bytes, config, element_offset, &exempt)
                .map_err(hdf5_error_to_unsupported)
        }
        ref other => Err(Error::InvalidDefinition(format!(
            "quantization requires float or double variable, got {other:?}"
        ))),
    }
}

/// Apply IEEE-754 quantization in-place across a row-major little-endian hyperslab,
/// preserving element parity offsets across full-dataset coordinates for BitGroom.
#[cfg(feature = "netcdf4")]
#[expect(
    clippy::too_many_arguments,
    reason = "row-major BitGroom parity offset depends on slab origin, shape, and full dataset extents"
)]
pub fn quantize_slab_le_in_place(
    dtype: &NcType,
    config: &QuantizeConfig,
    exempt_f32: &[u32],
    exempt_f64: &[u64],
    le_bytes: &mut [u8],
    full_shape: &[u64],
    origin: &[u64],
    slab_shape: &[u64],
) -> Result<()> {
    let apply = |slice: &mut [u8], element_offset: u64| -> Result<()> {
        match dtype {
            NcType::Float => quantize_f32_le_in_place(slice, config, element_offset, exempt_f32)
                .map_err(hdf5_error_to_unsupported),
            NcType::Double => quantize_f64_le_in_place(slice, config, element_offset, exempt_f64)
                .map_err(hdf5_error_to_unsupported),
            other => Err(Error::InvalidDefinition(format!(
                "quantization requires float or double variable, got {other:?}"
            ))),
        }
    };
    let rank = slab_shape.len();
    if rank <= 1 || config.mode != hdf5_writer::QuantizeMode::BitGroom {
        return apply(le_bytes, origin.first().copied().unwrap_or(0));
    }
    let elem_u64 = u64::try_from(dtype.size()?)
        .map_err(|_| Error::InvalidDefinition("element size overflow".into()))?;
    let dst_strides = row_major_strides(full_shape, "quantize full stride")?;
    let row_elems = slab_shape[rank - 1];
    let row_bytes = require_usize(
        checked_mul_u64(row_elems, elem_u64, "quantize row bytes")?,
        "quantize row bytes",
    )?;
    let outer = require_usize(
        checked_shape_elements(&slab_shape[..rank - 1], "quantize outer rows")?,
        "quantize outer rows",
    )?;
    let mut coords = vec![0u64; rank - 1];
    for row_idx in 0..outer {
        let mut elem_off = origin[rank - 1];
        for d in 0..rank - 1 {
            elem_off = checked_add(
                elem_off,
                checked_mul_u64(
                    checked_add(origin[d], coords[d], "quantize coord")?,
                    dst_strides[d],
                    "quantize stride offset",
                )?,
                "quantize element offset",
            )?;
        }
        let start = row_idx
            .checked_mul(row_bytes)
            .ok_or_else(|| Error::InvalidDefinition("quantize row byte offset overflow".into()))?;
        let end = start
            .checked_add(row_bytes)
            .ok_or_else(|| Error::InvalidDefinition("quantize row byte end overflow".into()))?;
        let row_slice = le_bytes.get_mut(start..end).ok_or_else(|| {
            Error::InvalidDefinition("quantize row slice exceeds input buffer".into())
        })?;
        apply(row_slice, elem_off)?;
        if row_idx + 1 < outer {
            netcdf_core::advance_row_major_coords(&mut coords, &slab_shape[..rank - 1]);
        }
    }
    Ok(())
}

#[cfg(feature = "netcdf4")]
pub(crate) fn quantize_metadata_attrs(
    variable: &VariableDef,
    config: &QuantizeConfig,
) -> Result<Vec<H5AttributeBuilder>> {
    let mut attrs = Vec::new();
    let nc_attr = config.mode.netcdf_attr_name();
    if !variable.attributes.iter().any(|a| a.name == nc_attr) {
        attrs.push(
            H5AttributeBuilder::scalar(nc_attr, i32::from(config.precision))
                .map_err(hdf5_error_to_unsupported)?,
        );
    }
    Ok(attrs)
}

#[cfg(feature = "netcdf4")]
pub(crate) struct CfQuantContainerSpec {
    pub(crate) path: String,
    pub(crate) algorithm: String,
    pub(crate) implementation: String,
}

#[cfg(feature = "netcdf4")]
pub(crate) type CfQuantContainerKey = (String, String, String, Option<String>);

#[cfg(feature = "netcdf4")]
pub(crate) type CfQuantContainerMap = std::collections::BTreeMap<CfQuantContainerKey, String>;

#[cfg(feature = "netcdf4")]
pub(crate) fn plan_cf_quant_container(
    variable: &VariableDef,
    config: &QuantizeConfig,
    reserved_paths: &mut std::collections::BTreeSet<String>,
    containers: &mut CfQuantContainerMap,
) -> Result<(Option<CfQuantContainerSpec>, Vec<H5AttributeBuilder>)> {
    if !config.write_cf_metadata {
        return Ok((None, Vec::new()));
    }
    if let Some(name) = &config.cf_container_name {
        hdf5_writer::quantize::validate_cf_container_leaf_name(name)
            .map_err(hdf5_error_to_unsupported)?;
    }
    let parent = parent_group_path(&variable.name).unwrap_or("").to_string();
    let algo = config.mode.cf_algorithm_name().to_string();
    let impl_str = config
        .cf_implementation
        .clone()
        .unwrap_or_else(|| format!("netcdf-rust {}", env!("CARGO_PKG_VERSION")));
    let key = (
        parent.clone(),
        algo.clone(),
        impl_str.clone(),
        config.cf_container_name.clone(),
    );
    let (container_path, created) = if let Some(existing) = containers.get(&key) {
        (existing.clone(), None)
    } else {
        let base_leaf = config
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
            let full = if parent.is_empty() {
                leaf
            } else {
                format!("{parent}/{leaf}")
            };
            if reserved_paths.insert(full.clone()) {
                break full;
            }
            suffix += 1;
        };
        containers.insert(key, chosen.clone());
        (
            chosen.clone(),
            Some(CfQuantContainerSpec {
                path: chosen,
                algorithm: algo,
                implementation: impl_str,
            }),
        )
    };
    let mut attrs = Vec::new();
    let leaf_ref = path_leaf_name(&container_path);
    if !variable.attributes.iter().any(|a| a.name == "quantization") {
        attrs.push(H5AttributeBuilder::fixed_string("quantization", leaf_ref));
    }
    let p_attr = config.mode.cf_precision_attr_name();
    if !variable.attributes.iter().any(|a| a.name == p_attr) {
        attrs.push(
            H5AttributeBuilder::scalar(p_attr, i32::from(config.precision))
                .map_err(hdf5_error_to_unsupported)?,
        );
    }
    Ok((created, attrs))
}

#[cfg(feature = "netcdf4")]
fn append_quantize_attrs(
    mut dataset: H5DatasetBuilder,
    builder: &mut Hdf5Builder,
    variable: &VariableDef,
    config: &QuantizeConfig,
    reserved_paths: &mut std::collections::BTreeSet<String>,
    containers: &mut CfQuantContainerMap,
) -> Result<H5DatasetBuilder> {
    for attr in quantize_metadata_attrs(variable, config)? {
        dataset = dataset.attribute(attr);
    }
    let (container_opt, cf_attrs) =
        plan_cf_quant_container(variable, config, reserved_paths, containers)?;
    if let Some(spec) = container_opt {
        let container_ds = H5DatasetBuilder::new(
            &spec.path,
            H5Datatype::FixedPoint {
                size: 1,
                signed: true,
                byte_order: H5ByteOrder::LittleEndian,
            },
            Vec::new(),
        )
        .raw_data(vec![0u8])
        .attribute(empty_dimension_list_attribute())
        .attribute(H5AttributeBuilder::fixed_string(
            "algorithm",
            &spec.algorithm,
        ))
        .attribute(H5AttributeBuilder::fixed_string(
            "implementation",
            &spec.implementation,
        ));
        *builder = std::mem::take(builder).dataset(container_ds);
    }
    for attr in cf_attrs {
        dataset = dataset.attribute(attr);
    }
    Ok(dataset)
}

fn attr_requires_cdf5(value: &NcAttrValue) -> bool {
    matches!(
        value,
        NcAttrValue::UBytes(_)
            | NcAttrValue::UShorts(_)
            | NcAttrValue::UInts(_)
            | NcAttrValue::Int64s(_)
            | NcAttrValue::UInt64s(_)
    )
}

pub(crate) fn validate_name(name: &str, kind: &str) -> Result<()> {
    if name.is_empty() {
        return Err(Error::InvalidDefinition(format!(
            "{kind} name must not be empty"
        )));
    }
    if name.ends_with(' ') || name.contains('/') || name.bytes().any(|b| b <= 0x1f || b == 0x7f) {
        return Err(Error::InvalidDefinition(format!(
            "{kind} name '{name}' contains invalid characters"
        )));
    }
    Ok(())
}

pub(crate) fn validate_path_name(path: String, kind: &str) -> Result<String> {
    let trimmed = path.trim_matches('/').to_string();
    if trimmed.is_empty() {
        return Err(Error::InvalidDefinition(format!(
            "{kind} path must not be empty"
        )));
    }
    for component in trimmed.split('/') {
        validate_name(component, kind)?;
    }
    Ok(trimmed)
}

#[cfg(feature = "netcdf4")]
pub(crate) fn path_leaf_name(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

fn validate_root_only_names(builder: &NcFileBuilder) -> Result<()> {
    for dimension in &builder.dimensions {
        if dimension.name.contains('/') {
            return Err(Error::RequiresNetcdf4 {
                reason: format!("grouped dimension '{}' needs NetCDF-4", dimension.name),
            });
        }
    }
    for variable in &builder.variables {
        if variable.name.contains('/') {
            return Err(Error::RequiresNetcdf4 {
                reason: format!("grouped variable '{}' needs NetCDF-4", variable.name),
            });
        }
    }
    if let Some(group) = builder.groups.first() {
        return Err(Error::RequiresNetcdf4 {
            reason: format!("group '{group}' needs NetCDF-4"),
        });
    }
    if let Some(group_attr) = builder.group_attributes.first() {
        return Err(Error::RequiresNetcdf4 {
            reason: format!(
                "group attribute on '{}' needs NetCDF-4",
                group_attr.group_path
            ),
        });
    }
    Ok(())
}

fn ensure_unique_attr(attrs: &[NcAttribute], name: &str) -> Result<()> {
    if attrs.iter().any(|a| a.name == name) {
        return Err(Error::InvalidDefinition(format!(
            "duplicate attribute '{name}'"
        )));
    }
    Ok(())
}

fn set_variable_fill_value_metadata(
    variable: &mut VariableDef,
    value: NcAttrValue,
    classic_bytes: Vec<u8>,
    hdf5_bytes: Vec<u8>,
) -> Result<()> {
    if let Some(attribute) = variable
        .attributes
        .iter_mut()
        .find(|attribute| attribute.name == FILL_VALUE_ATTR_NAME)
    {
        if variable.fill_value.is_none() {
            return Err(Error::InvalidDefinition(format!(
                "variable '{}' already has a manual _FillValue attribute",
                variable.name
            )));
        }
        attribute.value = value;
    } else {
        variable.attributes.push(NcAttribute {
            name: FILL_VALUE_ATTR_NAME.to_string(),
            value,
        });
    }

    variable.fill_value = Some(VariableFillValue {
        classic_bytes,
        hdf5_bytes,
    });
    Ok(())
}

pub(crate) fn write_raw_name(out: &mut Vec<u8>, format: NcFormat, raw_name: &[u8]) -> Result<()> {
    write_count(out, format, raw_name.len() as u64)?;
    out.extend_from_slice(raw_name);
    pad_vec_to_4(out);
    Ok(())
}

pub(crate) fn write_name(out: &mut Vec<u8>, format: NcFormat, name: &str) -> Result<()> {
    write_raw_name(out, format, name.as_bytes())
}

pub(crate) fn write_count(out: &mut Vec<u8>, format: NcFormat, value: u64) -> Result<()> {
    match format {
        NcFormat::Cdf5 => write_u64(out, value),
        NcFormat::Classic | NcFormat::Offset64 => write_u32(out, require_u32(value, "count")?),
        _ => unreachable!("classic count only"),
    }
    Ok(())
}

pub(crate) fn write_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_be_bytes());
}

pub(crate) fn write_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_be_bytes());
}

pub(crate) fn pad_vec_to_4(out: &mut Vec<u8>) {
    let pad = netcdf_core::padding_to_4(out.len());
    out.resize(out.len() + pad, 0);
}

/// Write `len` zero bytes to `writer`.
pub(crate) fn write_zero_padding(writer: &mut impl Write, mut len: u64) -> Result<()> {
    static ZEROS: [u8; 64 * 1024] = [0u8; 64 * 1024];
    while len > 0 {
        let step = usize::try_from(len.min(ZEROS.len() as u64))
            .map_err(|_| Error::InvalidDefinition("zero padding step overflow".into()))?;
        writer.write_all(&ZEROS[..step])?;
        len -= step as u64;
    }
    Ok(())
}

/// Write `len` bytes cycling `fill_pattern` (or zeros when `fill_pattern` is empty),
/// used for both 4-byte boundary slack and unwritten record-variable tail slabs.
pub(crate) fn write_fill_padding(
    writer: &mut impl Write,
    mut len: u64,
    fill_pattern: &[u8],
) -> Result<()> {
    if len == 0 {
        return Ok(());
    }
    if fill_pattern.is_empty() {
        return write_zero_padding(writer, len);
    }
    const STACK_BUF_BYTES: usize = 4096;
    if fill_pattern.len() <= STACK_BUF_BYTES {
        let unit = fill_pattern.len();
        let block_len = (STACK_BUF_BYTES / unit) * unit;
        let mut buf = [0u8; STACK_BUF_BYTES];
        fill_slice_repeating(&mut buf[..block_len], fill_pattern);
        while len > 0 {
            let step = usize::try_from(len.min(block_len as u64))
                .map_err(|_| Error::InvalidDefinition("padding exceeds platform usize".into()))?;
            writer.write_all(&buf[..step])?;
            len -= step as u64;
        }
        return Ok(());
    }
    let mut offset = 0usize;
    while len > 0 {
        let avail = fill_pattern.len() - offset;
        let step = usize::try_from(len.min(avail as u64))
            .map_err(|_| Error::InvalidDefinition("padding exceeds platform usize".into()))?;
        writer.write_all(&fill_pattern[offset..offset + step])?;
        offset = (offset + step) % fill_pattern.len();
        len -= step as u64;
    }
    Ok(())
}

pub(crate) fn pad4_u64(value: u64) -> Result<u64> {
    let rem = value % 4;
    if rem == 0 {
        Ok(value)
    } else {
        checked_add(value, 4 - rem, "4-byte padding")
    }
}

pub(crate) fn checked_add(lhs: u64, rhs: u64, context: &str) -> Result<u64> {
    lhs.checked_add(rhs)
        .ok_or_else(|| Error::InvalidDefinition(format!("{context} overflow")))
}

pub(crate) fn checked_mul_u64(lhs: u64, rhs: u64, context: &str) -> Result<u64> {
    lhs.checked_mul(rhs)
        .ok_or_else(|| Error::InvalidDefinition(format!("{context} overflow")))
}

pub(crate) fn checked_mul_usize(lhs: usize, rhs: usize, context: &str) -> Result<usize> {
    lhs.checked_mul(rhs)
        .ok_or_else(|| Error::InvalidDefinition(format!("{context} overflow")))
}

#[cfg(feature = "netcdf4")]
fn dtype_needs_endian_swap(dtype: &NcType) -> bool {
    match dtype {
        NcType::Byte
        | NcType::UByte
        | NcType::Char
        | NcType::String
        | NcType::VLen { .. }
        | NcType::Opaque { .. } => false,
        NcType::Short
        | NcType::UShort
        | NcType::Int
        | NcType::UInt
        | NcType::Float
        | NcType::Int64
        | NcType::UInt64
        | NcType::Double => true,
        NcType::Enum { base, .. } | NcType::Array { base, .. } => dtype_needs_endian_swap(base),
        NcType::Compound { fields, .. } => fields.iter().any(|f| dtype_needs_endian_swap(&f.dtype)),
    }
}

#[cfg(feature = "netcdf4")]
pub(crate) fn swap_nc4_le_to_order<'a>(
    dtype: &NcType,
    order: H5ByteOrder,
    bytes: &'a [u8],
) -> Result<std::borrow::Cow<'a, [u8]>> {
    if order != H5ByteOrder::BigEndian || bytes.is_empty() || !dtype_needs_endian_swap(dtype) {
        return Ok(std::borrow::Cow::Borrowed(bytes));
    }
    let mut out = bytes.to_vec();
    swap_nc4_bytes_in_place(dtype, &mut out)?;
    Ok(std::borrow::Cow::Owned(out))
}

#[cfg(feature = "netcdf4")]
pub(crate) fn swap_nc4_bytes_in_place(dtype: &NcType, bytes: &mut [u8]) -> Result<()> {
    if bytes.is_empty() {
        return Ok(());
    }
    match dtype {
        NcType::Byte | NcType::UByte | NcType::Char | NcType::String | NcType::VLen { .. } => {
            Ok(())
        }
        NcType::Opaque { size, .. } => {
            let elem_size = *size as usize;
            if elem_size == 0 || bytes.len() % elem_size != 0 {
                return Err(Error::InvalidDefinition(format!(
                    "opaque buffer length {} is not divisible by size {elem_size}",
                    bytes.len()
                )));
            }
            Ok(())
        }
        NcType::Short | NcType::UShort => {
            if bytes.len() % 2 != 0 {
                return Err(Error::InvalidDefinition(format!(
                    "variable data length {} is not a multiple of element size 2",
                    bytes.len()
                )));
            }
            netcdf_core::byteswap::swap_endian_in_place(bytes, 2);
            Ok(())
        }
        NcType::Int | NcType::UInt | NcType::Float => {
            if bytes.len() % 4 != 0 {
                return Err(Error::InvalidDefinition(format!(
                    "variable data length {} is not a multiple of element size 4",
                    bytes.len()
                )));
            }
            netcdf_core::byteswap::swap_endian_in_place(bytes, 4);
            Ok(())
        }
        NcType::Int64 | NcType::UInt64 | NcType::Double => {
            if bytes.len() % 8 != 0 {
                return Err(Error::InvalidDefinition(format!(
                    "variable data length {} is not a multiple of element size 8",
                    bytes.len()
                )));
            }
            netcdf_core::byteswap::swap_endian_in_place(bytes, 8);
            Ok(())
        }
        NcType::Enum { base, .. } | NcType::Array { base, .. } => {
            swap_nc4_bytes_in_place(base, bytes)
        }
        NcType::Compound { size, fields } => {
            let elem_size = *size as usize;
            if elem_size == 0 || bytes.len() % elem_size != 0 {
                return Err(Error::InvalidDefinition(format!(
                    "compound buffer length {} is not divisible by size {elem_size}",
                    bytes.len()
                )));
            }
            for elem in bytes.chunks_exact_mut(elem_size) {
                for field in fields {
                    let foff = usize::try_from(field.offset).map_err(|_| {
                        Error::InvalidDefinition("compound field offset overflows usize".into())
                    })?;
                    let fsize = field.dtype.size()?;
                    let fend = foff.checked_add(fsize).ok_or_else(|| {
                        Error::InvalidDefinition("compound field end overflows usize".into())
                    })?;
                    let slice = elem.get_mut(foff..fend).ok_or_else(|| {
                        Error::InvalidDefinition(format!(
                            "compound field '{}' exceeds element size {elem_size}",
                            field.name
                        ))
                    })?;
                    swap_nc4_bytes_in_place(&field.dtype, slice)?;
                }
            }
            Ok(())
        }
    }
}

pub(crate) fn promote_classic_format(
    requires_cdf5: bool,
    mut try_format: impl FnMut(NcFormat) -> Result<()>,
) -> Result<NcFormat> {
    let start = if requires_cdf5 {
        NcFormat::Cdf5
    } else {
        NcFormat::Classic
    };
    match try_format(start) {
        Ok(()) => Ok(start),
        Err(Error::FormatCapacityExceeded { .. }) if start == NcFormat::Classic => {
            match try_format(NcFormat::Offset64) {
                Ok(()) => Ok(NcFormat::Offset64),
                Err(Error::FormatCapacityExceeded { .. }) => {
                    try_format(NcFormat::Cdf5)?;
                    Ok(NcFormat::Cdf5)
                }
                Err(err) => Err(err),
            }
        }
        Err(err) => Err(err),
    }
}

#[cfg(feature = "netcdf4")]
fn needs_buffered_resize<'a>(
    buffered_shape: Option<&'a [u64]>,
    shape: &[u64],
) -> Option<&'a [u64]> {
    buffered_shape.filter(|&buf_shape| buf_shape != shape)
}

#[cfg(feature = "netcdf4")]
fn maybe_resize_variable_values<'a, T: Clone>(
    values: &'a [T],
    buffered_shape: Option<&[u64]>,
    shape: &[u64],
    fill_value: T,
) -> Result<Cow<'a, [T]>> {
    if let Some(buf_shape) = needs_buffered_resize(buffered_shape, shape) {
        let mut resized = values.to_vec();
        resize_variable_values(&mut resized, buf_shape, shape, fill_value)?;
        return Ok(Cow::Owned(resized));
    }
    Ok(Cow::Borrowed(values))
}

pub(crate) fn fill_value_from_attr(
    dtype: &NcType,
    value: &NcAttrValue,
) -> Result<VariableFillValue> {
    fill_value_from_attr_with_meta(dtype, value, None)
}

fn fill_value_from_attr_with_meta(
    dtype: &NcType,
    value: &NcAttrValue,
    meta: Option<&NcAttrMeta>,
) -> Result<VariableFillValue> {
    #[cfg(feature = "netcdf4")]
    if let NcAttrValue::UserDefined {
        dtype: attr_dt,
        values,
    } = value
    {
        if matches!(
            dtype,
            NcType::Compound { .. }
                | NcType::Enum { .. }
                | NcType::Array { .. }
                | NcType::Opaque { .. }
        ) && attr_dt == dtype
            && values.len() == 1
        {
            let size = dtype.size()?;
            let mut hdf5_bytes = Vec::with_capacity(size);
            encode_nc_value_le(dtype, &values[0], &mut hdf5_bytes)?;
            return Ok(VariableFillValue {
                classic_bytes: Vec::new(),
                hdf5_bytes,
            });
        }
    }
    let effective_dtype = match dtype {
        NcType::Enum { base, .. } => base.as_ref(),
        other => other,
    };
    let (classic_bytes, hdf5_bytes) = match (effective_dtype, value) {
        (NcType::Byte, NcAttrValue::Bytes(v)) if v.len() == 1 => {
            (vec![v[0] as u8], vec![v[0] as u8])
        }
        (NcType::Char, NcAttrValue::Chars(s)) if s.len() == 1 => {
            let b = s.as_bytes()[0];
            (vec![b], vec![b])
        }
        (NcType::Char, NcAttrValue::Chars(_))
            if meta
                .and_then(|m| m.raw_bytes.as_deref())
                .is_some_and(|raw| raw.len() == 1) =>
        {
            let b = meta
                .and_then(|m| m.raw_bytes.as_deref())
                .and_then(|raw| raw.first().copied())
                .unwrap_or(0);
            (vec![b], vec![b])
        }
        (NcType::Short, NcAttrValue::Shorts(v)) if v.len() == 1 => {
            (v[0].to_be_bytes().to_vec(), v[0].to_le_bytes().to_vec())
        }
        (NcType::Int, NcAttrValue::Ints(v)) if v.len() == 1 => {
            (v[0].to_be_bytes().to_vec(), v[0].to_le_bytes().to_vec())
        }
        (NcType::Float, NcAttrValue::Floats(v)) if v.len() == 1 => {
            (v[0].to_be_bytes().to_vec(), v[0].to_le_bytes().to_vec())
        }
        (NcType::Double, NcAttrValue::Doubles(v)) if v.len() == 1 => {
            (v[0].to_be_bytes().to_vec(), v[0].to_le_bytes().to_vec())
        }
        (NcType::UByte, NcAttrValue::UBytes(v)) if v.len() == 1 => (vec![v[0]], vec![v[0]]),
        (NcType::UShort, NcAttrValue::UShorts(v)) if v.len() == 1 => {
            (v[0].to_be_bytes().to_vec(), v[0].to_le_bytes().to_vec())
        }
        (NcType::UInt, NcAttrValue::UInts(v)) if v.len() == 1 => {
            (v[0].to_be_bytes().to_vec(), v[0].to_le_bytes().to_vec())
        }
        (NcType::Int64, NcAttrValue::Int64s(v)) if v.len() == 1 => {
            (v[0].to_be_bytes().to_vec(), v[0].to_le_bytes().to_vec())
        }
        (NcType::UInt64, NcAttrValue::UInt64s(v)) if v.len() == 1 => {
            (v[0].to_be_bytes().to_vec(), v[0].to_le_bytes().to_vec())
        }
        _ => {
            return Err(Error::TypeMismatch {
                expected: format!("scalar _FillValue matching {dtype:?}"),
                actual: format!("{value:?}"),
            });
        }
    };
    Ok(VariableFillValue {
        classic_bytes,
        hdf5_bytes,
    })
}

/// Maximum variable `begin` offset allowed in NetCDF Classic (CDF-1), which
/// stores non-negative offsets as signed 32-bit integers (2 GiB limit).
pub(crate) const CDF1_MAX_OFFSET: u64 = i32::MAX as u64;

pub(crate) fn require_cdf1_offset(value: u64, context: &str) -> Result<u32> {
    if value > CDF1_MAX_OFFSET {
        return Err(Error::FormatCapacityExceeded {
            reason: format!(
                "{context} exceeds the 2 GiB CDF-1 signed 32-bit offset limit; use NcWriteFormat::Offset64, NcWriteFormat::Cdf5, NcWriteFormat::AutoClassic, or NcWriteFormat::Nc4"
            ),
        });
    }
    Ok(value as u32)
}

pub(crate) fn require_u32(value: u64, context: &str) -> Result<u32> {
    u32::try_from(value).map_err(|_| Error::FormatCapacityExceeded {
        reason: format!("{context} exceeds the 32-bit classic field capacity"),
    })
}

pub(crate) fn require_usize(value: u64, context: &str) -> Result<usize> {
    usize::try_from(value)
        .map_err(|_| Error::InvalidDefinition(format!("{context} exceeds platform usize capacity")))
}

#[cfg(test)]
mod endian_encoding_tests {
    use super::NcWriteType;

    fn check_slice<T: NcWriteType>(values: &[T]) {
        let mut scalar_be = Vec::new();
        let mut scalar_le = Vec::new();
        for &v in values {
            v.write_one_be(&mut scalar_be);
            v.write_one_le(&mut scalar_le);
        }
        let mut bulk_be = Vec::new();
        let mut bulk_le = Vec::new();
        T::write_slice_be(values, &mut bulk_be);
        T::write_slice_le(values, &mut bulk_le);
        assert_eq!(bulk_be, scalar_be);
        assert_eq!(bulk_le, scalar_le);
        if let Some(native_le) = T::native_le_bytes(values) {
            assert_eq!(native_le, scalar_le.as_slice());
            assert_eq!(native_le.len(), std::mem::size_of_val(values));
        }
        // Verify alignment of typed slice and round-trip from an unaligned byte offset.
        assert_eq!(
            (values.as_ptr() as usize) % std::mem::align_of::<T>(),
            0,
            "typed slice must satisfy element alignment"
        );
        let mut unaligned = vec![0u8; 1 + bulk_le.len()];
        unaligned[1..].copy_from_slice(&bulk_le);
        assert_eq!(&unaligned[1..], scalar_le.as_slice());
        let mut be_unaligned = vec![0u8; 1 + bulk_be.len()];
        be_unaligned[1..].copy_from_slice(&bulk_be);
        assert_eq!(&be_unaligned[1..], scalar_be.as_slice());
    }

    #[test]
    fn bulk_endian_encoding_matches_scalar_helpers() {
        check_slice::<i8>(&[]);
        check_slice::<u8>(&[]);
        check_slice::<i16>(&[]);
        check_slice::<u16>(&[]);
        check_slice::<i32>(&[]);
        check_slice::<u32>(&[]);
        check_slice::<i64>(&[]);
        check_slice::<u64>(&[]);
        check_slice::<f32>(&[]);
        check_slice::<f64>(&[]);

        check_slice::<i8>(&[-128, -1, 0, 1, 127]);
        check_slice::<u8>(&[0, 1, 127, 128, 255]);
        check_slice::<i16>(&[-30000, -1, 0, 1, 25000]);
        check_slice::<u16>(&[0, 1, 0x1234, 0xBEEF, u16::MAX]);
        check_slice::<i32>(&[i32::MIN, -42, 0, 0x0102_0304, i32::MAX]);
        check_slice::<u32>(&[0, 1, 0xDEAD_BEEF, u32::MAX]);
        check_slice::<i64>(&[i64::MIN, -1, 0, 0x0102_0304_0506_0708, i64::MAX]);
        check_slice::<u64>(&[0, 1, 0x0123_4567_89AB_CDEF, u64::MAX]);
        check_slice::<f32>(&[-1.5, -0.0, 0.0, 3.25, f32::INFINITY, f32::NAN]);
        check_slice::<f64>(&[
            -1.5,
            -0.0,
            0.0,
            std::f64::consts::PI,
            f64::NEG_INFINITY,
            f64::NAN,
        ]);
    }

    #[test]
    fn encode_typed_nc_value_rejects_short_array_payload() {
        let arr_type = netcdf_core::NcType::Array {
            base: Box::new(netcdf_core::NcType::Int),
            dims: vec![2, 2],
        };
        let short_val = netcdf_core::NcValue::Array(netcdf_core::NcArrayValue {
            dims: vec![2, 2],
            values: vec![netcdf_core::NcValue::Int(1), netcdf_core::NcValue::Int(2)],
        });
        let mut out = [0u8; 16];
        let err = super::encode_typed_nc_value(&arr_type, &short_val, &mut out).unwrap_err();
        assert!(matches!(
            err,
            super::Error::DataLengthMismatch {
                expected: 4,
                actual: 2
            }
        ));
    }
}
