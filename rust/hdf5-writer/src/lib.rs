//! Pure-Rust HDF5 writer.
//!
//! Build a file from [`DatasetBuilder`]s and [`AttributeBuilder`]s with
//! [`Hdf5Builder`], turn it into an [`Hdf5WritePlan`], and serialize it with
//! [`Hdf5Writer`] (a seekable sink) or [`Hdf5WritePlan::encode`] (bytes):
//!
//! ```
//! use std::io::Cursor;
//! use hdf5_writer::{DatasetBuilder, Hdf5Builder, Hdf5Writer, WriteOptions};
//!
//! let plan = Hdf5Builder::new()
//!     .dataset(DatasetBuilder::typed_data("grid", vec![2, 3], &[0_i32, 1, 2, 3, 4, 5]).unwrap())
//!     .into_plan()
//!     .unwrap();
//! let bytes = Hdf5Writer::new(Cursor::new(Vec::new()), WriteOptions::default())
//!     .finish(plan)
//!     .unwrap()
//!     .into_inner();
//! assert_eq!(&bytes[..8], b"\x89HDF\r\n\x1a\n");
//! ```
//!
//! Supported: superblock v2; contiguous, compact, and chunked layouts (chunks
//! indexed by a version-1 B-tree, as netcdf-c writes them); groups; attributes; the deflate, shuffle, and
//! fletcher32 filters; and fixed-point, floating-point, string (fixed and
//! variable-length), reference, variable-length, bitfield, opaque, compound,
//! enum, and array datatypes. Output is validated against libhdf5.

#![forbid(unsafe_code)]

use std::borrow::Cow;
use std::io::{Cursor, Seek, SeekFrom, Write};

pub mod alignment;
mod append;
pub mod archival;
mod btree_v1_mut;
pub mod datatypes;
pub mod dense;
pub mod file_space;
mod filters;
mod filters_ccsds;
mod filters_packed;
mod free_space;
pub mod layout;
pub mod layout_v4;
pub mod links;
pub mod onion;
pub mod quantize;
mod streaming;
pub mod swmr;
pub mod vds;

pub use alignment::{alignment_from_env, probe_filesystem_stripe_size, AlignmentHint};
pub use append::{
    AppenderOptions, ExistingAttribute, ExistingDatasetInfo, Hdf5Appender,
    SB_CONSISTENCY_SWMR_WRITE_ACCESS, SB_CONSISTENCY_WRITE_ACCESS,
};
pub use archival::{
    verify_hdf5_bytes, verify_hdf5_file, verify_hdf5_path, verify_hdf5_storage, ArchivalProfile,
    VerificationReport,
};
pub use datatypes::{
    bfloat16_datatype, complex_compound_datatype, complex_datatype, encode_bf16_slice,
    encode_complex128_slice, encode_complex64_slice, encode_f16_slice, encode_u16_bits_slice,
    ieee_float16_datatype, swap_component_bytes_in_place,
};
pub use dense::{
    DenseStorageConfig, DEFAULT_BTREE_V2_NODE_SIZE, DEFAULT_FRHP_MAX_DIRECT_BLOCK_SIZE,
    DEFAULT_FRHP_STARTING_BLOCK_SIZE, DEFAULT_MAX_COMPACT_ATTRS, DEFAULT_MAX_COMPACT_LINKS,
    DEFAULT_MIN_DENSE_ATTRS, DEFAULT_MIN_DENSE_LINKS,
};
pub use file_space::{
    FileSpaceStrategy, DEFAULT_CLOUD_OPTIMIZED_PAGE_SIZE, MAX_FILE_SPACE_PAGE_SIZE,
    MIN_FILE_SPACE_PAGE_SIZE,
};
pub use filters::{
    supported_filters, CompressionBatchConfig, DeflateProfile, DEFAULT_BATCH_CHUNKS_PER_THREAD,
    DEFAULT_DEFLATE_BALANCED_LEVEL_MAP, DEFAULT_DEFLATE_COMPACT_LEVEL_MAP,
    DEFAULT_DEFLATE_FAST_LEVEL_MAP, DEFAULT_PARALLEL_WORKLOAD_THRESHOLD_BYTES,
};
pub use free_space::{FreeSpaceConfig, DEFAULT_FREE_SPACE_ALIGNMENT, DEFAULT_MIN_FRAGMENT_BYTES};
pub use hdf5_reader::storage::DynStorage;
pub use io_guard::{FileLockingMode, GuardError, WriterGuards};
pub use layout::{
    default_promoted_chunk_shape, promote_dataset_layout, LayoutPromotionConfig,
    LayoutPromotionInput, LayoutPromotionPolicy, DEFAULT_COMPACT_MAX_BYTES,
    DEFAULT_PROMOTION_CHUNK_TARGET_BYTES, DEFAULT_PROMOTION_UNLIM_1D_BYTES,
};
pub use layout_v4::{ChunkIndexFormat, ExtArrayParams};
pub use links::{LinkBuilder, RegionReferenceTarget, RegionSelection};
pub use onion::{OnionWriter, OnionWriterOptions};
pub use quantize::{
    quantize_f32_le_in_place, quantize_f64_le_in_place, QuantizeConfig, QuantizeFloatType,
    QuantizeMode,
};
pub use streaming::{StreamingDatasetDef, StreamingDatasetId, StreamingHdf5Writer};
pub use swmr::Hdf5SwmrWriter;
pub use vds::{
    MissingSourcePolicy, VdsView, VirtualConcatSource, VirtualLayoutSpec, VirtualMapping,
    VirtualSelection,
};

pub use hdf5_core::{
    fletcher32, format_filter_id, jenkins_lookup3, registered_filter_name, ByteOrder,
    ChunkIndexing, CompoundField, DataLayout, DataspaceMessage, DataspaceType, Datatype,
    EnumMember, FillTime, FillValueMessage, FilterCapability, FilterDescription,
    FilterPipelineMessage, ReferenceType, StringEncoding, StringPadding, StringSize, VarLenKind,
    FILTER_BITSHUFFLE, FILTER_BLOSC, FILTER_BLOSC2, FILTER_BZIP2, FILTER_DEFLATE, FILTER_FCIDECOMP,
    FILTER_FLETCHER32, FILTER_LZ4, FILTER_LZF, FILTER_NBIT, FILTER_SCALEOFFSET, FILTER_SHUFFLE,
    FILTER_SZ, FILTER_SZ3, FILTER_SZIP, FILTER_ZFP, FILTER_ZSTD, UNLIMITED,
};

pub(crate) const HDF5_MAGIC: [u8; 8] = [0x89, b'H', b'D', b'F', 0x0d, 0x0a, 0x1a, 0x0a];
const OFFSET_SIZE: u8 = 8;
const LENGTH_SIZE: u8 = 8;
pub(crate) const UNDEFINED_ADDRESS: u64 = u64::MAX;

const MSG_DATASPACE: u8 = 0x01;
const MSG_LINK_INFO: u8 = 0x02;
const MSG_DATATYPE: u8 = 0x03;
const MSG_FILL_VALUE: u8 = 0x05;
const MSG_LINK: u8 = 0x06;
const MSG_DATA_LAYOUT: u8 = 0x08;
const MSG_GROUP_INFO: u8 = 0x0a;

/// Execute `op(chunk_idx, chunk_slice)` across mutable chunks of `buf`,
/// dispatching across Rayon threads when `feature = "rayon"` is enabled and
/// `buf.len() >= threshold_bytes`.
pub fn parallel_for_chunks_mut<F>(
    buf: &mut [u8],
    chunk_len: usize,
    threshold_bytes: usize,
    op: F,
) -> Result<()>
where
    F: Fn(usize, &mut [u8]) -> Result<()> + Sync,
{
    if chunk_len == 0 {
        return Err(Error::InvalidDefinition(
            "parallel chunk length must be greater than zero".into(),
        ));
    }
    #[cfg(feature = "rayon")]
    if buf.len() >= threshold_bytes {
        return netcdf_parallel::par_try_for_each_byte_chunk_mut(buf, chunk_len, &op);
    }
    let _ = threshold_bytes;
    for (idx, slice) in buf.chunks_mut(chunk_len).enumerate() {
        op(idx, slice)?;
    }
    Ok(())
}
const MSG_FILTER_PIPELINE: u8 = 0x0b;
const MSG_ATTRIBUTE: u8 = 0x0c;
const MSG_CONTINUATION: u8 = 0x10;
pub(crate) const MSG_ATTRIBUTE_INFO: u8 = 0x15;

/// HDF5 object header message flags (`H5O_MSG_FLAG_*`).
pub(crate) const MSG_FLAG_CONSTANT: u8 = 0x01;
pub(crate) const MSG_FLAG_SHARED: u8 = 0x02;

/// Maximum dataspace and array datatype rank supported by HDF5 (`H5S_MAX_RANK`).
pub(crate) const HDF5_MAX_RANK: usize = 32;

pub(crate) const SUPERBLOCK_V2_SIZE: usize = 48;

/// Fluent setters shared by [`DatasetBuilder`] and [`StreamingDatasetDef`].
macro_rules! impl_dataset_common_setters {
    () => {
        pub fn max_shape(mut self, max_shape: impl Into<Vec<u64>>) -> Self {
            self.max_shape = Some(max_shape.into());
            self
        }

        pub fn chunked(mut self, chunk_shape: impl Into<Vec<u64>>) -> Self {
            self.layout = PlannedLayout::Chunked {
                chunk_shape: chunk_shape.into(),
            };
            self
        }

        pub fn filter(mut self, filter: FilterDescription) -> Self {
            self.filters.push(filter);
            self
        }

        pub fn fill_value(mut self, bytes: impl Into<Vec<u8>>) -> Self {
            self.fill_value = Some(bytes.into());
            self
        }

        pub fn fill_time(mut self, fill_time: FillTime) -> Self {
            self.fill_time = Some(fill_time);
            self
        }

        pub fn alloc_time(mut self, alloc_time: AllocTime) -> Self {
            self.alloc_time = Some(alloc_time);
            self
        }

        /// Skip fill-value prefill passes (`H5D_FILL_TIME_NEVER`).
        pub fn no_fill(mut self) -> Self {
            self.fill_time = Some(FillTime::Never);
            self
        }

        pub fn attribute(mut self, attribute: AttributeBuilder) -> Self {
            self.attributes.push(attribute);
            self
        }

        /// Override the [`DeflateProfile`] used when encoding `FILTER_DEFLATE` chunks
        /// for this dataset (`None` inherits [`WriteOptions::deflate_profile`]).
        pub fn deflate_profile(mut self, profile: DeflateProfile) -> Self {
            self.deflate_profile = Some(profile);
            self
        }

        /// Set or clear an optional per-dataset [`DeflateProfile`] override.
        pub fn deflate_profile_opt(mut self, profile: Option<DeflateProfile>) -> Self {
            self.deflate_profile = profile;
            self
        }
    };
}
pub(crate) use impl_dataset_common_setters;

/// HDF5 writer errors.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("HDF5 core error: {0}")]
    Core(#[from] hdf5_core::Error),

    #[error("invalid definition: {0}")]
    InvalidDefinition(String),

    /// The supplied data does not match the declared shape/type. `context`
    /// names what was being written (e.g. `dataset 'grid'`).
    #[error("{context}: expected {expected} element(s), got {actual}")]
    DataLengthMismatch {
        context: String,
        expected: usize,
        actual: usize,
    },

    #[error("unsupported write feature: {0}")]
    UnsupportedFeature(String),

    #[error(transparent)]
    Guard(#[from] io_guard::GuardError),
}

pub type Result<T> = std::result::Result<T, Error>;

/// HDF5 file variant emitted by the writer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hdf5Variant {
    /// Modern HDF5 superblock/object-header encoding.
    Modern,
}

/// Configuration for HDF5 writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WriteOptions {
    pub byte_order: ByteOrder,
    pub variant: Hdf5Variant,
    /// Optional `H5Pset_alignment(threshold, alignment)` layout hint.
    pub alignment: Option<AlignmentHint>,
    /// Optional `H5Pset_meta_block_size` metadata region boundary.
    pub meta_block_size: Option<u64>,
    /// Enable link and attribute creation-order tracking (`H5P_CRT_ORDER_TRACKED`).
    pub track_creation_order: bool,
    /// File-space aggregation strategy (`Default` or `Page { page_size }`).
    pub file_space: FileSpaceStrategy,
    /// Optional dense group-link / dense attribute storage thresholds.
    /// When `None`, existing compact header emission stays byte-identical.
    pub dense_storage: Option<DenseStorageConfig>,
    /// Default chunked-layout indexing format (`V3BTree` by default; supports v4/v5).
    pub chunk_index_format: ChunkIndexFormat,
    /// Extensible Array creation parameters when emitting v4/v5 Extensible Array indexes.
    pub ext_array_params: ExtArrayParams,
    /// Optional archival profile enforcing conservative format and filter locks.
    pub archival_profile: Option<ArchivalProfile>,
    /// Verify superblock, object-header, and Fletcher-32 checksums before finishing.
    pub verify_on_close: bool,
    /// Optional HDF5 userblock byte size (`0`, or power of 2 `>= 512`).
    pub userblock_size: u64,
    /// Default [`DeflateProfile`] governing `FILTER_DEFLATE` encoding effort.
    pub deflate_profile: DeflateProfile,
}

impl Default for WriteOptions {
    fn default() -> Self {
        Self {
            byte_order: ByteOrder::LittleEndian,
            variant: Hdf5Variant::Modern,
            alignment: None,
            meta_block_size: None,
            track_creation_order: false,
            file_space: FileSpaceStrategy::Default,
            dense_storage: None,
            chunk_index_format: ChunkIndexFormat::V3BTree,
            ext_array_params: ExtArrayParams::default(),
            archival_profile: None,
            verify_on_close: false,
            userblock_size: 0,
            deflate_profile: DeflateProfile::Balanced,
        }
    }
}

impl WriteOptions {
    /// Construct [`WriteOptions`] configured for the given [`ArchivalProfile`].
    pub fn archival(profile: ArchivalProfile) -> Self {
        Self {
            track_creation_order: profile.require_creation_order,
            archival_profile: Some(profile),
            verify_on_close: profile.verify_on_close,
            ..Self::default()
        }
    }

    pub fn with_alignment(mut self, alignment: Option<AlignmentHint>) -> Self {
        self.alignment = alignment;
        self
    }

    pub fn with_meta_block_size(mut self, meta_block_size: Option<u64>) -> Self {
        self.meta_block_size = meta_block_size;
        self
    }

    pub fn with_creation_order(mut self, enabled: bool) -> Self {
        self.track_creation_order = enabled;
        self
    }

    pub fn with_dense_storage(mut self, config: Option<DenseStorageConfig>) -> Self {
        self.dense_storage = config;
        self
    }

    pub fn with_chunk_index_format(mut self, format: ChunkIndexFormat) -> Self {
        self.chunk_index_format = format;
        self
    }

    pub fn with_file_space(mut self, file_space: FileSpaceStrategy) -> Self {
        self.file_space = file_space;
        self
    }

    pub fn with_archival_profile(mut self, profile: Option<ArchivalProfile>) -> Self {
        self.archival_profile = profile;
        self
    }

    pub fn with_verify_on_close(mut self, enabled: bool) -> Self {
        self.verify_on_close = enabled;
        self
    }

    pub fn with_userblock_size(mut self, userblock_size: u64) -> Self {
        self.userblock_size = userblock_size;
        self
    }

    pub fn with_deflate_profile(mut self, deflate_profile: DeflateProfile) -> Self {
        self.deflate_profile = deflate_profile;
        self
    }

    /// Return `true` when post-write verification is enabled directly or by `archival_profile`.
    pub fn effective_verify_on_close(&self) -> bool {
        self.verify_on_close || self.archival_profile.is_some_and(|p| p.verify_on_close)
    }
}

/// Trait for Rust types that can describe their HDF5 on-disk datatype.
pub trait H5WriteType {
    fn hdf5_type() -> Datatype;
}

/// Primitive element types that can be encoded into contiguous HDF5 raw data.
pub trait H5WriteElement: H5WriteType + Copy {
    fn hdf5_type_with_order(byte_order: ByteOrder) -> Datatype;
    fn write_one(self, byte_order: ByteOrder, dst: &mut Vec<u8>);
}

macro_rules! impl_int_type {
    ($ty:ty, $size:literal, $signed:literal) => {
        impl H5WriteType for $ty {
            fn hdf5_type() -> Datatype {
                <$ty as H5WriteElement>::hdf5_type_with_order(native_order())
            }
        }

        impl H5WriteElement for $ty {
            fn hdf5_type_with_order(byte_order: ByteOrder) -> Datatype {
                Datatype::FixedPoint {
                    size: $size,
                    signed: $signed,
                    byte_order,
                }
            }

            fn write_one(self, byte_order: ByteOrder, dst: &mut Vec<u8>) {
                match byte_order {
                    ByteOrder::LittleEndian => dst.extend_from_slice(&self.to_le_bytes()),
                    ByteOrder::BigEndian => dst.extend_from_slice(&self.to_be_bytes()),
                }
            }
        }
    };
}

impl_int_type!(i16, 2, true);
impl_int_type!(u16, 2, false);
impl_int_type!(i32, 4, true);
impl_int_type!(u32, 4, false);
impl_int_type!(i64, 8, true);
impl_int_type!(u64, 8, false);

macro_rules! impl_byte_type {
    ($ty:ty, $signed:literal) => {
        impl H5WriteType for $ty {
            fn hdf5_type() -> Datatype {
                <$ty as H5WriteElement>::hdf5_type_with_order(native_order())
            }
        }

        impl H5WriteElement for $ty {
            fn hdf5_type_with_order(byte_order: ByteOrder) -> Datatype {
                Datatype::FixedPoint {
                    size: 1,
                    signed: $signed,
                    byte_order,
                }
            }

            fn write_one(self, _byte_order: ByteOrder, dst: &mut Vec<u8>) {
                dst.push(self as u8);
            }
        }
    };
}

impl_byte_type!(i8, true);
impl_byte_type!(u8, false);

impl H5WriteType for f32 {
    fn hdf5_type() -> Datatype {
        <f32 as H5WriteElement>::hdf5_type_with_order(native_order())
    }
}

impl H5WriteElement for f32 {
    fn hdf5_type_with_order(byte_order: ByteOrder) -> Datatype {
        Datatype::FloatingPoint {
            size: 4,
            byte_order,
        }
    }

    fn write_one(self, byte_order: ByteOrder, dst: &mut Vec<u8>) {
        let bits = self.to_bits();
        match byte_order {
            ByteOrder::LittleEndian => dst.extend_from_slice(&bits.to_le_bytes()),
            ByteOrder::BigEndian => dst.extend_from_slice(&bits.to_be_bytes()),
        }
    }
}

impl H5WriteType for f64 {
    fn hdf5_type() -> Datatype {
        <f64 as H5WriteElement>::hdf5_type_with_order(native_order())
    }
}

impl H5WriteElement for f64 {
    fn hdf5_type_with_order(byte_order: ByteOrder) -> Datatype {
        Datatype::FloatingPoint {
            size: 8,
            byte_order,
        }
    }

    fn write_one(self, byte_order: ByteOrder, dst: &mut Vec<u8>) {
        let bits = self.to_bits();
        match byte_order {
            ByteOrder::LittleEndian => dst.extend_from_slice(&bits.to_le_bytes()),
            ByteOrder::BigEndian => dst.extend_from_slice(&bits.to_be_bytes()),
        }
    }
}

fn native_order() -> ByteOrder {
    if cfg!(target_endian = "little") {
        ByteOrder::LittleEndian
    } else {
        ByteOrder::BigEndian
    }
}

/// HDF5 space-allocation time (`H5D_alloc_time_t`) for a dataset's storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllocTime {
    Early,
    Late,
    Incremental,
}

/// Stored chunk location in a chunk index (64-bit size for HDF5 2.0 v4/v5 layouts).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ChunkLocation {
    pub(crate) address: u64,
    pub(crate) size: u64,
    pub(crate) filter_mask: u32,
}

/// Named (committed) HDF5 datatype object linked into a group and referenced
/// by datasets through shared `MSG_DATATYPE` header messages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommittedDatatypeBuilder {
    name: String,
    datatype: Datatype,
}

impl CommittedDatatypeBuilder {
    pub fn new(name: impl Into<String>, datatype: Datatype) -> Self {
        Self {
            name: name.into(),
            datatype,
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn datatype(&self) -> &Datatype {
        &self.datatype
    }

    pub fn validate(&self) -> Result<()> {
        validate_name(&self.name)?;
        datatype_element_size(&self.datatype)?;
        let _ = encode_datatype_message(&self.datatype)?;
        Ok(())
    }
}

/// Dataset definition used by the write planner.
/// Builds a single HDF5 dataset: its name/path, datatype, shape, layout
/// (contiguous, compact, or chunked), optional max shape, filters, fill value,
/// data, and attributes.
#[derive(Debug, Clone)]
pub struct DatasetBuilder {
    name: String,
    datatype: Datatype,
    committed_datatype: Option<String>,
    shape: Vec<u64>,
    max_shape: Option<Vec<u64>>,
    layout: PlannedLayout,
    chunk_index_format: Option<ChunkIndexFormat>,
    filters: Vec<FilterDescription>,
    deflate_profile: Option<DeflateProfile>,
    fill_value: Option<Vec<u8>>,
    fill_time: Option<FillTime>,
    alloc_time: Option<AllocTime>,
    raw_data: Option<Vec<u8>>,
    vlen_string_values: Option<Vec<String>>,
    vlen_sequence_values: Option<Vec<Vec<u8>>>,
    vlen_nested_strings: Option<Vec<Vec<String>>>,
    vlen_nested_sequences: Option<Vec<Vec<Vec<u8>>>>,
    object_reference_targets: Option<Vec<String>>,
    region_reference_targets: Option<Vec<RegionReferenceTarget>>,
    attributes: Vec<AttributeBuilder>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlannedLayout {
    Compact,
    Contiguous,
    Chunked { chunk_shape: Vec<u64> },
    Virtual(VirtualLayoutSpec),
}

impl DatasetBuilder {
    pub fn new(name: impl Into<String>, datatype: Datatype, shape: impl Into<Vec<u64>>) -> Self {
        Self {
            name: name.into(),
            datatype,
            committed_datatype: None,
            shape: shape.into(),
            max_shape: None,
            layout: PlannedLayout::Contiguous,
            chunk_index_format: None,
            filters: Vec::new(),
            deflate_profile: None,
            fill_value: None,
            fill_time: None,
            alloc_time: None,
            raw_data: None,
            vlen_string_values: None,
            vlen_sequence_values: None,
            vlen_nested_strings: None,
            vlen_nested_sequences: None,
            object_reference_targets: None,
            region_reference_targets: None,
            attributes: Vec::new(),
        }
    }

    pub fn typed<T: H5WriteType>(name: impl Into<String>, shape: impl Into<Vec<u64>>) -> Self {
        Self::new(name, T::hdf5_type(), shape)
    }

    pub fn typed_with_order<T: H5WriteElement>(
        name: impl Into<String>,
        shape: impl Into<Vec<u64>>,
        byte_order: ByteOrder,
    ) -> Self {
        Self::new(name, T::hdf5_type_with_order(byte_order), shape)
    }

    pub fn typed_data<T: H5WriteElement>(
        name: impl Into<String>,
        shape: impl Into<Vec<u64>>,
        values: &[T],
    ) -> Result<Self> {
        Self::typed::<T>(name, shape).data(values)
    }

    pub fn fixed_string_data<S: AsRef<str>>(
        name: impl Into<String>,
        shape: impl Into<Vec<u64>>,
        values: &[S],
    ) -> Result<Self> {
        let name = name.into();
        let shape = shape.into();
        let expected = expected_element_count(&shape)?;
        if values.len() != expected {
            return Err(Error::DataLengthMismatch {
                context: format!("dataset '{name}' string data"),
                expected,
                actual: values.len(),
            });
        }
        let (datatype, raw_data) = encode_fixed_string_values(values)?;
        Ok(Self::new(name, datatype, shape).raw_data(raw_data))
    }

    pub fn vlen_string_data<S: AsRef<str>>(
        name: impl Into<String>,
        shape: impl Into<Vec<u64>>,
        values: &[S],
    ) -> Result<Self> {
        let name = name.into();
        let shape = shape.into();
        let expected = expected_element_count(&shape)?;
        if values.len() != expected {
            return Err(Error::DataLengthMismatch {
                context: format!("dataset '{name}' string data"),
                expected,
                actual: values.len(),
            });
        }

        let mut strings = Vec::with_capacity(values.len());
        let mut encoding = StringEncoding::Ascii;
        for value in values {
            let value = value.as_ref();
            if value.as_bytes().contains(&0) {
                return Err(Error::InvalidDefinition(
                    "variable-length string values cannot contain NUL bytes".into(),
                ));
            }
            if !value.is_ascii() {
                encoding = StringEncoding::Utf8;
            }
            strings.push(value.to_string());
        }

        Ok(Self {
            name,
            datatype: Datatype::String {
                size: StringSize::Variable,
                encoding,
                padding: StringPadding::NullTerminate,
            },
            committed_datatype: None,
            shape,
            max_shape: None,
            layout: PlannedLayout::Contiguous,
            filters: Vec::new(),
            deflate_profile: None,
            fill_value: None,
            fill_time: None,
            alloc_time: None,
            raw_data: None,
            vlen_string_values: Some(strings),
            vlen_sequence_values: None,
            vlen_nested_strings: None,
            vlen_nested_sequences: None,
            object_reference_targets: None,
            region_reference_targets: None,
            attributes: Vec::new(),
            chunk_index_format: None,
        })
    }

    pub fn vlen_sequence_data(
        name: impl Into<String>,
        base: Datatype,
        shape: impl Into<Vec<u64>>,
        values: Vec<Vec<u8>>,
    ) -> Result<Self> {
        let name = name.into();
        let shape = shape.into();
        let expected = expected_element_count(&shape)?;
        if values.len() != expected {
            return Err(Error::DataLengthMismatch {
                context: format!("dataset '{name}' vlen sequence data"),
                expected,
                actual: values.len(),
            });
        }
        validate_vlen_sequence_base(&base)?;
        let base_size = datatype_element_size(&base)?;
        for value in &values {
            if value.len() % base_size != 0 {
                return Err(Error::InvalidDefinition(format!(
                    "dataset '{}' vlen sequence byte length {} is not a multiple of base element size {base_size}",
                    name,
                    value.len()
                )));
            }
        }

        Ok(Self {
            name,
            datatype: Datatype::VarLen {
                base: Box::new(base),
                kind: VarLenKind::Sequence,
                encoding: StringEncoding::Ascii,
                padding: StringPadding::NullTerminate,
            },
            committed_datatype: None,
            shape,
            max_shape: None,
            layout: PlannedLayout::Contiguous,
            filters: Vec::new(),
            deflate_profile: None,
            fill_value: None,
            fill_time: None,
            alloc_time: None,
            raw_data: None,
            vlen_string_values: None,
            vlen_sequence_values: Some(values),
            vlen_nested_strings: None,
            vlen_nested_sequences: None,
            object_reference_targets: None,
            region_reference_targets: None,
            attributes: Vec::new(),
            chunk_index_format: None,
        })
    }

    /// Build a nested variable-length dataset of `VLen<String>` sequences whose
    /// inner strings and outer sequence arrays are both stored on the global heap.
    pub fn vlen_string_sequences<S: AsRef<str>>(
        name: impl Into<String>,
        shape: impl Into<Vec<u64>>,
        rows: &[Vec<S>],
    ) -> Result<Self> {
        let name = name.into();
        let shape = shape.into();
        let expected = expected_element_count(&shape)?;
        if rows.len() != expected {
            return Err(Error::DataLengthMismatch {
                context: format!("dataset '{name}' nested vlen string sequences"),
                expected,
                actual: rows.len(),
            });
        }
        let mut owned = Vec::with_capacity(rows.len());
        let mut encoding = StringEncoding::Ascii;
        for row in rows {
            let mut inner = Vec::with_capacity(row.len());
            for item in row {
                let s = item.as_ref();
                if s.as_bytes().contains(&0) {
                    return Err(Error::InvalidDefinition(
                        "nested variable-length strings cannot contain NUL bytes".into(),
                    ));
                }
                if !s.is_ascii() {
                    encoding = StringEncoding::Utf8;
                }
                inner.push(s.to_string());
            }
            owned.push(inner);
        }
        let base = Datatype::String {
            size: StringSize::Variable,
            encoding,
            padding: StringPadding::NullTerminate,
        };
        Ok(Self {
            name,
            datatype: Datatype::VarLen {
                base: Box::new(base),
                kind: VarLenKind::Sequence,
                encoding,
                padding: StringPadding::NullTerminate,
            },
            committed_datatype: None,
            shape,
            max_shape: None,
            layout: PlannedLayout::Contiguous,
            chunk_index_format: None,
            filters: Vec::new(),
            deflate_profile: None,
            fill_value: None,
            fill_time: None,
            alloc_time: None,
            raw_data: None,
            vlen_string_values: None,
            vlen_sequence_values: None,
            vlen_nested_strings: Some(owned),
            vlen_nested_sequences: None,
            object_reference_targets: None,
            region_reference_targets: None,
            attributes: Vec::new(),
        })
    }

    /// Build a nested variable-length dataset of `VLen<VLen<inner_base>>`
    /// sequences backed by recursive global-heap objects.
    pub fn vlen_nested_sequences(
        name: impl Into<String>,
        inner_base: Datatype,
        shape: impl Into<Vec<u64>>,
        rows: Vec<Vec<Vec<u8>>>,
    ) -> Result<Self> {
        let name = name.into();
        let shape = shape.into();
        let expected = expected_element_count(&shape)?;
        if rows.len() != expected {
            return Err(Error::DataLengthMismatch {
                context: format!("dataset '{name}' nested vlen sequences"),
                expected,
                actual: rows.len(),
            });
        }
        validate_vlen_sequence_base(&inner_base)?;
        let inner_elem_size = datatype_element_size(&inner_base)?;
        for row in &rows {
            for seq in row {
                if seq.len() % inner_elem_size != 0 {
                    return Err(Error::InvalidDefinition(format!(
                        "dataset '{name}' inner sequence length {} is not a multiple of {inner_elem_size}",
                        seq.len()
                    )));
                }
            }
        }
        let inner_dt = Datatype::VarLen {
            base: Box::new(inner_base),
            kind: VarLenKind::Sequence,
            encoding: StringEncoding::Ascii,
            padding: StringPadding::NullTerminate,
        };
        Ok(Self {
            name,
            datatype: Datatype::VarLen {
                base: Box::new(inner_dt),
                kind: VarLenKind::Sequence,
                encoding: StringEncoding::Ascii,
                padding: StringPadding::NullTerminate,
            },
            committed_datatype: None,
            shape,
            max_shape: None,
            layout: PlannedLayout::Contiguous,
            chunk_index_format: None,
            filters: Vec::new(),
            deflate_profile: None,
            fill_value: None,
            fill_time: None,
            alloc_time: None,
            raw_data: None,
            vlen_string_values: None,
            vlen_sequence_values: None,
            vlen_nested_strings: None,
            vlen_nested_sequences: Some(rows),
            object_reference_targets: None,
            region_reference_targets: None,
            attributes: Vec::new(),
        })
    }

    /// Build a dataset of 8-byte `H5R_OBJECT` references resolved from `targets`
    /// (canonical dataset, group, committed datatype, or hard-link paths).
    pub fn object_reference_data(
        name: impl Into<String>,
        shape: impl Into<Vec<u64>>,
        targets: Vec<String>,
    ) -> Result<Self> {
        let name = name.into();
        let shape = shape.into();
        let expected = expected_element_count(&shape)?;
        if targets.len() != expected {
            return Err(Error::DataLengthMismatch {
                context: format!("dataset '{name}' object references"),
                expected,
                actual: targets.len(),
            });
        }
        for target in &targets {
            validate_name(target)?;
        }
        Ok(Self {
            name,
            datatype: Datatype::Reference {
                ref_type: ReferenceType::Object,
                size: 8,
            },
            committed_datatype: None,
            shape,
            max_shape: None,
            layout: PlannedLayout::Contiguous,
            filters: Vec::new(),
            deflate_profile: None,
            fill_value: None,
            fill_time: None,
            alloc_time: None,
            raw_data: None,
            vlen_string_values: None,
            vlen_sequence_values: None,
            vlen_nested_strings: None,
            vlen_nested_sequences: None,
            object_reference_targets: Some(targets),
            region_reference_targets: None,
            attributes: Vec::new(),
            chunk_index_format: None,
        })
    }

    /// Build a dataset of 12-byte `H5R_DATASET_REGION` references whose
    /// serialized `H5S_SEL_VERSION_1` selections are emitted in the file's
    /// global heap.
    pub fn region_reference_data(
        name: impl Into<String>,
        shape: impl Into<Vec<u64>>,
        targets: Vec<RegionReferenceTarget>,
    ) -> Result<Self> {
        let name = name.into();
        let shape = shape.into();
        let expected = expected_element_count(&shape)?;
        if targets.len() != expected {
            return Err(Error::DataLengthMismatch {
                context: format!("dataset '{name}' region references"),
                expected,
                actual: targets.len(),
            });
        }
        for target in &targets {
            target.validate()?;
        }
        Ok(Self {
            name,
            datatype: Datatype::Reference {
                ref_type: ReferenceType::DatasetRegion,
                size: 12,
            },
            committed_datatype: None,
            shape,
            max_shape: None,
            layout: PlannedLayout::Contiguous,
            filters: Vec::new(),
            deflate_profile: None,
            fill_value: None,
            fill_time: None,
            alloc_time: None,
            raw_data: None,
            vlen_string_values: None,
            vlen_sequence_values: None,
            vlen_nested_strings: None,
            vlen_nested_sequences: None,
            object_reference_targets: None,
            region_reference_targets: Some(targets),
            attributes: Vec::new(),
            chunk_index_format: None,
        })
    }

    impl_dataset_common_setters!();

    pub fn compact(mut self) -> Self {
        self.layout = PlannedLayout::Compact;
        self
    }

    /// Select a specific HDF5 layout message version and chunk index structure
    /// (`V3BTree` default, or v4/v5 `SingleChunk`, `Implicit`, `FixedArray`,
    /// `ExtensibleArray`, `BTreeV2`).
    pub fn chunk_index_format(mut self, format: ChunkIndexFormat) -> Self {
        self.chunk_index_format = Some(format);
        self
    }

    /// Configure this dataset as a zero-copy HDF5 Virtual Dataset (VDS)
    /// emitting layout message v4 class 3 (`Virtual`) plus global-heap mappings.
    pub fn virtual_layout(mut self, spec: VirtualLayoutSpec) -> Self {
        self.layout = PlannedLayout::Virtual(spec);
        self.raw_data = None;
        self.vlen_string_values = None;
        self.vlen_sequence_values = None;
        self.vlen_nested_strings = None;
        self.vlen_nested_sequences = None;
        self.object_reference_targets = None;
        self.region_reference_targets = None;
        self
    }

    /// Resolve this dataset's layout under `policy` and `config` (`StrictLayout`
    /// rejects incompatible definitions; `AutoPromote` promotes
    /// `Compact -> Contiguous -> Chunked`).
    pub fn apply_layout_promotion(
        mut self,
        policy: LayoutPromotionPolicy,
        config: LayoutPromotionConfig,
    ) -> Result<Self> {
        let input = LayoutPromotionInput {
            name: &self.name,
            requested: self.layout.clone(),
            datatype: &self.datatype,
            shape: &self.shape,
            max_shape: self.max_shape.as_deref(),
            has_filters: !self.filters.is_empty(),
            object_header_exhausted: false,
        };
        self.layout = promote_dataset_layout(&input, policy, config)?;
        Ok(self)
    }

    /// Reference a committed (named) datatype registered on [`Hdf5Builder`]
    /// instead of encoding the datatype inline inside the dataset header.
    pub fn committed_datatype(mut self, path: impl Into<String>) -> Self {
        self.committed_datatype = Some(path.into());
        self
    }

    pub fn raw_data(mut self, bytes: impl Into<Vec<u8>>) -> Self {
        self.raw_data = Some(bytes.into());
        self.vlen_string_values = None;
        self.vlen_sequence_values = None;
        self.vlen_nested_strings = None;
        self.vlen_nested_sequences = None;
        self.object_reference_targets = None;
        self.region_reference_targets = None;
        self
    }

    pub fn data<T: H5WriteElement>(mut self, values: &[T]) -> Result<Self> {
        let byte_order = numeric_datatype_order(&self.datatype)?;
        ensure_datatype_matches_element::<T>(&self.datatype)?;
        let expected = expected_data_len(&self.shape, datatype_element_size(&self.datatype)?)?;
        let actual = std::mem::size_of_val(values);
        if actual != expected {
            return Err(Error::DataLengthMismatch {
                context: format!("dataset '{}' data (bytes)", self.name),
                expected,
                actual,
            });
        }

        let mut bytes = Vec::with_capacity(actual);
        for &value in values {
            value.write_one(byte_order, &mut bytes);
        }
        self.raw_data = Some(bytes);
        self.vlen_string_values = None;
        self.vlen_sequence_values = None;
        self.vlen_nested_strings = None;
        self.vlen_nested_sequences = None;
        self.object_reference_targets = None;
        self.region_reference_targets = None;
        Ok(self)
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn datatype(&self) -> &Datatype {
        &self.datatype
    }

    pub fn committed_datatype_name(&self) -> Option<&str> {
        self.committed_datatype.as_deref()
    }

    pub fn shape(&self) -> &[u64] {
        &self.shape
    }

    pub fn layout(&self) -> &PlannedLayout {
        &self.layout
    }

    pub fn filters(&self) -> &[FilterDescription] {
        &self.filters
    }

    pub fn chunk_index_format_override(&self) -> Option<ChunkIndexFormat> {
        self.chunk_index_format
    }

    pub fn raw_data_bytes(&self) -> Option<&[u8]> {
        self.raw_data.as_deref()
    }

    pub fn validate(&self) -> Result<()> {
        validate_name(&self.name)?;
        if let Some(dt_path) = &self.committed_datatype {
            validate_name(dt_path)?;
        }
        if self.shape.len() > HDF5_MAX_RANK {
            return Err(Error::InvalidDefinition(format!(
                "dataset rank {} exceeds HDF5 maximum rank {HDF5_MAX_RANK}",
                self.shape.len()
            )));
        }
        datatype_element_size(&self.datatype)?;
        if let Some(max_shape) = &self.max_shape {
            if max_shape.len() != self.shape.len() {
                return Err(Error::InvalidDefinition(
                    "dataset max_shape rank must match shape rank".into(),
                ));
            }
            if !matches!(
                self.layout,
                PlannedLayout::Chunked { .. } | PlannedLayout::Virtual(_)
            ) {
                return Err(Error::InvalidDefinition(
                    "resizable HDF5 datasets must use chunked layout (or virtual layout)".into(),
                ));
            }
            for (&dim, &max_dim) in self.shape.iter().zip(max_shape) {
                if max_dim != UNLIMITED && max_dim < dim {
                    return Err(Error::InvalidDefinition(
                        "dataset max_shape cannot be smaller than current shape".into(),
                    ));
                }
            }
        }
        if !self.filters.is_empty() && !matches!(self.layout, PlannedLayout::Chunked { .. }) {
            return Err(Error::InvalidDefinition(
                "filtered HDF5 datasets must use chunked layout".into(),
            ));
        }
        if let PlannedLayout::Virtual(spec) = &self.layout {
            spec.validate(&self.shape, self.max_shape.as_deref())?;
            if self.raw_data.is_some()
                || self.vlen_string_values.is_some()
                || self.vlen_sequence_values.is_some()
                || self.vlen_nested_strings.is_some()
                || self.vlen_nested_sequences.is_some()
                || self.object_reference_targets.is_some()
                || self.region_reference_targets.is_some()
            {
                return Err(Error::InvalidDefinition(format!(
                    "virtual dataset '{}' cannot carry inline raw data or heap payloads",
                    self.name
                )));
            }
        }
        if let PlannedLayout::Chunked { chunk_shape } = &self.layout {
            if self.shape.is_empty() {
                return Err(Error::InvalidDefinition(
                    "scalar (0-D) HDF5 datasets cannot use chunked layout".into(),
                ));
            }
            if chunk_shape.len() != self.shape.len() {
                return Err(Error::InvalidDefinition(
                    "chunk shape rank must match dataset rank".into(),
                ));
            }
            if chunk_shape.contains(&0) {
                return Err(Error::InvalidDefinition(
                    "chunk dimensions must be non-zero".into(),
                ));
            }
        }
        if let Some(raw_data) = &self.raw_data {
            let element_size = datatype_element_size(&self.datatype)?;
            let expected = expected_data_len(&self.shape, element_size)?;
            if raw_data.len() != expected {
                return Err(Error::InvalidDefinition(format!(
                    "dataset '{}' expects {expected} data bytes, got {}",
                    self.name,
                    raw_data.len()
                )));
            }
        }
        if let Some(fill_value) = &self.fill_value {
            let is_vlen_string = matches!(
                self.datatype,
                Datatype::String {
                    size: StringSize::Variable,
                    ..
                }
            );
            if is_vlen_string {
                // Raw variable-length string fill value is placed on the global heap during encoding.
            } else if let Datatype::VarLen {
                base,
                kind: VarLenKind::Sequence,
                ..
            } = &self.datatype
            {
                let base_size = datatype_element_size(base)?;
                if fill_value.len() % base_size != 0 {
                    return Err(Error::InvalidDefinition(format!(
                        "dataset '{}' vlen fill value byte length {} is not a multiple of base element size {base_size}",
                        self.name,
                        fill_value.len()
                    )));
                }
            } else if !matches!(self.datatype, Datatype::VarLen { .. }) {
                let element_size = datatype_element_size(&self.datatype)?;
                if fill_value.len() != element_size {
                    return Err(Error::InvalidDefinition(format!(
                        "dataset '{}' fill value byte length must match datatype element size: expected {element_size}, got {}",
                        self.name,
                        fill_value.len()
                    )));
                }
            }
        }
        if let Some(values) = &self.vlen_sequence_values {
            let Datatype::VarLen {
                base,
                kind: VarLenKind::Sequence,
                ..
            } = &self.datatype
            else {
                return Err(Error::InvalidDefinition(format!(
                    "dataset '{}' vlen sequence values require a sequence datatype",
                    self.name
                )));
            };
            let expected = expected_element_count(&self.shape)?;
            if values.len() != expected {
                return Err(Error::InvalidDefinition(format!(
                    "dataset '{}' vlen sequence shape must match value count",
                    self.name
                )));
            }
            validate_vlen_sequence_base(base)?;
            let base_size = datatype_element_size(base)?;
            for value in values {
                if value.len() % base_size != 0 {
                    return Err(Error::InvalidDefinition(format!(
                        "dataset '{}' vlen sequence byte length {} is not a multiple of base element size {base_size}",
                        self.name,
                        value.len()
                    )));
                }
            }
        }
        if let Some(targets) = &self.object_reference_targets {
            let expected = expected_element_count(&self.shape)?;
            if targets.len() != expected {
                return Err(Error::InvalidDefinition(format!(
                    "dataset '{}' object reference shape must match target count",
                    self.name
                )));
            }
            for target in targets {
                validate_name(target)?;
            }
        }
        if let Some(targets) = &self.region_reference_targets {
            let expected = expected_element_count(&self.shape)?;
            if targets.len() != expected {
                return Err(Error::InvalidDefinition(format!(
                    "dataset '{}' region reference shape must match target count",
                    self.name
                )));
            }
            for target in targets {
                target.validate()?;
            }
        }
        validate_attributes(&self.attributes)?;
        Ok(())
    }
}

/// Attribute definition used by HDF5 object headers.
/// Builds a single HDF5 attribute attached to a dataset, group, or the file
/// root. Supports scalars, vectors, fixed and variable-length strings, object
/// references, and reference lists.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttributeBuilder {
    name: String,
    datatype: Datatype,
    shape: Vec<u64>,
    raw_data: Vec<u8>,
    vlen_object_reference_targets: Option<Vec<Vec<String>>>,
    vlen_string_values: Option<Vec<String>>,
    vlen_sequence_values: Option<Vec<Vec<u8>>>,
    /// Inline compound `{object reference, dimension}` list, resolved to object
    /// addresses at layout time. Used for HDF5 dimension-scale `REFERENCE_LIST`
    /// back-references.
    object_reference_list: Option<Vec<(String, u32)>>,
    /// Emit an `H5S_NULL` dataspace (zero-length `NC_CHAR` attributes).
    null_dataspace: bool,
    /// Deferred validation flag when `fixed_string` received embedded NUL bytes.
    reject_fixed_string_nul: bool,
}

impl AttributeBuilder {
    pub fn new(
        name: impl Into<String>,
        datatype: Datatype,
        shape: impl Into<Vec<u64>>,
        raw_data: impl Into<Vec<u8>>,
    ) -> Self {
        Self {
            name: name.into(),
            datatype,
            shape: shape.into(),
            raw_data: raw_data.into(),
            vlen_object_reference_targets: None,
            vlen_string_values: None,
            vlen_sequence_values: None,
            object_reference_list: None,
            null_dataspace: false,
            reject_fixed_string_nul: false,
        }
    }

    pub fn scalar<T: H5WriteElement>(name: impl Into<String>, value: T) -> Result<Self> {
        let datatype = T::hdf5_type();
        let byte_order = numeric_datatype_order(&datatype)?;
        let mut raw_data = Vec::with_capacity(datatype_element_size(&datatype)?);
        value.write_one(byte_order, &mut raw_data);
        Ok(Self::new(name, datatype, Vec::new(), raw_data))
    }

    pub fn vector<T: H5WriteElement>(name: impl Into<String>, values: &[T]) -> Result<Self> {
        let datatype = T::hdf5_type();
        let byte_order = numeric_datatype_order(&datatype)?;
        let element_size = datatype_element_size(&datatype)?;
        let mut raw_data = Vec::with_capacity(values.len() * element_size);
        for &value in values {
            value.write_one(byte_order, &mut raw_data);
        }
        Ok(Self::new(
            name,
            datatype,
            vec![values.len() as u64],
            raw_data,
        ))
    }

    pub fn fixed_string(name: impl Into<String>, value: impl AsRef<str>) -> Self {
        let value = value.as_ref();
        let has_nul = value.as_bytes().contains(&0);
        let mut raw_data = Vec::with_capacity(value.len() + 1);
        raw_data.extend_from_slice(value.as_bytes());
        raw_data.push(0);
        let mut attr = Self::new(
            name,
            Datatype::String {
                size: StringSize::Fixed(raw_data.len() as u32),
                encoding: if value.is_ascii() {
                    StringEncoding::Ascii
                } else {
                    StringEncoding::Utf8
                },
                padding: StringPadding::NullTerminate,
            },
            Vec::new(),
            raw_data,
        );
        attr.reject_fixed_string_nul = has_nul;
        attr
    }

    /// Zero-length fixed-string attribute stored with an `H5S_NULL` dataspace
    /// (the encoding netCDF-C uses for empty `NC_CHAR` attributes).
    pub fn null_fixed_string(name: impl Into<String>, encoding: StringEncoding) -> Self {
        let mut attribute = Self::new(
            name,
            Datatype::String {
                size: StringSize::Fixed(1),
                encoding,
                padding: StringPadding::NullPad,
            },
            vec![0],
            Vec::new(),
        );
        attribute.null_dataspace = true;
        attribute
    }

    pub fn fixed_string_vector<S: AsRef<str>>(
        name: impl Into<String>,
        values: &[S],
    ) -> Result<Self> {
        let element_count = u64::try_from(values.len()).map_err(|_| {
            Error::InvalidDefinition("string attribute element count exceeds u64 capacity".into())
        })?;
        let (datatype, raw_data) = encode_fixed_string_values(values)?;
        Ok(Self::new(name, datatype, vec![element_count], raw_data))
    }

    pub fn vlen_object_references(
        name: impl Into<String>,
        target_sequences: Vec<Vec<String>>,
    ) -> Self {
        Self {
            name: name.into(),
            datatype: Datatype::VarLen {
                base: Box::new(Datatype::Reference {
                    ref_type: ReferenceType::Object,
                    size: OFFSET_SIZE,
                }),
                kind: VarLenKind::Sequence,
                encoding: StringEncoding::Ascii,
                padding: StringPadding::NullTerminate,
            },
            shape: vec![target_sequences.len() as u64],
            raw_data: Vec::new(),
            vlen_object_reference_targets: Some(target_sequences),
            vlen_string_values: None,
            vlen_sequence_values: None,
            object_reference_list: None,
            null_dataspace: false,
            reject_fixed_string_nul: false,
        }
    }

    /// An inline `{object reference, dimension}` compound list, resolved to
    /// object-header addresses at write time. This is the HDF5 dimension-scale
    /// `REFERENCE_LIST` attribute: `entries` pairs each referencing dataset
    /// (by object path) with the dimension index it attaches the scale to.
    pub fn object_reference_list(name: impl Into<String>, entries: Vec<(String, u32)>) -> Self {
        Self {
            name: name.into(),
            datatype: reference_list_datatype(),
            shape: vec![entries.len() as u64],
            raw_data: Vec::new(),
            vlen_object_reference_targets: None,
            vlen_string_values: None,
            vlen_sequence_values: None,
            object_reference_list: Some(entries),
            null_dataspace: false,
            reject_fixed_string_nul: false,
        }
    }

    pub fn vlen_strings<S: AsRef<str>>(name: impl Into<String>, values: &[S]) -> Result<Self> {
        let element_count = u64::try_from(values.len()).map_err(|_| {
            Error::InvalidDefinition("string attribute element count exceeds u64 capacity".into())
        })?;
        Self::vlen_strings_with_shape(
            name,
            values,
            vec![element_count],
            None,
            StringPadding::NullTerminate,
        )
    }

    /// Build a scalar (rank-0) variable-length string attribute preserving exact
    /// HDF5 charset and padding metadata.
    pub fn vlen_string_scalar(
        name: impl Into<String>,
        value: &str,
        encoding: Option<StringEncoding>,
        padding: StringPadding,
    ) -> Result<Self> {
        Self::vlen_strings_with_shape(name, &[value], Vec::new(), encoding, padding)
    }

    fn vlen_strings_with_shape<S: AsRef<str>>(
        name: impl Into<String>,
        values: &[S],
        shape: Vec<u64>,
        forced_encoding: Option<StringEncoding>,
        padding: StringPadding,
    ) -> Result<Self> {
        let mut strings = Vec::with_capacity(values.len());
        let mut encoding = forced_encoding.unwrap_or(StringEncoding::Ascii);
        for value in values {
            let value = value.as_ref();
            if value.as_bytes().contains(&0) {
                return Err(Error::InvalidDefinition(
                    "variable-length string values cannot contain NUL bytes".into(),
                ));
            }
            if !value.is_ascii() {
                encoding = StringEncoding::Utf8;
            }
            strings.push(value.to_string());
        }

        Ok(Self {
            name: name.into(),
            datatype: Datatype::VarLen {
                base: Box::new(Datatype::FixedPoint {
                    size: 1,
                    signed: false,
                    byte_order: ByteOrder::LittleEndian,
                }),
                kind: VarLenKind::String,
                encoding,
                padding,
            },
            shape,
            raw_data: Vec::new(),
            vlen_object_reference_targets: None,
            vlen_string_values: Some(strings),
            vlen_sequence_values: None,
            object_reference_list: None,
            null_dataspace: false,
            reject_fixed_string_nul: false,
        })
    }

    pub fn vlen_sequences(
        name: impl Into<String>,
        base: Datatype,
        values: Vec<Vec<u8>>,
    ) -> Result<Self> {
        let name = name.into();
        validate_vlen_sequence_base(&base)?;
        let base_size = datatype_element_size(&base)?;
        for value in &values {
            if value.len() % base_size != 0 {
                return Err(Error::InvalidDefinition(format!(
                    "attribute '{}' vlen sequence byte length {} is not a multiple of base element size {base_size}",
                    name,
                    value.len()
                )));
            }
        }
        let element_count = u64::try_from(values.len()).map_err(|_| {
            Error::InvalidDefinition(
                "vlen sequence attribute element count exceeds u64 capacity".into(),
            )
        })?;

        Ok(Self {
            name,
            datatype: Datatype::VarLen {
                base: Box::new(base),
                kind: VarLenKind::Sequence,
                encoding: StringEncoding::Ascii,
                padding: StringPadding::NullTerminate,
            },
            shape: vec![element_count],
            raw_data: Vec::new(),
            vlen_object_reference_targets: None,
            vlen_string_values: None,
            vlen_sequence_values: Some(values),
            object_reference_list: None,
            null_dataspace: false,
            reject_fixed_string_nul: false,
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn datatype(&self) -> &Datatype {
        &self.datatype
    }

    pub fn shape(&self) -> &[u64] {
        &self.shape
    }

    pub fn raw_data(&self) -> &[u8] {
        &self.raw_data
    }

    pub fn validate(&self) -> Result<()> {
        validate_name(&self.name)?;
        if self.reject_fixed_string_nul {
            return Err(Error::InvalidDefinition(format!(
                "attribute '{}' fixed string value cannot contain NUL bytes",
                self.name
            )));
        }
        if self.shape.len() > HDF5_MAX_RANK {
            return Err(Error::InvalidDefinition(format!(
                "attribute '{}' rank {} exceeds HDF5 maximum rank {HDF5_MAX_RANK}",
                self.name,
                self.shape.len()
            )));
        }
        if let Some(values) = &self.vlen_string_values {
            let valid_shape =
                self.shape == [values.len() as u64] || (self.shape.is_empty() && values.len() == 1);
            if !valid_shape {
                return Err(Error::InvalidDefinition(format!(
                    "attribute '{}' vlen string shape must match value count",
                    self.name
                )));
            }
            for value in values {
                if value.as_bytes().contains(&0) {
                    return Err(Error::InvalidDefinition(format!(
                        "attribute '{}' vlen string values cannot contain NUL bytes",
                        self.name
                    )));
                }
            }
            return Ok(());
        }
        if let Some(values) = &self.vlen_sequence_values {
            let Datatype::VarLen {
                base,
                kind: VarLenKind::Sequence,
                ..
            } = &self.datatype
            else {
                return Err(Error::InvalidDefinition(format!(
                    "attribute '{}' vlen sequence values require a sequence datatype",
                    self.name
                )));
            };
            if self.shape != [values.len() as u64] {
                return Err(Error::InvalidDefinition(format!(
                    "attribute '{}' vlen sequence shape must match value count",
                    self.name
                )));
            }
            validate_vlen_sequence_base(base)?;
            let base_size = datatype_element_size(base)?;
            for value in values {
                if value.len() % base_size != 0 {
                    return Err(Error::InvalidDefinition(format!(
                        "attribute '{}' vlen sequence byte length {} is not a multiple of base element size {base_size}",
                        self.name,
                        value.len()
                    )));
                }
            }
            return Ok(());
        }
        if let Some(target_sequences) = &self.vlen_object_reference_targets {
            if self.shape != [target_sequences.len() as u64] {
                return Err(Error::InvalidDefinition(format!(
                    "attribute '{}' vlen reference shape must match sequence count",
                    self.name
                )));
            }
            for sequence in target_sequences {
                for target in sequence {
                    validate_name(target)?;
                }
            }
            return Ok(());
        }
        if let Some(entries) = &self.object_reference_list {
            if self.shape != [entries.len() as u64] {
                return Err(Error::InvalidDefinition(format!(
                    "attribute '{}' reference-list shape must match entry count",
                    self.name
                )));
            }
            for (target, _) in entries {
                validate_name(target)?;
            }
            return Ok(());
        }
        let expected = expected_data_len(&self.shape, datatype_element_size(&self.datatype)?)?;
        if self.raw_data.len() != expected {
            return Err(Error::DataLengthMismatch {
                context: format!("attribute '{}' data (bytes)", self.name),
                expected,
                actual: self.raw_data.len(),
            });
        }
        Ok(())
    }
}

/// Byte size of one `REFERENCE_LIST` compound entry, matching netcdf-c:
/// object reference (8) at offset 0, dimension `u32` at offset 8, padded to 16.
const REFERENCE_LIST_ENTRY_SIZE: u32 = 16;
const REFERENCE_LIST_DIMENSION_OFFSET: usize = 8;

/// The compound datatype netcdf-c uses for dimension-scale `REFERENCE_LIST`
/// attributes: `{ dataset: object reference, dimension: u32 }`.
pub(crate) fn reference_list_datatype() -> Datatype {
    Datatype::Compound {
        size: REFERENCE_LIST_ENTRY_SIZE,
        fields: vec![
            CompoundField {
                name: "dataset".to_string(),
                byte_offset: 0,
                datatype: Datatype::Reference {
                    ref_type: ReferenceType::Object,
                    size: OFFSET_SIZE,
                },
            },
            CompoundField {
                name: "dimension".to_string(),
                byte_offset: REFERENCE_LIST_DIMENSION_OFFSET as u32,
                datatype: Datatype::FixedPoint {
                    size: 4,
                    signed: false,
                    byte_order: ByteOrder::LittleEndian,
                },
            },
        ],
    }
}

/// Attribute attached to an HDF5 group addressed by relative path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupAttributeBuilder {
    pub(crate) path: String,
    pub(crate) attribute: AttributeBuilder,
}

impl GroupAttributeBuilder {
    pub fn new(group_path: impl Into<String>, attribute: AttributeBuilder) -> Self {
        Self {
            path: group_path.into(),
            attribute,
        }
    }

    pub fn path(&self) -> &str {
        &self.path
    }

    pub fn attribute(&self) -> &AttributeBuilder {
        &self.attribute
    }

    pub fn validate(&self) -> Result<()> {
        validate_name(&self.path)?;
        self.attribute.validate()
    }
}

/// Root HDF5 file builder.
/// Accumulates datasets, root attributes, and group attributes, then produces
/// a validated [`Hdf5WritePlan`] via [`Hdf5Builder::into_plan`].
#[derive(Debug, Clone)]
pub struct Hdf5Builder {
    datasets: Vec<DatasetBuilder>,
    committed_datatypes: Vec<CommittedDatatypeBuilder>,
    links: Vec<LinkBuilder>,
    groups: Vec<String>,
    attributes: Vec<AttributeBuilder>,
    group_attributes: Vec<GroupAttributeBuilder>,
    default_fill_time: FillTime,
}

impl Default for Hdf5Builder {
    fn default() -> Self {
        Self {
            datasets: Vec::new(),
            committed_datatypes: Vec::new(),
            links: Vec::new(),
            groups: Vec::new(),
            attributes: Vec::new(),
            group_attributes: Vec::new(),
            default_fill_time: FillTime::IfSet,
        }
    }
}

impl Hdf5Builder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the default HDF5 fill-value write time inherited by datasets that
    /// do not specify [`DatasetBuilder::fill_time`] or [`DatasetBuilder::no_fill`].
    pub fn fill_time(mut self, fill_time: FillTime) -> Self {
        self.default_fill_time = fill_time;
        self
    }

    pub fn dataset(mut self, dataset: DatasetBuilder) -> Self {
        self.datasets.push(dataset);
        self
    }

    /// Register a committed (named) datatype object linked in its parent group.
    pub fn committed_datatype(mut self, datatype: CommittedDatatypeBuilder) -> Self {
        self.committed_datatypes.push(datatype);
        self
    }

    /// Register an explicit hard, soft, or external link entry.
    pub fn link(mut self, link: LinkBuilder) -> Self {
        self.links.push(link);
        self
    }

    /// Register an explicit group path (and its ancestors) so empty groups are preserved.
    pub fn group(mut self, group_path: impl Into<String>) -> Self {
        self.groups.push(group_path.into());
        self
    }

    pub fn attribute(mut self, attribute: AttributeBuilder) -> Self {
        self.attributes.push(attribute);
        self
    }

    pub fn group_attribute(
        mut self,
        group_path: impl Into<String>,
        attribute: AttributeBuilder,
    ) -> Self {
        self.group_attributes
            .push(GroupAttributeBuilder::new(group_path, attribute));
        self
    }

    pub fn validate(&self) -> Result<()> {
        let mut names = std::collections::BTreeSet::new();
        let mut group_paths = std::collections::BTreeSet::new();
        let mut committed_map = std::collections::BTreeMap::new();
        for committed in &self.committed_datatypes {
            committed.validate()?;
            if committed_map
                .insert(committed.name.as_str(), &committed.datatype)
                .is_some()
            {
                return Err(Error::InvalidDefinition(format!(
                    "duplicate committed datatype '{}'",
                    committed.name
                )));
            }
            let mut parent = parent_path(&committed.name);
            while let Some(path) = parent {
                group_paths.insert(path.to_string());
                parent = parent_path(path);
            }
        }
        for dataset in &self.datasets {
            dataset.validate()?;
            if let Some(dt_path) = &dataset.committed_datatype {
                let Some(&committed_dt) = committed_map.get(dt_path.as_str()) else {
                    return Err(Error::InvalidDefinition(format!(
                        "dataset '{}' references unknown committed datatype '{dt_path}'",
                        dataset.name
                    )));
                };
                if committed_dt != &dataset.datatype {
                    return Err(Error::InvalidDefinition(format!(
                        "dataset '{}' datatype does not match committed datatype '{dt_path}'",
                        dataset.name
                    )));
                }
            }
            if !names.insert(dataset.name.as_str()) {
                return Err(Error::InvalidDefinition(format!(
                    "duplicate root dataset '{}'",
                    dataset.name
                )));
            }
            if committed_map.contains_key(dataset.name.as_str()) {
                return Err(Error::InvalidDefinition(format!(
                    "dataset '{}' conflicts with committed datatype at the same path",
                    dataset.name
                )));
            }
            let mut parent = parent_path(&dataset.name);
            while let Some(path) = parent {
                group_paths.insert(path.to_string());
                parent = parent_path(path);
            }
        }
        for group_path in &self.groups {
            validate_name(group_path)?;
            insert_group_ancestors(&mut group_paths, group_path);
        }
        for group_attribute in &self.group_attributes {
            group_attribute.validate()?;
            insert_group_ancestors(&mut group_paths, &group_attribute.path);
        }
        let mut explicit_link_paths = std::collections::BTreeSet::new();
        for link in &self.links {
            link.validate()?;
            let lp = link.link_path();
            if !explicit_link_paths.insert(lp) {
                return Err(Error::InvalidDefinition(format!(
                    "duplicate explicit link '{lp}'"
                )));
            }
            if names.contains(lp) || committed_map.contains_key(lp) {
                return Err(Error::InvalidDefinition(format!(
                    "link '{lp}' conflicts with an existing HDF5 object at the same path"
                )));
            }
            let mut parent = parent_path(lp);
            while let Some(path) = parent {
                group_paths.insert(path.to_string());
                parent = parent_path(path);
            }
        }
        for link in &self.links {
            if group_paths.contains(link.link_path()) {
                return Err(Error::InvalidDefinition(format!(
                    "link '{}' conflicts with an implicit HDF5 group at the same path",
                    link.link_path()
                )));
            }
            if let LinkBuilder::Hard {
                link_path,
                target_path,
            } = link
            {
                let target_is_group = group_paths.contains(target_path.as_str());
                let target_exists = target_is_group
                    || names.contains(target_path.as_str())
                    || committed_map.contains_key(target_path.as_str());
                if !target_exists {
                    return Err(Error::InvalidDefinition(format!(
                        "hard link '{link_path}' targets unknown HDF5 object '{target_path}'"
                    )));
                }
                if target_is_group
                    && (link_path == target_path
                        || link_path
                            .strip_prefix(target_path.as_str())
                            .is_some_and(|rest| rest.starts_with('/')))
                {
                    return Err(Error::InvalidDefinition(format!(
                        "hard link '{link_path}' cannot create a cycle into ancestor group '{target_path}'"
                    )));
                }
            }
        }
        // Check transitive cycles across group hard links.
        let mut group_edges: std::collections::BTreeMap<String, Vec<String>> =
            std::collections::BTreeMap::new();
        for gp in &group_paths {
            if let Some(parent) = parent_path(gp) {
                group_edges
                    .entry(parent.to_string())
                    .or_default()
                    .push(gp.clone());
            }
        }
        for link in &self.links {
            if let LinkBuilder::Hard {
                link_path,
                target_path,
            } = link
            {
                if group_paths.contains(target_path.as_str()) {
                    let parent = parent_path(link_path).unwrap_or("");
                    group_edges
                        .entry(parent.to_string())
                        .or_default()
                        .push(target_path.clone());
                }
            }
        }
        for gp in &group_paths {
            let mut stack = vec![gp.as_str()];
            let mut seen = std::collections::BTreeSet::new();
            while let Some(cur) = stack.pop() {
                if let Some(children) = group_edges.get(cur) {
                    for child in children {
                        if child == gp {
                            return Err(Error::InvalidDefinition(format!(
                                "hard links form a cycle involving group '{gp}'"
                            )));
                        }
                        if seen.insert(child.as_str()) {
                            stack.push(child.as_str());
                        }
                    }
                }
            }
        }
        for dataset in &self.datasets {
            if group_paths.contains(dataset.name.as_str()) {
                return Err(Error::InvalidDefinition(format!(
                    "dataset '{}' conflicts with an implicit HDF5 group at the same path",
                    dataset.name
                )));
            }
        }
        for committed in &self.committed_datatypes {
            if group_paths.contains(committed.name.as_str()) {
                return Err(Error::InvalidDefinition(format!(
                    "committed datatype '{}' conflicts with an implicit HDF5 group at the same path",
                    committed.name
                )));
            }
        }
        validate_attributes(&self.attributes)?;
        validate_group_attributes(&self.group_attributes)?;
        Ok(())
    }

    pub fn into_plan(self) -> Result<Hdf5WritePlan> {
        self.validate()?;
        Ok(Hdf5WritePlan {
            datasets: self.datasets,
            committed_datatypes: self.committed_datatypes,
            links: self.links,
            groups: self.groups,
            attributes: self.attributes,
            group_attributes: self.group_attributes,
            default_fill_time: self.default_fill_time,
        })
    }
}

/// Validated HDF5 write plan.
/// A validated set of datasets and attributes ready to be serialized by
/// [`Hdf5Writer`] or [`Hdf5WritePlan::encode`].
#[derive(Debug, Clone)]
pub struct Hdf5WritePlan {
    datasets: Vec<DatasetBuilder>,
    committed_datatypes: Vec<CommittedDatatypeBuilder>,
    links: Vec<LinkBuilder>,
    groups: Vec<String>,
    attributes: Vec<AttributeBuilder>,
    group_attributes: Vec<GroupAttributeBuilder>,
    default_fill_time: FillTime,
}

impl Hdf5WritePlan {
    pub fn datasets(&self) -> &[DatasetBuilder] {
        &self.datasets
    }

    pub fn committed_datatypes(&self) -> &[CommittedDatatypeBuilder] {
        &self.committed_datatypes
    }

    pub fn links(&self) -> &[LinkBuilder] {
        &self.links
    }

    pub fn groups(&self) -> &[String] {
        &self.groups
    }

    pub fn attributes(&self) -> &[AttributeBuilder] {
        &self.attributes
    }

    pub fn group_attributes(&self) -> &[GroupAttributeBuilder] {
        &self.group_attributes
    }

    pub fn default_fill_time(&self) -> FillTime {
        self.default_fill_time
    }

    pub fn validate(&self) -> Result<()> {
        Hdf5Builder {
            datasets: self.datasets.clone(),
            committed_datatypes: self.committed_datatypes.clone(),
            links: self.links.clone(),
            groups: self.groups.clone(),
            attributes: self.attributes.clone(),
            group_attributes: self.group_attributes.clone(),
            default_fill_time: self.default_fill_time,
        }
        .validate()
    }

    /// Encode the plan to the complete HDF5 file bytes. Callers that already
    /// hold a plain [`Write`] sink (and cannot supply a [`Seek`] one) can write
    /// these bytes directly, avoiding an intermediate in-memory copy.
    pub fn encode(&self, options: WriteOptions) -> Result<Vec<u8>> {
        let mut cursor = Cursor::new(Vec::new());
        write_hdf5_plan(self, options, &mut cursor)?;
        let bytes = cursor.into_inner();
        if options.effective_verify_on_close() {
            let _ = archival::verify_hdf5_bytes(&bytes, options.archival_profile.as_ref())?;
        }
        Ok(bytes)
    }
}

/// Writes an [`Hdf5WritePlan`] to a seekable sink. Use
/// [`Hdf5WritePlan::encode`] when the sink is a plain [`Write`].
pub struct Hdf5Writer<W: Write + Seek> {
    sink: W,
    options: WriteOptions,
}

impl<W: Write + Seek> Hdf5Writer<W> {
    pub fn new(sink: W, options: WriteOptions) -> Self {
        Self { sink, options }
    }

    /// Encode `plan` and stream the file directly to the sink without buffering
    /// the entire output file in a single allocation. Consumes the writer.
    pub fn finish(mut self, plan: Hdf5WritePlan) -> Result<W> {
        write_hdf5_plan(&plan, self.options, &mut self.sink)?;
        Ok(self.sink)
    }

    /// Encode `plan`, flush the sink, and verify superblock, object-header, and
    /// Fletcher-32 chunk checksums (plus any active [`ArchivalProfile`]) before returning `W`.
    pub fn finish_verified(mut self, plan: Hdf5WritePlan) -> Result<W>
    where
        W: std::io::Read + Send + 'static,
    {
        write_hdf5_plan(&plan, self.options, &mut self.sink)?;
        self.sink.flush()?;
        let (sink, _report) =
            archival::verify_owned_read_seek(self.sink, self.options.archival_profile.as_ref())?;
        Ok(sink)
    }

    pub fn into_inner(self) -> W {
        self.sink
    }
}

pub(crate) fn validate_name(name: &str) -> Result<()> {
    if name.is_empty() {
        return Err(Error::InvalidDefinition("name must not be empty".into()));
    }
    if name.as_bytes().contains(&0) {
        return Err(Error::InvalidDefinition(format!(
            "HDF5 name '{name}' cannot contain NUL bytes"
        )));
    }
    if name == "/" || name.split('/').any(str::is_empty) {
        return Err(Error::InvalidDefinition(format!(
            "invalid HDF5 relative path '{name}'"
        )));
    }
    Ok(())
}

pub(crate) fn validate_attributes(attributes: &[AttributeBuilder]) -> Result<()> {
    let mut names = std::collections::BTreeSet::new();
    for attribute in attributes {
        attribute.validate()?;
        if !names.insert(attribute.name.as_str()) {
            return Err(Error::InvalidDefinition(format!(
                "duplicate attribute '{}'",
                attribute.name
            )));
        }
    }
    Ok(())
}

pub(crate) fn validate_group_attributes(group_attributes: &[GroupAttributeBuilder]) -> Result<()> {
    let mut names_by_group =
        std::collections::BTreeMap::<&str, std::collections::BTreeSet<&str>>::new();
    for group_attribute in group_attributes {
        group_attribute.validate()?;
        let group_names = names_by_group
            .entry(group_attribute.path.as_str())
            .or_default();
        if !group_names.insert(group_attribute.attribute.name.as_str()) {
            return Err(Error::InvalidDefinition(format!(
                "duplicate attribute '{}' on HDF5 group '{}'",
                group_attribute.attribute.name, group_attribute.path
            )));
        }
    }
    Ok(())
}

#[derive(Debug)]
enum PreparedStorage<'a> {
    Buffered(Cow<'a, [u8]>),
    StreamUnfilteredChunks {
        raw_data: Cow<'a, [u8]>,
        element_size: usize,
        total_bytes: usize,
    },
}

impl<'a> PreparedStorage<'a> {
    fn len(&self) -> usize {
        match self {
            Self::Buffered(buf) => buf.len(),
            Self::StreamUnfilteredChunks { total_bytes, .. } => *total_bytes,
        }
    }

    fn buffered_slice(&self) -> &[u8] {
        match self {
            Self::Buffered(buf) => buf.as_ref(),
            Self::StreamUnfilteredChunks { .. } => &[],
        }
    }
}

#[derive(Debug)]
struct DatasetEmission<'a> {
    dataset: &'a DatasetBuilder,
    storage: PreparedStorage<'a>,
    header_address: u64,
    data_address: u64,
    header: Vec<u8>,
    chunk_index: Option<ChunkIndexEmission>,
    aligned_chunks: Vec<(u64, usize, u64)>,
}

#[derive(Debug)]
struct GroupEmission {
    header_address: u64,
    header: Vec<u8>,
}

/// Every node of a dataset's v1 B-tree chunk index, written contiguously with
/// the root node first (at `address`).
#[derive(Debug)]
struct ChunkIndexEmission {
    address: u64,
    nodes: Vec<u8>,
}

#[derive(Debug)]
pub(crate) struct HeaderMessage {
    pub(crate) type_id: u8,
    pub(crate) flags: u8,
    pub(crate) payload: Vec<u8>,
}

impl HeaderMessage {
    pub(crate) fn new(type_id: u8, payload: Vec<u8>) -> Self {
        Self {
            type_id,
            flags: 0,
            payload,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct PlannedAttribute {
    name: String,
    datatype: Datatype,
    shape: Vec<u64>,
    raw_data: PlannedAttributeRaw,
    null_dataspace: bool,
}

#[derive(Debug, Clone)]
enum PlannedAttributeRaw {
    Inline(Vec<u8>),
    GlobalHeapVLenReferences(Vec<VLenHeapReference>),
}

#[derive(Debug, Clone)]
struct VLenHeapReference {
    sequence_len: u32,
    /// 1-based position in the file's list of heap objects; 0 is an empty sequence.
    heap_object: u32,
}

#[derive(Debug, Clone)]
pub(crate) struct GlobalHeapObjectPlan {
    pub(crate) reference_count: u16,
    pub(crate) data: Vec<u8>,
    pub(crate) nested_refs: Vec<(usize, VLenHeapReference)>,
}

impl GlobalHeapObjectPlan {
    fn plain(reference_count: u16, data: Vec<u8>) -> Self {
        Self {
            reference_count,
            data,
            nested_refs: Vec::new(),
        }
    }
}

/// Where the file's global heap collections sit, for encoding references to their objects.
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapLayout<'a> {
    pub(crate) address: u64,
    pub(crate) collection_offsets: &'a [u64],
    pub(crate) index_offset: u16,
}

impl HeapLayout<'_> {
    /// For sizing passes: references have the same width whatever they point at.
    pub(crate) const PLACEHOLDER: HeapLayout<'static> = HeapLayout {
        address: 0,
        collection_offsets: &[],
        index_offset: 0,
    };

    /// The collection address and object index of a 1-based heap object position.
    fn locate(self, heap_object: u32) -> (u64, u32) {
        let position = (heap_object - 1) as usize;
        let collection = position / GLOBAL_HEAP_MAX_OBJECTS;
        let offset = self
            .collection_offsets
            .get(collection)
            .copied()
            .unwrap_or(0);
        let index = position % GLOBAL_HEAP_MAX_OBJECTS + 1 + usize::from(self.index_offset);
        (self.address + offset, index as u32)
    }
}

#[derive(Debug, Clone)]
struct PlannedAttributes {
    root: Vec<PlannedAttribute>,
    groups: Vec<Vec<PlannedAttribute>>,
    datasets: Vec<Vec<PlannedAttribute>>,
    dataset_vlen_refs: Vec<Option<Vec<VLenHeapReference>>>,
    dataset_fill_heap_refs: Vec<Option<VLenHeapReference>>,
    dataset_region_refs: Vec<Option<Vec<u32>>>,
    dataset_vds_heap_objs: Vec<Option<u32>>,
    heap_objects: Vec<GlobalHeapObjectPlan>,
}

#[derive(Debug, Clone)]
pub(crate) struct GroupHierarchy {
    pub(crate) paths: Vec<String>,
    pub(crate) root_links: Vec<PlannedLink>,
    pub(crate) group_links: Vec<Vec<PlannedLink>>,
    pub(crate) group_ref_counts: Vec<u32>,
    pub(crate) dataset_ref_counts: Vec<u32>,
    pub(crate) datatype_ref_counts: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PlannedLink {
    name: String,
    target: PlannedLinkTarget,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlannedLinkTarget {
    Group(usize),
    Dataset(usize),
    Datatype(usize),
    Soft(usize),
    External(usize),
}

impl PlannedAttribute {
    fn raw_data(&self, heap: HeapLayout<'_>) -> Vec<u8> {
        match &self.raw_data {
            PlannedAttributeRaw::Inline(raw_data) => raw_data.clone(),
            PlannedAttributeRaw::GlobalHeapVLenReferences(refs) => {
                encode_vlen_heap_references(refs, heap)
            }
        }
    }
}

fn encode_vlen_heap_references(refs: &[VLenHeapReference], heap: HeapLayout<'_>) -> Vec<u8> {
    let mut raw_data = Vec::with_capacity(refs.len() * (4 + usize::from(OFFSET_SIZE) + 4));
    for reference in refs {
        if reference.heap_object == 0 {
            // Empty sequence: an all-zero reference, never dereferenced
            // (index 0 is the collection's free-space object).
            raw_data.resize(raw_data.len() + 4 + usize::from(OFFSET_SIZE) + 4, 0);
            continue;
        }
        let (collection_address, index) = heap.locate(reference.heap_object);
        raw_data.extend_from_slice(&reference.sequence_len.to_le_bytes());
        raw_data.extend_from_slice(&collection_address.to_le_bytes());
        raw_data.extend_from_slice(&index.to_le_bytes());
    }
    raw_data
}

/// Validate an HDF5 userblock byte size (`0`, or a power of two `>= 512`).
pub fn validate_userblock_size(userblock_size: u64) -> Result<()> {
    if userblock_size == 0 || (userblock_size >= 512 && userblock_size.is_power_of_two()) {
        return Ok(());
    }
    Err(Error::InvalidDefinition(format!(
        "HDF5 userblock_size must be 0 or a power of 2 >= 512, got {userblock_size}"
    )))
}

trait WriteSeek: Write + Seek {}
impl<T: Write + Seek + ?Sized> WriteSeek for T {}

fn write_hdf5_plan<W: Write + Seek>(
    plan: &Hdf5WritePlan,
    options: WriteOptions,
    sink: &mut W,
) -> Result<()> {
    validate_userblock_size(options.userblock_size)?;
    if options.userblock_size == 0 {
        return write_hdf5_plan_body(plan, options, sink);
    }
    sink.seek(SeekFrom::Start(0))?;
    let _ = pad_sink_to(sink, 0, options.userblock_size)?;
    let mut offset_sink = append::BaseOffsetStream {
        inner: sink,
        base_address: options.userblock_size,
    };
    write_hdf5_plan_body(plan, options, &mut offset_sink)
}

fn write_hdf5_plan_body(
    plan: &Hdf5WritePlan,
    options: WriteOptions,
    sink: &mut dyn WriteSeek,
) -> Result<()> {
    if options.variant != Hdf5Variant::Modern {
        return Err(Error::UnsupportedFeature(format!(
            "unsupported HDF5 variant {:?}",
            options.variant
        )));
    }

    if let Some(hint) = options.alignment {
        hint.validate()?;
    }
    if let Some(dense_cfg) = options.dense_storage {
        dense_cfg.validate()?;
    }
    options.file_space.validate()?;
    if let Some(profile) = options.archival_profile.as_ref() {
        profile.validate_plan(plan, &options)?;
    }
    let track_order = options.track_creation_order;
    let active_alignment = options.alignment.filter(AlignmentHint::is_active);
    let sb_extension = match options.file_space.page_size() {
        Some(page_size) => {
            let ext_addr = align_u64(SUPERBLOCK_V2_SIZE as u64, 8);
            let ext_bytes = file_space::encode_superblock_extension(page_size)?;
            Some((ext_addr, ext_bytes))
        }
        None => None,
    };

    let mut prepared = prepare_datasets(plan, options)?;
    let groups = plan_group_hierarchy(
        &prepared,
        &plan.committed_datatypes,
        &plan.links,
        &plan.groups,
        &plan.group_attributes,
    )?;
    let placeholder_group_addresses = vec![0; groups.paths.len()];
    let placeholder_datatype_addresses = vec![0; plan.committed_datatypes.len()];
    let placeholder_dataset_addresses = vec![0; prepared.len()];
    let committed_index_by_name: std::collections::BTreeMap<&str, usize> = plan
        .committed_datatypes
        .iter()
        .enumerate()
        .map(|(idx, cd)| (cd.name.as_str(), idx))
        .collect();
    let placeholder_targets = object_target_addresses_with_aliases(
        &prepared,
        &placeholder_dataset_addresses,
        &plan.committed_datatypes,
        &placeholder_datatype_addresses,
        &groups,
        &placeholder_group_addresses,
        &plan.links,
    );
    let placeholder_attributes = plan_attributes(plan, &groups, &placeholder_targets)?;
    let root_header_size = encode_group_header_maybe_dense(
        &groups.root_links,
        &placeholder_group_addresses,
        &placeholder_dataset_addresses,
        &placeholder_datatype_addresses,
        &plan.links,
        &placeholder_attributes.root,
        HeapLayout::PLACEHOLDER,
        track_order,
        1,
        options.dense_storage,
        0,
    )?
    .0
    .len();
    let mut next_address = match &sb_extension {
        Some((ext_addr, ext_bytes)) => align_u64(
            checked_add_u64(
                *ext_addr,
                ext_bytes.len() as u64,
                "superblock extension end",
            )?,
            8,
        ),
        None => align_u64(SUPERBLOCK_V2_SIZE as u64, 8),
    };
    let root_address = next_address;
    next_address = align_u64(
        checked_add_u64(
            next_address,
            root_header_size as u64,
            "root object header end",
        )?,
        8,
    );

    let mut group_addresses = Vec::with_capacity(groups.paths.len());
    for ((group_links, attributes), &ref_count) in groups
        .group_links
        .iter()
        .zip(&placeholder_attributes.groups)
        .zip(&groups.group_ref_counts)
    {
        group_addresses.push(next_address);
        let placeholder = encode_group_header_maybe_dense(
            group_links,
            &placeholder_group_addresses,
            &placeholder_dataset_addresses,
            &placeholder_datatype_addresses,
            &plan.links,
            attributes,
            HeapLayout::PLACEHOLDER,
            track_order,
            ref_count,
            options.dense_storage,
            0,
        )?
        .0;
        next_address = align_u64(
            checked_add_u64(
                next_address,
                placeholder.len() as u64,
                "group object header end",
            )?,
            8,
        );
    }

    let mut committed_datatype_addresses = Vec::with_capacity(plan.committed_datatypes.len());
    let mut committed_datatype_emissions = Vec::with_capacity(plan.committed_datatypes.len());
    for (committed, &ref_count) in plan
        .committed_datatypes
        .iter()
        .zip(&groups.datatype_ref_counts)
    {
        let header = encode_committed_datatype_header(&committed.datatype, ref_count)?;
        committed_datatype_addresses.push(next_address);
        next_address = align_u64(
            checked_add_u64(
                next_address,
                header.len() as u64,
                "committed datatype header end",
            )?,
            8,
        );
        committed_datatype_emissions.push(GroupEmission {
            header_address: *committed_datatype_addresses.last().unwrap_or(&0),
            header,
        });
    }

    let mut header_addresses = Vec::with_capacity(prepared.len());
    for ((prepared_dataset, attributes), &ref_count) in prepared
        .iter()
        .zip(&placeholder_attributes.datasets)
        .zip(&groups.dataset_ref_counts)
    {
        header_addresses.push(next_address);
        let committed_addr = prepared_dataset
            .dataset
            .committed_datatype
            .as_deref()
            .and_then(|name| committed_index_by_name.get(name))
            .map(|&idx| committed_datatype_addresses[idx]);
        let eff_idx_fmt = prepared_dataset
            .dataset
            .chunk_index_format
            .unwrap_or(options.chunk_index_format);
        let placeholder_fill_ref = placeholder_attributes
            .dataset_fill_heap_refs
            .get(header_addresses.len() - 1)
            .and_then(Option::as_ref);
        let placeholder_fv = if placeholder_fill_ref.is_some() {
            Some(vec![0u8; 4 + usize::from(OFFSET_SIZE) + 4])
        } else {
            prepared_dataset.dataset.fill_value.clone()
        };
        let placeholder = encode_dataset_header_with_options(
            prepared_dataset,
            attributes,
            0,
            None,
            committed_addr,
            HeapLayout::PLACEHOLDER,
            track_order,
            ref_count,
            eff_idx_fmt,
            None,
            0,
            &options.ext_array_params,
            placeholder_fv.as_deref(),
            options.dense_storage,
            0,
        )?
        .0;
        next_address = align_u64(
            checked_add_u64(
                next_address,
                placeholder.len() as u64,
                "dataset object header end",
            )?,
            8,
        );
    }

    let mut chunk_index_addresses = Vec::with_capacity(prepared.len());
    for prepared_dataset in &prepared {
        if let Some(chunk_index) = &prepared_dataset.chunk_index {
            let eff_idx_fmt = prepared_dataset
                .dataset
                .chunk_index_format
                .unwrap_or(options.chunk_index_format);
            let index_len = compute_chunk_index_byte_size(
                prepared_dataset,
                chunk_index,
                eff_idx_fmt,
                &options.ext_array_params,
            )?;
            if let Some(len) = index_len {
                chunk_index_addresses.push(Some(next_address));
                next_address = align_u64(checked_add_u64(next_address, len, "chunk index end")?, 8);
            } else {
                chunk_index_addresses.push(None);
            }
        } else {
            chunk_index_addresses.push(None);
        }
    }

    let mut dense_blobs: Vec<(u64, Vec<u8>)> = Vec::new();
    let root_dense_base = next_address;
    let (_, root_dense_len) = encode_group_header_maybe_dense(
        &groups.root_links,
        &placeholder_group_addresses,
        &placeholder_dataset_addresses,
        &placeholder_datatype_addresses,
        &plan.links,
        &placeholder_attributes.root,
        HeapLayout::PLACEHOLDER,
        track_order,
        1,
        options.dense_storage,
        root_dense_base,
    )?;
    if !root_dense_len.is_empty() {
        next_address = align_u64(
            checked_add_u64(next_address, root_dense_len.len() as u64, "root dense end")?,
            8,
        );
    }
    let mut group_dense_bases = Vec::with_capacity(groups.paths.len());
    for ((group_links, attributes), &ref_count) in groups
        .group_links
        .iter()
        .zip(&placeholder_attributes.groups)
        .zip(&groups.group_ref_counts)
    {
        let base = next_address;
        group_dense_bases.push(base);
        let (_, dbytes) = encode_group_header_maybe_dense(
            group_links,
            &placeholder_group_addresses,
            &placeholder_dataset_addresses,
            &placeholder_datatype_addresses,
            &plan.links,
            attributes,
            HeapLayout::PLACEHOLDER,
            track_order,
            ref_count,
            options.dense_storage,
            base,
        )?;
        if !dbytes.is_empty() {
            next_address = align_u64(
                checked_add_u64(next_address, dbytes.len() as u64, "group dense end")?,
                8,
            );
        }
    }
    let mut ds_dense_bases = Vec::with_capacity(prepared.len());
    for attributes in &placeholder_attributes.datasets {
        let base = next_address;
        ds_dense_bases.push(base);
        if let Some(cfg) = options.dense_storage {
            if attributes.len() > cfg.max_compact_attrs {
                let (_, dbytes) = build_dense_attrs_for_object(
                    attributes,
                    HeapLayout::PLACEHOLDER,
                    track_order,
                    cfg,
                    base,
                )?;
                if !dbytes.is_empty() {
                    next_address = align_u64(
                        checked_add_u64(next_address, dbytes.len() as u64, "dataset dense end")?,
                        8,
                    );
                }
            }
        }
    }

    let target_addresses = object_target_addresses_with_aliases(
        &prepared,
        &header_addresses,
        &plan.committed_datatypes,
        &committed_datatype_addresses,
        &groups,
        &group_addresses,
        &plan.links,
    );
    resolve_object_reference_datasets(&mut prepared, &target_addresses)?;
    let planned_attributes = plan_attributes(plan, &groups, &target_addresses)?;

    let mut global_heap = encode_global_heap(&planned_attributes.heap_objects)?;
    let has_vlen_or_region_refs = planned_attributes
        .dataset_vlen_refs
        .iter()
        .any(Option::is_some)
        || planned_attributes
            .dataset_fill_heap_refs
            .iter()
            .any(Option::is_some)
        || planned_attributes
            .dataset_region_refs
            .iter()
            .any(Option::is_some);
    let front_heap_address = if options.file_space.is_page() && !has_vlen_or_region_refs {
        let addr = if global_heap.bytes.is_empty() {
            0
        } else {
            next_address
        };
        if !global_heap.bytes.is_empty() {
            next_address = align_u64(
                checked_add_u64(
                    next_address,
                    global_heap.bytes.len() as u64,
                    "front global heap end",
                )?,
                8,
            );
        }
        Some(addr)
    } else {
        None
    };
    let data_start_address = file_space::align_metadata_end_for_strategy(
        AlignmentHint::align_metadata_end(next_address, options.meta_block_size)?,
        options.file_space,
    );
    let DataHeapLayout {
        data_addresses,
        chunk_addresses,
        heap_address,
        eof_address,
    } = stabilize_vlen_dataset_storage(
        &mut prepared,
        &planned_attributes,
        data_start_address,
        &global_heap,
        active_alignment,
        options.file_space,
        front_heap_address,
    )?;
    global_heap.patch_nested_refs(heap_address);
    let heap = global_heap.layout(heap_address);

    let (mut root_header, root_dense) = encode_group_header_maybe_dense(
        &groups.root_links,
        &group_addresses,
        &header_addresses,
        &committed_datatype_addresses,
        &plan.links,
        &planned_attributes.root,
        heap,
        track_order,
        1,
        options.dense_storage,
        root_dense_base,
    )?;
    patch_ohdr_continuation_address(&mut root_header, root_address);
    if !root_dense.is_empty() {
        dense_blobs.push((root_dense_base, root_dense));
    }

    let mut group_emissions = Vec::with_capacity(groups.paths.len());
    for ((((group_links, attributes), header_address), &ref_count), &dbase) in groups
        .group_links
        .iter()
        .zip(&planned_attributes.groups)
        .zip(group_addresses.iter().copied())
        .zip(&groups.group_ref_counts)
        .zip(&group_dense_bases)
    {
        let (mut header, gdense) = encode_group_header_maybe_dense(
            group_links,
            &group_addresses,
            &header_addresses,
            &committed_datatype_addresses,
            &plan.links,
            attributes,
            heap,
            track_order,
            ref_count,
            options.dense_storage,
            dbase,
        )?;
        patch_ohdr_continuation_address(&mut header, header_address);
        if !gdense.is_empty() {
            dense_blobs.push((dbase, gdense));
        }
        group_emissions.push(GroupEmission {
            header_address,
            header,
        });
    }

    let mut emissions = Vec::with_capacity(prepared.len());
    // Consume `prepared` so each dataset's storage bytes move into the emission
    // instead of being cloned.
    for (
        (
            (
                (
                    (
                        (((prepared_dataset, attributes), vds_heap_obj), fill_heap_ref),
                        header_address,
                    ),
                    data_address,
                ),
                chunk_index_address,
            ),
            ds_chunk_addrs,
        ),
        (&ref_count, &dbase),
    ) in prepared
        .into_iter()
        .zip(&planned_attributes.datasets)
        .zip(&planned_attributes.dataset_vds_heap_objs)
        .zip(&planned_attributes.dataset_fill_heap_refs)
        .zip(header_addresses.iter().copied())
        .zip(data_addresses.iter().copied())
        .zip(chunk_index_addresses.iter().copied())
        .zip(chunk_addresses)
        .zip(groups.dataset_ref_counts.iter().zip(&ds_dense_bases))
    {
        let eff_idx_fmt = prepared_dataset
            .dataset
            .chunk_index_format
            .unwrap_or(options.chunk_index_format);
        // Chunked datasets with a separate index point at the index address;
        // SingleChunk and Implicit point directly at `data_address`.
        let layout_address = chunk_index_address.unwrap_or(data_address);
        let committed_addr = prepared_dataset
            .dataset
            .committed_datatype
            .as_deref()
            .and_then(|name| committed_index_by_name.get(name))
            .map(|&idx| committed_datatype_addresses[idx]);
        let (single_filtered_size, single_filter_mask) = if matches!(
            eff_idx_fmt,
            ChunkIndexFormat::V4SingleChunk | ChunkIndexFormat::V5SingleChunk
        ) {
            prepared_dataset
                .chunk_index
                .as_ref()
                .and_then(|ci| ci.chunks.first())
                .map_or((None, 0), |c| (Some(c.size), c.filter_mask))
        } else {
            (None, 0)
        };
        let resolved_fv = fill_heap_ref
            .as_ref()
            .map(|r| encode_vlen_heap_references(std::slice::from_ref(r), heap));
        let eff_fv = resolved_fv
            .as_deref()
            .or(prepared_dataset.dataset.fill_value.as_deref());
        let (mut header, ddense) = encode_dataset_header_with_options(
            &prepared_dataset,
            attributes,
            layout_address,
            *vds_heap_obj,
            committed_addr,
            heap,
            track_order,
            ref_count,
            eff_idx_fmt,
            single_filtered_size,
            single_filter_mask,
            &options.ext_array_params,
            eff_fv,
            options.dense_storage,
            dbase,
        )?;
        patch_ohdr_continuation_address(&mut header, header_address);
        if !ddense.is_empty() {
            dense_blobs.push((dbase, ddense));
        }
        let (chunk_index, aligned_chunks) = if let (Some(chunk_index), Some(address)) =
            (&prepared_dataset.chunk_index, chunk_index_address)
        {
            if let Some(abs_addrs) = ds_chunk_addrs {
                let nodes = encode_chunk_index_with_format(
                    eff_idx_fmt,
                    &prepared_dataset,
                    chunk_index,
                    address,
                    Some(&abs_addrs),
                    data_address,
                    &options.ext_array_params,
                )?;
                let spans = chunk_index
                    .chunks
                    .iter()
                    .zip(abs_addrs)
                    .map(|(entry, addr)| (entry.relative_address, entry.size as usize, addr))
                    .collect();
                (Some(ChunkIndexEmission { address, nodes }), spans)
            } else {
                (
                    Some(ChunkIndexEmission {
                        address,
                        nodes: encode_chunk_index_with_format(
                            eff_idx_fmt,
                            &prepared_dataset,
                            chunk_index,
                            address,
                            None,
                            data_address,
                            &options.ext_array_params,
                        )?,
                    }),
                    Vec::new(),
                )
            }
        } else {
            (None, Vec::new())
        };
        emissions.push(DatasetEmission {
            dataset: prepared_dataset.dataset,
            storage: prepared_dataset.storage,
            header_address,
            data_address,
            header,
            chunk_index,
            aligned_chunks,
        });
    }

    // Stream sections directly to `sink` without materializing a single
    // full-file `Vec<u8>`.
    sink.seek(SeekFrom::Start(0))?;
    let sb = match &sb_extension {
        Some((ext_addr, _)) => {
            encode_superblock_with_version(3, 0, *ext_addr, root_address, eof_address)
        }
        None => encode_superblock_v2(root_address, eof_address),
    };
    sink.write_all(&sb)?;
    let mut written = u64::try_from(sb.len())
        .map_err(|_| Error::InvalidDefinition("superblock length overflow".into()))?;

    if let Some((ext_addr, ext_bytes)) = &sb_extension {
        written = pad_sink_to(sink, written, *ext_addr)?;
        sink.write_all(ext_bytes)?;
        written = checked_add_u64(
            written,
            u64::try_from(ext_bytes.len())
                .map_err(|_| Error::InvalidDefinition("superblock extension overflow".into()))?,
            "superblock extension end",
        )?;
    }

    written = pad_sink_to(sink, written, root_address)?;
    sink.write_all(&root_header)?;
    written = checked_add_u64(
        written,
        u64::try_from(root_header.len())
            .map_err(|_| Error::InvalidDefinition("root header length overflow".into()))?,
        "root header end",
    )?;

    for emission in &group_emissions {
        written = pad_sink_to(sink, written, emission.header_address)?;
        sink.write_all(&emission.header)?;
        written = checked_add_u64(
            written,
            u64::try_from(emission.header.len())
                .map_err(|_| Error::InvalidDefinition("group header length overflow".into()))?,
            "group header end",
        )?;
    }

    for emission in &committed_datatype_emissions {
        written = pad_sink_to(sink, written, emission.header_address)?;
        sink.write_all(&emission.header)?;
        written = checked_add_u64(
            written,
            u64::try_from(emission.header.len()).map_err(|_| {
                Error::InvalidDefinition("committed datatype header length overflow".into())
            })?,
            "committed datatype header end",
        )?;
    }

    for emission in &emissions {
        written = pad_sink_to(sink, written, emission.header_address)?;
        sink.write_all(&emission.header)?;
        written = checked_add_u64(
            written,
            u64::try_from(emission.header.len())
                .map_err(|_| Error::InvalidDefinition("dataset header length overflow".into()))?,
            "dataset header end",
        )?;
    }

    for emission in &emissions {
        if let Some(chunk_index) = &emission.chunk_index {
            written = pad_sink_to(sink, written, chunk_index.address)?;
            sink.write_all(&chunk_index.nodes)?;
            written = checked_add_u64(
                written,
                u64::try_from(chunk_index.nodes.len())
                    .map_err(|_| Error::InvalidDefinition("chunk index length overflow".into()))?,
                "chunk index end",
            )?;
        }
    }

    dense_blobs.sort_by_key(|(addr, _)| *addr);
    for (addr, bytes) in &dense_blobs {
        written = pad_sink_to(sink, written, *addr)?;
        sink.write_all(bytes)?;
        written = checked_add_u64(
            written,
            u64::try_from(bytes.len())
                .map_err(|_| Error::InvalidDefinition("dense metadata region overflow".into()))?,
            "dense metadata region end",
        )?;
    }

    if front_heap_address.is_some() && !global_heap.bytes.is_empty() {
        written = pad_sink_to(sink, written, heap_address)?;
        sink.write_all(&global_heap.bytes)?;
        written = checked_add_u64(
            written,
            u64::try_from(global_heap.bytes.len())
                .map_err(|_| Error::InvalidDefinition("global heap length overflow".into()))?,
            "global heap end",
        )?;
    }

    for emission in &emissions {
        if !matches!(
            emission.dataset.layout,
            PlannedLayout::Compact | PlannedLayout::Virtual(_)
        ) {
            match &emission.storage {
                PreparedStorage::Buffered(raw_data) => {
                    if !emission.aligned_chunks.is_empty() {
                        for &(raw_offset, len, abs_addr) in &emission.aligned_chunks {
                            let start = checked_usize(raw_offset, "aligned chunk offset")?;
                            written = pad_sink_to(sink, written, abs_addr)?;
                            sink.write_all(&raw_data[start..start + len])?;
                            written = checked_add_u64(
                                written,
                                u64::try_from(len).map_err(|_| {
                                    Error::InvalidDefinition("aligned chunk length overflow".into())
                                })?,
                                "aligned chunk end",
                            )?;
                        }
                    } else {
                        written = pad_sink_to(sink, written, emission.data_address)?;
                        sink.write_all(raw_data)?;
                        written = checked_add_u64(
                            written,
                            u64::try_from(raw_data.len()).map_err(|_| {
                                Error::InvalidDefinition("dataset data length overflow".into())
                            })?,
                            "dataset data end",
                        )?;
                    }
                }
                PreparedStorage::StreamUnfilteredChunks {
                    raw_data,
                    element_size,
                    ..
                } => {
                    if let PlannedLayout::Chunked { chunk_shape } = &emission.dataset.layout {
                        written = stream_unfiltered_chunks_to_sink(
                            sink,
                            written,
                            emission.data_address,
                            &emission.aligned_chunks,
                            raw_data,
                            &emission.dataset.shape,
                            chunk_shape,
                            *element_size,
                            emission.dataset.fill_value.as_deref(),
                        )?;
                    }
                }
            }
        }
    }

    if front_heap_address.is_none() && !global_heap.bytes.is_empty() {
        written = pad_sink_to(sink, written, heap_address)?;
        sink.write_all(&global_heap.bytes)?;
        written = checked_add_u64(
            written,
            u64::try_from(global_heap.bytes.len())
                .map_err(|_| Error::InvalidDefinition("global heap length overflow".into()))?,
            "global heap end",
        )?;
    }

    let _ = pad_sink_to(sink, written, eof_address)?;
    Ok(())
}

#[derive(Debug)]
struct PreparedDataset<'a> {
    dataset: &'a DatasetBuilder,
    filters: Vec<FilterDescription>,
    deflate_profile: DeflateProfile,
    storage: PreparedStorage<'a>,
    data_size: u64,
    chunk_index: Option<PreparedChunkIndex>,
    fill_time: FillTime,
    alloc_time: AllocTime,
}

/// The chunks of a chunked dataset, indexed on disk by a version-1 B-tree.
///
/// Every chunked dataset uses a version-3 layout message with a v1 B-tree
/// index, whatever its filters or maximum dimensions. That is the encoding
/// netcdf-c and libhdf5 produce at their default format bounds, and the one
/// every HDF5 reader supports; the v4 layout's newer indexes (implicit,
/// single chunk, fixed array, v2 B-tree) are not, e.g. netcdf-java misreads
/// them.
#[derive(Debug)]
struct PreparedChunkIndex {
    /// Chunk dimensions in elements, one per dataset dimension.
    chunk_shape: Vec<u64>,
    /// Chunks in row-major grid order, which is the B-tree key order.
    chunks: Vec<PreparedChunkIndexEntry>,
}

#[derive(Debug)]
struct PreparedChunkIndexEntry {
    relative_address: u64,
    /// Stored (post-filter) chunk byte length (64-bit for HDF5 2.0 v4/v5 layouts).
    size: u64,
    filter_mask: u32,
    /// Chunk grid coordinates (one per dataset dimension).
    scaled_offsets: Vec<u64>,
}

#[derive(Debug, Clone)]
struct DataHeapLayout {
    data_addresses: Vec<u64>,
    chunk_addresses: Vec<Option<Vec<u64>>>,
    heap_address: u64,
    eof_address: u64,
}

fn prepare_datasets(
    plan: &Hdf5WritePlan,
    options: WriteOptions,
) -> Result<Vec<PreparedDataset<'_>>> {
    plan.validate()?;
    let mut prepared = Vec::with_capacity(plan.datasets.len());
    for dataset in &plan.datasets {
        let element_size = datatype_element_size(&dataset.datatype)?;
        let filters = validate_writer_filters(dataset, element_size)?;
        let deflate_profile = dataset.deflate_profile.unwrap_or(options.deflate_profile);
        let fill_time = dataset.fill_time.unwrap_or(plan.default_fill_time);
        let alloc_time = dataset.alloc_time.unwrap_or(match dataset.layout {
            PlannedLayout::Compact => AllocTime::Early,
            PlannedLayout::Contiguous => AllocTime::Late,
            PlannedLayout::Chunked { .. } | PlannedLayout::Virtual(_) => AllocTime::Incremental,
        });
        let expected = expected_data_len(&dataset.shape, element_size)?;
        let (storage, chunk_index) = if matches!(dataset.layout, PlannedLayout::Virtual(_)) {
            (PreparedStorage::Buffered(Cow::Owned(Vec::new())), None)
        } else if let Some(values) = &dataset.vlen_string_values {
            let refs = vlen_string_heap_references(&dataset.name, values, None)?;
            let raw_data = encode_vlen_heap_references(&refs, HeapLayout::PLACEHOLDER);
            if raw_data.len() != expected {
                return Err(Error::InvalidDefinition(format!(
                    "dataset '{}' expects {expected} vlen reference bytes, got {}",
                    dataset.name,
                    raw_data.len()
                )));
            }
            prepare_raw_dataset_storage(
                Cow::Owned(raw_data),
                &dataset.shape,
                &dataset.layout,
                &filters,
                None,
                element_size,
                deflate_profile,
            )?
        } else if let Some(values) = &dataset.vlen_sequence_values {
            let Datatype::VarLen {
                base,
                kind: VarLenKind::Sequence,
                ..
            } = &dataset.datatype
            else {
                return Err(Error::InvalidDefinition(format!(
                    "dataset '{}' vlen sequence values require a sequence datatype",
                    dataset.name
                )));
            };
            validate_vlen_sequence_base(base)?;
            let base_size = datatype_element_size(base)?;
            let refs = vlen_sequence_heap_references(&dataset.name, values, base_size, None)?;
            let raw_data = encode_vlen_heap_references(&refs, HeapLayout::PLACEHOLDER);
            if raw_data.len() != expected {
                return Err(Error::InvalidDefinition(format!(
                    "dataset '{}' expects {expected} vlen reference bytes, got {}",
                    dataset.name,
                    raw_data.len()
                )));
            }
            prepare_raw_dataset_storage(
                Cow::Owned(raw_data),
                &dataset.shape,
                &dataset.layout,
                &filters,
                None,
                element_size,
                deflate_profile,
            )?
        } else if let Some(rows) = &dataset.vlen_nested_strings {
            let refs = nested_vlen_string_heap_references(&dataset.name, rows, None)?;
            let raw_data = encode_vlen_heap_references(&refs, HeapLayout::PLACEHOLDER);
            prepare_raw_dataset_storage(
                Cow::Owned(raw_data),
                &dataset.shape,
                &dataset.layout,
                &filters,
                None,
                element_size,
                deflate_profile,
            )?
        } else if let Some(rows) = &dataset.vlen_nested_sequences {
            let Datatype::VarLen { base, .. } = &dataset.datatype else {
                return Err(Error::InvalidDefinition(format!(
                    "dataset '{}' nested vlen sequence values require nested VarLen datatype",
                    dataset.name
                )));
            };
            let Datatype::VarLen {
                base: inner_base, ..
            } = base.as_ref()
            else {
                return Err(Error::InvalidDefinition(format!(
                    "dataset '{}' nested vlen sequence values require VarLen<VarLen<T>>",
                    dataset.name
                )));
            };
            let inner_size = datatype_element_size(inner_base)?;
            let refs = nested_vlen_sequence_heap_references(&dataset.name, rows, inner_size, None)?;
            let raw_data = encode_vlen_heap_references(&refs, HeapLayout::PLACEHOLDER);
            prepare_raw_dataset_storage(
                Cow::Owned(raw_data),
                &dataset.shape,
                &dataset.layout,
                &filters,
                None,
                element_size,
                deflate_profile,
            )?
        } else if let Some(targets) = &dataset.object_reference_targets {
            if dataset.fill_value.is_some() {
                return Err(Error::InvalidDefinition(format!(
                    "dataset '{}' cannot combine object references with a fill value",
                    dataset.name
                )));
            }
            let raw_data = vec![0u8; targets.len().saturating_mul(8)];
            prepare_raw_dataset_storage(
                Cow::Owned(raw_data),
                &dataset.shape,
                &dataset.layout,
                &filters,
                None,
                element_size,
                deflate_profile,
            )?
        } else if let Some(targets) = &dataset.region_reference_targets {
            if dataset.fill_value.is_some() {
                return Err(Error::InvalidDefinition(format!(
                    "dataset '{}' cannot combine region references with a fill value",
                    dataset.name
                )));
            }
            let raw_data = vec![0u8; targets.len().saturating_mul(12)];
            prepare_raw_dataset_storage(
                Cow::Owned(raw_data),
                &dataset.shape,
                &dataset.layout,
                &filters,
                None,
                element_size,
                deflate_profile,
            )?
        } else if let Some(raw_data) = dataset.raw_data.as_deref() {
            if raw_data.len() != expected {
                return Err(Error::InvalidDefinition(format!(
                    "dataset '{}' expects {expected} data bytes, got {}",
                    dataset.name,
                    raw_data.len()
                )));
            }
            prepare_raw_dataset_storage(
                Cow::Borrowed(raw_data),
                &dataset.shape,
                &dataset.layout,
                &filters,
                dataset.fill_value.as_deref(),
                element_size,
                deflate_profile,
            )?
        } else if dataset.fill_value.is_some() || fill_time == FillTime::Never {
            if matches!(dataset.layout, PlannedLayout::Compact)
                || (alloc_time == AllocTime::Early
                    && fill_time == FillTime::Always
                    && !dataset.shape.contains(&0))
            {
                let filled = streaming::make_fill_buffer(
                    expected,
                    dataset.fill_value.as_deref(),
                    element_size,
                );
                prepare_raw_dataset_storage(
                    Cow::Owned(filled),
                    &dataset.shape,
                    &dataset.layout,
                    &filters,
                    dataset.fill_value.as_deref(),
                    element_size,
                    deflate_profile,
                )?
            } else {
                (PreparedStorage::Buffered(Cow::Owned(Vec::new())), None)
            }
        } else {
            return Err(Error::InvalidDefinition(format!(
                "dataset '{}' has no raw data for binary emission",
                dataset.name
            )));
        };
        let data_size = u64::try_from(storage.len()).map_err(|_| {
            Error::InvalidDefinition(format!(
                "dataset '{}' storage byte length exceeds u64 capacity",
                dataset.name
            ))
        })?;

        prepared.push(PreparedDataset {
            dataset,
            filters,
            deflate_profile,
            storage,
            data_size,
            chunk_index,
            fill_time,
            alloc_time,
        });
    }
    Ok(prepared)
}

fn prepare_raw_dataset_storage<'a>(
    raw_data: Cow<'a, [u8]>,
    shape: &[u64],
    layout: &PlannedLayout,
    filters: &[FilterDescription],
    fill_value: Option<&[u8]>,
    element_size: usize,
    deflate_profile: DeflateProfile,
) -> Result<(PreparedStorage<'a>, Option<PreparedChunkIndex>)> {
    match layout {
        PlannedLayout::Contiguous | PlannedLayout::Compact | PlannedLayout::Virtual(_) => {
            Ok((PreparedStorage::Buffered(raw_data), None))
        }
        PlannedLayout::Chunked { chunk_shape } => {
            if filters.is_empty() {
                let total_bytes = unfiltered_chunked_total_bytes(shape, chunk_shape, element_size)?;
                let index = unfiltered_chunk_index(shape, chunk_shape, element_size)?;
                Ok((
                    PreparedStorage::StreamUnfilteredChunks {
                        raw_data,
                        element_size,
                        total_bytes,
                    },
                    index,
                ))
            } else {
                let (storage, index) = filtered_chunk_storage_data(
                    raw_data.as_ref(),
                    shape,
                    chunk_shape,
                    element_size,
                    filters,
                    fill_value,
                    deflate_profile,
                )?;
                Ok((PreparedStorage::Buffered(Cow::Owned(storage)), index))
            }
        }
    }
}

fn stabilize_vlen_dataset_storage(
    prepared: &mut [PreparedDataset<'_>],
    planned_attributes: &PlannedAttributes,
    data_start_address: u64,
    heap: &EncodedGlobalHeap,
    alignment: Option<AlignmentHint>,
    file_space: FileSpaceStrategy,
    front_heap_address: Option<u64>,
) -> Result<DataHeapLayout> {
    // Dataset regions and aligned per-chunk slots only ever grow: a compressed
    // VLen dataset whose size oscillates with the (address-dependent) heap
    // references keeps the largest region/chunk seen, so iteration is monotone
    // and guaranteed non-overlapping even when one chunk grows while another shrinks.
    let mut reserved: Vec<usize> = prepared.iter().map(|p| p.storage.len()).collect();
    let per_chunk_placement = alignment.is_some() || file_space.is_page();
    let mut chunk_reserved: Vec<Option<Vec<u64>>> = if per_chunk_placement {
        prepared
            .iter()
            .map(|p| {
                p.chunk_index
                    .as_ref()
                    .map(|ci| ci.chunks.iter().map(|c| c.size).collect())
            })
            .collect()
    } else {
        vec![None; prepared.len()]
    };
    let mut layout = compute_data_heap_layout(
        prepared,
        &reserved,
        &chunk_reserved,
        data_start_address,
        &heap.bytes,
        alignment,
        file_space,
        front_heap_address,
    )?;
    for _ in 0..STABILIZE_MAX_ITERATIONS {
        let mut region_grew = false;
        for ((((prepared_dataset, refs), region_refs), reserve), c_reserve) in prepared
            .iter_mut()
            .zip(&planned_attributes.dataset_vlen_refs)
            .zip(&planned_attributes.dataset_region_refs)
            .zip(reserved.iter_mut())
            .zip(chunk_reserved.iter_mut())
        {
            let (storage, chunk_index) = if let Some(refs) = refs {
                dataset_vlen_storage_data(
                    prepared_dataset.dataset,
                    refs,
                    heap.layout(layout.heap_address),
                    &prepared_dataset.filters,
                    prepared_dataset.deflate_profile,
                )?
            } else if let Some(region_objs) = region_refs {
                let raw = links::encode_region_reference_entries(
                    region_objs,
                    heap.layout(layout.heap_address),
                );
                let element_size = datatype_element_size(&prepared_dataset.dataset.datatype)?;
                prepare_raw_dataset_storage(
                    Cow::Owned(raw),
                    &prepared_dataset.dataset.shape,
                    &prepared_dataset.dataset.layout,
                    &prepared_dataset.filters,
                    None,
                    element_size,
                    prepared_dataset.deflate_profile,
                )?
            } else {
                continue;
            };
            let old_chunk_count = prepared_dataset
                .chunk_index
                .as_ref()
                .map(|chunk_index| chunk_index.chunks.len());
            let data_size = u64::try_from(storage.len()).map_err(|_| {
                Error::InvalidDefinition(format!(
                    "dataset '{}' storage byte length exceeds u64 capacity",
                    prepared_dataset.dataset.name
                ))
            })?;
            let new_chunk_count = chunk_index
                .as_ref()
                .map(|chunk_index| chunk_index.chunks.len());
            if old_chunk_count != new_chunk_count {
                return Err(Error::InvalidDefinition(format!(
                    "dataset '{}' changed filtered chunk index cardinality during VLen address stabilization",
                    prepared_dataset.dataset.name
                )));
            }
            if let (Some(slots), Some(ci)) = (c_reserve.as_mut(), chunk_index.as_ref()) {
                for (slot, chunk) in slots.iter_mut().zip(&ci.chunks) {
                    if chunk.size > *slot {
                        *slot = chunk.size;
                        region_grew = true;
                    }
                }
            }
            prepared_dataset.storage = storage;
            prepared_dataset.data_size = data_size;
            prepared_dataset.chunk_index = chunk_index;
            let new_len = prepared_dataset.storage.len();
            if new_len > *reserve {
                *reserve = new_len;
                region_grew = true;
            }
        }
        if !region_grew {
            return Ok(layout);
        }
        layout = compute_data_heap_layout(
            prepared,
            &reserved,
            &chunk_reserved,
            data_start_address,
            &heap.bytes,
            alignment,
            file_space,
            front_heap_address,
        )?;
    }

    Err(Error::InvalidDefinition(
        "HDF5 VLen dataset storage did not stabilize after repeated address planning".into(),
    ))
}

/// Upper bound on VLen address-stabilization passes; regions grow monotonically
/// and are bounded by the compressed size, so this is only a safety net.
const STABILIZE_MAX_ITERATIONS: usize = 64;

#[expect(
    clippy::too_many_arguments,
    reason = "computes raw-data, chunk, global-heap, and EOF addresses across alignment and paged file-space modes"
)]
fn compute_data_heap_layout(
    prepared: &[PreparedDataset<'_>],
    reserved: &[usize],
    chunk_reserved: &[Option<Vec<u64>>],
    data_start_address: u64,
    heap: &[u8],
    alignment: Option<AlignmentHint>,
    file_space: FileSpaceStrategy,
    front_heap_address: Option<u64>,
) -> Result<DataHeapLayout> {
    let mut next_address = data_start_address;
    let mut data_addresses = Vec::with_capacity(prepared.len());
    let mut chunk_addresses = Vec::with_capacity(prepared.len());
    let page_size = file_space.page_size();
    let per_chunk_placement = alignment.is_some() || page_size.is_some();
    for ((prepared_dataset, &region_len), c_reserve) in
        prepared.iter().zip(reserved).zip(chunk_reserved)
    {
        if matches!(
            prepared_dataset.dataset.layout,
            PlannedLayout::Compact | PlannedLayout::Virtual(_)
        ) {
            data_addresses.push(next_address);
            chunk_addresses.push(None);
            continue;
        }
        if let (true, Some(chunk_index)) = (per_chunk_placement, &prepared_dataset.chunk_index) {
            let mut addrs = Vec::with_capacity(chunk_index.chunks.len());
            let mut ds_addr = next_address;
            for (idx, chunk) in chunk_index.chunks.iter().enumerate() {
                let slot_size = c_reserve
                    .as_deref()
                    .and_then(|s| s.get(idx).copied())
                    .unwrap_or(chunk.size);
                let chunk_addr = file_space::align_and_place_allocation(
                    next_address,
                    slot_size,
                    alignment,
                    page_size,
                )?;
                if idx == 0 {
                    ds_addr = chunk_addr;
                }
                addrs.push(chunk_addr);
                next_address = align_u64(
                    checked_add_u64(chunk_addr, slot_size, "aligned chunk end")?,
                    8,
                );
            }
            data_addresses.push(ds_addr);
            chunk_addresses.push(Some(addrs));
        } else {
            let start = file_space::align_and_place_allocation(
                next_address,
                region_len as u64,
                alignment,
                page_size,
            )?;
            data_addresses.push(start);
            chunk_addresses.push(None);
            next_address = align_u64(
                checked_add_u64(start, region_len as u64, "dataset raw data end")?,
                8,
            );
        }
    }

    let (heap_address, end_address) = if let Some(addr) = front_heap_address {
        (addr, next_address)
    } else if heap.is_empty() {
        (0, next_address)
    } else {
        let addr = match page_size {
            Some(ps) => align_u64(next_address, ps),
            None => next_address,
        };
        let end = checked_add_u64(addr, heap.len() as u64, "global heap end")?;
        (addr, end)
    };
    let eof_address = file_space::align_eof_for_strategy(end_address, file_space);
    Ok(DataHeapLayout {
        data_addresses,
        chunk_addresses,
        heap_address,
        eof_address,
    })
}

fn plan_group_hierarchy(
    prepared: &[PreparedDataset<'_>],
    committed_datatypes: &[CommittedDatatypeBuilder],
    explicit_links: &[LinkBuilder],
    explicit_groups: &[String],
    group_attributes: &[GroupAttributeBuilder],
) -> Result<GroupHierarchy> {
    let names: Vec<&str> = prepared.iter().map(|p| p.dataset.name.as_str()).collect();
    let dt_names: Vec<&str> = committed_datatypes
        .iter()
        .map(|c| c.name.as_str())
        .collect();
    let mut hierarchy = plan_group_hierarchy_with_datatypes(
        &names,
        &dt_names,
        explicit_links,
        explicit_groups,
        group_attributes,
    )?;
    let group_index_by_name: std::collections::BTreeMap<&str, usize> = hierarchy
        .paths
        .iter()
        .enumerate()
        .map(|(idx, p)| (p.as_str(), idx))
        .collect();
    let dataset_index_by_name: std::collections::BTreeMap<&str, usize> =
        names.iter().enumerate().map(|(idx, &n)| (n, idx)).collect();
    let datatype_index_by_name: std::collections::BTreeMap<&str, usize> = dt_names
        .iter()
        .enumerate()
        .map(|(idx, &n)| (n, idx))
        .collect();

    let mut root_names: std::collections::BTreeSet<String> = hierarchy
        .root_links
        .iter()
        .map(|l| l.name.clone())
        .collect();
    let mut group_names: Vec<std::collections::BTreeSet<String>> = hierarchy
        .group_links
        .iter()
        .map(|links| links.iter().map(|l| l.name.clone()).collect())
        .collect();

    for (link_idx, link) in explicit_links.iter().enumerate() {
        let target = match link {
            LinkBuilder::Hard { target_path, .. } => {
                if let Some(&g_idx) = group_index_by_name.get(target_path.as_str()) {
                    hierarchy.group_ref_counts[g_idx] = hierarchy.group_ref_counts[g_idx]
                        .checked_add(1)
                        .ok_or_else(|| {
                            Error::InvalidDefinition("group reference count overflow".into())
                        })?;
                    PlannedLinkTarget::Group(g_idx)
                } else if let Some(&d_idx) = dataset_index_by_name.get(target_path.as_str()) {
                    hierarchy.dataset_ref_counts[d_idx] = hierarchy.dataset_ref_counts[d_idx]
                        .checked_add(1)
                        .ok_or_else(|| {
                            Error::InvalidDefinition("dataset reference count overflow".into())
                        })?;
                    PlannedLinkTarget::Dataset(d_idx)
                } else if let Some(&t_idx) = datatype_index_by_name.get(target_path.as_str()) {
                    hierarchy.datatype_ref_counts[t_idx] = hierarchy.datatype_ref_counts[t_idx]
                        .checked_add(1)
                        .ok_or_else(|| {
                            Error::InvalidDefinition("datatype reference count overflow".into())
                        })?;
                    PlannedLinkTarget::Datatype(t_idx)
                } else {
                    return Err(Error::InvalidDefinition(format!(
                        "hard link '{}' targets unknown HDF5 object '{target_path}'",
                        link.link_path()
                    )));
                }
            }
            LinkBuilder::Soft { .. } => PlannedLinkTarget::Soft(link_idx),
            LinkBuilder::External { .. } => PlannedLinkTarget::External(link_idx),
        };
        let planned = PlannedLink {
            name: path_basename(link.link_path()).to_string(),
            target,
        };
        if let Some(parent) = parent_path(link.link_path()) {
            let parent_idx = group_index_by_name[parent];
            push_group_link(
                &mut hierarchy.group_links[parent_idx],
                &mut group_names[parent_idx],
                planned,
            )?;
        } else {
            push_group_link(&mut hierarchy.root_links, &mut root_names, planned)?;
        }
    }
    Ok(hierarchy)
}

pub(crate) fn plan_group_hierarchy_from_meta(
    dataset_names: &[&str],
    group_attributes: &[GroupAttributeBuilder],
    explicit_groups: &[String],
) -> Result<GroupHierarchy> {
    plan_group_hierarchy_with_datatypes(dataset_names, &[], &[], explicit_groups, group_attributes)
}

pub(crate) fn insert_group_ancestors(
    group_paths: &mut std::collections::BTreeSet<String>,
    group_path: &str,
) {
    let mut path = Some(group_path);
    while let Some(gp) = path {
        group_paths.insert(gp.to_string());
        path = parent_path(gp);
    }
}

fn plan_group_hierarchy_with_datatypes(
    dataset_names: &[&str],
    committed_type_names: &[&str],
    explicit_links: &[LinkBuilder],
    explicit_groups: &[String],
    group_attributes: &[GroupAttributeBuilder],
) -> Result<GroupHierarchy> {
    let mut group_paths = std::collections::BTreeSet::new();
    for &name in dataset_names.iter().chain(committed_type_names.iter()) {
        if let Some(parent) = parent_path(name) {
            insert_group_ancestors(&mut group_paths, parent);
        }
    }
    for link in explicit_links {
        if let Some(parent) = parent_path(link.link_path()) {
            insert_group_ancestors(&mut group_paths, parent);
        }
    }
    for group_path in explicit_groups {
        insert_group_ancestors(&mut group_paths, group_path.as_str());
    }
    for group_attribute in group_attributes {
        insert_group_ancestors(&mut group_paths, group_attribute.path.as_str());
    }

    for &name in dataset_names {
        if group_paths.contains(name) {
            return Err(Error::InvalidDefinition(format!(
                "dataset '{name}' conflicts with an implicit HDF5 group at the same path"
            )));
        }
    }
    for &name in committed_type_names {
        if group_paths.contains(name) {
            return Err(Error::InvalidDefinition(format!(
                "committed datatype '{name}' conflicts with an implicit HDF5 group at the same path"
            )));
        }
    }

    let paths: Vec<_> = group_paths.into_iter().collect();
    let group_indices: std::collections::BTreeMap<_, _> = paths
        .iter()
        .enumerate()
        .map(|(index, path)| (path.as_str(), index))
        .collect();
    let mut root_names = std::collections::BTreeSet::new();
    let mut group_names = vec![std::collections::BTreeSet::new(); paths.len()];
    let mut root_links = Vec::new();
    let mut group_links = vec![Vec::new(); paths.len()];

    for (group_index, path) in paths.iter().enumerate() {
        let link = PlannedLink {
            name: path_basename(path).to_string(),
            target: PlannedLinkTarget::Group(group_index),
        };
        if let Some(parent) = parent_path(path) {
            let parent_index = group_indices[parent];
            push_group_link(
                &mut group_links[parent_index],
                &mut group_names[parent_index],
                link,
            )?;
        } else {
            push_group_link(&mut root_links, &mut root_names, link)?;
        }
    }

    for (datatype_index, &path) in committed_type_names.iter().enumerate() {
        let link = PlannedLink {
            name: path_basename(path).to_string(),
            target: PlannedLinkTarget::Datatype(datatype_index),
        };
        if let Some(parent) = parent_path(path) {
            let parent_index = group_indices[parent];
            push_group_link(
                &mut group_links[parent_index],
                &mut group_names[parent_index],
                link,
            )?;
        } else {
            push_group_link(&mut root_links, &mut root_names, link)?;
        }
    }

    for (dataset_index, &path) in dataset_names.iter().enumerate() {
        let link = PlannedLink {
            name: path_basename(path).to_string(),
            target: PlannedLinkTarget::Dataset(dataset_index),
        };
        if let Some(parent) = parent_path(path) {
            let parent_index = group_indices[parent];
            push_group_link(
                &mut group_links[parent_index],
                &mut group_names[parent_index],
                link,
            )?;
        } else {
            push_group_link(&mut root_links, &mut root_names, link)?;
        }
    }

    let group_ref_counts = vec![1u32; paths.len()];
    let dataset_ref_counts = vec![1u32; dataset_names.len()];
    let datatype_ref_counts = vec![1u32; committed_type_names.len()];
    Ok(GroupHierarchy {
        paths,
        root_links,
        group_links,
        group_ref_counts,
        dataset_ref_counts,
        datatype_ref_counts,
    })
}

fn push_group_link(
    links: &mut Vec<PlannedLink>,
    names: &mut std::collections::BTreeSet<String>,
    link: PlannedLink,
) -> Result<()> {
    if !names.insert(link.name.clone()) {
        return Err(Error::InvalidDefinition(format!(
            "duplicate HDF5 link name '{}'",
            link.name
        )));
    }
    links.push(link);
    Ok(())
}

pub(crate) fn parent_path(path: &str) -> Option<&str> {
    path.rsplit_once('/').map(|(parent, _)| parent)
}

pub(crate) fn path_basename(path: &str) -> &str {
    path.rsplit_once('/').map_or(path, |(_, name)| name)
}

fn object_target_addresses_with_aliases(
    prepared: &[PreparedDataset<'_>],
    header_addresses: &[u64],
    committed_datatypes: &[CommittedDatatypeBuilder],
    committed_datatype_addresses: &[u64],
    groups: &GroupHierarchy,
    group_addresses: &[u64],
    explicit_links: &[LinkBuilder],
) -> std::collections::BTreeMap<String, u64> {
    let mut map = object_target_addresses(
        prepared,
        header_addresses,
        committed_datatypes,
        committed_datatype_addresses,
        groups,
        group_addresses,
    );
    for link in explicit_links {
        if let LinkBuilder::Hard {
            link_path,
            target_path,
        } = link
        {
            if let Some(&addr) = map.get(target_path.as_str()) {
                map.entry(link_path.clone()).or_insert(addr);
            }
        }
    }
    map
}

fn resolve_object_reference_datasets(
    prepared: &mut [PreparedDataset<'_>],
    target_addresses: &std::collections::BTreeMap<String, u64>,
) -> Result<()> {
    for prepared_dataset in prepared.iter_mut() {
        let Some(targets) = prepared_dataset.dataset.object_reference_targets.as_deref() else {
            continue;
        };
        let mut raw = Vec::with_capacity(targets.len().saturating_mul(8));
        for target in targets {
            let addr = target_addresses.get(target.as_str()).ok_or_else(|| {
                Error::InvalidDefinition(format!(
                    "dataset '{}' object reference targets unknown HDF5 object '{target}'",
                    prepared_dataset.dataset.name
                ))
            })?;
            raw.extend_from_slice(&addr.to_le_bytes());
        }
        let element_size = datatype_element_size(&prepared_dataset.dataset.datatype)?;
        let (storage, chunk_index) = prepare_raw_dataset_storage(
            Cow::Owned(raw),
            &prepared_dataset.dataset.shape,
            &prepared_dataset.dataset.layout,
            &prepared_dataset.filters,
            None,
            element_size,
            prepared_dataset.deflate_profile,
        )?;
        prepared_dataset.data_size = u64::try_from(storage.len()).map_err(|_| {
            Error::InvalidDefinition(format!(
                "dataset '{}' storage byte length exceeds u64 capacity",
                prepared_dataset.dataset.name
            ))
        })?;
        prepared_dataset.storage = storage;
        prepared_dataset.chunk_index = chunk_index;
    }
    Ok(())
}

fn object_target_addresses(
    prepared: &[PreparedDataset<'_>],
    header_addresses: &[u64],
    committed_datatypes: &[CommittedDatatypeBuilder],
    committed_datatype_addresses: &[u64],
    groups: &GroupHierarchy,
    group_addresses: &[u64],
) -> std::collections::BTreeMap<String, u64> {
    let mut target_addresses: std::collections::BTreeMap<String, u64> = groups
        .paths
        .iter()
        .zip(group_addresses.iter().copied())
        .map(|(path, address)| (path.clone(), address))
        .collect();
    target_addresses.extend(
        committed_datatypes
            .iter()
            .zip(committed_datatype_addresses.iter().copied())
            .map(|(dt, address)| (dt.name.clone(), address)),
    );
    target_addresses.extend(
        prepared
            .iter()
            .zip(header_addresses.iter().copied())
            .map(|(prepared_dataset, address)| (prepared_dataset.dataset.name.clone(), address)),
    );
    target_addresses
}

enum ResolvedPlannedLink<'a> {
    Hard {
        name: &'a str,
        address: u64,
    },
    Soft {
        name: &'a str,
        target_path: &'a str,
    },
    External {
        name: &'a str,
        file_path: &'a str,
        object_path: &'a str,
    },
}

fn resolve_planned_links<'a>(
    links: &'a [PlannedLink],
    group_addresses: &[u64],
    dataset_addresses: &[u64],
    datatype_addresses: &[u64],
    explicit_links: &'a [LinkBuilder],
) -> Result<Vec<ResolvedPlannedLink<'a>>> {
    links
        .iter()
        .map(|link| match link.target {
            PlannedLinkTarget::Group(index) => {
                let address = *group_addresses.get(index).ok_or_else(|| {
                    Error::InvalidDefinition(format!(
                        "missing planned address for HDF5 group '{}'",
                        link.name
                    ))
                })?;
                Ok(ResolvedPlannedLink::Hard {
                    name: link.name.as_str(),
                    address,
                })
            }
            PlannedLinkTarget::Dataset(index) => {
                let address = *dataset_addresses.get(index).ok_or_else(|| {
                    Error::InvalidDefinition(format!(
                        "missing planned address for HDF5 dataset '{}'",
                        link.name
                    ))
                })?;
                Ok(ResolvedPlannedLink::Hard {
                    name: link.name.as_str(),
                    address,
                })
            }
            PlannedLinkTarget::Datatype(index) => {
                let address = *datatype_addresses.get(index).ok_or_else(|| {
                    Error::InvalidDefinition(format!(
                        "missing planned address for HDF5 committed datatype '{}'",
                        link.name
                    ))
                })?;
                Ok(ResolvedPlannedLink::Hard {
                    name: link.name.as_str(),
                    address,
                })
            }
            PlannedLinkTarget::Soft(index) => match explicit_links.get(index) {
                Some(LinkBuilder::Soft { target_path, .. }) => Ok(ResolvedPlannedLink::Soft {
                    name: link.name.as_str(),
                    target_path: target_path.as_str(),
                }),
                _ => Err(Error::InvalidDefinition(format!(
                    "missing planned soft link '{}'",
                    link.name
                ))),
            },
            PlannedLinkTarget::External(index) => match explicit_links.get(index) {
                Some(LinkBuilder::External {
                    file_path,
                    object_path,
                    ..
                }) => Ok(ResolvedPlannedLink::External {
                    name: link.name.as_str(),
                    file_path: file_path.as_str(),
                    object_path: object_path.as_str(),
                }),
                _ => Err(Error::InvalidDefinition(format!(
                    "missing planned external link '{}'",
                    link.name
                ))),
            },
        })
        .collect()
}

/// Children per v1 B-tree chunk-index node (2K, where K is the indexed-storage
/// rank). Superblock v2 files carry no K, so readers use libhdf5's default of
/// 32.
pub(crate) const BTREE_V1_CHUNK_NODE_CAPACITY: usize = 64;
/// Node header: signature, node type, level, entries used, sibling addresses.
const BTREE_V1_NODE_HEADER_SIZE: u64 = 4 + 1 + 1 + 2 + 2 * OFFSET_SIZE as u64;
pub(crate) const BTREE_V1_RAW_DATA_NODE_TYPE: u8 = 1;

/// Byte size of one raw-data chunk key: chunk size, filter mask, and an
/// element offset per dataset dimension plus the trailing element-size one.
pub(crate) fn btree_v1_chunk_key_size(rank: usize) -> Result<u64> {
    let offsets = checked_mul_u64(rank as u64 + 1, 8, "v1 B-tree chunk key size")?;
    checked_add_u64(4 + 4, offsets, "v1 B-tree chunk key size")
}

/// On-disk size of one chunk-index node. Readers load a node at its full
/// capacity (2K children, 2K + 1 keys) whatever its entries-used count, so
/// every node is written at this size.
pub(crate) fn btree_v1_chunk_node_size(rank: usize) -> Result<u64> {
    let capacity = BTREE_V1_CHUNK_NODE_CAPACITY as u64;
    let children = capacity * u64::from(OFFSET_SIZE);
    let keys = checked_mul_u64(
        capacity + 1,
        btree_v1_chunk_key_size(rank)?,
        "v1 B-tree node size",
    )?;
    checked_add_u64(
        BTREE_V1_NODE_HEADER_SIZE + children,
        keys,
        "v1 B-tree node size",
    )
}

/// Node count of each tree level, root level first.
pub(crate) fn btree_v1_level_widths(num_chunks: usize) -> Vec<usize> {
    let mut widths = vec![num_chunks.div_ceil(BTREE_V1_CHUNK_NODE_CAPACITY).max(1)];
    while widths[0] > 1 {
        widths.insert(0, widths[0].div_ceil(BTREE_V1_CHUNK_NODE_CAPACITY));
    }
    widths
}

/// Byte length of a chunk index's B-tree. It depends only on the chunk count
/// and rank, never on addresses.
fn btree_v1_chunk_index_size(chunk_index: &PreparedChunkIndex) -> Result<u64> {
    let nodes: usize = btree_v1_level_widths(chunk_index.chunks.len()).iter().sum();
    checked_mul_u64(
        nodes as u64,
        btree_v1_chunk_node_size(chunk_index.chunk_shape.len())?,
        "v1 B-tree chunk index size",
    )
}

/// Encode a raw-data chunk key. Offsets are in elements; the trailing
/// element-size dimension's offset is always 0.
fn encode_btree_v1_chunk_key(
    size: u64,
    filter_mask: u32,
    scaled_offsets: &[u64],
    chunk_shape: &[u64],
) -> Result<Vec<u8>> {
    let size_u32 = u32::try_from(size).map_err(|_| {
        Error::UnsupportedFeature(
            "chunk byte length exceeds the 4-byte v1 B-tree chunk key field; use v4/v5 chunk indexing".into(),
        )
    })?;
    let mut key = Vec::with_capacity(checked_usize(
        btree_v1_chunk_key_size(chunk_shape.len())?,
        "v1 B-tree chunk key size",
    )?);
    key.extend_from_slice(&size_u32.to_le_bytes());
    key.extend_from_slice(&filter_mask.to_le_bytes());
    for (&scaled, &chunk_dim) in scaled_offsets.iter().zip(chunk_shape) {
        let offset = checked_mul_u64(scaled, chunk_dim, "v1 B-tree chunk key offset")?;
        key.extend_from_slice(&offset.to_le_bytes());
    }
    key.extend_from_slice(&0u64.to_le_bytes());
    Ok(key)
}

/// Encode every node of a chunk index's v1 B-tree, root first, for a tree
/// written at `index_address` over chunk data starting at `data_address`.
///
/// Levels are laid out top-down and each level's nodes left to right. Every
/// node's key `i` is the first key of child `i`; its final key bounds the
/// subtree from above, and for the last chunk is that chunk's grid position
/// plus one in every dimension, as libhdf5 writes it.
fn encode_btree_v1_chunk_index(
    chunk_index: &PreparedChunkIndex,
    index_address: u64,
    data_address: u64,
) -> Result<Vec<u8>> {
    let abs_addrs = chunk_index
        .chunks
        .iter()
        .map(|chunk| checked_add_u64(data_address, chunk.relative_address, "chunk address"))
        .collect::<Result<Vec<_>>>()?;
    encode_btree_v1_chunk_index_with_addrs(chunk_index, index_address, &abs_addrs)
}

fn encode_btree_v1_chunk_index_with_addrs(
    chunk_index: &PreparedChunkIndex,
    index_address: u64,
    abs_addresses: &[u64],
) -> Result<Vec<u8>> {
    let entries = chunk_index
        .chunks
        .iter()
        .zip(abs_addresses.iter().copied())
        .map(|(chunk, address)| {
            (
                chunk.scaled_offsets.clone(),
                ChunkLocation {
                    address,
                    size: chunk.size,
                    filter_mask: chunk.filter_mask,
                },
            )
        })
        .collect::<Vec<_>>();
    encode_btree_v1_chunk_index_abs(&chunk_index.chunk_shape, &entries, index_address)
}

/// Encode every node of a chunk index's v1 B-tree, root first, using absolute
/// on-disk chunk addresses.
pub(crate) fn encode_btree_v1_chunk_index_abs(
    chunk_shape: &[u64],
    entries: &[(Vec<u64>, ChunkLocation)],
    index_address: u64,
) -> Result<Vec<u8>> {
    let (last_offsets, _) = entries.last().ok_or_else(|| {
        Error::InvalidDefinition("v1 B-tree chunk index requires at least one chunk".into())
    })?;
    let upper_bound = last_offsets
        .iter()
        .map(|&scaled| checked_add_u64(scaled, 1, "v1 B-tree chunk bound"))
        .collect::<Result<Vec<_>>>()?;
    let closing_key = encode_btree_v1_chunk_key(0, 0, &upper_bound, chunk_shape)?;

    // (first key, address) of each child of the level being built.
    let mut children = entries
        .iter()
        .map(|(offsets, loc)| {
            Ok((
                encode_btree_v1_chunk_key(loc.size, loc.filter_mask, offsets, chunk_shape)?,
                loc.address,
            ))
        })
        .collect::<Result<Vec<_>>>()?;

    let node_size = btree_v1_chunk_node_size(chunk_shape.len())?;
    let node_len = checked_usize(node_size, "v1 B-tree node size")?;
    let widths = btree_v1_level_widths(children.len());
    let total_nodes: usize = widths.iter().sum();
    let mut nodes = vec![0u8; checked_mul_usize(total_nodes, node_len, "v1 B-tree size")?];
    let node_address = |index: usize| -> Result<u64> {
        checked_add_u64(
            index_address,
            checked_mul_u64(index as u64, node_size, "v1 B-tree node offset")?,
            "v1 B-tree node address",
        )
    };

    // Build leaves first: each level's keys come from the level below.
    let mut level_start = total_nodes;
    for (level, &width) in widths.iter().rev().enumerate() {
        level_start -= width;
        let level = u8::try_from(level)
            .map_err(|_| Error::InvalidDefinition("v1 B-tree depth exceeds u8".into()))?;
        let mut parents = Vec::with_capacity(width);
        for (position, group) in children.chunks(BTREE_V1_CHUNK_NODE_CAPACITY).enumerate() {
            let index = level_start + position;
            let left_sibling = if position == 0 {
                UNDEFINED_ADDRESS
            } else {
                node_address(index - 1)?
            };
            let right_sibling = if position + 1 == width {
                UNDEFINED_ADDRESS
            } else {
                node_address(index + 1)?
            };
            let upper_key = children
                .get((position + 1) * BTREE_V1_CHUNK_NODE_CAPACITY)
                .map_or(&closing_key, |(key, _)| key);

            let node = &mut nodes[index * node_len..(index + 1) * node_len];
            let mut cursor = 0;
            let mut put = |bytes: &[u8]| {
                node[cursor..cursor + bytes.len()].copy_from_slice(bytes);
                cursor += bytes.len();
            };
            put(b"TREE");
            put(&[BTREE_V1_RAW_DATA_NODE_TYPE, level]);
            put(&(group.len() as u16).to_le_bytes());
            put(&left_sibling.to_le_bytes());
            put(&right_sibling.to_le_bytes());
            for (key, address) in group {
                put(key);
                put(&address.to_le_bytes());
            }
            put(upper_key);

            parents.push((group[0].0.clone(), node_address(index)?));
        }
        debug_assert_eq!(parents.len(), width);
        children = parents;
    }
    Ok(nodes)
}

fn plan_attributes(
    plan: &Hdf5WritePlan,
    groups: &GroupHierarchy,
    target_addresses: &std::collections::BTreeMap<String, u64>,
) -> Result<PlannedAttributes> {
    let mut heap_objects = Vec::new();
    let root = plan_attribute_list(plan.attributes.iter(), target_addresses, &mut heap_objects)?;
    let groups = groups
        .paths
        .iter()
        .map(|path| {
            plan_attribute_list(
                plan.group_attributes.iter().filter_map(|group_attribute| {
                    (group_attribute.path == *path).then_some(&group_attribute.attribute)
                }),
                target_addresses,
                &mut heap_objects,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let datasets = plan
        .datasets
        .iter()
        .map(|dataset| {
            plan_attribute_list(
                dataset.attributes.iter(),
                target_addresses,
                &mut heap_objects,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let dataset_vlen_refs = plan
        .datasets
        .iter()
        .map(|dataset| plan_dataset_vlen_values(dataset, &mut heap_objects))
        .collect::<Result<Vec<_>>>()?;
    let dataset_region_refs = plan
        .datasets
        .iter()
        .map(|dataset| {
            let Some(targets) = dataset.region_reference_targets.as_deref() else {
                return Ok(None);
            };
            let mut objs = Vec::with_capacity(targets.len());
            for target in targets {
                let target_addr =
                    *target_addresses
                        .get(target.dataset.as_str())
                        .ok_or_else(|| {
                            Error::InvalidDefinition(format!(
                                "dataset '{}' region reference targets unknown HDF5 dataset '{}'",
                                dataset.name, target.dataset
                            ))
                        })?;
                let payload = links::encode_region_reference_object(target_addr, target)?;
                let obj_id = next_heap_object(&heap_objects)?;
                heap_objects.push(GlobalHeapObjectPlan::plain(1, payload));
                objs.push(obj_id);
            }
            Ok(Some(objs))
        })
        .collect::<Result<Vec<_>>>()?;
    let dataset_fill_heap_refs = plan
        .datasets
        .iter()
        .map(|dataset| {
            let Some(fv) = dataset.fill_value.as_deref() else {
                return Ok(None);
            };
            if dataset.vlen_string_values.is_some()
                || matches!(
                    dataset.datatype,
                    Datatype::String {
                        size: StringSize::Variable,
                        ..
                    }
                )
            {
                let mut data = fv.to_vec();
                if data.last() != Some(&0) {
                    data.push(0);
                }
                let seq_len = u32::try_from(data.len()).map_err(|_| {
                    Error::UnsupportedFeature("vlen string fill value exceeds u32 capacity".into())
                })?;
                let heap_object = next_heap_object(&heap_objects)?;
                heap_objects.push(GlobalHeapObjectPlan::plain(1, data));
                return Ok(Some(VLenHeapReference {
                    sequence_len: seq_len,
                    heap_object,
                }));
            }
            if let Datatype::VarLen {
                base,
                kind: VarLenKind::Sequence,
                ..
            } = &dataset.datatype
            {
                if dataset.vlen_nested_strings.is_none() && dataset.vlen_nested_sequences.is_none()
                {
                    let base_size = datatype_element_size(base)?;
                    if fv.len() % base_size != 0 {
                        return Err(Error::InvalidDefinition(format!(
                            "dataset '{}' vlen fill value length {} is not a multiple of {base_size}",
                            dataset.name,
                            fv.len()
                        )));
                    }
                    let seq_len = u32::try_from(fv.len() / base_size).map_err(|_| {
                        Error::UnsupportedFeature(
                            "vlen sequence fill value exceeds u32 capacity".into(),
                        )
                    })?;
                    let heap_object = if seq_len == 0 {
                        0
                    } else {
                        let id = next_heap_object(&heap_objects)?;
                        heap_objects.push(GlobalHeapObjectPlan::plain(1, fv.to_vec()));
                        id
                    };
                    return Ok(Some(VLenHeapReference {
                        sequence_len: seq_len,
                        heap_object,
                    }));
                }
            }
            Ok(None)
        })
        .collect::<Result<Vec<_>>>()?;
    let dataset_vds_heap_objs = plan
        .datasets
        .iter()
        .map(|dataset| {
            let PlannedLayout::Virtual(spec) = &dataset.layout else {
                return Ok(None);
            };
            let payload = hdf5_core::encode_virtual_mappings(&spec.mappings)
                .map_err(|e| Error::InvalidDefinition(e.to_string()))?;
            let obj_id = next_heap_object(&heap_objects)?;
            heap_objects.push(GlobalHeapObjectPlan::plain(1, payload));
            Ok(Some(obj_id))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(PlannedAttributes {
        root,
        groups,
        datasets,
        dataset_vlen_refs,
        dataset_fill_heap_refs,
        dataset_region_refs,
        dataset_vds_heap_objs,
        heap_objects,
    })
}

pub(crate) fn plan_attribute_list<'a>(
    attributes: impl IntoIterator<Item = &'a AttributeBuilder>,
    target_addresses: &std::collections::BTreeMap<String, u64>,
    heap_objects: &mut Vec<GlobalHeapObjectPlan>,
) -> Result<Vec<PlannedAttribute>> {
    attributes
        .into_iter()
        .map(|attribute| plan_attribute(attribute, target_addresses, heap_objects))
        .collect()
}

fn plan_attribute(
    attribute: &AttributeBuilder,
    target_addresses: &std::collections::BTreeMap<String, u64>,
    heap_objects: &mut Vec<GlobalHeapObjectPlan>,
) -> Result<PlannedAttribute> {
    attribute.validate()?;
    if let Some(values) = &attribute.vlen_string_values {
        let refs = vlen_string_heap_references(&attribute.name, values, Some(heap_objects))?;
        Ok(PlannedAttribute {
            name: attribute.name.clone(),
            datatype: attribute.datatype.clone(),
            shape: attribute.shape.clone(),
            raw_data: PlannedAttributeRaw::GlobalHeapVLenReferences(refs),
            null_dataspace: false,
        })
    } else if let Some(values) = &attribute.vlen_sequence_values {
        let Datatype::VarLen {
            base,
            kind: VarLenKind::Sequence,
            ..
        } = &attribute.datatype
        else {
            return Err(Error::InvalidDefinition(format!(
                "attribute '{}' vlen sequence values require a sequence datatype",
                attribute.name
            )));
        };
        validate_vlen_sequence_base(base)?;
        let base_size = datatype_element_size(base)?;
        let refs =
            vlen_sequence_heap_references(&attribute.name, values, base_size, Some(heap_objects))?;
        Ok(PlannedAttribute {
            name: attribute.name.clone(),
            datatype: attribute.datatype.clone(),
            shape: attribute.shape.clone(),
            raw_data: PlannedAttributeRaw::GlobalHeapVLenReferences(refs),
            null_dataspace: false,
        })
    } else if let Some(target_sequences) = &attribute.vlen_object_reference_targets {
        let mut refs = Vec::with_capacity(target_sequences.len());
        for sequence in target_sequences {
            if sequence.is_empty() {
                refs.push(VLenHeapReference {
                    sequence_len: 0,
                    heap_object: 0,
                });
                continue;
            }
            let heap_object = next_heap_object(heap_objects)?;
            let mut data = Vec::with_capacity(sequence.len() * usize::from(OFFSET_SIZE));
            for target in sequence {
                let address = target_addresses.get(target).ok_or_else(|| {
                    Error::InvalidDefinition(format!(
                        "attribute '{}' references unknown HDF5 object '{}'",
                        attribute.name, target
                    ))
                })?;
                data.extend_from_slice(&address.to_le_bytes());
            }
            let sequence_len = u32::try_from(sequence.len()).map_err(|_| {
                Error::UnsupportedFeature(format!(
                    "attribute '{}' vlen object-reference sequence exceeds u32 capacity",
                    attribute.name
                ))
            })?;
            heap_objects.push(GlobalHeapObjectPlan::plain(1, data));
            refs.push(VLenHeapReference {
                sequence_len,
                heap_object,
            });
        }
        Ok(PlannedAttribute {
            name: attribute.name.clone(),
            datatype: attribute.datatype.clone(),
            shape: attribute.shape.clone(),
            raw_data: PlannedAttributeRaw::GlobalHeapVLenReferences(refs),
            null_dataspace: false,
        })
    } else if let Some(entries) = &attribute.object_reference_list {
        // Inline compound of resolved object references + dimension index,
        // one 16-byte entry each (address, u32 dimension, padding).
        let mut data = Vec::with_capacity(entries.len() * REFERENCE_LIST_ENTRY_SIZE as usize);
        for (target, dimension) in entries {
            let address = target_addresses.get(target).ok_or_else(|| {
                Error::InvalidDefinition(format!(
                    "attribute '{}' references unknown HDF5 object '{}'",
                    attribute.name, target
                ))
            })?;
            let start = data.len();
            data.extend_from_slice(&address.to_le_bytes());
            data.extend_from_slice(&dimension.to_le_bytes());
            data.resize(start + REFERENCE_LIST_ENTRY_SIZE as usize, 0);
        }
        Ok(PlannedAttribute {
            name: attribute.name.clone(),
            datatype: attribute.datatype.clone(),
            shape: attribute.shape.clone(),
            raw_data: PlannedAttributeRaw::Inline(data),
            null_dataspace: false,
        })
    } else {
        Ok(PlannedAttribute {
            name: attribute.name.clone(),
            datatype: attribute.datatype.clone(),
            shape: attribute.shape.clone(),
            raw_data: PlannedAttributeRaw::Inline(attribute.raw_data.clone()),
            null_dataspace: attribute.null_dataspace,
        })
    }
}

fn plan_dataset_vlen_values(
    dataset: &DatasetBuilder,
    heap_objects: &mut Vec<GlobalHeapObjectPlan>,
) -> Result<Option<Vec<VLenHeapReference>>> {
    if let Some(values) = dataset.vlen_string_values.as_ref() {
        return vlen_string_heap_references(&dataset.name, values, Some(heap_objects)).map(Some);
    }
    if let Some(values) = dataset.vlen_sequence_values.as_ref() {
        let Datatype::VarLen {
            base,
            kind: VarLenKind::Sequence,
            ..
        } = &dataset.datatype
        else {
            return Err(Error::InvalidDefinition(format!(
                "dataset '{}' vlen sequence values require a sequence datatype",
                dataset.name
            )));
        };
        validate_vlen_sequence_base(base)?;
        let base_size = datatype_element_size(base)?;
        return vlen_sequence_heap_references(&dataset.name, values, base_size, Some(heap_objects))
            .map(Some);
    }
    if let Some(rows) = dataset.vlen_nested_strings.as_ref() {
        return nested_vlen_string_heap_references(&dataset.name, rows, Some(heap_objects))
            .map(Some);
    }
    if let Some(rows) = dataset.vlen_nested_sequences.as_ref() {
        let Datatype::VarLen { base, .. } = &dataset.datatype else {
            return Err(Error::InvalidDefinition(format!(
                "dataset '{}' nested vlen sequence values require VarLen",
                dataset.name
            )));
        };
        let Datatype::VarLen {
            base: inner_base, ..
        } = base.as_ref()
        else {
            return Err(Error::InvalidDefinition(format!(
                "dataset '{}' nested vlen sequence values require VarLen<VarLen<T>>",
                dataset.name
            )));
        };
        let inner_size = datatype_element_size(inner_base)?;
        return nested_vlen_sequence_heap_references(
            &dataset.name,
            rows,
            inner_size,
            Some(heap_objects),
        )
        .map(Some);
    }
    Ok(None)
}

fn nested_vlen_string_heap_references(
    context: &str,
    rows: &[Vec<String>],
    mut heap_objects: Option<&mut Vec<GlobalHeapObjectPlan>>,
) -> Result<Vec<VLenHeapReference>> {
    let mut out_refs = Vec::with_capacity(rows.len());
    for row in rows {
        let sequence_len = u32::try_from(row.len()).map_err(|_| {
            Error::UnsupportedFeature(format!(
                "'{context}' nested vlen string row exceeds u32 length"
            ))
        })?;
        let heap_object = match heap_objects.as_deref_mut() {
            Some(heap) if sequence_len != 0 => {
                let mut inner_refs = Vec::with_capacity(row.len());
                let mut nested_patches = Vec::with_capacity(row.len());
                for (idx, s) in row.iter().enumerate() {
                    let s_len = u32::try_from(s.len() + 1).map_err(|_| {
                        Error::UnsupportedFeature(format!(
                            "'{context}' inner string exceeds u32 length"
                        ))
                    })?;
                    let child_id = next_heap_object(heap)?;
                    let mut s_bytes = Vec::with_capacity(s.len() + 1);
                    s_bytes.extend_from_slice(s.as_bytes());
                    s_bytes.push(0);
                    heap.push(GlobalHeapObjectPlan::plain(1, s_bytes));
                    let href = VLenHeapReference {
                        sequence_len: s_len,
                        heap_object: child_id,
                    };
                    nested_patches.push((idx * 16, href.clone()));
                    inner_refs.push(href);
                }
                let outer_data = encode_vlen_heap_references(&inner_refs, HeapLayout::PLACEHOLDER);
                let outer_id = next_heap_object(heap)?;
                heap.push(GlobalHeapObjectPlan {
                    reference_count: 1,
                    data: outer_data,
                    nested_refs: nested_patches,
                });
                outer_id
            }
            _ => 0,
        };
        out_refs.push(VLenHeapReference {
            sequence_len,
            heap_object,
        });
    }
    Ok(out_refs)
}

fn nested_vlen_sequence_heap_references(
    context: &str,
    rows: &[Vec<Vec<u8>>],
    inner_elem_size: usize,
    mut heap_objects: Option<&mut Vec<GlobalHeapObjectPlan>>,
) -> Result<Vec<VLenHeapReference>> {
    let mut out_refs = Vec::with_capacity(rows.len());
    for row in rows {
        let sequence_len = u32::try_from(row.len()).map_err(|_| {
            Error::UnsupportedFeature(format!(
                "'{context}' nested vlen sequence row exceeds u32 length"
            ))
        })?;
        let heap_object = match heap_objects.as_deref_mut() {
            Some(heap) if sequence_len != 0 => {
                let mut inner_refs = Vec::with_capacity(row.len());
                let mut nested_patches = Vec::with_capacity(row.len());
                for (idx, seq) in row.iter().enumerate() {
                    let s_len = u32::try_from(seq.len() / inner_elem_size).map_err(|_| {
                        Error::UnsupportedFeature(format!(
                            "'{context}' inner sequence exceeds u32 length"
                        ))
                    })?;
                    let child_id = if s_len == 0 {
                        0
                    } else {
                        let id = next_heap_object(heap)?;
                        heap.push(GlobalHeapObjectPlan::plain(1, seq.clone()));
                        id
                    };
                    let href = VLenHeapReference {
                        sequence_len: s_len,
                        heap_object: child_id,
                    };
                    nested_patches.push((idx * 16, href.clone()));
                    inner_refs.push(href);
                }
                let outer_data = encode_vlen_heap_references(&inner_refs, HeapLayout::PLACEHOLDER);
                let outer_id = next_heap_object(heap)?;
                heap.push(GlobalHeapObjectPlan {
                    reference_count: 1,
                    data: outer_data,
                    nested_refs: nested_patches,
                });
                outer_id
            }
            _ => 0,
        };
        out_refs.push(VLenHeapReference {
            sequence_len,
            heap_object,
        });
    }
    Ok(out_refs)
}

/// Plan the global-heap references for variable-length string values.
///
/// With `heap_objects` present the strings are written to the heap and each
/// reference points at its real object; with `None` only the sequence lengths
/// are computed (the placeholder pass used for address sizing, heap object 0).
fn vlen_string_heap_references(
    context: &str,
    values: &[String],
    mut heap_objects: Option<&mut Vec<GlobalHeapObjectPlan>>,
) -> Result<Vec<VLenHeapReference>> {
    let mut refs = Vec::with_capacity(values.len());
    for value in values {
        // The stored object is the string plus a NUL terminator.
        let sequence_len = value
            .len()
            .checked_add(1)
            .and_then(|len| u32::try_from(len).ok())
            .ok_or_else(|| {
                Error::UnsupportedFeature(format!(
                    "'{context}' variable-length string exceeds u32 capacity"
                ))
            })?;
        let heap_object = match heap_objects.as_deref_mut() {
            Some(heap) => {
                let heap_object = next_heap_object(heap)?;
                let mut data = Vec::with_capacity(value.len() + 1);
                data.extend_from_slice(value.as_bytes());
                data.push(0);
                heap.push(GlobalHeapObjectPlan::plain(1, data));
                heap_object
            }
            None => 0,
        };
        refs.push(VLenHeapReference {
            sequence_len,
            heap_object,
        });
    }
    Ok(refs)
}

/// Plan the global-heap references for variable-length sequence values. As with
/// [`vlen_string_heap_references`], `None` computes only sequence lengths.
/// Empty sequences never occupy a heap object (object 0).
fn vlen_sequence_heap_references(
    context: &str,
    values: &[Vec<u8>],
    base_size: usize,
    mut heap_objects: Option<&mut Vec<GlobalHeapObjectPlan>>,
) -> Result<Vec<VLenHeapReference>> {
    let mut refs = Vec::with_capacity(values.len());
    for value in values {
        if value.len() % base_size != 0 {
            return Err(Error::InvalidDefinition(format!(
                "'{context}' variable-length sequence byte length {} is not a multiple of base element size {base_size}",
                value.len()
            )));
        }
        let sequence_len = u32::try_from(value.len() / base_size).map_err(|_| {
            Error::UnsupportedFeature(format!(
                "'{context}' variable-length sequence exceeds u32 element capacity"
            ))
        })?;
        let heap_object = match heap_objects.as_deref_mut() {
            Some(heap) if sequence_len != 0 => {
                let heap_object = next_heap_object(heap)?;
                heap.push(GlobalHeapObjectPlan::plain(1, value.clone()));
                heap_object
            }
            _ => 0,
        };
        refs.push(VLenHeapReference {
            sequence_len,
            heap_object,
        });
    }
    Ok(refs)
}

fn dataset_vlen_storage_data(
    dataset: &DatasetBuilder,
    refs: &[VLenHeapReference],
    heap: HeapLayout<'_>,
    filters: &[FilterDescription],
    deflate_profile: DeflateProfile,
) -> Result<(PreparedStorage<'static>, Option<PreparedChunkIndex>)> {
    let element_size = datatype_element_size(&dataset.datatype)?;
    let raw_data = encode_vlen_heap_references(refs, heap);
    prepare_raw_dataset_storage(
        Cow::Owned(raw_data),
        &dataset.shape,
        &dataset.layout,
        filters,
        None,
        element_size,
        deflate_profile,
    )
}

/// The position the next object pushed to `heap_objects` will have.
fn next_heap_object(heap_objects: &[GlobalHeapObjectPlan]) -> Result<u32> {
    u32::try_from(heap_objects.len() + 1).map_err(|_| {
        Error::UnsupportedFeature("global heap object count exceeds u32 capacity".into())
    })
}

/// Smallest global heap collection libhdf5 accepts (H5HG_MINSIZE).
const GLOBAL_HEAP_MIN_COLLECTION_SIZE: u64 = 4096;

/// Objects one collection can number: indices are 16 bits, and 0 is the free-space object.
const GLOBAL_HEAP_MAX_OBJECTS: usize = u16::MAX as usize;

/// The file's global heap: its collections back to back, each aligned to 8 bytes.
pub(crate) struct EncodedGlobalHeap {
    pub(crate) bytes: Vec<u8>,
    pub(crate) collection_offsets: Vec<u64>,
    pub(crate) nested_patches: Vec<(usize, VLenHeapReference)>,
}

impl EncodedGlobalHeap {
    pub(crate) fn layout(&self, address: u64) -> HeapLayout<'_> {
        HeapLayout {
            address,
            collection_offsets: &self.collection_offsets,
            index_offset: 0,
        }
    }

    pub(crate) fn patch_nested_refs(&mut self, heap_address: u64) {
        if self.nested_patches.is_empty() {
            return;
        }
        let layout = HeapLayout {
            address: heap_address,
            collection_offsets: &self.collection_offsets,
            index_offset: 0,
        };
        for (byte_offset, href) in &self.nested_patches {
            let encoded = encode_vlen_heap_references(std::slice::from_ref(href), layout);
            if let Some(slot) = self
                .bytes
                .get_mut(*byte_offset..*byte_offset + encoded.len())
            {
                slot.copy_from_slice(&encoded);
            }
        }
    }
}

pub(crate) fn encode_global_heap(objects: &[GlobalHeapObjectPlan]) -> Result<EncodedGlobalHeap> {
    let mut bytes = Vec::new();
    let mut collection_offsets = Vec::new();
    let mut nested_patches = Vec::new();
    for collection in objects.chunks(GLOBAL_HEAP_MAX_OBJECTS) {
        let base_off = bytes.len();
        collection_offsets.push(base_off as u64);
        let (coll_bytes, coll_patches) = encode_global_heap_collection_with_patches(collection)?;
        for (rel_off, href) in coll_patches {
            nested_patches.push((base_off + rel_off, href));
        }
        bytes.extend_from_slice(&coll_bytes);
    }
    Ok(EncodedGlobalHeap {
        bytes,
        collection_offsets,
        nested_patches,
    })
}

type EncodedHeapCollection = (Vec<u8>, Vec<(usize, VLenHeapReference)>);

fn encode_global_heap_collection_with_patches(
    objects: &[GlobalHeapObjectPlan],
) -> Result<EncodedHeapCollection> {
    let mut body = Vec::new();
    let mut patches = Vec::new();
    for (position, object) in objects.iter().enumerate() {
        let index = (position + 1) as u16;
        body.extend_from_slice(&index.to_le_bytes());
        body.extend_from_slice(&object.reference_count.to_le_bytes());
        body.extend_from_slice(&[0; 4]);
        body.extend_from_slice(&(object.data.len() as u64).to_le_bytes());
        let data_start = 16 + body.len();
        for (rel, href) in &object.nested_refs {
            patches.push((data_start + *rel, href.clone()));
        }
        body.extend_from_slice(&object.data);
        let padded_len = align_u64(object.data.len() as u64, 8) as usize;
        body.resize(body.len() + (padded_len - object.data.len()), 0);
    }

    // Close the collection with the free-space object (index 0) covering the
    // remaining bytes, its declared size including its own 16-byte header.
    // libhdf5 also rejects collections below its 4096-byte floor.
    let used = checked_add_u64(16, body.len() as u64, "global heap size")?;
    let collection_size = align_u64(checked_add_u64(used, 16, "global heap free object end")?, 8)
        .max(GLOBAL_HEAP_MIN_COLLECTION_SIZE);
    let free_space = collection_size - used;
    body.extend_from_slice(&0u16.to_le_bytes());
    body.extend_from_slice(&0u16.to_le_bytes());
    body.extend_from_slice(&[0; 4]);
    body.extend_from_slice(&free_space.to_le_bytes());

    let mut bytes = Vec::with_capacity(checked_usize(collection_size, "global heap size")?);
    bytes.extend_from_slice(b"GCOL");
    bytes.push(1);
    bytes.extend_from_slice(&[0, 0, 0]);
    bytes.extend_from_slice(&collection_size.to_le_bytes());
    bytes.extend_from_slice(&body);
    bytes.resize(checked_usize(collection_size, "global heap size")?, 0);
    Ok((bytes, patches))
}

pub(crate) fn encode_superblock_v2(root_address: u64, eof_address: u64) -> Vec<u8> {
    encode_superblock_with_version(2, 0, UNDEFINED_ADDRESS, root_address, eof_address)
}

pub(crate) fn encode_superblock_with_version(
    version: u8,
    consistency_flags: u8,
    extension_addr: u64,
    root_address: u64,
    eof_address: u64,
) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(SUPERBLOCK_V2_SIZE);
    bytes.extend_from_slice(&HDF5_MAGIC);
    bytes.push(version);
    bytes.push(OFFSET_SIZE);
    bytes.push(LENGTH_SIZE);
    bytes.push(consistency_flags);
    bytes.extend_from_slice(&0u64.to_le_bytes());
    bytes.extend_from_slice(&extension_addr.to_le_bytes());
    bytes.extend_from_slice(&eof_address.to_le_bytes());
    bytes.extend_from_slice(&root_address.to_le_bytes());
    let checksum = jenkins_lookup3(&bytes);
    bytes.extend_from_slice(&checksum.to_le_bytes());
    bytes
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared group object-header encoder supporting hard/soft/external links and reference counts"
)]
fn encode_group_header_from_plan_full(
    links: &[PlannedLink],
    group_addresses: &[u64],
    dataset_addresses: &[u64],
    datatype_addresses: &[u64],
    explicit_links: &[LinkBuilder],
    attributes: &[PlannedAttribute],
    heap: HeapLayout<'_>,
    track_creation_order: bool,
    ref_count: u32,
) -> Result<Vec<u8>> {
    let resolved_links = resolve_planned_links(
        links,
        group_addresses,
        dataset_addresses,
        datatype_addresses,
        explicit_links,
    )?;
    encode_group_header_from_links(
        &resolved_links,
        attributes,
        heap,
        track_creation_order,
        ref_count,
    )
}

pub(crate) fn build_dense_attrs_for_object(
    attributes: &[PlannedAttribute],
    heap: HeapLayout<'_>,
    track_creation_order: bool,
    config: DenseStorageConfig,
    base_address: u64,
) -> Result<(HeaderMessage, Vec<u8>)> {
    let entries: Vec<(&str, u8, u32, Vec<u8>)> = attributes
        .iter()
        .enumerate()
        .map(|(idx, attr)| {
            let payload = encode_attribute_message(attr, heap)?;
            Ok((attr.name.as_str(), 0u8, idx as u32, payload))
        })
        .collect::<Result<Vec<_>>>()?;
    let region =
        dense::encode_dense_attrs_region(&entries, track_creation_order, &config, base_address)?;
    let msg_payload = dense::encode_dense_attribute_info_message(&region, track_creation_order)?;
    Ok((
        HeaderMessage::new(MSG_ATTRIBUTE_INFO, msg_payload),
        region.bytes,
    ))
}

#[expect(
    clippy::too_many_arguments,
    reason = "single group header encoder supporting compact and dense links/attributes"
)]
pub(crate) fn encode_group_header_maybe_dense(
    links: &[PlannedLink],
    group_addresses: &[u64],
    dataset_addresses: &[u64],
    datatype_addresses: &[u64],
    explicit_links: &[LinkBuilder],
    attributes: &[PlannedAttribute],
    heap: HeapLayout<'_>,
    track_creation_order: bool,
    ref_count: u32,
    dense_storage: Option<DenseStorageConfig>,
    dense_base_address: u64,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let Some(cfg) = dense_storage else {
        let hdr = encode_group_header_from_plan_full(
            links,
            group_addresses,
            dataset_addresses,
            datatype_addresses,
            explicit_links,
            attributes,
            heap,
            track_creation_order,
            ref_count,
        )?;
        return Ok((hdr, Vec::new()));
    };
    let dense_links = links.len() > cfg.max_compact_links;
    let dense_attrs = attributes.len() > cfg.max_compact_attrs;
    if !dense_links && !dense_attrs {
        let hdr = encode_group_header_from_plan_full(
            links,
            group_addresses,
            dataset_addresses,
            datatype_addresses,
            explicit_links,
            attributes,
            heap,
            track_creation_order,
            ref_count,
        )?;
        return Ok((hdr, Vec::new()));
    }

    let resolved_links = resolve_planned_links(
        links,
        group_addresses,
        dataset_addresses,
        datatype_addresses,
        explicit_links,
    )?;
    let mut messages = Vec::new();
    let mut dense_bytes = Vec::new();

    if dense_links {
        let link_entries = encode_resolved_link_entries(&resolved_links, track_creation_order)?;
        let region = dense::encode_dense_links_region(
            &link_entries,
            track_creation_order,
            &cfg,
            dense_base_address,
        )?;
        messages.push(HeaderMessage::new(
            MSG_LINK_INFO,
            dense::encode_dense_link_info_message(&region, track_creation_order),
        ));
        dense_bytes.extend_from_slice(&region.bytes);
    } else {
        messages.push(HeaderMessage::new(
            MSG_LINK_INFO,
            encode_link_info_message_with_order(track_creation_order, resolved_links.len() as u64),
        ));
    }
    messages.push(HeaderMessage::new(
        MSG_GROUP_INFO,
        if dense_links {
            encode_group_info_message_with_phase_change(cfg.max_compact_links, cfg.min_dense_links)
        } else {
            encode_group_info_message()
        },
    ));
    if ref_count > 1 {
        messages.push(HeaderMessage::new(
            links::MSG_REF_COUNT,
            links::encode_ref_count_message(ref_count),
        ));
    }

    if dense_attrs {
        let aligned = align_u64(dense_base_address + dense_bytes.len() as u64, 8);
        dense_bytes.resize((aligned - dense_base_address) as usize, 0);
        let (attr_info_msg, abytes) =
            build_dense_attrs_for_object(attributes, heap, track_creation_order, cfg, aligned)?;
        messages.push(attr_info_msg);
        dense_bytes.extend_from_slice(&abytes);
    } else {
        messages.extend(encode_attribute_header_messages(attributes, heap)?);
    }

    if !dense_links {
        for (_name, payload) in encode_resolved_link_entries(&resolved_links, track_creation_order)?
        {
            messages.push(HeaderMessage::new(MSG_LINK, payload));
        }
    }

    let hdr = encode_object_header_v2_with_order(&messages, track_creation_order)?;
    Ok((hdr, dense_bytes))
}

fn indexed_chunks_from(
    chunk_index: &PreparedChunkIndex,
    abs_chunk_addrs: Option<&[u64]>,
    data_address: u64,
) -> Vec<layout_v4::IndexedChunk> {
    chunk_index
        .chunks
        .iter()
        .enumerate()
        .map(|(idx, c)| {
            let address = abs_chunk_addrs
                .and_then(|a| a.get(idx).copied())
                .unwrap_or(data_address + c.relative_address);
            layout_v4::IndexedChunk {
                address,
                size: c.size,
                filter_mask: c.filter_mask,
                scaled_offsets: c.scaled_offsets.clone(),
            }
        })
        .collect()
}

fn compute_chunk_index_byte_size(
    prepared: &PreparedDataset<'_>,
    chunk_index: &PreparedChunkIndex,
    format: ChunkIndexFormat,
    ext_params: &ExtArrayParams,
) -> Result<Option<u64>> {
    let PlannedLayout::Chunked { chunk_shape } = &prepared.dataset.layout else {
        return Ok(None);
    };
    let is_filtered = !prepared.filters.is_empty();
    let placeholders = indexed_chunks_from(chunk_index, None, 0);
    match format {
        ChunkIndexFormat::V3BTree => btree_v1_chunk_index_size(chunk_index).map(Some),
        ChunkIndexFormat::V4SingleChunk | ChunkIndexFormat::V5SingleChunk => {
            if chunk_index.chunks.len() > 1 {
                return Err(Error::InvalidDefinition(format!(
                    "dataset '{}' has {} chunks; SingleChunk layout requires at most 1 chunk",
                    prepared.dataset.name,
                    chunk_index.chunks.len()
                )));
            }
            Ok(None)
        }
        ChunkIndexFormat::V4Implicit | ChunkIndexFormat::V5Implicit => {
            if is_filtered {
                return Err(Error::InvalidDefinition(format!(
                    "dataset '{}' cannot combine Implicit chunk index with filters",
                    prepared.dataset.name
                )));
            }
            Ok(None)
        }
        ChunkIndexFormat::V4FixedArray | ChunkIndexFormat::V5FixedArray => {
            let bytes = layout_v4::encode_fixed_array_index(
                &placeholders,
                &prepared.dataset.shape,
                prepared.dataset.max_shape.as_deref(),
                chunk_shape,
                is_filtered,
                format.chunk_size_len(),
                0,
            )?;
            Ok(Some(bytes.len() as u64))
        }
        ChunkIndexFormat::V4ExtensibleArray | ChunkIndexFormat::V5ExtensibleArray => {
            let (_, bytes) = layout_v4::encode_extensible_array_index(
                &placeholders,
                &prepared.dataset.shape,
                prepared.dataset.max_shape.as_deref(),
                chunk_shape,
                is_filtered,
                format.chunk_size_len(),
                ext_params,
                0,
            )?;
            Ok(Some(bytes.len() as u64))
        }
        ChunkIndexFormat::V4BTreeV2 | ChunkIndexFormat::V5BTreeV2 => {
            let bytes = layout_v4::encode_btree_v2_chunk_index(
                &placeholders,
                is_filtered,
                format.chunk_size_len(),
                0,
            )?;
            Ok(Some(bytes.len() as u64))
        }
    }
}

fn encode_chunk_index_with_format(
    format: ChunkIndexFormat,
    prepared: &PreparedDataset<'_>,
    chunk_index: &PreparedChunkIndex,
    index_address: u64,
    abs_chunk_addrs: Option<&[u64]>,
    data_address: u64,
    ext_params: &ExtArrayParams,
) -> Result<Vec<u8>> {
    if format == ChunkIndexFormat::V3BTree {
        return match abs_chunk_addrs {
            Some(addrs) => {
                encode_btree_v1_chunk_index_with_addrs(chunk_index, index_address, addrs)
            }
            None => encode_btree_v1_chunk_index(chunk_index, index_address, data_address),
        };
    }
    let PlannedLayout::Chunked { chunk_shape } = &prepared.dataset.layout else {
        return Ok(Vec::new());
    };
    let is_filtered = !prepared.filters.is_empty();
    let relocated = indexed_chunks_from(chunk_index, abs_chunk_addrs, data_address);
    match format {
        ChunkIndexFormat::V4FixedArray | ChunkIndexFormat::V5FixedArray => {
            layout_v4::encode_fixed_array_index(
                &relocated,
                &prepared.dataset.shape,
                prepared.dataset.max_shape.as_deref(),
                chunk_shape,
                is_filtered,
                format.chunk_size_len(),
                index_address,
            )
        }
        ChunkIndexFormat::V4ExtensibleArray | ChunkIndexFormat::V5ExtensibleArray => {
            let (_, bytes) = layout_v4::encode_extensible_array_index(
                &relocated,
                &prepared.dataset.shape,
                prepared.dataset.max_shape.as_deref(),
                chunk_shape,
                is_filtered,
                format.chunk_size_len(),
                ext_params,
                index_address,
            )?;
            Ok(bytes)
        }
        ChunkIndexFormat::V4BTreeV2 | ChunkIndexFormat::V5BTreeV2 => {
            layout_v4::encode_btree_v2_chunk_index(
                &relocated,
                is_filtered,
                format.chunk_size_len(),
                index_address,
            )
        }
        _ => Ok(Vec::new()),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "single dataset header encoder supporting v3/v4/v5 chunked layouts, fill heap refs, and dense attrs"
)]
fn encode_dataset_header_with_options(
    dataset: &PreparedDataset<'_>,
    attributes: &[PlannedAttribute],
    data_address: u64,
    vds_heap_obj: Option<u32>,
    committed_datatype_addr: Option<u64>,
    heap: HeapLayout<'_>,
    track_creation_order: bool,
    ref_count: u32,
    chunk_index_format: ChunkIndexFormat,
    single_filtered_size: Option<u64>,
    single_filter_mask: u32,
    ext_params: &ExtArrayParams,
    fill_value: Option<&[u8]>,
    dense_storage: Option<DenseStorageConfig>,
    dense_base_address: u64,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let is_chunked = matches!(dataset.dataset.layout, PlannedLayout::Chunked { .. });
    let layout_address = if (dataset.data_size == 0 && !is_chunked)
        || (is_chunked && dataset.chunk_index.is_none())
    {
        UNDEFINED_ADDRESS
    } else {
        data_address
    };
    let contiguous_size = if matches!(dataset.dataset.layout, PlannedLayout::Contiguous) {
        let element_size = datatype_element_size(&dataset.dataset.datatype)?;
        let expected = expected_data_len(&dataset.dataset.shape, element_size)?;
        u64::try_from(expected).map_err(|_| {
            Error::InvalidDefinition(format!(
                "dataset '{}' contiguous byte length overflow",
                dataset.dataset.name
            ))
        })?
    } else {
        dataset.data_size
    };
    let (hdr, _dense) = encode_dataset_header_core(
        &dataset.dataset.datatype,
        committed_datatype_addr,
        &dataset.dataset.shape,
        dataset.dataset.max_shape.as_deref(),
        &dataset.dataset.layout,
        &dataset.filters,
        fill_value,
        dataset.fill_time,
        dataset.alloc_time,
        contiguous_size,
        dataset.storage.buffered_slice(),
        layout_address,
        vds_heap_obj,
        attributes,
        heap,
        track_creation_order,
        ref_count,
        chunk_index_format,
        single_filtered_size,
        single_filter_mask,
        ext_params,
        dense_storage,
        dense_base_address,
    )?;
    Ok((hdr, _dense))
}

fn encode_resolved_link_entries<'a>(
    links: &[ResolvedPlannedLink<'a>],
    track_creation_order: bool,
) -> Result<Vec<(&'a str, Vec<u8>)>> {
    links
        .iter()
        .enumerate()
        .map(|(idx, link)| {
            let co = track_creation_order.then_some(idx as u64);
            let (name, payload) = match *link {
                ResolvedPlannedLink::Hard { name, address } => (
                    name,
                    links::encode_hard_link_message_with_order(name, address, co)?,
                ),
                ResolvedPlannedLink::Soft { name, target_path } => (
                    name,
                    links::encode_soft_link_message_with_order(name, target_path, co)?,
                ),
                ResolvedPlannedLink::External {
                    name,
                    file_path,
                    object_path,
                } => (
                    name,
                    links::encode_external_link_message_with_order(
                        name,
                        file_path,
                        object_path,
                        co,
                    )?,
                ),
            };
            Ok((name, payload))
        })
        .collect()
}

fn encode_group_header_from_links(
    links: &[ResolvedPlannedLink<'_>],
    attributes: &[PlannedAttribute],
    heap: HeapLayout<'_>,
    track_creation_order: bool,
    ref_count: u32,
) -> Result<Vec<u8>> {
    // New-style groups must carry a Link Info message so readers can resolve
    // the link storage style (libhdf5 rejects group headers without one).
    let mut messages = vec![
        HeaderMessage::new(
            MSG_LINK_INFO,
            encode_link_info_message_with_order(track_creation_order, links.len() as u64),
        ),
        HeaderMessage::new(MSG_GROUP_INFO, encode_group_info_message()),
    ];
    if ref_count > 1 {
        messages.push(HeaderMessage::new(
            links::MSG_REF_COUNT,
            links::encode_ref_count_message(ref_count),
        ));
    }
    messages.extend(encode_attribute_header_messages(attributes, heap)?);
    for (_name, payload) in encode_resolved_link_entries(links, track_creation_order)? {
        messages.push(HeaderMessage::new(MSG_LINK, payload));
    }
    encode_object_header_v2_with_order(&messages, track_creation_order)
}

fn encode_committed_datatype_header(datatype: &Datatype, ref_count: u32) -> Result<Vec<u8>> {
    let payload = encode_datatype_message(datatype)?;
    let mut messages = vec![HeaderMessage {
        type_id: MSG_DATATYPE,
        flags: MSG_FLAG_CONSTANT,
        payload,
    }];
    if ref_count > 1 {
        messages.push(HeaderMessage::new(
            links::MSG_REF_COUNT,
            links::encode_ref_count_message(ref_count),
        ));
    }
    encode_object_header_v2(&messages)
}

fn encode_shared_datatype_message(committed_address: u64) -> HeaderMessage {
    let mut payload = Vec::with_capacity(2 + usize::from(OFFSET_SIZE));
    payload.push(2); // shared message version 2
    payload.push(2); // H5O_SHARE_TYPE_COMMITTED
    payload.extend_from_slice(&committed_address.to_le_bytes());
    HeaderMessage {
        type_id: MSG_DATATYPE,
        flags: MSG_FLAG_SHARED,
        payload,
    }
}

/// Link Info message: version 0. Links are stored compactly in the header,
/// so the fractal heap and name/creation-order B-tree addresses are undefined.
pub(crate) fn encode_link_info_message_with_order(
    track_creation_order: bool,
    max_creation_index: u64,
) -> Vec<u8> {
    let capacity = if track_creation_order { 34 } else { 18 };
    let mut bytes = Vec::with_capacity(capacity);
    bytes.push(0);
    bytes.push(if track_creation_order { 0x03 } else { 0x00 });
    if track_creation_order {
        bytes.extend_from_slice(&max_creation_index.to_le_bytes());
    }
    bytes.extend_from_slice(&UNDEFINED_ADDRESS.to_le_bytes());
    bytes.extend_from_slice(&UNDEFINED_ADDRESS.to_le_bytes());
    if track_creation_order {
        bytes.extend_from_slice(&UNDEFINED_ADDRESS.to_le_bytes());
    }
    bytes
}

/// Group Info message: version 0, default phase-change values and estimates.
pub(crate) fn encode_group_info_message() -> Vec<u8> {
    vec![0, 0]
}

/// Group Info message carrying explicit link phase-change thresholds.
pub(crate) fn encode_group_info_message_with_phase_change(
    max_compact_links: usize,
    min_dense_links: usize,
) -> Vec<u8> {
    let max_c = u16::try_from(max_compact_links).unwrap_or(u16::MAX);
    let min_d = u16::try_from(min_dense_links).unwrap_or(u16::MAX);
    let mut bytes = Vec::with_capacity(6);
    bytes.push(0); // version
    bytes.push(0x01); // bit 0: link phase-change values present
    bytes.extend_from_slice(&max_c.to_le_bytes());
    bytes.extend_from_slice(&min_d.to_le_bytes());
    bytes
}

#[expect(
    clippy::too_many_arguments,
    reason = "single shared HDF5 dataset object-header encoder used by monolithic, streaming, and append paths"
)]
pub(crate) fn encode_dataset_header_raw(
    datatype: &Datatype,
    shape: &[u64],
    max_shape: Option<&[u64]>,
    layout: &PlannedLayout,
    filters: &[FilterDescription],
    fill_value: Option<&[u8]>,
    fill_time: FillTime,
    alloc_time: AllocTime,
    contiguous_size: u64,
    compact_data: &[u8],
    layout_address: u64,
    attributes: &[PlannedAttribute],
    heap: HeapLayout<'_>,
) -> Result<Vec<u8>> {
    encode_dataset_header_raw_with_committed(
        datatype,
        None,
        shape,
        max_shape,
        layout,
        filters,
        fill_value,
        fill_time,
        alloc_time,
        contiguous_size,
        compact_data,
        layout_address,
        None,
        attributes,
        heap,
        false,
        1,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "single shared HDF5 dataset object-header encoder used by monolithic, streaming, append, and v4/v5 paths"
)]
fn encode_dataset_header_raw_with_committed(
    datatype: &Datatype,
    committed_datatype_addr: Option<u64>,
    shape: &[u64],
    max_shape: Option<&[u64]>,
    layout: &PlannedLayout,
    filters: &[FilterDescription],
    fill_value: Option<&[u8]>,
    fill_time: FillTime,
    alloc_time: AllocTime,
    contiguous_size: u64,
    compact_data: &[u8],
    layout_address: u64,
    vds_heap_obj: Option<u32>,
    attributes: &[PlannedAttribute],
    heap: HeapLayout<'_>,
    track_creation_order: bool,
    ref_count: u32,
) -> Result<Vec<u8>> {
    let ext_params = ExtArrayParams::default();
    let (hdr, _dense) = encode_dataset_header_core(
        datatype,
        committed_datatype_addr,
        shape,
        max_shape,
        layout,
        filters,
        fill_value,
        fill_time,
        alloc_time,
        contiguous_size,
        compact_data,
        layout_address,
        vds_heap_obj,
        attributes,
        heap,
        track_creation_order,
        ref_count,
        ChunkIndexFormat::V3BTree,
        None,
        0,
        &ext_params,
        None,
        0,
    )?;
    Ok(hdr)
}

#[expect(
    clippy::too_many_arguments,
    reason = "single shared HDF5 dataset object-header encoder avoiding duplication across v3 and v4/v5 layouts"
)]
pub(crate) fn encode_dataset_header_core(
    datatype: &Datatype,
    committed_datatype_addr: Option<u64>,
    shape: &[u64],
    max_shape: Option<&[u64]>,
    layout: &PlannedLayout,
    filters: &[FilterDescription],
    fill_value: Option<&[u8]>,
    fill_time: FillTime,
    alloc_time: AllocTime,
    contiguous_size: u64,
    compact_data: &[u8],
    layout_address: u64,
    vds_heap_obj: Option<u32>,
    attributes: &[PlannedAttribute],
    heap: HeapLayout<'_>,
    track_creation_order: bool,
    ref_count: u32,
    chunk_index_format: ChunkIndexFormat,
    single_filtered_size: Option<u64>,
    single_filter_mask: u32,
    ext_params: &ExtArrayParams,
    dense_storage: Option<DenseStorageConfig>,
    dense_base_address: u64,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let mut messages = Vec::new();
    if ref_count > 1 {
        messages.push(HeaderMessage::new(
            links::MSG_REF_COUNT,
            links::encode_ref_count_message(ref_count),
        ));
    }
    messages.push(HeaderMessage::new(
        MSG_DATASPACE,
        encode_dataspace_message(shape, max_shape)?,
    ));
    messages.push(match committed_datatype_addr {
        Some(addr) => encode_shared_datatype_message(addr),
        None => HeaderMessage::new(MSG_DATATYPE, encode_datatype_message(datatype)?),
    });
    let alloc_bits = alloc_time_bits(alloc_time);
    messages.push(HeaderMessage::new(
        MSG_FILL_VALUE,
        match fill_value {
            Some(fv) => encode_fill_value_message(fv, alloc_bits, fill_time)?,
            None => encode_default_fill_value_message(alloc_bits, fill_time),
        },
    ));
    if !filters.is_empty() {
        messages.push(HeaderMessage::new(
            MSG_FILTER_PIPELINE,
            encode_filter_pipeline_message(filters)?,
        ));
    }
    let layout_payload = match layout {
        PlannedLayout::Contiguous => {
            let addr = if contiguous_size == 0 {
                UNDEFINED_ADDRESS
            } else {
                layout_address
            };
            encode_contiguous_layout_message(addr, contiguous_size)
        }
        PlannedLayout::Chunked { chunk_shape } => {
            if chunk_index_format.is_v4_or_v5() {
                let eff_ext = layout_v4::effective_ext_params(
                    chunk_index_format,
                    chunk_shape,
                    shape,
                    max_shape,
                    ext_params,
                );
                layout_v4::encode_chunked_layout_v4_v5(
                    chunk_index_format,
                    chunk_shape,
                    layout_address,
                    single_filtered_size,
                    single_filter_mask,
                    !filters.is_empty(),
                    &eff_ext,
                )?
            } else {
                encode_chunked_layout_message(
                    layout_address,
                    chunk_shape,
                    chunk_element_size(datatype)?,
                )?
            }
        }
        PlannedLayout::Compact => encode_compact_layout_message(compact_data)?,
        PlannedLayout::Virtual(_) => {
            let (heap_addr, heap_idx) = match vds_heap_obj {
                Some(obj_id) => heap.locate(obj_id),
                None => (0, 0),
            };
            hdf5_core::encode_virtual_layout_message(heap_addr, heap_idx)
        }
    };
    messages.push(HeaderMessage::new(MSG_DATA_LAYOUT, layout_payload));

    let mut dense_bytes = Vec::new();
    if let Some(cfg) = dense_storage {
        if attributes.len() > cfg.max_compact_attrs {
            let (attr_info_msg, abytes) = build_dense_attrs_for_object(
                attributes,
                heap,
                track_creation_order,
                cfg,
                dense_base_address,
            )?;
            messages.push(attr_info_msg);
            dense_bytes = abytes;
        } else {
            messages.extend(encode_attribute_header_messages(attributes, heap)?);
        }
    } else {
        messages.extend(encode_attribute_header_messages(attributes, heap)?);
    }
    let hdr = encode_object_header_v2_with_order(&messages, track_creation_order)?;
    Ok((hdr, dense_bytes))
}

/// Byte width of one dataset element as stored in chunked data, appended as
/// the trailing chunk dimension in the chunked layout message.
fn chunk_element_size(datatype: &Datatype) -> Result<u32> {
    let size = datatype_element_size(datatype)?;
    u32::try_from(size).map_err(|_| {
        Error::UnsupportedFeature("chunked element size exceeds layout message capacity".into())
    })
}

fn encode_attribute_header_messages(
    attributes: &[PlannedAttribute],
    heap: HeapLayout<'_>,
) -> Result<Vec<HeaderMessage>> {
    attributes
        .iter()
        .map(|attribute| {
            Ok(HeaderMessage::new(
                MSG_ATTRIBUTE,
                encode_attribute_message(attribute, heap)?,
            ))
        })
        .collect()
}

pub(crate) fn encode_object_header_v2(messages: &[HeaderMessage]) -> Result<Vec<u8>> {
    encode_object_header_v2_with_order(messages, false)
}

pub(crate) fn encode_object_header_v2_with_order(
    messages: &[HeaderMessage],
    track_attr_creation_order: bool,
) -> Result<Vec<u8>> {
    let mut encoded_msgs: Vec<Vec<u8>> = Vec::with_capacity(messages.len());
    let mut total_len = 0usize;
    let mut attr_order: u16 = 0;
    for message in messages {
        if message.payload.len() > u16::MAX as usize {
            return Err(Error::UnsupportedFeature(
                "single HDF5 object header message payload exceeds u16::MAX (65535 bytes)".into(),
            ));
        }
        let mut entry = Vec::with_capacity(6 + message.payload.len());
        entry.push(message.type_id);
        entry.extend_from_slice(&(message.payload.len() as u16).to_le_bytes());
        entry.push(message.flags);
        if track_attr_creation_order {
            let co = if message.type_id == MSG_ATTRIBUTE {
                let current = attr_order;
                attr_order = attr_order.checked_add(1).ok_or_else(|| {
                    Error::UnsupportedFeature(
                        "attribute creation-order index exceeded u16 capacity".into(),
                    )
                })?;
                current
            } else {
                0
            };
            entry.extend_from_slice(&co.to_le_bytes());
        }
        entry.extend_from_slice(&message.payload);
        total_len = total_len.saturating_add(entry.len());
        encoded_msgs.push(entry);
    }

    let flags_base = if track_attr_creation_order { 0x04 } else { 0 };
    if u16::try_from(total_len).is_ok() {
        let (size_flag, size_width) = size_width_for(total_len as u64)?;
        let mut bytes = Vec::with_capacity(12 + total_len);
        bytes.extend_from_slice(b"OHDR");
        bytes.push(2);
        bytes.push(size_flag | flags_base);
        write_uvar(total_len as u64, size_width, &mut bytes);
        for entry in &encoded_msgs {
            bytes.extend_from_slice(entry);
        }
        let checksum = jenkins_lookup3(&bytes);
        bytes.extend_from_slice(&checksum.to_le_bytes());
        return Ok(bytes);
    }

    // Overflow (> 64 KiB): pack initial messages + MSG_CONTINUATION (0x10) into
    // chunk0 (`OHDR`) and all remaining messages into an immediately following
    // `OCHK` continuation block (supports sizes > 64 KiB via 64-bit length).
    let cont_entry_len = if track_attr_creation_order {
        6 + 16
    } else {
        4 + 16
    };
    let chunk0_limit = (u16::MAX as usize) - cont_entry_len;
    let mut split_idx = 0usize;
    let mut chunk0_msg_len = 0usize;
    while split_idx < encoded_msgs.len()
        && chunk0_msg_len + encoded_msgs[split_idx].len() <= chunk0_limit
    {
        chunk0_msg_len += encoded_msgs[split_idx].len();
        split_idx += 1;
    }

    let mut ochk = Vec::from(&b"OCHK"[..]);
    for entry in &encoded_msgs[split_idx..] {
        ochk.extend_from_slice(entry);
    }
    let ochk_ck = jenkins_lookup3(&ochk);
    ochk.extend_from_slice(&ochk_ck.to_le_bytes());

    let chunk0_body_len = chunk0_msg_len + cont_entry_len;
    let (size_flag, size_width) = size_width_for(chunk0_body_len as u64)?;
    let mut ohdr = Vec::with_capacity(12 + chunk0_body_len + ochk.len());
    ohdr.extend_from_slice(b"OHDR");
    ohdr.push(2);
    ohdr.push(size_flag | flags_base);
    write_uvar(chunk0_body_len as u64, size_width, &mut ohdr);
    for entry in &encoded_msgs[..split_idx] {
        ohdr.extend_from_slice(entry);
    }
    ohdr.push(MSG_CONTINUATION);
    ohdr.extend_from_slice(&16u16.to_le_bytes());
    ohdr.push(0);
    if track_attr_creation_order {
        ohdr.extend_from_slice(&0u16.to_le_bytes());
    }
    // Placeholder offset patched once the header's file address is finalized.
    ohdr.extend_from_slice(&0u64.to_le_bytes());
    ohdr.extend_from_slice(&(ochk.len() as u64).to_le_bytes());
    let ohdr_ck = jenkins_lookup3(&ohdr);
    ohdr.extend_from_slice(&ohdr_ck.to_le_bytes());
    ohdr.extend_from_slice(&ochk);
    Ok(ohdr)
}

/// Patch the continuation offset inside a multi-chunk `OHDR` + `OCHK` buffer
/// produced by [`encode_object_header_v2_with_order`] once its file address is known.
fn patch_ohdr_continuation_address(header: &mut [u8], header_address: u64) {
    if header.len() < 8 || &header[..4] != b"OHDR" || header[4] != 2 {
        return;
    }
    let flags = header[5];
    let size_width = 1usize << (flags & 0x03);
    let prefix_end = 6 + size_width;
    if header.len() < prefix_end + 4 {
        return;
    }
    let mut chunk0_bytes = [0u8; 8];
    chunk0_bytes[..size_width].copy_from_slice(&header[6..prefix_end]);
    let chunk0_size = u64::from_le_bytes(chunk0_bytes) as usize;
    let ohdr_len = prefix_end.saturating_add(chunk0_size).saturating_add(4);
    if ohdr_len >= header.len() || header.get(ohdr_len..ohdr_len + 4) != Some(b"OCHK") {
        return;
    }
    let cont_payload_start = prefix_end + chunk0_size - 16;
    let ochk_addr = header_address.saturating_add(ohdr_len as u64);
    header[cont_payload_start..cont_payload_start + 8].copy_from_slice(&ochk_addr.to_le_bytes());
    let checksum = jenkins_lookup3(&header[..ohdr_len - 4]);
    header[ohdr_len - 4..ohdr_len].copy_from_slice(&checksum.to_le_bytes());
}

pub(crate) use links::encode_hard_link_message_with_order;

pub(crate) fn encode_attribute_message(
    attribute: &PlannedAttribute,
    heap: HeapLayout<'_>,
) -> Result<Vec<u8>> {
    let name_bytes = attribute.name.as_bytes();
    let datatype = encode_datatype_message(&attribute.datatype)?;
    // A zero-length NC_CHAR attribute uses an H5S_NULL dataspace, as netCDF-C
    // does; it is opt-in so rank-1 `[0]` string vectors keep their shape.
    let dataspace = if attribute.null_dataspace {
        vec![2, 0, 0, 2]
    } else {
        encode_dataspace_message(&attribute.shape, None)?
    };
    let raw_data = attribute.raw_data(heap);
    if name_bytes.len() + 1 > u16::MAX as usize
        || datatype.len() > u16::MAX as usize
        || dataspace.len() > u16::MAX as usize
    {
        return Err(Error::UnsupportedFeature(format!(
            "attribute '{}' is too large for compact attribute message emission",
            attribute.name
        )));
    }

    let mut bytes = Vec::new();
    bytes.push(3);
    bytes.push(0);
    bytes.extend_from_slice(&((name_bytes.len() + 1) as u16).to_le_bytes());
    bytes.extend_from_slice(&(datatype.len() as u16).to_le_bytes());
    bytes.extend_from_slice(&(dataspace.len() as u16).to_le_bytes());
    bytes.push(if attribute.name.is_ascii() { 0 } else { 1 });
    bytes.extend_from_slice(name_bytes);
    bytes.push(0);
    bytes.extend_from_slice(&datatype);
    bytes.extend_from_slice(&dataspace);
    bytes.extend_from_slice(&raw_data);
    Ok(bytes)
}

fn encode_dataspace_message(shape: &[u64], max_shape: Option<&[u64]>) -> Result<Vec<u8>> {
    if shape.len() > HDF5_MAX_RANK {
        return Err(Error::InvalidDefinition(format!(
            "dataspace rank {} exceeds HDF5 maximum rank {HDF5_MAX_RANK}",
            shape.len()
        )));
    }
    let mut bytes = Vec::new();
    bytes.push(2);
    bytes.push(shape.len() as u8);
    bytes.push(if max_shape.is_some() { 0x01 } else { 0x00 });
    bytes.push(if shape.is_empty() { 0 } else { 1 });
    for &dim in shape {
        bytes.extend_from_slice(&dim.to_le_bytes());
    }
    if let Some(max_shape) = max_shape {
        for &dim in max_shape {
            bytes.extend_from_slice(&dim.to_le_bytes());
        }
    }
    Ok(bytes)
}

fn encode_datatype_message(datatype: &Datatype) -> Result<Vec<u8>> {
    match datatype {
        Datatype::FixedPoint {
            size,
            signed,
            byte_order,
        } => {
            let mut flags = byte_order_flag(*byte_order);
            if *signed {
                flags |= 0x08;
            }
            let mut bytes = Vec::new();
            bytes.extend_from_slice(&class_word(0, 1, flags).to_le_bytes());
            bytes.extend_from_slice(&u32::from(*size).to_le_bytes());
            bytes.extend_from_slice(&0u16.to_le_bytes());
            bytes.extend_from_slice(&(u16::from(*size) * 8).to_le_bytes());
            Ok(bytes)
        }
        Datatype::FloatingPoint { size, byte_order } => {
            let (exp_location, exp_size, mantissa_size, exp_bias, sign_location) = match *size {
                2 => (10u8, 5u8, 10u8, 15u32, 15u32),
                4 => (23u8, 8u8, 23u8, 127u32, 31u32),
                8 => (52u8, 11u8, 52u8, 1023u32, 63u32),
                other => {
                    return Err(Error::UnsupportedFeature(format!(
                        "unsupported floating-point byte width {other}"
                    )))
                }
            };
            // Class flags: byte order in bit 0, implied mantissa
            // normalization in bits 4-5 (IEEE), and the sign-bit position in
            // bits 8-15 (readers reject a sign bit overlapping the mantissa).
            let flags = byte_order_flag(*byte_order) | 0x20 | (sign_location << 8);
            let mut bytes = Vec::new();
            bytes.extend_from_slice(&class_word(1, 1, flags).to_le_bytes());
            bytes.extend_from_slice(&u32::from(*size).to_le_bytes());
            bytes.extend_from_slice(&0u16.to_le_bytes());
            bytes.extend_from_slice(&(u16::from(*size) * 8).to_le_bytes());
            bytes.push(exp_location);
            bytes.push(exp_size);
            bytes.push(0);
            bytes.push(mantissa_size);
            bytes.extend_from_slice(&exp_bias.to_le_bytes());
            Ok(bytes)
        }
        Datatype::BFloat16 { byte_order } => {
            let flags = byte_order_flag(*byte_order) | 0x20 | (15u32 << 8);
            let mut bytes = Vec::new();
            bytes.extend_from_slice(&class_word(1, 1, flags).to_le_bytes());
            bytes.extend_from_slice(&2u32.to_le_bytes());
            bytes.extend_from_slice(&0u16.to_le_bytes());
            bytes.extend_from_slice(&16u16.to_le_bytes());
            bytes.push(7); // exp_location
            bytes.push(8); // exp_size
            bytes.push(0); // mant_location
            bytes.push(7); // mant_size
            bytes.extend_from_slice(&127u32.to_le_bytes());
            Ok(bytes)
        }
        Datatype::Complex {
            component_size,
            byte_order,
        } => {
            if !matches!(*component_size, 2 | 4 | 8) {
                return Err(Error::UnsupportedFeature(format!(
                    "unsupported H5T_COMPLEX component size {component_size}"
                )));
            }
            let base = encode_datatype_message(&Datatype::FloatingPoint {
                size: *component_size,
                byte_order: *byte_order,
            })?;
            let mut bytes = Vec::with_capacity(8 + base.len());
            bytes.extend_from_slice(&class_word(11, 5, 0).to_le_bytes());
            bytes.extend_from_slice(&(u32::from(*component_size) * 2).to_le_bytes());
            bytes.extend_from_slice(&base);
            Ok(bytes)
        }
        Datatype::String {
            size,
            encoding,
            padding,
        } => match size {
            StringSize::Fixed(size) => {
                let flags = string_padding_bits(*padding) | (string_encoding_bits(*encoding) << 4);
                let mut bytes = Vec::new();
                bytes.extend_from_slice(&class_word(3, 1, flags).to_le_bytes());
                bytes.extend_from_slice(&size.to_le_bytes());
                Ok(bytes)
            }
            // A variable-length string is a class-9 (variable-length) datatype
            // over the 1-byte fixed-point base libhdf5 uses; class 3 has no
            // zero-size encoding.
            StringSize::Variable => encode_datatype_message(&Datatype::VarLen {
                base: Box::new(Datatype::FixedPoint {
                    size: 1,
                    signed: false,
                    byte_order: ByteOrder::LittleEndian,
                }),
                kind: VarLenKind::String,
                encoding: *encoding,
                padding: *padding,
            }),
        },
        Datatype::Reference { ref_type, size } => {
            let (version, flags) = match ref_type {
                hdf5_core::ReferenceType::Object => (1u8, 0u32),
                hdf5_core::ReferenceType::DatasetRegion => (1u8, 1u32),
                hdf5_core::ReferenceType::Object2 => (4u8, 2u32),
                hdf5_core::ReferenceType::DatasetRegion2 => (4u8, 3u32),
                hdf5_core::ReferenceType::Attribute => (4u8, 4u32),
            };
            let mut bytes = Vec::new();
            bytes.extend_from_slice(&class_word(7, version, flags).to_le_bytes());
            bytes.extend_from_slice(&u32::from(*size).to_le_bytes());
            Ok(bytes)
        }
        Datatype::VarLen {
            base,
            kind,
            encoding,
            padding,
        } => {
            let kind_bits = match kind {
                VarLenKind::Sequence => 0,
                VarLenKind::String => 1,
                VarLenKind::Unknown(value) => u32::from(*value),
            };
            let flags = kind_bits
                | (string_padding_bits(*padding) << 4)
                | (string_encoding_bits(*encoding) << 8);
            let mut bytes = Vec::new();
            bytes.extend_from_slice(&class_word(9, 1, flags).to_le_bytes());
            bytes.extend_from_slice(&16u32.to_le_bytes());
            bytes.extend_from_slice(&encode_datatype_message(base)?);
            Ok(bytes)
        }
        Datatype::Bitfield { size, byte_order } => {
            let mut bytes = Vec::new();
            bytes.extend_from_slice(&class_word(4, 1, byte_order_flag(*byte_order)).to_le_bytes());
            bytes.extend_from_slice(&u32::from(*size).to_le_bytes());
            bytes.extend_from_slice(&0u16.to_le_bytes());
            bytes.extend_from_slice(&(u16::from(*size) * 8).to_le_bytes());
            Ok(bytes)
        }
        Datatype::Opaque { size, tag } => {
            if tag.as_bytes().contains(&0) {
                return Err(Error::InvalidDefinition(
                    "opaque datatype tag cannot contain NUL bytes".into(),
                ));
            }
            let (raw_tag_len, padded_tag_len) = if tag.is_empty() {
                (0usize, 0usize)
            } else {
                let raw = checked_add_usize(tag.len(), 1, "opaque datatype tag length")?;
                let raw_u64 = u64::try_from(raw).map_err(|_| {
                    Error::UnsupportedFeature("opaque datatype tag exceeds u64 capacity".into())
                })?;
                let padded = checked_usize(align_u64(raw_u64, 8), "opaque datatype tag length")?;
                (raw, padded)
            };
            let flags = u32::try_from(padded_tag_len).map_err(|_| {
                Error::UnsupportedFeature("opaque datatype tag exceeds u32 capacity".into())
            })?;
            if flags > 0xff {
                return Err(Error::UnsupportedFeature(
                    "opaque datatype padded tag length exceeds HDF5 class flag capacity (max 247 bytes)"
                        .into(),
                ));
            }
            let mut bytes = Vec::new();
            bytes.extend_from_slice(&class_word(5, 1, flags).to_le_bytes());
            bytes.extend_from_slice(&size.to_le_bytes());
            if raw_tag_len > 0 {
                bytes.extend_from_slice(tag.as_bytes());
                bytes.push(0);
                align_vec(&mut bytes, 8);
            }
            Ok(bytes)
        }
        Datatype::Compound { size, fields } => {
            let n_fields = u32::try_from(fields.len()).map_err(|_| {
                Error::UnsupportedFeature(
                    "compound datatype member count exceeds u32 capacity".into(),
                )
            })?;
            if n_fields > 0xffff {
                return Err(Error::UnsupportedFeature(
                    "compound datatype member count exceeds HDF5 class flag capacity".into(),
                ));
            }
            if n_fields == 0 {
                return Err(Error::InvalidDefinition(
                    "compound datatype requires at least one member".into(),
                ));
            }
            let offset_size = compound_member_offset_size(*size);
            let mut bytes = Vec::new();
            bytes.extend_from_slice(&class_word(6, 3, n_fields).to_le_bytes());
            bytes.extend_from_slice(&size.to_le_bytes());
            let mut names = std::collections::BTreeSet::new();
            let mut ranges: Vec<(u32, u32, &str)> = Vec::with_capacity(fields.len());
            for field in fields {
                encode_datatype_name(&field.name, "compound field")?;
                if !names.insert(field.name.as_str()) {
                    return Err(Error::InvalidDefinition(format!(
                        "duplicate compound field '{}'",
                        field.name
                    )));
                }
                let field_size =
                    u32::try_from(datatype_element_size(&field.datatype)?).map_err(|_| {
                        Error::UnsupportedFeature(format!(
                            "compound field '{}' size exceeds u32 capacity",
                            field.name
                        ))
                    })?;
                let field_end = field.byte_offset.checked_add(field_size).ok_or_else(|| {
                    Error::InvalidDefinition(format!(
                        "compound field '{}' offset overflows datatype size",
                        field.name
                    ))
                })?;
                if field_end > *size {
                    return Err(Error::InvalidDefinition(format!(
                        "compound field '{}' byte range {}..{} is outside datatype size {size}",
                        field.name, field.byte_offset, field_end
                    )));
                }
                ranges.push((field.byte_offset, field_end, field.name.as_str()));
                bytes.extend_from_slice(field.name.as_bytes());
                bytes.push(0);
                write_uvar(u64::from(field.byte_offset), offset_size, &mut bytes);
                bytes.extend_from_slice(&encode_datatype_message(&field.datatype)?);
            }
            ranges.sort_unstable_by_key(|&(start, end, _)| (start, end));
            for pair in ranges.windows(2) {
                let (prev_start, prev_end, prev_name) = pair[0];
                let (curr_start, curr_end, curr_name) = pair[1];
                if prev_end > curr_start {
                    return Err(Error::InvalidDefinition(format!(
                        "compound fields '{prev_name}' ({prev_start}..{prev_end}) and '{curr_name}' ({curr_start}..{curr_end}) overlap"
                    )));
                }
            }
            Ok(bytes)
        }
        Datatype::Enum { base, members } => {
            let n_members = u32::try_from(members.len()).map_err(|_| {
                Error::UnsupportedFeature("enum datatype member count exceeds u32 capacity".into())
            })?;
            if n_members > 0xffff {
                return Err(Error::UnsupportedFeature(
                    "enum datatype member count exceeds HDF5 class flag capacity".into(),
                ));
            }
            if !matches!(base.as_ref(), Datatype::FixedPoint { .. }) {
                return Err(Error::InvalidDefinition(
                    "enum datatype base must be fixed-point integer".into(),
                ));
            }
            let value_size = datatype_element_size(base)?;
            let value_size_u32 = u32::try_from(value_size).map_err(|_| {
                Error::UnsupportedFeature("enum datatype value size exceeds u32 capacity".into())
            })?;
            let mut bytes = Vec::new();
            bytes.extend_from_slice(&class_word(8, 3, n_members).to_le_bytes());
            bytes.extend_from_slice(&value_size_u32.to_le_bytes());
            bytes.extend_from_slice(&encode_datatype_message(base)?);
            let mut names = std::collections::BTreeSet::new();
            for member in members {
                encode_datatype_name(&member.name, "enum member")?;
                if !names.insert(member.name.as_str()) {
                    return Err(Error::InvalidDefinition(format!(
                        "duplicate enum member '{}'",
                        member.name
                    )));
                }
                bytes.extend_from_slice(member.name.as_bytes());
                bytes.push(0);
            }
            for member in members {
                if member.value.len() != value_size {
                    return Err(Error::InvalidDefinition(format!(
                        "enum member '{}' value byte length must be {value_size}, got {}",
                        member.name,
                        member.value.len()
                    )));
                }
                bytes.extend_from_slice(&member.value);
            }
            Ok(bytes)
        }
        Datatype::Array { base, dims } => {
            if dims.len() > HDF5_MAX_RANK {
                return Err(Error::InvalidDefinition(format!(
                    "array datatype rank {} exceeds HDF5 maximum rank {HDF5_MAX_RANK}",
                    dims.len()
                )));
            }
            let rank = u8::try_from(dims.len()).map_err(|_| {
                Error::UnsupportedFeature("array datatype rank exceeds HDF5 capacity".into())
            })?;
            let element_size = datatype_element_size(datatype)?;
            let element_size_u32 = u32::try_from(element_size).map_err(|_| {
                Error::UnsupportedFeature("array datatype element size exceeds u32 capacity".into())
            })?;
            let mut bytes = Vec::new();
            bytes.extend_from_slice(&class_word(10, 3, 0).to_le_bytes());
            bytes.extend_from_slice(&element_size_u32.to_le_bytes());
            bytes.push(rank);
            for &dim in dims {
                let dim = u32::try_from(dim).map_err(|_| {
                    Error::UnsupportedFeature(
                        "array datatype dimension exceeds HDF5 u32 capacity".into(),
                    )
                })?;
                bytes.extend_from_slice(&dim.to_le_bytes());
            }
            bytes.extend_from_slice(&encode_datatype_message(base)?);
            Ok(bytes)
        }
    }
}

fn encode_datatype_name(name: &str, context: &str) -> Result<()> {
    if name.is_empty() {
        return Err(Error::InvalidDefinition(format!(
            "{context} name must not be empty"
        )));
    }
    if name.as_bytes().contains(&0) {
        return Err(Error::InvalidDefinition(format!(
            "{context} name cannot contain NUL bytes"
        )));
    }
    Ok(())
}

fn compound_member_offset_size(size: u32) -> usize {
    match size {
        0..=0xff => 1,
        0x100..=0xffff => 2,
        0x1_0000..=0xff_ffff => 3,
        _ => 4,
    }
}

fn align_vec(bytes: &mut Vec<u8>, align: usize) {
    let padding = (align - (bytes.len() % align)) % align;
    bytes.resize(bytes.len() + padding, 0);
}

fn encode_contiguous_layout_message(address: u64, size: u64) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(18);
    bytes.push(3);
    bytes.push(1);
    bytes.extend_from_slice(&address.to_le_bytes());
    bytes.extend_from_slice(&size.to_le_bytes());
    bytes
}

/// Version-3 chunked layout: the v1 B-tree root address, then the chunk
/// dimensions as 4-byte values with the element size as the trailing one.
fn encode_chunked_layout_message(
    btree_address: u64,
    chunk_shape: &[u64],
    element_size: u32,
) -> Result<Vec<u8>> {
    let ndims = u8::try_from(chunk_shape.len() + 1).map_err(|_| {
        Error::InvalidDefinition("chunked dataset rank exceeds HDF5 rank field capacity".into())
    })?;
    let mut bytes = Vec::with_capacity(3 + usize::from(OFFSET_SIZE) + usize::from(ndims) * 4);
    bytes.push(3);
    bytes.push(2);
    bytes.push(ndims);
    bytes.extend_from_slice(&btree_address.to_le_bytes());
    for &dim in chunk_shape {
        let dim = u32::try_from(dim).map_err(|_| {
            Error::InvalidDefinition("chunk dimension exceeds HDF5 layout message capacity".into())
        })?;
        bytes.extend_from_slice(&dim.to_le_bytes());
    }
    bytes.extend_from_slice(&element_size.to_le_bytes());
    Ok(bytes)
}

fn encode_compact_layout_message(data: &[u8]) -> Result<Vec<u8>> {
    let size = u16::try_from(data.len()).map_err(|_| {
        Error::UnsupportedFeature(
            "compact HDF5 dataset data exceeds u16 byte length capacity".into(),
        )
    })?;
    let mut bytes = Vec::with_capacity(4 + data.len());
    bytes.push(3);
    bytes.push(0);
    bytes.extend_from_slice(&size.to_le_bytes());
    bytes.extend_from_slice(data);
    Ok(bytes)
}

/// Space-allocation-time codes (bits 0-1) for the v3 fill value message.
const ALLOC_TIME_EARLY: u8 = 1;
const ALLOC_TIME_LATE: u8 = 2;
const ALLOC_TIME_INCREMENTAL: u8 = 3;
/// Fill-value-write-time codes (bits 2-3) per HDF5 spec and `H5D_fill_time_t`.
const FILL_WRITE_TIME_ALLOC: u8 = 0 << 2;
const FILL_WRITE_TIME_NEVER: u8 = 1 << 2;
const FILL_WRITE_TIME_IFSET: u8 = 2 << 2;
/// Flag bit 5: the message carries a defined fill value (size + data).
const FILL_VALUE_DEFINED: u8 = 0x20;

fn alloc_time_bits(alloc_time: AllocTime) -> u8 {
    match alloc_time {
        AllocTime::Early => ALLOC_TIME_EARLY,
        AllocTime::Late => ALLOC_TIME_LATE,
        AllocTime::Incremental => ALLOC_TIME_INCREMENTAL,
    }
}

fn fill_time_bits(fill_time: FillTime) -> u8 {
    match fill_time {
        FillTime::Always => FILL_WRITE_TIME_ALLOC,
        FillTime::Never => FILL_WRITE_TIME_NEVER,
        FillTime::IfSet => FILL_WRITE_TIME_IFSET,
    }
}

fn encode_fill_value_message(
    fill_value: &[u8],
    alloc_time: u8,
    fill_time: FillTime,
) -> Result<Vec<u8>> {
    let size = u32::try_from(fill_value.len()).map_err(|_| {
        Error::UnsupportedFeature("HDF5 fill value exceeds u32 byte length capacity".into())
    })?;
    let mut bytes = Vec::with_capacity(6 + fill_value.len());
    bytes.push(3);
    bytes.push(alloc_time | fill_time_bits(fill_time) | FILL_VALUE_DEFINED);
    bytes.extend_from_slice(&size.to_le_bytes());
    bytes.extend_from_slice(fill_value);
    Ok(bytes)
}

/// Fill value message for datasets without a user fill: allocation/write time
/// only, no defined value (readers use the library default of all zeros).
fn encode_default_fill_value_message(alloc_time: u8, fill_time: FillTime) -> Vec<u8> {
    vec![3, alloc_time | fill_time_bits(fill_time)]
}

fn encode_filter_pipeline_message(filters: &[FilterDescription]) -> Result<Vec<u8>> {
    let filter_count = u8::try_from(filters.len()).map_err(|_| {
        Error::UnsupportedFeature("HDF5 filter pipeline exceeds u8 filter count capacity".into())
    })?;
    let mut bytes = Vec::new();
    bytes.push(2);
    bytes.push(filter_count);
    for filter in filters {
        bytes.extend_from_slice(&filter.id.to_le_bytes());
        if filter.id >= 256 {
            let name_len = filter.name.as_ref().map_or(0usize, |name| name.len() + 1);
            let name_len = u16::try_from(name_len).map_err(|_| {
                Error::UnsupportedFeature(format!(
                    "HDF5 filter {} name exceeds u16 byte length capacity",
                    filter.id
                ))
            })?;
            bytes.extend_from_slice(&name_len.to_le_bytes());
        }
        bytes.extend_from_slice(&0u16.to_le_bytes());
        let client_count = u16::try_from(filter.client_data.len()).map_err(|_| {
            Error::UnsupportedFeature(format!(
                "HDF5 filter {} client data exceeds u16 count capacity",
                filter.id
            ))
        })?;
        bytes.extend_from_slice(&client_count.to_le_bytes());
        if filter.id >= 256 {
            if let Some(name) = &filter.name {
                bytes.extend_from_slice(name.as_bytes());
                bytes.push(0);
            }
        }
        for value in &filter.client_data {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    Ok(bytes)
}

fn class_word(class: u8, version: u8, flags: u32) -> u32 {
    u32::from(class) | (u32::from(version) << 4) | (flags << 8)
}

fn byte_order_flag(byte_order: ByteOrder) -> u32 {
    match byte_order {
        ByteOrder::LittleEndian => 0,
        ByteOrder::BigEndian => 1,
    }
}

fn string_padding_bits(padding: StringPadding) -> u32 {
    match padding {
        StringPadding::NullTerminate => 0,
        StringPadding::NullPad => 1,
        StringPadding::SpacePad => 2,
    }
}

fn string_encoding_bits(encoding: StringEncoding) -> u32 {
    match encoding {
        StringEncoding::Ascii => 0,
        StringEncoding::Utf8 => 1,
    }
}

pub fn datatype_element_size(datatype: &Datatype) -> Result<usize> {
    let size = match datatype {
        Datatype::FixedPoint { size, .. }
        | Datatype::FloatingPoint { size, .. }
        | Datatype::Bitfield { size, .. }
        | Datatype::Reference { size, .. } => Ok(*size as usize),
        Datatype::BFloat16 { .. } => Ok(2),
        Datatype::Complex { component_size, .. } => Ok(usize::from(*component_size) * 2),
        Datatype::String {
            size: StringSize::Fixed(size),
            ..
        } => Ok(*size as usize),
        Datatype::Compound { size, .. } | Datatype::Opaque { size, .. } => Ok(*size as usize),
        Datatype::Array { base, dims } => {
            if dims.is_empty() {
                return Err(Error::InvalidDefinition(
                    "array datatype must have at least one dimension".into(),
                ));
            }
            if dims.contains(&0) {
                return Err(Error::InvalidDefinition(
                    "array datatype dimensions must be non-zero".into(),
                ));
            }
            let base_size = datatype_element_size(base)?;
            let count = dims.iter().try_fold(1usize, |acc, &dim| {
                let dim = checked_usize(dim, "array datatype dimension")?;
                checked_mul_usize(acc, dim, "array datatype element count")
            })?;
            checked_mul_usize(base_size, count, "array datatype byte size")
        }
        Datatype::Enum { base, .. } => datatype_element_size(base),
        Datatype::String {
            size: StringSize::Variable,
            ..
        } => Ok(16),
        Datatype::VarLen { .. } => Ok(16),
    }?;
    if size == 0 {
        return Err(Error::InvalidDefinition(
            "datatype byte size must be non-zero".into(),
        ));
    }
    Ok(size)
}

fn validate_vlen_sequence_base(datatype: &Datatype) -> Result<()> {
    if datatype_element_size(datatype)? == 0 {
        return Err(Error::InvalidDefinition(
            "variable-length sequence base datatype must have non-zero byte size".into(),
        ));
    }
    match datatype {
        Datatype::String {
            size: StringSize::Variable,
            ..
        }
        | Datatype::VarLen { .. } => Err(Error::UnsupportedFeature(
            "nested heap-backed variable-length sequence bases are not emitted yet".into(),
        )),
        Datatype::Compound { fields, .. } => {
            for field in fields {
                validate_vlen_sequence_base(&field.datatype)?;
            }
            Ok(())
        }
        Datatype::Array { base, .. } | Datatype::Enum { base, .. } => {
            validate_vlen_sequence_base(base)
        }
        Datatype::FixedPoint { .. }
        | Datatype::FloatingPoint { .. }
        | Datatype::BFloat16 { .. }
        | Datatype::Complex { .. }
        | Datatype::Bitfield { .. }
        | Datatype::Reference { .. }
        | Datatype::String {
            size: StringSize::Fixed(_),
            ..
        }
        | Datatype::Opaque { .. } => Ok(()),
    }
}

fn validate_writer_filters(
    dataset: &DatasetBuilder,
    element_size: usize,
) -> Result<Vec<FilterDescription>> {
    for filter in &dataset.filters {
        match filter.id {
            FILTER_ZFP | FILTER_SZ3 => {
                let codec = if filter.id == FILTER_ZFP {
                    "ZFP"
                } else {
                    "SZ3"
                };
                match dataset.datatype {
                    Datatype::FloatingPoint {
                        size: 4 | 8,
                        byte_order: ByteOrder::LittleEndian,
                    } => {}
                    _ => {
                        return Err(Error::InvalidDefinition(format!(
                            "{codec} filter requires little-endian 32-bit or 64-bit floating-point datatype, got {:?}",
                            dataset.datatype
                        )));
                    }
                }
            }
            _ => {}
        }
    }
    validate_writer_filters_raw(
        &dataset.layout,
        &dataset.shape,
        &dataset.filters,
        element_size,
    )
}

pub(crate) fn validate_writer_filters_raw(
    layout: &PlannedLayout,
    shape: &[u64],
    raw_filters: &[FilterDescription],
    element_size: usize,
) -> Result<Vec<FilterDescription>> {
    if raw_filters.is_empty() {
        return Ok(Vec::new());
    }
    let PlannedLayout::Chunked { chunk_shape } = layout else {
        return Err(Error::InvalidDefinition(
            "filtered HDF5 datasets must use chunked layout".into(),
        ));
    };
    let _ = chunk_count(shape, chunk_shape)?;
    let mut filters = Vec::with_capacity(raw_filters.len());
    for filter in raw_filters {
        match filter.id {
            FILTER_DEFLATE => {
                if filter.client_data.len() != 1 || filter.client_data[0] > 9 {
                    return Err(Error::InvalidDefinition(
                        "deflate filter requires one compression level in 0..=9".into(),
                    ));
                }
                if filter.name.is_some() {
                    return Err(Error::InvalidDefinition(
                        "well-known HDF5 deflate filter must not carry a name".into(),
                    ));
                }
                filters.push(filter.clone());
            }
            FILTER_SHUFFLE => {
                if filter.name.is_some() {
                    return Err(Error::InvalidDefinition(
                        "well-known HDF5 shuffle filter must not carry a name".into(),
                    ));
                }
                let element_size_client_data = u32::try_from(element_size).map_err(|_| {
                    Error::UnsupportedFeature(
                        "shuffle filter element size exceeds u32 capacity".into(),
                    )
                })?;
                match filter.client_data.as_slice() {
                    [] => filters.push(FilterDescription {
                        id: FILTER_SHUFFLE,
                        name: None,
                        client_data: vec![element_size_client_data],
                    }),
                    [size] if *size == element_size_client_data => filters.push(filter.clone()),
                    [_] => {
                        return Err(Error::InvalidDefinition(format!(
                            "shuffle filter element size must match datatype element size {element_size}"
                        )));
                    }
                    _ => {
                        return Err(Error::InvalidDefinition(
                            "shuffle filter requires zero or one element-size client value".into(),
                        ));
                    }
                }
            }
            FILTER_FLETCHER32 => {
                if filter.name.is_some() {
                    return Err(Error::InvalidDefinition(
                        "well-known HDF5 Fletcher32 filter must not carry a name".into(),
                    ));
                }
                if !filter.client_data.is_empty() {
                    return Err(Error::InvalidDefinition(
                        "Fletcher32 filter must not carry client data".into(),
                    ));
                }
                filters.push(filter.clone());
            }
            FILTER_ZSTD => {
                if filter.client_data.len() > 1 {
                    return Err(Error::InvalidDefinition(
                        "Zstd filter accepts zero or one compression level value".into(),
                    ));
                }
                let cd = if filter.client_data.is_empty() {
                    vec![3]
                } else {
                    filter.client_data.clone()
                };
                filters.push(FilterDescription {
                    id: FILTER_ZSTD,
                    name: filter.name.clone().or_else(|| Some("zstd".into())),
                    client_data: cd,
                });
            }
            FILTER_LZF => {
                let chunk_bytes = chunk_shape
                    .iter()
                    .try_fold(element_size as u64, |acc, &d| acc.checked_mul(d))
                    .unwrap_or(0);
                let cd = hdf5_core::lzf::normalize_cd_values(&filter.client_data, chunk_bytes)
                    .map_err(|e| Error::InvalidDefinition(e.to_string()))?;
                filters.push(FilterDescription {
                    id: FILTER_LZF,
                    name: filter.name.clone().or_else(|| Some("lzf".into())),
                    client_data: cd,
                });
            }
            FILTER_BZIP2 => {
                let level = filter.client_data.first().copied().unwrap_or(9);
                if !(1..=9).contains(&level) {
                    return Err(Error::InvalidDefinition(
                        "BZip2 filter requires block size level in 1..=9".into(),
                    ));
                }
                filters.push(FilterDescription {
                    id: FILTER_BZIP2,
                    name: filter.name.clone().or_else(|| Some("bzip2".into())),
                    client_data: vec![level],
                });
            }
            #[cfg(feature = "lz4")]
            FILTER_LZ4 => {
                filters.push(FilterDescription {
                    id: FILTER_LZ4,
                    name: filter.name.clone().or_else(|| Some("lz4".into())),
                    client_data: filter.client_data.clone(),
                });
            }
            FILTER_BLOSC | FILTER_BLOSC2 => {
                let _ = filters::parse_blosc_cd_values(&filter.client_data, element_size)?;
                let mut cd = filter.client_data.clone();
                if cd.len() < 7 {
                    cd.resize(7, 0);
                }
                if cd[2] == 0 {
                    cd[2] = element_size as u32;
                }
                filters.push(FilterDescription {
                    id: filter.id,
                    name: filter
                        .name
                        .clone()
                        .or_else(|| registered_filter_name(filter.id).map(str::to_string)),
                    client_data: cd,
                });
            }
            FILTER_BITSHUFFLE => {
                let (_, _, _) =
                    hdf5_core::bitshuffle::parse_client_data(&filter.client_data, element_size)
                        .map_err(|e| Error::InvalidDefinition(e.to_string()))?;
                let mut cd = filter.client_data.clone();
                if cd.len() < 5 {
                    cd.resize(5, 0);
                }
                if cd[2] == 0 {
                    cd[2] = element_size as u32;
                }
                filters.push(FilterDescription {
                    id: FILTER_BITSHUFFLE,
                    name: filter.name.clone().or_else(|| Some("bitshuffle".into())),
                    client_data: cd,
                });
            }
            FILTER_SZIP => {
                filters_ccsds::validate_params(&filter.client_data)?;
                filters.push(filter.clone());
            }
            FILTER_NBIT => {
                filters_packed::validate_nbit(&filter.client_data)?;
                filters.push(filter.clone());
            }
            FILTER_SCALEOFFSET => {
                filters_packed::validate_scaleoffset(&filter.client_data)?;
                filters.push(filter.clone());
            }
            FILTER_ZFP => {
                let (_cfg, kind, dims) =
                    hdf5_core::zfp::ZfpConfig::from_cd_values(&filter.client_data)
                        .map_err(|e| Error::InvalidDefinition(e.to_string()))?;
                if element_size != kind.byte_size() {
                    return Err(Error::InvalidDefinition(format!(
                        "ZFP element_size {element_size} does not match cd_values datatype width {}",
                        kind.byte_size()
                    )));
                }
                let cd_dims_u64: Vec<u64> = dims.iter().map(|&d| u64::from(d)).collect();
                if cd_dims_u64.as_slice() != chunk_shape.as_slice() {
                    return Err(Error::InvalidDefinition(format!(
                        "ZFP cd_values chunk dims {dims:?} do not match dataset chunk_shape {chunk_shape:?}"
                    )));
                }
                filters.push(FilterDescription {
                    id: FILTER_ZFP,
                    name: filter.name.clone().or_else(|| Some("zfp".into())),
                    client_data: filter.client_data.clone(),
                });
            }
            FILTER_SZ3 => {
                let (_cfg, kind, dims) =
                    hdf5_core::sz3::Sz3Config::from_cd_values(&filter.client_data)
                        .map_err(|e| Error::InvalidDefinition(e.to_string()))?;
                if element_size != kind.byte_size() {
                    return Err(Error::InvalidDefinition(format!(
                        "SZ3 element_size {element_size} does not match cd_values datatype width {}",
                        kind.byte_size()
                    )));
                }
                let cd_dims_u64: Vec<u64> = dims.iter().map(|&d| u64::from(d)).collect();
                if cd_dims_u64.as_slice() != chunk_shape.as_slice() {
                    return Err(Error::InvalidDefinition(format!(
                        "SZ3 cd_values chunk dims {dims:?} do not match dataset chunk_shape {chunk_shape:?}"
                    )));
                }
                filters.push(FilterDescription {
                    id: FILTER_SZ3,
                    name: filter.name.clone().or_else(|| Some("sz3".into())),
                    client_data: filter.client_data.clone(),
                });
            }
            other => {
                return Err(Error::UnsupportedFeature(format!(
                    "{} is not implemented for writing",
                    format_filter_id(other)
                )));
            }
        }
    }
    Ok(filters)
}

fn ensure_datatype_matches_element<T: H5WriteElement>(datatype: &Datatype) -> Result<()> {
    let expected = T::hdf5_type_with_order(numeric_datatype_order(datatype)?);
    if &expected != datatype {
        return Err(Error::InvalidDefinition(format!(
            "typed data does not match dataset datatype: expected {datatype:?}, got {expected:?}"
        )));
    }
    Ok(())
}

pub(crate) fn chunk_count(shape: &[u64], chunk_shape: &[u64]) -> Result<u64> {
    if shape.contains(&0) {
        return Ok(0);
    }
    shape
        .iter()
        .zip(chunk_shape)
        .try_fold(1u64, |acc, (&dim, &chunk_dim)| {
            checked_mul_u64(acc, dim.div_ceil(chunk_dim), "chunk count")
        })
}

fn validate_chunk_grid(
    shape: &[u64],
    chunk_shape: &[u64],
    element_size: usize,
) -> Result<(Vec<u64>, usize, u64)> {
    if shape.is_empty() {
        return Err(Error::InvalidDefinition(
            "chunked scalar HDF5 datasets are not supported".into(),
        ));
    }
    if chunk_shape.len() != shape.len() {
        return Err(Error::InvalidDefinition(
            "chunk shape rank must match dataset rank".into(),
        ));
    }

    let mut chunks_per_dim = Vec::with_capacity(shape.len());
    for (&dim, &chunk_dim) in shape.iter().zip(chunk_shape) {
        if chunk_dim == 0 {
            return Err(Error::InvalidDefinition(
                "chunk dimensions must be non-zero".into(),
            ));
        }
        u32::try_from(chunk_dim).map_err(|_| {
            Error::InvalidDefinition("chunk dimension exceeds HDF5 layout message capacity".into())
        })?;
        chunks_per_dim.push(dim.div_ceil(chunk_dim));
    }
    let chunk_elements = chunk_shape.iter().try_fold(1u64, |acc, &dim| {
        checked_mul_u64(acc, dim, "chunk element count")
    })?;
    let element_size_u64 = u64::try_from(element_size).map_err(|_| {
        Error::InvalidDefinition("datatype element size exceeds u64 capacity".into())
    })?;
    let chunk_bytes_u64 = checked_mul_u64(chunk_elements, element_size_u64, "chunk byte length")?;
    let chunk_bytes = checked_usize(chunk_bytes_u64, "chunk byte length")?;
    let total_chunks = if shape.contains(&0) {
        0
    } else {
        chunks_per_dim.iter().try_fold(1u64, |acc, &count| {
            checked_mul_u64(acc, count, "chunk count")
        })?
    };
    Ok((chunks_per_dim, chunk_bytes, total_chunks))
}

fn unfiltered_chunked_total_bytes(
    shape: &[u64],
    chunk_shape: &[u64],
    element_size: usize,
) -> Result<usize> {
    let (_chunks_per_dim, chunk_bytes, total_chunks) =
        validate_chunk_grid(shape, chunk_shape, element_size)?;
    if total_chunks == 0 {
        return Ok(0);
    }
    let total_u64 = checked_mul_u64(
        total_chunks,
        u64::try_from(chunk_bytes).unwrap_or(u64::MAX),
        "chunked data length",
    )?;
    checked_usize(total_u64, "chunked data length")
}

#[expect(
    clippy::too_many_arguments,
    reason = "streams unfiltered chunks straight to a seekable sink without materializing a duplicate full-dataset buffer"
)]
fn stream_unfiltered_chunks_to_sink(
    sink: &mut dyn WriteSeek,
    mut written: u64,
    data_address: u64,
    aligned_chunks: &[(u64, usize, u64)],
    raw_data: &[u8],
    shape: &[u64],
    chunk_shape: &[u64],
    element_size: usize,
    fill_value: Option<&[u8]>,
) -> Result<u64> {
    let (chunks_per_dim, chunk_bytes, total_chunks) =
        validate_chunk_grid(shape, chunk_shape, element_size)?;
    if total_chunks == 0 {
        if aligned_chunks.is_empty() {
            written = pad_sink_to(sink, written, data_address)?;
        }
        return Ok(written);
    }
    if aligned_chunks.is_empty() {
        written = pad_sink_to(sink, written, data_address)?;
    }

    let dataset_strides = row_major_strides(shape, "dataset stride")?;
    let chunk_strides = row_major_strides(chunk_shape, "chunk stride")?;
    let mut chunk_indices = vec![0u64; shape.len()];
    let mut chunk_buf = vec![0u8; chunk_bytes];
    let mut starts = Vec::with_capacity(shape.len());
    let mut counts = Vec::with_capacity(shape.len());
    let total_usize = checked_usize(total_chunks, "chunk count")?;

    for chunk_linear in 0..total_usize {
        starts.clear();
        counts.clear();
        let mut is_full = true;
        for ((&chunk_index, &chunk_dim), &dim) in chunk_indices.iter().zip(chunk_shape).zip(shape) {
            let start = checked_mul_u64(chunk_index, chunk_dim, "chunk start")?;
            let count = (dim - start).min(chunk_dim);
            if count != chunk_dim {
                is_full = false;
            }
            starts.push(start);
            counts.push(count);
        }
        if !is_full {
            streaming::fill_slice_in_place(&mut chunk_buf, fill_value, element_size);
        }
        let src_start =
            starts
                .iter()
                .zip(&dataset_strides)
                .try_fold(0u64, |acc, (&start, &stride)| {
                    checked_add_u64(
                        acc,
                        checked_mul_u64(start, stride, "chunk source element offset")?,
                        "chunk source element offset",
                    )
                })?;
        copy_chunk_rows(
            raw_data,
            &mut chunk_buf,
            element_size,
            &dataset_strides,
            &chunk_strides,
            &counts,
            0,
            src_start,
            0,
            0,
        )?;
        if let Some(&(_, _, abs_addr)) = aligned_chunks.get(chunk_linear) {
            written = pad_sink_to(sink, written, abs_addr)?;
        }
        sink.write_all(&chunk_buf)?;
        written = checked_add_u64(
            written,
            u64::try_from(chunk_bytes)
                .map_err(|_| Error::InvalidDefinition("unfiltered chunk length overflow".into()))?,
            "unfiltered chunk end",
        )?;
        increment_row_major_index(&mut chunk_indices, &chunks_per_dim);
    }

    Ok(written)
}

fn filtered_chunk_storage_data(
    raw_data: &[u8],
    shape: &[u64],
    chunk_shape: &[u64],
    element_size: usize,
    filters: &[FilterDescription],
    fill_value: Option<&[u8]>,
    deflate_profile: DeflateProfile,
) -> Result<(Vec<u8>, Option<PreparedChunkIndex>)> {
    let (storage, abs_entries) = encode_chunked_raw_abs(
        raw_data,
        shape,
        chunk_shape,
        element_size,
        filters,
        fill_value,
        0,
        deflate_profile,
    )?;
    if abs_entries.is_empty() {
        return Ok((storage, None));
    }
    let entries = abs_entries
        .into_iter()
        .map(|(scaled_offsets, loc)| PreparedChunkIndexEntry {
            relative_address: loc.address,
            size: loc.size,
            filter_mask: loc.filter_mask,
            scaled_offsets,
        })
        .collect();
    Ok((
        storage,
        Some(PreparedChunkIndex {
            chunk_shape: chunk_shape.to_vec(),
            chunks: entries,
        }),
    ))
}

/// Pack and optionally filter all chunks of `raw_data` in parallel (using
/// Rayon when enabled and the workload exceeds the threshold), returning the
/// concatenated chunk bytes and B-tree entries anchored at `base_address`.
pub(crate) type ChunkEntryList = Vec<(Vec<u64>, ChunkLocation)>;

#[expect(
    clippy::too_many_arguments,
    reason = "packs and filters all chunks of a dataset in parallel batches"
)]
pub(crate) fn encode_chunked_raw_abs(
    raw_data: &[u8],
    shape: &[u64],
    chunk_shape: &[u64],
    element_size: usize,
    filters: &[FilterDescription],
    fill_value: Option<&[u8]>,
    base_address: u64,
    deflate_profile: DeflateProfile,
) -> Result<(Vec<u8>, ChunkEntryList)> {
    let (chunks_per_dim, chunk_bytes, total_chunks) =
        validate_chunk_grid(shape, chunk_shape, element_size)?;
    if total_chunks == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let total_chunks_usize = checked_usize(total_chunks, "chunk count")?;

    let dataset_strides = row_major_strides(shape, "dataset stride")?;
    let chunk_strides = row_major_strides(chunk_shape, "chunk stride")?;
    let grid_strides = row_major_strides(&chunks_per_dim, "chunk grid stride")?;

    // Encode chunks in bounded parallel batches, draining each batch directly
    // into `storage` so transient Vec<Vec<u8>> allocations stay window-bounded.
    let mut storage = Vec::new();
    let mut entries = Vec::with_capacity(total_chunks_usize);
    let mut chunk_indices = vec![0u64; shape.len()];
    let batch_config = filters::CompressionBatchConfig {
        deflate_profile,
        ..filters::CompressionBatchConfig::default()
    };

    let _ = filters::encode_chunks_batched(
        total_chunks_usize,
        chunk_bytes,
        &batch_config,
        |scratch, linear_idx| {
            let mut rem = u64::try_from(linear_idx)
                .map_err(|_| Error::InvalidDefinition("chunk index overflow".into()))?;
            let mut starts = Vec::with_capacity(shape.len());
            let mut counts = Vec::with_capacity(shape.len());
            let mut is_full = true;
            for ((&g_stride, &chunk_dim), &dim) in grid_strides.iter().zip(chunk_shape).zip(shape) {
                let c_idx = rem / g_stride;
                rem %= g_stride;
                let start = checked_mul_u64(c_idx, chunk_dim, "chunk start")?;
                let count = (dim - start).min(chunk_dim);
                if count != chunk_dim {
                    is_full = false;
                }
                starts.push(start);
                counts.push(count);
            }
            let src_start =
                starts
                    .iter()
                    .zip(&dataset_strides)
                    .try_fold(0u64, |acc, (&start, &stride)| {
                        checked_add_u64(
                            acc,
                            checked_mul_u64(start, stride, "chunk source element offset")?,
                            "chunk source element offset",
                        )
                    })?;
            if scratch.raw_chunk.len() != chunk_bytes {
                scratch.raw_chunk.resize(chunk_bytes, 0);
            }
            if !is_full {
                streaming::fill_slice_in_place(&mut scratch.raw_chunk, fill_value, element_size);
            }
            copy_chunk_rows(
                raw_data,
                &mut scratch.raw_chunk,
                element_size,
                &dataset_strides,
                &chunk_strides,
                &counts,
                0,
                src_start,
                0,
                0,
            )?;
            let mut out = Vec::new();
            scratch.apply_raw_chunk_into(filters, element_size, &mut out)?;
            Ok(out)
        },
        |_start, encoded_batch| {
            for encoded in encoded_batch {
                let rel = u64::try_from(storage.len()).map_err(|_| {
                    Error::InvalidDefinition("filtered chunk storage exceeds u64 capacity".into())
                })?;
                let address = checked_add_u64(base_address, rel, "chunk address")?;
                let size = u64::try_from(encoded.len()).map_err(|_| {
                    Error::InvalidDefinition(
                        "encoded chunk byte length exceeds u64 capacity".into(),
                    )
                })?;
                storage.extend_from_slice(&encoded);
                entries.push((
                    chunk_indices.clone(),
                    ChunkLocation {
                        address,
                        size,
                        filter_mask: 0,
                    },
                ));
                increment_row_major_index(&mut chunk_indices, &chunks_per_dim);
            }
            Ok(())
        },
    )?;

    Ok((storage, entries))
}

/// Build the chunk index over an unfiltered chunked dataset, whose
/// full-size chunks are laid out back to back in row-major grid order.
fn unfiltered_chunk_index(
    shape: &[u64],
    chunk_shape: &[u64],
    element_size: usize,
) -> Result<Option<PreparedChunkIndex>> {
    if shape.is_empty() || shape.contains(&0) {
        return Ok(None);
    }
    let mut chunks_per_dim = Vec::with_capacity(shape.len());
    for (&dim, &chunk_dim) in shape.iter().zip(chunk_shape) {
        if chunk_dim == 0 {
            return Err(Error::InvalidDefinition(
                "chunk dimensions must be non-zero".into(),
            ));
        }
        chunks_per_dim.push(dim.div_ceil(chunk_dim));
    }
    let chunk_elements = chunk_shape.iter().try_fold(1u64, |acc, &dim| {
        checked_mul_u64(acc, dim, "chunk element count")
    })?;
    let element_size_u64 = u64::try_from(element_size).map_err(|_| {
        Error::InvalidDefinition("datatype element size exceeds u64 capacity".into())
    })?;
    let chunk_bytes = checked_mul_u64(chunk_elements, element_size_u64, "chunk byte length")?;
    let size = chunk_bytes;
    let total_chunks = chunks_per_dim.iter().try_fold(1u64, |acc, &count| {
        checked_mul_u64(acc, count, "chunk count")
    })?;

    let mut chunk_indices = vec![0u64; shape.len()];
    let mut entries = Vec::with_capacity(checked_usize(total_chunks, "chunk count")?);
    let mut relative_address = 0u64;
    for _ in 0..total_chunks {
        entries.push(PreparedChunkIndexEntry {
            relative_address,
            size,
            filter_mask: 0,
            scaled_offsets: chunk_indices.clone(),
        });
        relative_address = checked_add_u64(relative_address, chunk_bytes, "chunk offset")?;
        increment_row_major_index(&mut chunk_indices, &chunks_per_dim);
    }
    Ok(Some(PreparedChunkIndex {
        chunk_shape: chunk_shape.to_vec(),
        chunks: entries,
    }))
}

#[expect(clippy::too_many_arguments, reason = "recursive chunk row copy helper")]
pub(crate) fn copy_chunk_rows(
    src: &[u8],
    dst: &mut [u8],
    element_size: usize,
    src_strides: &[u64],
    chunk_strides: &[u64],
    counts: &[u64],
    dim: usize,
    src_element: u64,
    dst_element: u64,
    dst_chunk_base: usize,
) -> Result<()> {
    let last_dim = counts.len() - 1;
    if dim == last_dim {
        let count = checked_usize(counts[dim], "chunk row element count")?;
        let byte_count = checked_mul_usize(count, element_size, "chunk row byte length")?;
        let src_start = element_byte_offset(src_element, element_size, "chunk source offset")?;
        let dst_relative =
            element_byte_offset(dst_element, element_size, "chunk destination offset")?;
        let dst_start = dst_chunk_base.checked_add(dst_relative).ok_or_else(|| {
            Error::InvalidDefinition("chunk destination offset overflows usize".into())
        })?;
        let src_end = src_start
            .checked_add(byte_count)
            .ok_or_else(|| Error::InvalidDefinition("chunk source end overflows usize".into()))?;
        let dst_end = dst_start.checked_add(byte_count).ok_or_else(|| {
            Error::InvalidDefinition("chunk destination end overflows usize".into())
        })?;
        if src_end > src.len() || dst_end > dst.len() {
            return Err(Error::InvalidDefinition(
                "chunk packing range exceeds dataset storage".into(),
            ));
        }
        dst[dst_start..dst_end].copy_from_slice(&src[src_start..src_end]);
        return Ok(());
    }

    for index in 0..counts[dim] {
        copy_chunk_rows(
            src,
            dst,
            element_size,
            src_strides,
            chunk_strides,
            counts,
            dim + 1,
            checked_add_u64(
                src_element,
                checked_mul_u64(index, src_strides[dim], "chunk source stride")?,
                "chunk source stride",
            )?,
            checked_add_u64(
                dst_element,
                checked_mul_u64(index, chunk_strides[dim], "chunk destination stride")?,
                "chunk destination stride",
            )?,
            dst_chunk_base,
        )?;
    }
    Ok(())
}

pub(crate) fn row_major_strides(dims: &[u64], context: &str) -> Result<Vec<u64>> {
    let mut strides = vec![1u64; dims.len()];
    let mut stride = 1u64;
    for index in (0..dims.len()).rev() {
        strides[index] = stride;
        stride = checked_mul_u64(stride, dims[index], context)?;
    }
    Ok(strides)
}

pub(crate) fn increment_row_major_index(indices: &mut [u64], limits: &[u64]) {
    for dim in (0..indices.len()).rev() {
        indices[dim] += 1;
        if indices[dim] < limits[dim] {
            return;
        }
        indices[dim] = 0;
    }
}

fn element_byte_offset(element_offset: u64, element_size: usize, context: &str) -> Result<usize> {
    let element_size = u64::try_from(element_size).map_err(|_| {
        Error::InvalidDefinition(format!("{context} element size exceeds u64 capacity"))
    })?;
    checked_usize(
        checked_mul_u64(element_offset, element_size, context)?,
        context,
    )
}

fn numeric_datatype_order(datatype: &Datatype) -> Result<ByteOrder> {
    datatype_numeric_order(datatype).ok_or_else(|| {
        Error::UnsupportedFeature(format!(
            "typed data encoding is not implemented for {datatype:?}"
        ))
    })
}

pub(crate) fn datatype_numeric_order(datatype: &Datatype) -> Option<ByteOrder> {
    match datatype {
        Datatype::FixedPoint { byte_order, .. }
        | Datatype::FloatingPoint { byte_order, .. }
        | Datatype::BFloat16 { byte_order }
        | Datatype::Complex { byte_order, .. } => Some(*byte_order),
        _ => None,
    }
}

fn encode_fixed_string_values<S: AsRef<str>>(values: &[S]) -> Result<(Datatype, Vec<u8>)> {
    let mut width = 1usize;
    let mut encoding = StringEncoding::Ascii;
    for value in values {
        let value = value.as_ref();
        if value.as_bytes().contains(&0) {
            return Err(Error::InvalidDefinition(
                "fixed string values cannot contain NUL bytes".into(),
            ));
        }
        width = width.max(value.len());
        if !value.is_ascii() {
            encoding = StringEncoding::Utf8;
        }
    }

    let width_u32 = u32::try_from(width).map_err(|_| {
        Error::InvalidDefinition("fixed string element width exceeds HDF5 capacity".into())
    })?;
    let capacity = checked_mul_usize(values.len(), width, "fixed string data byte length")?;
    let mut raw_data = Vec::with_capacity(capacity);
    for value in values {
        let element_end = raw_data.len().checked_add(width).ok_or_else(|| {
            Error::InvalidDefinition("fixed string data byte length exceeds usize capacity".into())
        })?;
        raw_data.extend_from_slice(value.as_ref().as_bytes());
        raw_data.resize(element_end, 0);
    }

    Ok((
        Datatype::String {
            size: StringSize::Fixed(width_u32),
            encoding,
            padding: StringPadding::NullPad,
        },
        raw_data,
    ))
}

fn expected_element_count(shape: &[u64]) -> Result<usize> {
    if shape.is_empty() {
        return Ok(1);
    }
    shape.iter().try_fold(1usize, |acc, &dim| {
        checked_mul_usize(
            acc,
            checked_usize(dim, "dataset dimension")?,
            "dataset element count",
        )
    })
}

pub(crate) fn expected_data_len(shape: &[u64], element_size: usize) -> Result<usize> {
    let elements = expected_element_count(shape)?;
    checked_mul_usize(elements, element_size, "dataset byte length")
}

pub(crate) fn size_width_for(value: u64) -> Result<(u8, usize)> {
    if u8::try_from(value).is_ok() {
        Ok((0, 1))
    } else if u16::try_from(value).is_ok() {
        Ok((1, 2))
    } else if u32::try_from(value).is_ok() {
        Ok((2, 4))
    } else {
        Ok((3, 8))
    }
}

pub(crate) fn write_uvar(value: u64, width: usize, dst: &mut Vec<u8>) {
    let bytes = value.to_le_bytes();
    dst.extend_from_slice(&bytes[..width]);
}

pub(crate) fn pad_sink_to<W: Write + ?Sized>(
    sink: &mut W,
    current: u64,
    target: u64,
) -> Result<u64> {
    if current > target {
        return Err(Error::InvalidDefinition(format!(
            "internal HDF5 layout overlap: current offset {current} exceeds target {target}"
        )));
    }
    if current == target {
        return Ok(current);
    }
    const ZERO_PAD_BUF: [u8; 4096] = [0u8; 4096];
    let mut remaining = target - current;
    while remaining > 0 {
        let step = checked_usize(
            remaining.min(u64::try_from(ZERO_PAD_BUF.len()).unwrap_or(4096)),
            "padding step",
        )?;
        sink.write_all(&ZERO_PAD_BUF[..step])?;
        remaining -= u64::try_from(step)
            .map_err(|_| Error::InvalidDefinition("padding step overflow".into()))?;
    }
    Ok(target)
}

pub(crate) fn align_u64(value: u64, alignment: u64) -> u64 {
    debug_assert!(alignment.is_power_of_two());
    (value + alignment - 1) & !(alignment - 1)
}

pub(crate) fn checked_usize(value: u64, context: &str) -> Result<usize> {
    usize::try_from(value).map_err(|_| {
        Error::InvalidDefinition(format!(
            "{context} value {value} exceeds platform usize capacity"
        ))
    })
}

pub(crate) fn checked_mul_usize(lhs: usize, rhs: usize, context: &str) -> Result<usize> {
    lhs.checked_mul(rhs).ok_or_else(|| {
        Error::InvalidDefinition(format!("{context} exceeds platform usize capacity"))
    })
}

fn checked_add_usize(lhs: usize, rhs: usize, context: &str) -> Result<usize> {
    lhs.checked_add(rhs).ok_or_else(|| {
        Error::InvalidDefinition(format!("{context} exceeds platform usize capacity"))
    })
}

pub(crate) fn checked_mul_u64(lhs: u64, rhs: u64, context: &str) -> Result<u64> {
    lhs.checked_mul(rhs)
        .ok_or_else(|| Error::InvalidDefinition(format!("{context} exceeds u64 capacity")))
}

pub(crate) fn checked_add_u64(lhs: u64, rhs: u64, context: &str) -> Result<u64> {
    lhs.checked_add(rhs)
        .ok_or_else(|| Error::InvalidDefinition(format!("{context} exceeds u64 capacity")))
}
