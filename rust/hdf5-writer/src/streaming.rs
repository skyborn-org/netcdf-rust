//! Out-of-core streaming HDF5 writer.
//!
//! Writes headers up front with fixed-width slots, streams raw or
//! parallel-compressed chunks directly to a seekable sink without buffering
//! whole datasets in memory, appends version-1 B-tree chunk indexes at EOF,
//! and patches dataset headers plus the superblock on [`StreamingHdf5Writer::finish`].

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{Seek, SeekFrom, Write};
use std::path::Path;

use hdf5_core::{Datatype, FillTime, FilterDescription, UNLIMITED};
use io_guard::{FileLockingMode, WriterGuards};

use crate::alignment::AlignmentHint;
use crate::file_space::{
    self, align_eof_for_strategy, align_metadata_end_for_strategy, FileSpaceStrategy,
};
use crate::filters::{encode_chunks_batched, CompressionBatchConfig};
use crate::layout_v4::{self, ChunkIndexFormat, ExtArrayParams, IndexedChunk};
use crate::{
    align_u64, build_dense_attrs_for_object, checked_add_u64, checked_mul_u64, checked_mul_usize,
    checked_usize, copy_chunk_rows, datatype_element_size, encode_btree_v1_chunk_index_abs,
    encode_dataset_header_core, encode_global_heap, encode_group_header_maybe_dense,
    encode_superblock_v2, encode_superblock_with_version, expected_data_len,
    increment_row_major_index, insert_group_ancestors, pad_sink_to, plan_attribute_list,
    plan_group_hierarchy_from_meta, row_major_strides, validate_attributes,
    validate_group_attributes, validate_name, validate_writer_filters_raw, AllocTime,
    AttributeBuilder, ChunkLocation, DenseStorageConfig, GroupAttributeBuilder, H5WriteType,
    Hdf5Variant, HeapLayout, PlannedLayout, WriteOptions, HDF5_MAX_RANK, SUPERBLOCK_V2_SIZE,
    UNDEFINED_ADDRESS,
};
use crate::{DeflateProfile, Error, Result};

/// Schema definition for a dataset written through [`StreamingHdf5Writer`].
#[derive(Debug, Clone)]
pub struct StreamingDatasetDef {
    pub(crate) name: String,
    pub(crate) datatype: Datatype,
    pub(crate) shape: Vec<u64>,
    pub(crate) max_shape: Option<Vec<u64>>,
    pub(crate) layout: PlannedLayout,
    pub(crate) filters: Vec<FilterDescription>,
    pub(crate) deflate_profile: Option<DeflateProfile>,
    pub(crate) fill_value: Option<Vec<u8>>,
    pub(crate) fill_time: Option<FillTime>,
    pub(crate) alloc_time: Option<AllocTime>,
    pub(crate) unallocated: bool,
    pub(crate) committed_datatype: Option<String>,
    pub(crate) attributes: Vec<AttributeBuilder>,
}

impl StreamingDatasetDef {
    pub fn new(name: impl Into<String>, datatype: Datatype, shape: impl Into<Vec<u64>>) -> Self {
        Self {
            name: name.into(),
            datatype,
            shape: shape.into(),
            max_shape: None,
            layout: PlannedLayout::Contiguous,
            filters: Vec::new(),
            deflate_profile: None,
            fill_value: None,
            fill_time: None,
            alloc_time: None,
            unallocated: false,
            committed_datatype: None,
            attributes: Vec::new(),
        }
    }

    /// Reference a committed (named) HDF5 datatype path for this dataset.
    pub fn committed_datatype(mut self, path: impl Into<String>) -> Self {
        self.committed_datatype = Some(path.into());
        self
    }

    /// Return the referenced committed datatype path, if any.
    pub fn committed_datatype_name(&self) -> Option<&str> {
        self.committed_datatype.as_deref()
    }

    /// Emit metadata only with zero backing storage (`SIZE 0, OFFSET HADDR_UNDEF`),
    /// used for hidden NetCDF-4 dimension-scale datasets (`NC_NOFILL`).
    pub fn unallocated(mut self) -> Self {
        self.unallocated = true;
        self.fill_time = Some(FillTime::Never);
        self
    }

    pub fn typed<T: H5WriteType>(name: impl Into<String>, shape: impl Into<Vec<u64>>) -> Self {
        Self::new(name, T::hdf5_type(), shape)
    }

    crate::impl_dataset_common_setters!();

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn datatype(&self) -> &Datatype {
        &self.datatype
    }

    pub fn shape(&self) -> &[u64] {
        &self.shape
    }

    /// Resolve this streaming dataset's layout under `policy` and `config`.
    pub fn apply_layout_promotion(
        mut self,
        policy: crate::LayoutPromotionPolicy,
        config: crate::LayoutPromotionConfig,
    ) -> Result<Self> {
        let input = crate::LayoutPromotionInput {
            name: &self.name,
            requested: self.layout.clone(),
            datatype: &self.datatype,
            shape: &self.shape,
            max_shape: self.max_shape.as_deref(),
            has_filters: !self.filters.is_empty(),
            object_header_exhausted: false,
        };
        self.layout = crate::promote_dataset_layout(&input, policy, config)?;
        Ok(self)
    }

    pub fn validate(&self) -> Result<()> {
        validate_name(&self.name)?;
        if self.shape.len() > HDF5_MAX_RANK {
            return Err(Error::InvalidDefinition(format!(
                "dataset rank {} exceeds HDF5 maximum rank {HDF5_MAX_RANK}",
                self.shape.len()
            )));
        }
        let element_size = datatype_element_size(&self.datatype)?;
        if let Some(max_shape) = &self.max_shape {
            if max_shape.len() != self.shape.len() {
                return Err(Error::InvalidDefinition(
                    "dataset max_shape rank must match shape rank".into(),
                ));
            }
            if !matches!(self.layout, PlannedLayout::Chunked { .. }) {
                return Err(Error::InvalidDefinition(
                    "resizable HDF5 datasets must use chunked layout".into(),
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
        match &self.layout {
            PlannedLayout::Compact | PlannedLayout::Virtual(_) => {
                return Err(Error::UnsupportedFeature(format!(
                    "streaming writer does not support compact or virtual dataset '{}'",
                    self.name
                )));
            }
            PlannedLayout::Contiguous => {
                if !self.filters.is_empty() {
                    return Err(Error::InvalidDefinition(
                        "filtered HDF5 datasets must use chunked layout".into(),
                    ));
                }
                let _ = expected_data_len(&self.shape, element_size)?;
            }
            PlannedLayout::Chunked { chunk_shape } => {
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
                for (axis, &dim) in chunk_shape.iter().enumerate() {
                    u32::try_from(dim).map_err(|_| {
                        Error::InvalidDefinition(
                            "chunk dimension exceeds HDF5 layout message capacity".into(),
                        )
                    })?;
                    let max_dim = self
                        .max_shape
                        .as_ref()
                        .map_or(self.shape[axis], |ms| ms[axis]);
                    if max_dim != UNLIMITED && dim > max_dim {
                        return Err(Error::InvalidDefinition(format!(
                            "chunk dimension {dim} along axis {axis} exceeds dataset maximum dimension {max_dim}"
                        )));
                    }
                }
            }
        }
        if let Some(fill_value) = &self.fill_value {
            if fill_value.len() != element_size {
                return Err(Error::InvalidDefinition(format!(
                    "dataset '{}' fill value byte length must match datatype element size: expected {element_size}, got {}",
                    self.name,
                    fill_value.len()
                )));
            }
        }
        let _ =
            validate_writer_filters_raw(&self.layout, &self.shape, &self.filters, element_size)?;
        validate_attributes(&self.attributes)?;
        Ok(())
    }
}

/// Handle referencing a dataset registered with [`StreamingHdf5Writer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StreamingDatasetId(usize);

struct StreamingDatasetState {
    def: StreamingDatasetDef,
    element_size: usize,
    chunk_shape: Option<Vec<u64>>,
    chunk_bytes: usize,
    filters: Vec<FilterDescription>,
    deflate_profile: crate::DeflateProfile,
    fill_time: FillTime,
    alloc_time: AllocTime,
    current_shape: Vec<u64>,
    header_address: u64,
    header_len: usize,
    /// For contiguous datasets, the reserved raw-data address and byte size.
    contiguous_address: u64,
    contiguous_bytes: u64,
    planned_attributes: Vec<crate::PlannedAttribute>,
    dense_base_address: u64,
    ext_params: ExtArrayParams,
    /// Written chunk locations keyed by chunk grid coordinates (B-tree order).
    chunks: BTreeMap<Vec<u64>, ChunkLocation>,
    /// Active partial chunks accumulated by non-chunk-aligned `write_slab` calls.
    partial_chunks: BTreeMap<Vec<u64>, PartialChunkBuffer>,
}

struct PartialChunkBuffer {
    bytes: Vec<u8>,
    written_elements: u64,
    regions: Vec<(Vec<u64>, Vec<u64>)>,
    has_overlap: bool,
}

struct ChunkedDatasetMeta {
    chunk_shape: Vec<u64>,
    chunk_bytes: usize,
    element_size: usize,
    filters: Vec<FilterDescription>,
    deflate_profile: DeflateProfile,
    max_shape: Option<Vec<u64>>,
    base_shape: Vec<u64>,
    name: String,
}

impl ChunkedDatasetMeta {
    fn validate_chunks<'a>(
        &self,
        chunks: impl IntoIterator<Item = (&'a [u64], &'a [u8])>,
    ) -> Result<()> {
        for (coords, raw) in chunks {
            validate_chunk_coords(
                &self.name,
                coords,
                &self.chunk_shape,
                &self.base_shape,
                self.max_shape.as_deref(),
            )?;
            if raw.len() != self.chunk_bytes {
                return Err(Error::InvalidDefinition(format!(
                    "dataset '{}' chunk byte length mismatch: expected {}, got {}",
                    self.name,
                    self.chunk_bytes,
                    raw.len()
                )));
            }
        }
        Ok(())
    }
}

trait WriteSeek: Write + Seek {}
impl<W: Write + Seek> WriteSeek for W {}

struct StreamingHdf5Init {
    root_address: u64,
    cursor: u64,
    heap_address: u64,
    heap_collection_offsets: Vec<u64>,
    datasets: Vec<StreamingDatasetState>,
    name_to_id: BTreeMap<String, StreamingDatasetId>,
    alignment: Option<AlignmentHint>,
    file_space: FileSpaceStrategy,
    sb_extension: Option<(u64, Vec<u8>)>,
    track_creation_order: bool,
    archival_profile: Option<crate::ArchivalProfile>,
    dense_storage: Option<DenseStorageConfig>,
    chunk_index_format: ChunkIndexFormat,
}

/// Out-of-core HDF5 writer that streams chunks straight to `W` without holding
/// complete datasets in memory.
pub struct StreamingHdf5Writer<W: Write + Seek> {
    sink: W,
    root_address: u64,
    cursor: u64,
    heap_address: u64,
    heap_collection_offsets: Vec<u64>,
    datasets: Vec<StreamingDatasetState>,
    name_to_id: BTreeMap<String, StreamingDatasetId>,
    alignment: Option<AlignmentHint>,
    file_space: FileSpaceStrategy,
    sb_extension: Option<(u64, Vec<u8>)>,
    track_creation_order: bool,
    archival_profile: Option<crate::ArchivalProfile>,
    dense_storage: Option<DenseStorageConfig>,
    chunk_index_format: ChunkIndexFormat,
    guards: Option<WriterGuards>,
    batch_config: CompressionBatchConfig,
}

impl StreamingHdf5Writer<File> {
    /// Create/overwrite an HDF5 file at `path` only after acquiring an exclusive
    /// in-process write lease, preventing truncation of any active reader's file.
    pub fn create_path(
        path: impl AsRef<Path>,
        datasets: Vec<StreamingDatasetDef>,
        root_attributes: Vec<AttributeBuilder>,
        group_attributes: Vec<GroupAttributeBuilder>,
        options: WriteOptions,
    ) -> Result<Self> {
        Self::create_path_with_locking(
            path,
            datasets,
            root_attributes,
            group_attributes,
            options,
            None,
        )
    }

    /// Same as [`Self::create_path`] with an explicit advisory write-locking mode.
    pub fn create_path_with_locking(
        path: impl AsRef<Path>,
        datasets: Vec<StreamingDatasetDef>,
        root_attributes: Vec<AttributeBuilder>,
        group_attributes: Vec<GroupAttributeBuilder>,
        options: WriteOptions,
        locking: Option<FileLockingMode>,
    ) -> Result<Self> {
        Self::create_path_with_mode(
            path.as_ref(),
            datasets,
            root_attributes,
            group_attributes,
            options,
            locking,
            false,
        )
    }

    /// Create a new HDF5 file at `path` exclusively (`create_new(true)`),
    /// failing with [`std::io::ErrorKind::AlreadyExists`] if `path` exists.
    pub fn create_path_exclusive(
        path: impl AsRef<Path>,
        datasets: Vec<StreamingDatasetDef>,
        root_attributes: Vec<AttributeBuilder>,
        group_attributes: Vec<GroupAttributeBuilder>,
        options: WriteOptions,
    ) -> Result<Self> {
        Self::create_path_exclusive_with_locking(
            path,
            datasets,
            root_attributes,
            group_attributes,
            options,
            None,
        )
    }

    /// Same as [`Self::create_path_exclusive`] with an explicit advisory write-locking mode.
    pub fn create_path_exclusive_with_locking(
        path: impl AsRef<Path>,
        datasets: Vec<StreamingDatasetDef>,
        root_attributes: Vec<AttributeBuilder>,
        group_attributes: Vec<GroupAttributeBuilder>,
        options: WriteOptions,
        locking: Option<FileLockingMode>,
    ) -> Result<Self> {
        Self::create_path_with_mode(
            path.as_ref(),
            datasets,
            root_attributes,
            group_attributes,
            options,
            locking,
            true,
        )
    }

    fn create_path_with_mode(
        path: &Path,
        datasets: Vec<StreamingDatasetDef>,
        root_attributes: Vec<AttributeBuilder>,
        group_attributes: Vec<GroupAttributeBuilder>,
        options: WriteOptions,
        locking: Option<FileLockingMode>,
        exclusive: bool,
    ) -> Result<Self> {
        let (file, guards) = if exclusive {
            io_guard::open_writer_for_exclusive_create(path, locking)?
        } else {
            io_guard::open_writer_for_overwrite(path, locking)?
        };
        let res = Self::create_with_guards(
            file,
            datasets,
            root_attributes,
            group_attributes,
            Vec::new(),
            options,
            Some(guards),
        );
        if res.is_err() && exclusive {
            let _ = std::fs::remove_file(path);
        }
        res
    }
}

impl<W: Write + Seek> StreamingHdf5Writer<W> {
    /// Initialize a streaming HDF5 file on `sink` with the given schema.
    pub fn create(
        sink: W,
        datasets: Vec<StreamingDatasetDef>,
        root_attributes: Vec<AttributeBuilder>,
        group_attributes: Vec<GroupAttributeBuilder>,
        options: WriteOptions,
    ) -> Result<Self> {
        Self::create_with_guards(
            sink,
            datasets,
            root_attributes,
            group_attributes,
            Vec::new(),
            options,
            None,
        )
    }

    /// Initialize a streaming HDF5 file on `sink` with explicit groups (preserving empty groups).
    pub fn create_with_groups(
        sink: W,
        datasets: Vec<StreamingDatasetDef>,
        root_attributes: Vec<AttributeBuilder>,
        group_attributes: Vec<GroupAttributeBuilder>,
        groups: Vec<String>,
        options: WriteOptions,
    ) -> Result<Self> {
        Self::create_with_guards(
            sink,
            datasets,
            root_attributes,
            group_attributes,
            groups,
            options,
            None,
        )
    }

    fn create_with_guards(
        mut sink: W,
        datasets: Vec<StreamingDatasetDef>,
        root_attributes: Vec<AttributeBuilder>,
        group_attributes: Vec<GroupAttributeBuilder>,
        explicit_groups: Vec<String>,
        options: WriteOptions,
        guards: Option<WriterGuards>,
    ) -> Result<Self> {
        let init = create_streaming_hdf5_init(
            &mut sink,
            datasets,
            root_attributes,
            group_attributes,
            explicit_groups,
            options,
        )?;
        Ok(Self {
            sink,
            root_address: init.root_address,
            cursor: init.cursor,
            heap_address: init.heap_address,
            heap_collection_offsets: init.heap_collection_offsets,
            datasets: init.datasets,
            name_to_id: init.name_to_id,
            alignment: init.alignment,
            file_space: init.file_space,
            sb_extension: init.sb_extension,
            track_creation_order: init.track_creation_order,
            archival_profile: init.archival_profile,
            dense_storage: init.dense_storage,
            chunk_index_format: init.chunk_index_format,
            guards,
            batch_config: CompressionBatchConfig {
                deflate_profile: options.deflate_profile,
                ..CompressionBatchConfig::default()
            },
        })
    }
}

#[inline(never)]
fn create_streaming_hdf5_init(
    sink: &mut dyn WriteSeek,
    datasets: Vec<StreamingDatasetDef>,
    root_attributes: Vec<AttributeBuilder>,
    group_attributes: Vec<GroupAttributeBuilder>,
    explicit_groups: Vec<String>,
    options: WriteOptions,
) -> Result<StreamingHdf5Init> {
    if options.variant != Hdf5Variant::Modern {
        return Err(Error::UnsupportedFeature(format!(
            "unsupported HDF5 variant {:?}",
            options.variant
        )));
    }
    if let Some(hint) = options.alignment {
        hint.validate()?;
    }
    options.file_space.validate()?;
    if let Some(profile) = options.archival_profile.as_ref() {
        profile.validate_streaming(&datasets, &options)?;
    }
    let active_alignment = options.alignment.filter(AlignmentHint::is_active);
    let sb_extension = match options.file_space.page_size() {
        Some(page_size) => {
            let ext_addr = align_u64(SUPERBLOCK_V2_SIZE as u64, 8);
            let ext_bytes = file_space::encode_superblock_extension(page_size)?;
            Some((ext_addr, ext_bytes))
        }
        None => None,
    };
    let track_order = options.track_creation_order;
    let dense_storage = options.dense_storage;
    let chunk_index_format = options.chunk_index_format;
    let base_ext_params = options.ext_array_params;

    let mut names = BTreeSet::new();
    let mut group_paths = BTreeSet::new();
    for dataset in &datasets {
        dataset.validate()?;
        if let PlannedLayout::Chunked { ref chunk_shape } = dataset.layout {
            let has_unlimited = dataset
                .max_shape
                .as_ref()
                .is_some_and(|m| m.contains(&UNLIMITED));
            match chunk_index_format {
                ChunkIndexFormat::V4Implicit | ChunkIndexFormat::V5Implicit => {
                    return Err(Error::UnsupportedFeature(format!(
                        "streaming writer does not support {:?} chunk index for dataset '{}'",
                        chunk_index_format, dataset.name
                    )));
                }
                ChunkIndexFormat::V4FixedArray | ChunkIndexFormat::V5FixedArray
                    if has_unlimited =>
                {
                    return Err(Error::UnsupportedFeature(format!(
                        "{:?} chunk index does not support unlimited dataset '{}'",
                        chunk_index_format, dataset.name
                    )));
                }
                ChunkIndexFormat::V4SingleChunk | ChunkIndexFormat::V5SingleChunk => {
                    let grid_count = crate::chunk_count(&dataset.shape, chunk_shape)?;
                    if has_unlimited || grid_count > 1 {
                        return Err(Error::UnsupportedFeature(format!(
                            "{:?} chunk index requires a fixed single-chunk dataset for '{}'",
                            chunk_index_format, dataset.name
                        )));
                    }
                }
                _ => {}
            }
        }
        if !names.insert(dataset.name.as_str()) {
            return Err(Error::InvalidDefinition(format!(
                "duplicate dataset '{}'",
                dataset.name
            )));
        }
        let mut parent = crate::parent_path(&dataset.name);
        while let Some(path) = parent {
            group_paths.insert(path.to_string());
            parent = crate::parent_path(path);
        }
    }
    validate_attributes(&root_attributes)?;
    validate_group_attributes(&group_attributes)?;
    for gp in &explicit_groups {
        validate_name(gp)?;
        insert_group_ancestors(&mut group_paths, gp);
    }
    for ga in &group_attributes {
        insert_group_ancestors(&mut group_paths, &ga.path);
    }
    for dataset in &datasets {
        if group_paths.contains(dataset.name.as_str()) {
            return Err(Error::InvalidDefinition(format!(
                "dataset '{}' conflicts with an implicit HDF5 group at the same path",
                dataset.name
            )));
        }
    }

    let dataset_names: Vec<&str> = datasets.iter().map(|d| d.name.as_str()).collect();
    let groups =
        plan_group_hierarchy_from_meta(&dataset_names, &group_attributes, &explicit_groups)?;
    let placeholder_group_addrs = vec![0u64; groups.paths.len()];
    let placeholder_dataset_addrs = vec![0u64; datasets.len()];
    let placeholder_targets = object_target_addresses_from_names(
        &dataset_names,
        &placeholder_dataset_addrs,
        &groups,
        &placeholder_group_addrs,
    );

    let mut placeholder_heap_objects = Vec::new();
    let placeholder_root_attrs = plan_attribute_list(
        root_attributes.iter(),
        &placeholder_targets,
        &mut placeholder_heap_objects,
    )?;
    let placeholder_group_attrs: Vec<_> = groups
        .paths
        .iter()
        .map(|path| {
            plan_attribute_list(
                group_attributes
                    .iter()
                    .filter_map(|ga| (ga.path == *path).then_some(&ga.attribute)),
                &placeholder_targets,
                &mut placeholder_heap_objects,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let placeholder_ds_attrs: Vec<_> = datasets
        .iter()
        .map(|ds| {
            plan_attribute_list(
                ds.attributes.iter(),
                &placeholder_targets,
                &mut placeholder_heap_objects,
            )
        })
        .collect::<Result<Vec<_>>>()?;

    let (root_placeholder_hdr, root_placeholder_dense) = encode_group_header_maybe_dense(
        &groups.root_links,
        &placeholder_group_addrs,
        &placeholder_dataset_addrs,
        &[],
        &[],
        &placeholder_root_attrs,
        HeapLayout::PLACEHOLDER,
        track_order,
        1,
        dense_storage,
        0,
    )?;
    let root_header_size = root_placeholder_hdr.len();

    let mut next_addr = match &sb_extension {
        Some((ext_addr, ext_bytes)) => align_u64(
            checked_add_u64(
                *ext_addr,
                u64::try_from(ext_bytes.len()).map_err(|_| {
                    Error::InvalidDefinition("superblock extension size overflow".into())
                })?,
                "superblock extension end",
            )?,
            8,
        ),
        None => align_u64(
            u64::try_from(SUPERBLOCK_V2_SIZE)
                .map_err(|_| Error::InvalidDefinition("superblock size overflow".into()))?,
            8,
        ),
    };
    let root_address = next_addr;
    next_addr = align_u64(
        checked_add_u64(
            next_addr,
            u64::try_from(root_header_size)
                .map_err(|_| Error::InvalidDefinition("root header size overflow".into()))?,
            "root header end",
        )?,
        8,
    );

    let mut group_addresses = Vec::with_capacity(groups.paths.len());
    let mut group_placeholder_dense_lens = Vec::with_capacity(groups.paths.len());
    for (links, attrs) in groups.group_links.iter().zip(&placeholder_group_attrs) {
        group_addresses.push(next_addr);
        let (hdr, dbytes) = encode_group_header_maybe_dense(
            links,
            &placeholder_group_addrs,
            &placeholder_dataset_addrs,
            &[],
            &[],
            attrs,
            HeapLayout::PLACEHOLDER,
            track_order,
            1,
            dense_storage,
            0,
        )?;
        group_placeholder_dense_lens.push(dbytes.len());
        next_addr = align_u64(
            checked_add_u64(
                next_addr,
                u64::try_from(hdr.len())
                    .map_err(|_| Error::InvalidDefinition("group header size overflow".into()))?,
                "group header end",
            )?,
            8,
        );
    }

    let mut ds_meta = Vec::with_capacity(datasets.len());
    let mut header_addresses = Vec::with_capacity(datasets.len());
    for (ds, attrs) in datasets.iter().zip(&placeholder_ds_attrs) {
        let element_size = datatype_element_size(&ds.datatype)?;
        let filters =
            validate_writer_filters_raw(&ds.layout, &ds.shape, &ds.filters, element_size)?;
        let fill_time = ds.fill_time.unwrap_or(FillTime::IfSet);
        let alloc_time = ds.alloc_time.unwrap_or(match ds.layout {
            PlannedLayout::Compact | PlannedLayout::Virtual(_) => AllocTime::Early,
            PlannedLayout::Contiguous => AllocTime::Late,
            PlannedLayout::Chunked { .. } => AllocTime::Incremental,
        });
        let (chunk_shape, chunk_bytes, contiguous_bytes) = match &ds.layout {
            PlannedLayout::Chunked { chunk_shape } => {
                let chunk_elems = chunk_shape.iter().try_fold(1u64, |acc, &d| {
                    checked_mul_u64(acc, d, "chunk element count")
                })?;
                let elem_u64 = u64::try_from(element_size)
                    .map_err(|_| Error::InvalidDefinition("element size overflow".into()))?;
                let cbytes_u64 = checked_mul_u64(chunk_elems, elem_u64, "chunk byte length")?;
                if options.chunk_index_format == ChunkIndexFormat::V3BTree
                    && u32::try_from(cbytes_u64).is_err()
                {
                    return Err(Error::UnsupportedFeature(
                            "chunk byte length exceeds the 4-byte v1 B-tree chunk index size field; use v4/v5 chunk indexing".into(),
                        ));
                }
                (
                    Some(chunk_shape.clone()),
                    checked_usize(cbytes_u64, "chunk byte length")?,
                    0u64,
                )
            }
            PlannedLayout::Contiguous => {
                let total_bytes = expected_data_len(&ds.shape, element_size)?;
                let total_u64 = u64::try_from(total_bytes).map_err(|_| {
                    Error::InvalidDefinition("contiguous byte length overflow".into())
                })?;
                (None, 0usize, total_u64)
            }
            PlannedLayout::Compact | PlannedLayout::Virtual(_) => {
                return Err(Error::UnsupportedFeature(
                    "streaming writer does not support compact or virtual datasets".into(),
                ));
            }
        };
        let eff_ext = match chunk_shape.as_deref() {
            Some(cs) => layout_v4::effective_ext_params(
                chunk_index_format,
                cs,
                &ds.shape,
                ds.max_shape.as_deref(),
                &base_ext_params,
            ),
            None => base_ext_params,
        };
        let (placeholder_header, _) = encode_dataset_header_core(
            &ds.datatype,
            None,
            &ds.shape,
            ds.max_shape.as_deref(),
            &ds.layout,
            &filters,
            ds.fill_value.as_deref(),
            fill_time,
            alloc_time,
            contiguous_bytes,
            &[],
            UNDEFINED_ADDRESS,
            None,
            attrs,
            HeapLayout::PLACEHOLDER,
            track_order,
            1,
            chunk_index_format,
            if !filters.is_empty()
                && matches!(
                    chunk_index_format,
                    ChunkIndexFormat::V4SingleChunk | ChunkIndexFormat::V5SingleChunk
                )
            {
                Some(0)
            } else {
                None
            },
            0,
            &eff_ext,
            dense_storage,
            0,
        )?;
        let header_len = placeholder_header.len();
        header_addresses.push(next_addr);
        next_addr = align_u64(
            checked_add_u64(
                next_addr,
                u64::try_from(header_len)
                    .map_err(|_| Error::InvalidDefinition("dataset header size overflow".into()))?,
                "dataset header end",
            )?,
            8,
        );
        let deflate_profile = ds.deflate_profile.unwrap_or(options.deflate_profile);
        ds_meta.push((
            element_size,
            chunk_shape,
            chunk_bytes,
            filters,
            deflate_profile,
            fill_time,
            alloc_time,
            header_len,
            contiguous_bytes,
            eff_ext,
        ));
    }

    // Resolve final targets and build the attribute global heap before data streaming.
    let targets = object_target_addresses_from_names(
        &dataset_names,
        &header_addresses,
        &groups,
        &group_addresses,
    );
    let mut heap_objects = Vec::new();
    let planned_root_attrs =
        plan_attribute_list(root_attributes.iter(), &targets, &mut heap_objects)?;
    let planned_group_attrs: Vec<_> = groups
        .paths
        .iter()
        .map(|path| {
            plan_attribute_list(
                group_attributes
                    .iter()
                    .filter_map(|ga| (ga.path == *path).then_some(&ga.attribute)),
                &targets,
                &mut heap_objects,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let planned_ds_attrs: Vec<_> = datasets
        .iter()
        .map(|ds| plan_attribute_list(ds.attributes.iter(), &targets, &mut heap_objects))
        .collect::<Result<Vec<_>>>()?;

    let global_heap = encode_global_heap(&heap_objects)?;
    let heap_address = if global_heap.bytes.is_empty() {
        0
    } else {
        next_addr
    };
    if !global_heap.bytes.is_empty() {
        next_addr = align_u64(
            checked_add_u64(
                next_addr,
                u64::try_from(global_heap.bytes.len())
                    .map_err(|_| Error::InvalidDefinition("global heap size overflow".into()))?,
                "global heap end",
            )?,
            8,
        );
    }
    let heap = global_heap.layout(heap_address);
    let root_dense_base = next_addr;
    if !root_placeholder_dense.is_empty() {
        next_addr = align_u64(
            checked_add_u64(
                next_addr,
                u64::try_from(root_placeholder_dense.len()).unwrap_or(0),
                "root dense end",
            )?,
            8,
        );
    }
    let mut group_dense_bases = Vec::with_capacity(groups.paths.len());
    for dlen in group_placeholder_dense_lens {
        group_dense_bases.push(next_addr);
        if dlen > 0 {
            next_addr = align_u64(
                checked_add_u64(
                    next_addr,
                    u64::try_from(dlen).unwrap_or(0),
                    "group dense end",
                )?,
                8,
            );
        }
    }
    let mut ds_dense_bases = Vec::with_capacity(datasets.len());
    for attrs in &planned_ds_attrs {
        let base = next_addr;
        ds_dense_bases.push(base);
        if let Some(cfg) = dense_storage {
            if attrs.len() > cfg.max_compact_attrs {
                let (_, dbytes) = build_dense_attrs_for_object(
                    attrs,
                    HeapLayout::PLACEHOLDER,
                    track_order,
                    cfg,
                    base,
                )?;
                if !dbytes.is_empty() {
                    next_addr = align_u64(
                        checked_add_u64(
                            next_addr,
                            u64::try_from(dbytes.len()).unwrap_or(0),
                            "dataset dense end",
                        )?,
                        8,
                    );
                }
            }
        }
    }
    let mut dense_blobs: Vec<(u64, Vec<u8>)> = Vec::new();

    // Emit superblock placeholder, root header, group headers, dataset headers, and heap.
    sink.seek(SeekFrom::Start(0))?;
    let mut written = 0u64;
    let sb_placeholder = [0u8; SUPERBLOCK_V2_SIZE];
    sink.write_all(&sb_placeholder)?;
    written += u64::try_from(sb_placeholder.len())
        .map_err(|_| Error::InvalidDefinition("superblock size overflow".into()))?;

    if let Some((ext_addr, ext_bytes)) = &sb_extension {
        written = pad_sink_to(sink, written, *ext_addr)?;
        sink.write_all(ext_bytes)?;
        written = checked_add_u64(
            written,
            u64::try_from(ext_bytes.len()).map_err(|_| {
                Error::InvalidDefinition("superblock extension size overflow".into())
            })?,
            "superblock extension end",
        )?;
    }

    written = pad_sink_to(sink, written, root_address)?;
    let (root_header, root_dense) = encode_group_header_maybe_dense(
        &groups.root_links,
        &group_addresses,
        &header_addresses,
        &[],
        &[],
        &planned_root_attrs,
        heap,
        track_order,
        1,
        dense_storage,
        root_dense_base,
    )?;
    if root_header.len() != root_header_size {
        return Err(Error::InvalidDefinition(
            "root header size changed between planning and emission".into(),
        ));
    }
    sink.write_all(&root_header)?;
    written += u64::try_from(root_header.len())
        .map_err(|_| Error::InvalidDefinition("root header size overflow".into()))?;
    if !root_dense.is_empty() {
        dense_blobs.push((root_dense_base, root_dense));
    }

    for (((links, attrs), &gaddr), &gdbase) in groups
        .group_links
        .iter()
        .zip(&planned_group_attrs)
        .zip(&group_addresses)
        .zip(&group_dense_bases)
    {
        written = pad_sink_to(sink, written, gaddr)?;
        let (header, gdense) = encode_group_header_maybe_dense(
            links,
            &group_addresses,
            &header_addresses,
            &[],
            &[],
            attrs,
            heap,
            track_order,
            1,
            dense_storage,
            gdbase,
        )?;
        sink.write_all(&header)?;
        written += u64::try_from(header.len())
            .map_err(|_| Error::InvalidDefinition("group header size overflow".into()))?;
        if !gdense.is_empty() {
            dense_blobs.push((gdbase, gdense));
        }
    }

    let mut states = Vec::with_capacity(datasets.len());
    let mut name_to_id = BTreeMap::new();
    // Pre-allocate contiguous storage slots right after headers (data cursor moves past them).
    let mut data_cursor = align_metadata_end_for_strategy(
        AlignmentHint::align_metadata_end(next_addr, options.meta_block_size)?,
        options.file_space,
    );
    let mut contiguous_addrs = vec![UNDEFINED_ADDRESS; datasets.len()];
    for (idx, meta) in ds_meta.iter().enumerate() {
        let contiguous_bytes = meta.8;
        if meta.1.is_none() && contiguous_bytes > 0 && !datasets[idx].unallocated {
            data_cursor = file_space::align_and_place_allocation(
                data_cursor,
                contiguous_bytes,
                active_alignment,
                options.file_space.page_size(),
            )?;
            contiguous_addrs[idx] = data_cursor;
            data_cursor = align_u64(
                checked_add_u64(data_cursor, contiguous_bytes, "contiguous dataset end")?,
                8,
            );
        }
    }

    for (idx, (((ds, meta), attrs), &haddr)) in datasets
        .into_iter()
        .zip(ds_meta)
        .zip(planned_ds_attrs)
        .zip(&header_addresses)
        .enumerate()
    {
        let (
            element_size,
            chunk_shape,
            chunk_bytes,
            filters,
            deflate_profile,
            fill_time,
            alloc_time,
            header_len,
            contiguous_bytes,
            ext_params,
        ) = meta;
        let dense_base_address = ds_dense_bases[idx];
        let contiguous_address = contiguous_addrs[idx];
        let layout_addr = if chunk_shape.is_some() {
            UNDEFINED_ADDRESS
        } else {
            contiguous_address
        };
        let (header, ddense) = encode_dataset_header_core(
            &ds.datatype,
            None,
            &ds.shape,
            ds.max_shape.as_deref(),
            &ds.layout,
            &filters,
            ds.fill_value.as_deref(),
            fill_time,
            alloc_time,
            contiguous_bytes,
            &[],
            layout_addr,
            None,
            &attrs,
            heap,
            track_order,
            1,
            chunk_index_format,
            if !filters.is_empty()
                && matches!(
                    chunk_index_format,
                    ChunkIndexFormat::V4SingleChunk | ChunkIndexFormat::V5SingleChunk
                )
            {
                Some(0)
            } else {
                None
            },
            0,
            &ext_params,
            dense_storage,
            dense_base_address,
        )?;
        if header.len() != header_len {
            return Err(Error::InvalidDefinition(
                "dataset header size changed between planning and emission".into(),
            ));
        }
        if !ddense.is_empty() {
            dense_blobs.push((dense_base_address, ddense));
        }
        written = pad_sink_to(sink, written, haddr)?;
        sink.write_all(&header)?;
        written += u64::try_from(header.len())
            .map_err(|_| Error::InvalidDefinition("dataset header size overflow".into()))?;
        name_to_id.insert(ds.name.clone(), StreamingDatasetId(idx));
        let current_shape = ds.shape.clone();
        states.push(StreamingDatasetState {
            def: ds,
            element_size,
            chunk_shape,
            chunk_bytes,
            filters,
            deflate_profile,
            fill_time,
            alloc_time,
            current_shape,
            header_address: haddr,
            header_len,
            contiguous_address,
            contiguous_bytes,
            planned_attributes: attrs,
            dense_base_address,
            ext_params,
            chunks: BTreeMap::new(),
            partial_chunks: BTreeMap::new(),
        });
    }

    if !global_heap.bytes.is_empty() {
        written = pad_sink_to(sink, written, heap_address)?;
        sink.write_all(&global_heap.bytes)?;
        written += u64::try_from(global_heap.bytes.len())
            .map_err(|_| Error::InvalidDefinition("global heap size overflow".into()))?;
    }
    for (dbase, dbytes) in dense_blobs {
        written = pad_sink_to(sink, written, dbase)?;
        sink.write_all(&dbytes)?;
        written += u64::try_from(dbytes.len())
            .map_err(|_| Error::InvalidDefinition("dense metadata size overflow".into()))?;
    }

    // Prefill contiguous datasets only when FillTime::Always (or IfSet with explicit fill).
    // Under FillTime::Never, skip the prefill write pass completely.
    for state in &states {
        if state.chunk_shape.is_some() || state.def.unallocated || state.contiguous_bytes == 0 {
            continue;
        }
        let should_prefill = match state.fill_time {
            FillTime::Never => false,
            FillTime::IfSet => state.def.fill_value.is_some(),
            FillTime::Always => true,
        };
        if should_prefill {
            write_fill_region(
                sink,
                state.contiguous_address,
                state.contiguous_bytes,
                state.def.fill_value.as_deref(),
                state.element_size,
            )?;
        }
    }

    let cursor = align_u64(data_cursor.max(written), 8);
    sink.seek(SeekFrom::Start(cursor))?;

    Ok(StreamingHdf5Init {
        root_address,
        cursor,
        heap_address,
        heap_collection_offsets: global_heap.collection_offsets,
        datasets: states,
        name_to_id,
        alignment: active_alignment,
        file_space: options.file_space,
        sb_extension,
        track_creation_order: track_order,
        archival_profile: options.archival_profile,
        dense_storage,
        chunk_index_format,
    })
}

impl<W: Write + Seek> StreamingHdf5Writer<W> {
    /// Active advisory write-locking mode, if opened via [`Self::create_path`].
    pub fn file_locking_mode(&self) -> FileLockingMode {
        self.guards
            .as_ref()
            .map_or(FileLockingMode::None, |g| g.locking_mode)
    }

    /// Configure the bounded-window compression batch settings used by
    /// `write_chunk_refs`, `write_slab`, and `flush_pending`.
    pub fn with_batch_config(mut self, config: CompressionBatchConfig) -> Result<Self> {
        self.set_batch_config(config)?;
        Ok(self)
    }

    /// Update the bounded-window compression batch settings in place.
    pub fn set_batch_config(&mut self, config: CompressionBatchConfig) -> Result<()> {
        config.validate()?;
        self.batch_config = config;
        Ok(())
    }

    /// Active bounded-window compression batch configuration.
    pub fn batch_config(&self) -> CompressionBatchConfig {
        self.batch_config
    }

    pub fn dataset_id(&self, name: &str) -> Option<StreamingDatasetId> {
        self.name_to_id.get(name).copied()
    }

    pub fn current_shape(&self, id: StreamingDatasetId) -> Result<&[u64]> {
        Ok(&self.dataset(id)?.current_shape)
    }

    /// Current EOF write cursor (bytes reserved/written so far).
    pub fn bytes_written(&self) -> u64 {
        self.cursor
    }

    /// Explicitly update a resizable dataset's logical shape along unlimited
    /// dimensions (for example, to trim trailing chunk slack after raw chunk
    /// writes or sync a dimension scale dataset).
    pub fn set_dataset_shape(&mut self, id: StreamingDatasetId, new_shape: &[u64]) -> Result<()> {
        let state = self.dataset_mut(id)?;
        if new_shape.len() != state.current_shape.len() {
            return Err(Error::InvalidDefinition(
                "new dataset shape rank must match declared rank".into(),
            ));
        }
        let has_max_shape = state.def.max_shape.is_some();
        for (dim, (&new_dim, &old_dim)) in new_shape.iter().zip(&state.current_shape).enumerate() {
            let max_dim = state
                .def
                .max_shape
                .as_ref()
                .map_or(state.def.shape[dim], |m| m[dim]);
            if !has_max_shape && new_dim != old_dim {
                return Err(Error::InvalidDefinition(format!(
                    "dataset '{}' fixed dimension {dim} cannot change from {old_dim} to {new_dim}",
                    state.def.name
                )));
            }
            if max_dim != UNLIMITED && new_dim > max_dim {
                return Err(Error::InvalidDefinition(format!(
                    "dataset '{}' dimension {dim} exceeds max_shape {max_dim}",
                    state.def.name
                )));
            }
        }
        state.current_shape.copy_from_slice(new_shape);
        Ok(())
    }

    /// Write raw bytes into a fixed-size contiguous dataset at `byte_offset`.
    pub fn write_contiguous_at(
        &mut self,
        id: StreamingDatasetId,
        byte_offset: u64,
        raw_bytes: &[u8],
    ) -> Result<()> {
        let (base_addr, total_bytes, unallocated, name) = {
            let state = self.dataset(id)?;
            if state.chunk_shape.is_some() {
                return Err(Error::InvalidDefinition(format!(
                    "dataset '{}' is chunked; use write_chunk or write_slab",
                    state.def.name
                )));
            }
            (
                state.contiguous_address,
                state.contiguous_bytes,
                state.def.unallocated,
                state.def.name.clone(),
            )
        };
        if unallocated {
            if raw_bytes.is_empty() && byte_offset == 0 {
                return Ok(());
            }
            return Err(Error::InvalidDefinition(format!(
                "dataset '{name}' is unallocated and has no contiguous storage"
            )));
        }
        let len_u64 = u64::try_from(raw_bytes.len())
            .map_err(|_| Error::InvalidDefinition("contiguous write length overflow".into()))?;
        let end = checked_add_u64(byte_offset, len_u64, "contiguous write end")?;
        if end > total_bytes {
            return Err(Error::InvalidDefinition(format!(
                "contiguous write range {byte_offset}..{end} exceeds dataset '{name}' size {total_bytes}"
            )));
        }
        if raw_bytes.is_empty() {
            return Ok(());
        }
        let target = checked_add_u64(base_addr, byte_offset, "contiguous write address")?;
        self.sink.seek(SeekFrom::Start(target))?;
        self.sink.write_all(raw_bytes)?;
        let file_end = checked_add_u64(target, len_u64, "contiguous file end")?;
        if file_end > self.cursor {
            self.cursor = align_u64(file_end, 8);
        }
        Ok(())
    }

    /// Encode and stream a single full chunk at grid coordinates `chunk_coords`.
    pub fn write_chunk(
        &mut self,
        id: StreamingDatasetId,
        chunk_coords: &[u64],
        raw_bytes: &[u8],
    ) -> Result<()> {
        self.write_chunk_refs(id, &[(chunk_coords, raw_bytes)])
    }

    /// Encode and stream a batch of owned `(chunk_coords, raw_bytes)` chunks,
    /// compressing in parallel with Rayon when beneficial.
    pub fn write_chunks(
        &mut self,
        id: StreamingDatasetId,
        chunks: &[(Vec<u64>, Vec<u8>)],
    ) -> Result<()> {
        let refs: Vec<(&[u64], &[u8])> = chunks
            .iter()
            .map(|(coords, data)| (coords.as_slice(), data.as_slice()))
            .collect();
        self.write_chunk_refs(id, &refs)
    }

    /// Zero-copy parallel batch write of full chunks.
    pub fn write_chunk_refs(
        &mut self,
        id: StreamingDatasetId,
        chunks: &[(&[u64], &[u8])],
    ) -> Result<()> {
        if chunks.is_empty() {
            return Ok(());
        }
        let meta = self.chunked_dataset_meta(id)?;
        meta.validate_chunks(chunks.iter().copied())?;

        if meta.filters.is_empty() {
            for &(coords, raw) in chunks {
                self.write_encoded_chunk(id, coords, raw, 0, true)?;
            }
            return Ok(());
        }

        let batch_config = CompressionBatchConfig {
            deflate_profile: meta.deflate_profile,
            ..self.batch_config
        };
        let _ = self.encode_and_write_chunk_refs(id, chunks, &meta, &batch_config)?;
        Ok(())
    }

    /// Compress and stream owned chunks in bounded sub-batches whose cumulative
    /// uncompressed payload stays at or below `max_batch_bytes` (always flushing
    /// at least one chunk per sub-batch). Returns the number of flushed batches.
    pub fn write_chunks_bounded(
        &mut self,
        id: StreamingDatasetId,
        chunks: &[(Vec<u64>, Vec<u8>)],
        max_batch_bytes: usize,
    ) -> Result<usize> {
        let refs: Vec<(&[u64], &[u8])> = chunks
            .iter()
            .map(|(coords, data)| (coords.as_slice(), data.as_slice()))
            .collect();
        self.write_chunk_refs_bounded(id, &refs, max_batch_bytes)
    }

    /// Zero-copy bounded-batch chunk write keeping peak compression staging
    /// memory at or below `max_batch_bytes` (minimum one chunk per batch).
    /// Returns the number of flushed batches.
    pub fn write_chunk_refs_bounded(
        &mut self,
        id: StreamingDatasetId,
        chunks: &[(&[u64], &[u8])],
        max_batch_bytes: usize,
    ) -> Result<usize> {
        if chunks.is_empty() {
            return Ok(0);
        }
        let meta = self.chunked_dataset_meta(id)?;
        let per_batch = if meta.chunk_bytes == 0 || max_batch_bytes == 0 {
            1
        } else {
            (max_batch_bytes / meta.chunk_bytes).max(1)
        };
        if meta.filters.is_empty() {
            let mut batches = 0usize;
            for slice in chunks.chunks(per_batch) {
                self.write_chunk_refs(id, slice)?;
                batches = batches.saturating_add(1);
            }
            return Ok(batches);
        }
        meta.validate_chunks(chunks.iter().copied())?;
        let batch_config = CompressionBatchConfig {
            max_batch_chunks: Some(
                per_batch.min(self.batch_config.max_batch_chunks.unwrap_or(usize::MAX)),
            ),
            max_batch_bytes: Some(max_batch_bytes.max(1)),
            deflate_profile: meta.deflate_profile,
            ..self.batch_config
        };
        self.encode_and_write_chunk_refs(id, chunks, &meta, &batch_config)
    }

    /// Compress and stream owned chunks in closed-loop bounded batches governed
    /// by a [`netcdf_planner::PlannedSession`]. Returns the number of flushed batches.
    #[cfg(feature = "planner")]
    pub fn write_chunks_with_session(
        &mut self,
        id: StreamingDatasetId,
        chunks: &[(Vec<u64>, Vec<u8>)],
        session: &netcdf_planner::PlannedSession,
    ) -> Result<usize> {
        self.write_chunks_with_session_transform(id, chunks, session, |_coords, raw, out| {
            out.clear();
            out.extend_from_slice(raw);
            Ok(())
        })
    }

    /// Compress and stream owned chunks in closed-loop bounded batches governed
    /// by a [`netcdf_planner::PlannedSession`], transforming each chunk per batch
    /// (for example, quantization) without materializing the full transformed batch.
    #[cfg(feature = "planner")]
    pub fn write_chunks_with_session_transform<F>(
        &mut self,
        id: StreamingDatasetId,
        chunks: &[(Vec<u64>, Vec<u8>)],
        session: &netcdf_planner::PlannedSession,
        mut transform: F,
    ) -> Result<usize>
    where
        F: FnMut(&[u64], &[u8], &mut Vec<u8>) -> Result<()>,
    {
        if chunks.is_empty() {
            return Ok(0);
        }
        let meta = self.chunked_dataset_meta(id)?;
        meta.validate_chunks(
            chunks
                .iter()
                .map(|(coords, raw)| (coords.as_slice(), raw.as_slice())),
        )?;
        let max_batch_chunks = session.bounded_write_batch_chunks(meta.chunk_bytes).max(1);
        let chunk_bytes_u128 = u128::try_from(meta.chunk_bytes.max(1)).unwrap_or(u128::MAX);
        let governor = session
            .batch_governor(chunks.len(), chunk_bytes_u128, true)
            .map_err(|e| Error::InvalidDefinition(e.to_string()))?;

        let mut cur_batch = max_batch_chunks.min(chunks.len()).max(1);
        let mut offset = 0usize;
        let mut batches = 0usize;
        let mut transformed_batch: Vec<Vec<u8>> = Vec::new();
        while offset < chunks.len() {
            let step = cur_batch.min(chunks.len() - offset).max(1);
            let slice = &chunks[offset..offset + step];
            transformed_batch.clear();
            transformed_batch.reserve(slice.len());
            for (coords, raw) in slice {
                let mut buf = Vec::with_capacity(raw.len());
                transform(coords, raw, &mut buf)?;
                transformed_batch.push(buf);
            }
            let encoded = if meta.filters.is_empty() {
                None
            } else {
                Some(session.execute(None, || {
                    crate::filters::encode_chunks_indexed_with_profile(
                        slice.len(),
                        meta.chunk_bytes,
                        meta.deflate_profile,
                        |scratch, idx| {
                            let mut out = Vec::new();
                            scratch.apply_filters_into(
                                &transformed_batch[idx],
                                &meta.filters,
                                meta.element_size,
                                &mut out,
                            )?;
                            Ok(out)
                        },
                    )
                })?)
            };
            for (idx, (coords, _)) in slice.iter().enumerate() {
                let payload: &[u8] = match &encoded {
                    Some(enc) => &enc[idx],
                    None => transformed_batch[idx].as_slice(),
                };
                self.write_encoded_chunk(id, coords, payload, 0, true)?;
            }
            offset = offset.saturating_add(step);
            batches = batches.saturating_add(1);
            if offset < chunks.len() {
                let est_ws = u128::try_from(step)
                    .unwrap_or(u128::MAX)
                    .saturating_mul(chunk_bytes_u128);
                let step_u64 = u64::try_from(step).unwrap_or(u64::MAX);
                if let Ok(adj) = session.step_governor_live(&governor, &[step_u64], est_ws) {
                    if let Some(&next) = adj.next_batch.first() {
                        let next_usize = usize::try_from(next).unwrap_or(max_batch_chunks);
                        cur_batch = next_usize.clamp(1, max_batch_chunks);
                    }
                }
            }
        }
        Ok(batches)
    }

    /// Out-of-core slab streaming governed by a [`netcdf_planner::PlannedSession`]
    /// where each adaptive leading-axis window is produced on demand by `produce`
    /// so full-variable arrays are never held in memory.
    #[cfg(feature = "planner")]
    pub fn write_slab_streaming_with_session<F>(
        &mut self,
        id: StreamingDatasetId,
        origin: &[u64],
        total_shape: &[u64],
        session: &netcdf_planner::PlannedSession,
        mut produce: F,
    ) -> Result<usize>
    where
        F: FnMut(&[u64], &[u64]) -> Result<Vec<u8>>,
    {
        self.write_slab_streaming_impl(id, origin, total_shape, session, |sub_origin, sub_shape| {
            produce(sub_origin, sub_shape).map(std::borrow::Cow::Owned)
        })
    }

    #[cfg(feature = "planner")]
    fn write_slab_streaming_impl<'a, F>(
        &mut self,
        id: StreamingDatasetId,
        origin: &[u64],
        total_shape: &[u64],
        session: &netcdf_planner::PlannedSession,
        mut produce: F,
    ) -> Result<usize>
    where
        F: FnMut(&[u64], &[u64]) -> Result<std::borrow::Cow<'a, [u8]>>,
    {
        let (chunk_shape, element_size, name) = {
            let state = self.dataset(id)?;
            let Some(chunk_shape) = state.chunk_shape.clone() else {
                return Err(Error::InvalidDefinition(format!(
                    "dataset '{}' is not chunked; use write_contiguous_at",
                    state.def.name
                )));
            };
            (chunk_shape, state.element_size, state.def.name.clone())
        };
        if total_shape.is_empty()
            || origin.len() != chunk_shape.len()
            || total_shape.len() != chunk_shape.len()
        {
            return Err(Error::InvalidDefinition(format!(
                "slab rank mismatch for dataset '{name}': expected {}",
                chunk_shape.len()
            )));
        }
        if total_shape.contains(&0) {
            return Ok(0);
        }
        let elem_u64 = u64::try_from(element_size)
            .map_err(|_| Error::InvalidDefinition("element size overflow".into()))?;
        let plan = session
            .plan_wavefront(
                total_shape,
                elem_u64,
                Some(&chunk_shape),
                Some(&chunk_shape),
                1,
                Some(0),
                None,
                None,
            )
            .map_err(|e| Error::InvalidDefinition(e.to_string()))?;
        let mut cur_step = plan
            .window_shape
            .first()
            .copied()
            .unwrap_or(total_shape[0])
            .clamp(1, total_shape[0]);
        let align0 = chunk_shape[0].clamp(1, total_shape[0]);
        let governor = session
            .governor_for(&plan, vec![align0], vec![total_shape[0]], true)
            .map_err(|e| Error::InvalidDefinition(e.to_string()))?;

        let mut pos = 0u64;
        let mut windows = 0usize;
        while pos < total_shape[0] {
            let step = cur_step.min(total_shape[0] - pos).max(1);
            let mut sub_origin = origin.to_vec();
            sub_origin[0] = checked_add_u64(origin[0], pos, "sub-slab origin")?;
            let mut sub_shape = total_shape.to_vec();
            sub_shape[0] = step;
            let bytes = produce(&sub_origin, &sub_shape)?;
            let expected = expected_data_len(&sub_shape, element_size)?;
            if bytes.len() != expected {
                return Err(Error::DataLengthMismatch {
                    context: format!("dataset '{name}' streamed window"),
                    expected,
                    actual: bytes.len(),
                });
            }
            self.write_slab(id, &sub_origin, &sub_shape, &bytes)?;
            pos = checked_add_u64(pos, step, "sub-slab advance")?;
            windows = windows.saturating_add(1);
            if pos < total_shape[0] {
                let est_ws = u128::try_from(bytes.len()).unwrap_or(u128::MAX);
                if let Ok(adj) = session.step_governor_live(&governor, &[step], est_ws) {
                    if let Some(&next) = adj.next_batch.first() {
                        cur_step = next.clamp(1, total_shape[0]);
                    }
                }
            }
        }
        Ok(windows)
    }

    /// Stream an N-D hyperslab across bounded leading-axis windows governed by
    /// a [`netcdf_planner::PlannedSession`]. Returns the number of flushed windows.
    #[cfg(feature = "planner")]
    pub fn write_slab_with_session(
        &mut self,
        id: StreamingDatasetId,
        origin: &[u64],
        slab_shape: &[u64],
        raw_bytes: &[u8],
        session: &netcdf_planner::PlannedSession,
    ) -> Result<usize> {
        let (element_size, name) = {
            let state = self.dataset(id)?;
            (state.element_size, state.def.name.clone())
        };
        if slab_shape.is_empty() || origin.len() != slab_shape.len() {
            return Err(Error::InvalidDefinition(format!(
                "slab rank mismatch for dataset '{name}': expected {}",
                slab_shape.len()
            )));
        }
        let expected = expected_data_len(slab_shape, element_size)?;
        if raw_bytes.len() != expected {
            return Err(Error::DataLengthMismatch {
                context: format!("dataset '{name}' slab"),
                expected,
                actual: raw_bytes.len(),
            });
        }
        let row_elems = slab_shape[1..]
            .iter()
            .try_fold(1u64, |acc, &d| checked_mul_u64(acc, d, "slab row elements"))?;
        let row_bytes = checked_mul_usize(
            checked_usize(row_elems, "slab row elements")?,
            element_size,
            "slab row bytes",
        )?;
        let origin0 = origin[0];
        self.write_slab_streaming_impl(id, origin, slab_shape, session, |sub_origin, sub_shape| {
            let rel = sub_origin[0].checked_sub(origin0).ok_or_else(|| {
                Error::InvalidDefinition("streamed window origin underflow".into())
            })?;
            let start_b = checked_mul_usize(
                checked_usize(rel, "sub-slab start")?,
                row_bytes,
                "sub-slab start bytes",
            )?;
            let len_b = checked_mul_usize(
                checked_usize(sub_shape[0], "sub-slab len")?,
                row_bytes,
                "sub-slab len bytes",
            )?;
            Ok(std::borrow::Cow::Borrowed(
                &raw_bytes[start_b..start_b + len_b],
            ))
        })
    }

    /// Write an already-filtered raw chunk payload with its exact HDF5
    /// `filter_mask` (`H5Dwrite_chunk` equivalent) without re-running filters.
    pub fn write_raw_chunk(
        &mut self,
        id: StreamingDatasetId,
        chunk_coords: &[u64],
        filter_mask: u32,
        raw_bytes: &[u8],
    ) -> Result<()> {
        let (chunk_shape, chunk_bytes, filters, max_shape, base_shape, name) = {
            let state = self.dataset(id)?;
            let Some(chunk_shape) = state.chunk_shape.clone() else {
                return Err(Error::InvalidDefinition(format!(
                    "dataset '{}' is not chunked",
                    state.def.name
                )));
            };
            (
                chunk_shape,
                state.chunk_bytes,
                state.filters.clone(),
                state.def.max_shape.clone(),
                state.def.shape.clone(),
                state.def.name.clone(),
            )
        };

        validate_chunk_coords(
            &name,
            chunk_coords,
            &chunk_shape,
            &base_shape,
            max_shape.as_deref(),
        )?;

        let valid_mask_bits = if filters.len() >= 32 {
            u32::MAX
        } else {
            (1u32 << filters.len()) - 1
        };
        if (filter_mask & !valid_mask_bits) != 0 {
            return Err(Error::InvalidDefinition(format!(
                "dataset '{name}' raw chunk filter_mask {filter_mask:#x} sets bits beyond {} declared filter(s)",
                filters.len()
            )));
        }

        let all_skipped = filters.is_empty() || (filter_mask & valid_mask_bits) == valid_mask_bits;
        if all_skipped && raw_bytes.len() != chunk_bytes {
            return Err(Error::InvalidDefinition(format!(
                "dataset '{name}' unfiltered raw chunk byte length mismatch: expected {chunk_bytes}, got {}",
                raw_bytes.len()
            )));
        }

        self.write_encoded_chunk(id, chunk_coords, raw_bytes, filter_mask, true)
    }

    /// Stream an arbitrary N-D hyperslab (`origin`, `slab_shape`) into a
    /// chunked dataset without buffering the full variable.
    ///
    /// Full chunks covered by the slab are compressed in parallel and flushed
    /// immediately. Partial chunks are merged in a bounded per-chunk buffer and
    /// flushed automatically once complete (or during [`finish`](Self::finish)).
    pub fn write_slab(
        &mut self,
        id: StreamingDatasetId,
        origin: &[u64],
        slab_shape: &[u64],
        raw_bytes: &[u8],
    ) -> Result<()> {
        let (
            chunk_shape,
            chunk_bytes,
            element_size,
            filters,
            fill_value,
            max_shape,
            base_shape,
            name,
        ) = {
            let state = self.dataset(id)?;
            let Some(chunk_shape) = state.chunk_shape.clone() else {
                return Err(Error::InvalidDefinition(format!(
                    "dataset '{}' is not chunked; use write_contiguous_at",
                    state.def.name
                )));
            };
            (
                chunk_shape,
                state.chunk_bytes,
                state.element_size,
                state.filters.clone(),
                state.def.fill_value.clone(),
                state.def.max_shape.clone(),
                state.def.shape.clone(),
                state.def.name.clone(),
            )
        };

        let rank = chunk_shape.len();
        if origin.len() != rank || slab_shape.len() != rank {
            return Err(Error::InvalidDefinition(format!(
                "slab rank mismatch for dataset '{name}': expected {rank}"
            )));
        }
        let expected = expected_data_len(slab_shape, element_size)?;
        if raw_bytes.len() != expected {
            return Err(Error::DataLengthMismatch {
                context: format!("dataset '{name}' slab"),
                expected,
                actual: raw_bytes.len(),
            });
        }
        if expected == 0 {
            return Ok(());
        }

        let mut slab_end = Vec::with_capacity(rank);
        let mut first_chunk = Vec::with_capacity(rank);
        let mut chunk_counts = Vec::with_capacity(rank);
        for d in 0..rank {
            let end = checked_add_u64(origin[d], slab_shape[d], "slab end")?;
            let max_dim = max_shape.as_ref().map_or(base_shape[d], |m| m[d]);
            if max_dim != UNLIMITED && end > max_dim {
                return Err(Error::InvalidDefinition(format!(
                    "slab range {}..{end} exceeds dataset '{name}' dimension {d} limit {max_dim}",
                    origin[d]
                )));
            }
            let c_start = origin[d] / chunk_shape[d];
            let c_last = (end - 1) / chunk_shape[d];
            slab_end.push(end);
            first_chunk.push(c_start);
            chunk_counts.push(c_last - c_start + 1);
        }

        let total_touched = chunk_counts
            .iter()
            .try_fold(1u64, |acc, &c| checked_mul_u64(acc, c, "slab chunk count"))?;
        let touched_usize = checked_usize(total_touched, "slab chunk count")?;

        let slab_strides = row_major_strides(slab_shape, "slab stride")?;
        let chunk_strides = row_major_strides(&chunk_shape, "chunk stride")?;

        // Phase 1: classify and pre-validate every touched chunk before mutating
        // `current_shape`, `partial_chunks`, or the sink.
        struct PartialTouch {
            coords: Vec<u64>,
            dst_offsets: Vec<u64>,
            counts: Vec<u64>,
            src_elem: u64,
            dst_elem: u64,
            written_elems: u64,
            valid_elems: u64,
        }

        let mut full_coords: Vec<Vec<u64>> = Vec::new();
        let mut full_scratch_check = Vec::with_capacity(rank);
        let mut partial_touches: Vec<PartialTouch> = Vec::new();
        let mut rel = vec![0u64; rank];

        {
            let state = self.dataset(id)?;
            for _ in 0..touched_usize {
                let mut coords = Vec::with_capacity(rank);
                let mut dst_offsets = Vec::with_capacity(rank);
                let mut counts = Vec::with_capacity(rank);
                let mut src_elem = 0u64;
                let mut dst_elem = 0u64;
                let mut covers_all = true;

                for d in 0..rank {
                    let c_idx = first_chunk[d] + rel[d];
                    coords.push(c_idx);
                    let c_base = checked_mul_u64(c_idx, chunk_shape[d], "chunk base")?;
                    let c_end = checked_add_u64(c_base, chunk_shape[d], "chunk end")?;
                    let ov_start = origin[d].max(c_base);
                    let ov_end = slab_end[d].min(c_end);
                    let count = ov_end - ov_start;
                    let s_off = ov_start - origin[d];
                    let d_off = ov_start - c_base;
                    src_elem = checked_add_u64(
                        src_elem,
                        checked_mul_u64(s_off, slab_strides[d], "slab src offset")?,
                        "slab src offset",
                    )?;
                    dst_elem = checked_add_u64(
                        dst_elem,
                        checked_mul_u64(d_off, chunk_strides[d], "chunk dst offset")?,
                        "chunk dst offset",
                    )?;
                    dst_offsets.push(d_off);
                    counts.push(count);
                    let max_dim = max_shape.as_ref().map_or(base_shape[d], |m| m[d]);
                    let valid_dim = if max_dim == UNLIMITED {
                        chunk_shape[d]
                    } else {
                        max_dim.saturating_sub(c_base).min(chunk_shape[d])
                    };
                    if d_off != 0 || count != valid_dim {
                        covers_all = false;
                    }
                }

                if covers_all && !state.partial_chunks.contains_key(&coords) {
                    full_scratch_check.push((src_elem, dst_elem, counts));
                    full_coords.push(coords);
                } else {
                    if state.chunks.contains_key(&coords) {
                        return Err(Error::InvalidDefinition(format!(
                            "cannot partially update an already-flushed chunk in dataset '{name}'; align slabs to chunk boundaries or use Hdf5Appender"
                        )));
                    }
                    let written_elems = counts.iter().try_fold(1u64, |acc, &c| {
                        checked_mul_u64(acc, c, "partial chunk count")
                    })?;
                    let valid_elems = valid_chunk_elements(
                        &coords,
                        &chunk_shape,
                        &base_shape,
                        max_shape.as_deref(),
                    )?;
                    partial_touches.push(PartialTouch {
                        coords,
                        dst_offsets,
                        counts,
                        src_elem,
                        dst_elem,
                        written_elems,
                        valid_elems,
                    });
                }
                increment_row_major_index(&mut rel, &chunk_counts);
            }
        }

        // Phase 2: apply validated partial-chunk merges, batch-encode completed
        // partial chunks, and stream full-cover chunks in bounded compression
        // windows so peak writer memory stays proportional to the batch window.
        let mut completed_partials: Vec<(Vec<u64>, Vec<u8>)> = Vec::new();
        for touch in partial_touches {
            let state = self.dataset_mut(id)?;
            let partial = state
                .partial_chunks
                .entry(touch.coords.clone())
                .or_insert_with(|| {
                    let bytes = make_fill_buffer(chunk_bytes, fill_value.as_deref(), element_size);
                    PartialChunkBuffer {
                        bytes,
                        written_elements: 0,
                        regions: Vec::new(),
                        has_overlap: false,
                    }
                });
            copy_chunk_rows(
                raw_bytes,
                &mut partial.bytes,
                element_size,
                &slab_strides,
                &chunk_strides,
                &touch.counts,
                0,
                touch.src_elem,
                touch.dst_elem,
                0,
            )?;
            let reg_end: Vec<u64> = touch
                .dst_offsets
                .iter()
                .zip(&touch.counts)
                .map(|(&s, &c)| s.saturating_add(c))
                .collect();
            let overlaps = partial.regions.iter().any(|(ps, pe)| {
                touch
                    .dst_offsets
                    .iter()
                    .zip(&reg_end)
                    .zip(ps.iter().zip(pe.iter()))
                    .all(|((&ns, &ne), (&os, &oe))| ns < oe && os < ne)
            });
            if overlaps {
                partial.has_overlap = true;
            } else {
                partial.written_elements =
                    partial.written_elements.saturating_add(touch.written_elems);
                partial.regions.push((touch.dst_offsets, reg_end));
            }
            if !partial.has_overlap && partial.written_elements >= touch.valid_elems {
                if let Some(done) = state.partial_chunks.remove(&touch.coords) {
                    completed_partials.push((touch.coords, done.bytes));
                }
            }
        }
        self.emit_batched_chunks(id, completed_partials, &filters, element_size, chunk_bytes)?;

        if !full_coords.is_empty() {
            let deflate_profile = self.dataset(id)?.deflate_profile;
            let batch_config = CompressionBatchConfig {
                deflate_profile,
                ..self.batch_config
            };
            let _ = encode_chunks_batched(
                full_coords.len(),
                chunk_bytes,
                &batch_config,
                |scratch, idx| {
                    let (src_elem, dst_elem, ref counts) = full_scratch_check[idx];
                    let chunk_is_full = counts.iter().zip(&chunk_shape).all(|(&c, &cd)| c == cd);
                    if scratch.raw_chunk.len() != chunk_bytes {
                        scratch.raw_chunk.resize(chunk_bytes, 0);
                    }
                    if !chunk_is_full {
                        fill_slice_in_place(
                            &mut scratch.raw_chunk,
                            fill_value.as_deref(),
                            element_size,
                        );
                    }
                    copy_chunk_rows(
                        raw_bytes,
                        &mut scratch.raw_chunk,
                        element_size,
                        &slab_strides,
                        &chunk_strides,
                        counts,
                        0,
                        src_elem,
                        dst_elem,
                        0,
                    )?;
                    let mut out = Vec::new();
                    scratch.apply_raw_chunk_into(&filters, element_size, &mut out)?;
                    Ok(out)
                },
                |start, encoded| {
                    for (rel, payload) in encoded.into_iter().enumerate() {
                        self.write_encoded_chunk(
                            id,
                            &full_coords[start + rel],
                            &payload,
                            0,
                            false,
                        )?;
                    }
                    Ok(())
                },
            )?;
        }

        let state = self.dataset_mut(id)?;
        for d in 0..rank {
            let max_dim = state
                .def
                .max_shape
                .as_ref()
                .map_or(state.def.shape[d], |m| m[d]);
            if (max_dim == UNLIMITED || slab_end[d] <= max_dim)
                && slab_end[d] > state.current_shape[d]
            {
                state.current_shape[d] = slab_end[d];
            }
        }
        Ok(())
    }

    fn emit_batched_chunks(
        &mut self,
        id: StreamingDatasetId,
        mut chunks: Vec<(Vec<u64>, Vec<u8>)>,
        filters: &[FilterDescription],
        element_size: usize,
        chunk_bytes: usize,
    ) -> Result<()> {
        if chunks.is_empty() {
            return Ok(());
        }
        if filters.is_empty() {
            for (coords, payload) in chunks {
                self.write_encoded_chunk(id, &coords, &payload, 0, false)?;
            }
            return Ok(());
        }
        let deflate_profile = self.dataset(id)?.deflate_profile;
        let batch_config = CompressionBatchConfig {
            deflate_profile,
            ..self.batch_config
        };
        batch_config.validate()?;
        let batch_size = batch_config.resolve_batch_size(chunk_bytes)?;
        let mut cursor = 0usize;
        while cursor < chunks.len() {
            let end = cursor.saturating_add(batch_size).min(chunks.len());
            let batch_len = end - cursor;
            let _ = encode_chunks_batched(
                batch_len,
                chunk_bytes,
                &batch_config,
                |scratch, rel| {
                    let mut out = Vec::new();
                    scratch.apply_filters_into(
                        &chunks[cursor + rel].1,
                        filters,
                        element_size,
                        &mut out,
                    )?;
                    Ok(out)
                },
                |start, encoded| {
                    for (rel, payload) in encoded.into_iter().enumerate() {
                        self.write_encoded_chunk(
                            id,
                            &chunks[cursor + start + rel].0,
                            &payload,
                            0,
                            false,
                        )?;
                    }
                    Ok(())
                },
            )?;
            // Release raw uncompressed chunk buffers immediately once this batch is flushed.
            for item in &mut chunks[cursor..end] {
                item.1 = Vec::new();
            }
            cursor = end;
        }
        Ok(())
    }

    /// Flush all buffered partial chunks straight to the sink, batch-encoding
    /// each dataset's pending chunks through `encode_chunks_batched`.
    pub fn flush_pending(&mut self) -> Result<()> {
        type PendingFlushBatch = (
            StreamingDatasetId,
            Vec<FilterDescription>,
            usize,
            usize,
            Vec<(Vec<u64>, Vec<u8>)>,
        );
        let mut batches: Vec<PendingFlushBatch> = Vec::new();
        for (idx, state) in self.datasets.iter_mut().enumerate() {
            let pending = std::mem::take(&mut state.partial_chunks);
            if pending.is_empty() {
                continue;
            }
            let items: Vec<(Vec<u64>, Vec<u8>)> = pending
                .into_iter()
                .map(|(coords, buf)| (coords, buf.bytes))
                .collect();
            batches.push((
                StreamingDatasetId(idx),
                state.filters.clone(),
                state.element_size,
                state.chunk_bytes,
                items,
            ));
        }
        for (id, filters, element_size, chunk_bytes, items) in batches {
            self.emit_batched_chunks(id, items, &filters, element_size, chunk_bytes)?;
        }
        Ok(())
    }

    /// Finalize all chunk indexes, patch dataset headers and the superblock,
    /// flush the sink, and return it.
    pub fn finish(mut self) -> Result<W> {
        self.flush_pending()?;

        // Materialize missing chunks only when FillTime::Always + AllocTime::Early.
        let mut early_fill_jobs: Vec<(StreamingDatasetId, Vec<Vec<u64>>, Vec<u8>)> = Vec::new();
        for (idx, state) in self.datasets.iter().enumerate() {
            if state.fill_time != FillTime::Always || state.alloc_time != AllocTime::Early {
                continue;
            }
            let Some(chunk_shape) = &state.chunk_shape else {
                continue;
            };
            if state.current_shape.contains(&0) {
                continue;
            }
            let mut missing = Vec::new();
            let chunks_per_dim: Vec<u64> = state
                .current_shape
                .iter()
                .zip(chunk_shape)
                .map(|(&dim, &cd)| dim.div_ceil(cd))
                .collect();
            let total = chunks_per_dim
                .iter()
                .try_fold(1u64, |acc, &c| checked_mul_u64(acc, c, "chunk count"))?;
            let mut coords = vec![0u64; chunk_shape.len()];
            for _ in 0..total {
                if !state.chunks.contains_key(&coords) {
                    missing.push(coords.clone());
                }
                increment_row_major_index(&mut coords, &chunks_per_dim);
            }
            if !missing.is_empty() {
                let fill_buf = make_fill_buffer(
                    state.chunk_bytes,
                    state.def.fill_value.as_deref(),
                    state.element_size,
                );
                early_fill_jobs.push((StreamingDatasetId(idx), missing, fill_buf));
            }
        }
        for (id, missing, fill_buf) in early_fill_jobs {
            let refs: Vec<(&[u64], &[u8])> = missing
                .iter()
                .map(|c| (c.as_slice(), fill_buf.as_slice()))
                .collect();
            self.write_chunk_refs(id, &refs)?;
        }

        finalize_streaming_hdf5_metadata(
            &mut self.sink,
            StreamingHdf5FinalizeCtx {
                root_address: self.root_address,
                cursor: self.cursor,
                heap_address: self.heap_address,
                heap_collection_offsets: &self.heap_collection_offsets,
                datasets: &self.datasets,
                file_space: self.file_space,
                sb_extension: self.sb_extension.as_ref(),
                track_creation_order: self.track_creation_order,
                dense_storage: self.dense_storage,
                chunk_index_format: self.chunk_index_format,
            },
        )?;
        Ok(self.sink)
    }

    /// Finalize metadata, flush the sink, and verify superblock, object-header,
    /// and Fletcher-32 chunk checksums (plus any active [`crate::ArchivalProfile`]) before returning `W`.
    pub fn finish_verified(self) -> Result<W>
    where
        W: std::io::Read + Send + 'static,
    {
        let archival_profile = self.archival_profile;
        let sink = self.finish()?;
        let (sink, _report) =
            crate::archival::verify_owned_read_seek(sink, archival_profile.as_ref())?;
        Ok(sink)
    }

    fn write_encoded_chunk(
        &mut self,
        id: StreamingDatasetId,
        coords: &[u64],
        payload: &[u8],
        filter_mask: u32,
        grow_shape: bool,
    ) -> Result<()> {
        let size = u64::try_from(payload.len()).map_err(|_| {
            Error::InvalidDefinition("encoded chunk byte length exceeds u64 capacity".into())
        })?;
        if self.chunk_index_format == ChunkIndexFormat::V3BTree && u32::try_from(size).is_err() {
            return Err(Error::UnsupportedFeature(
                "encoded chunk byte length exceeds the 4-byte v1 B-tree chunk index size field; use v4/v5 chunk indexing".into(),
            ));
        }
        let existing = self.dataset(id)?.chunks.get(coords).copied();
        let target_address = match existing {
            Some(prev) if usize::try_from(prev.size).ok() >= Some(payload.len()) => prev.address,
            _ => {
                let addr = file_space::align_and_place_allocation(
                    self.cursor,
                    size,
                    self.alignment,
                    self.file_space.page_size(),
                )?;
                self.cursor = checked_add_u64(
                    addr,
                    u64::try_from(payload.len())
                        .map_err(|_| Error::InvalidDefinition("chunk payload overflow".into()))?,
                    "streamed chunk end",
                )?;
                addr
            }
        };
        self.sink.seek(SeekFrom::Start(target_address))?;
        self.sink.write_all(payload)?;

        let state = self.dataset_mut(id)?;
        state.partial_chunks.remove(coords);
        state.chunks.insert(
            coords.to_vec(),
            ChunkLocation {
                address: target_address,
                size,
                filter_mask,
            },
        );
        if grow_shape {
            if let Some(chunk_shape) = &state.chunk_shape {
                for (d, (&coord, &chunk_dim)) in coords.iter().zip(chunk_shape).enumerate() {
                    let max_dim = state
                        .def
                        .max_shape
                        .as_ref()
                        .map_or(state.def.shape[d], |m| m[d]);
                    let end = checked_mul_u64(coord + 1, chunk_dim, "chunk extent")?;
                    let capped_end = if max_dim == UNLIMITED {
                        end
                    } else {
                        end.min(max_dim)
                    };
                    if capped_end > state.current_shape[d] {
                        state.current_shape[d] = capped_end;
                    }
                }
            }
        }
        Ok(())
    }

    fn chunked_dataset_meta(&self, id: StreamingDatasetId) -> Result<ChunkedDatasetMeta> {
        let state = self.dataset(id)?;
        let Some(chunk_shape) = state.chunk_shape.clone() else {
            return Err(Error::InvalidDefinition(format!(
                "dataset '{}' is not chunked",
                state.def.name
            )));
        };
        Ok(ChunkedDatasetMeta {
            chunk_shape,
            chunk_bytes: state.chunk_bytes,
            element_size: state.element_size,
            filters: state.filters.clone(),
            deflate_profile: state.deflate_profile,
            max_shape: state.def.max_shape.clone(),
            base_shape: state.def.shape.clone(),
            name: state.def.name.clone(),
        })
    }

    fn encode_and_write_chunk_refs(
        &mut self,
        id: StreamingDatasetId,
        chunks: &[(&[u64], &[u8])],
        meta: &ChunkedDatasetMeta,
        batch_config: &CompressionBatchConfig,
    ) -> Result<usize> {
        encode_chunks_batched(
            chunks.len(),
            meta.chunk_bytes,
            batch_config,
            |scratch, idx| {
                let mut out = Vec::new();
                scratch.apply_filters_into(
                    chunks[idx].1,
                    &meta.filters,
                    meta.element_size,
                    &mut out,
                )?;
                Ok(out)
            },
            |start, encoded| {
                for (rel, payload) in encoded.into_iter().enumerate() {
                    self.write_encoded_chunk(id, chunks[start + rel].0, &payload, 0, true)?;
                }
                Ok(())
            },
        )
    }

    fn dataset(&self, id: StreamingDatasetId) -> Result<&StreamingDatasetState> {
        self.datasets
            .get(id.0)
            .ok_or_else(|| Error::InvalidDefinition("invalid streaming dataset handle".into()))
    }

    fn dataset_mut(&mut self, id: StreamingDatasetId) -> Result<&mut StreamingDatasetState> {
        self.datasets
            .get_mut(id.0)
            .ok_or_else(|| Error::InvalidDefinition("invalid streaming dataset handle".into()))
    }
}

fn validate_chunk_coords(
    name: &str,
    coords: &[u64],
    chunk_shape: &[u64],
    base_shape: &[u64],
    max_shape: Option<&[u64]>,
) -> Result<()> {
    if coords.len() != chunk_shape.len() {
        return Err(Error::InvalidDefinition(format!(
            "dataset '{name}' chunk coordinate rank mismatch: expected {}, got {}",
            chunk_shape.len(),
            coords.len()
        )));
    }
    for (d, (&coord, &chunk_dim)) in coords.iter().zip(chunk_shape).enumerate() {
        let max_dim = max_shape.map_or(base_shape[d], |m| m[d]);
        if max_dim != UNLIMITED {
            let max_chunks = max_dim.div_ceil(chunk_dim);
            if coord >= max_chunks {
                return Err(Error::InvalidDefinition(format!(
                    "dataset '{name}' chunk coordinate {coord} out of bounds for dim {d} ({max_chunks} chunks)"
                )));
            }
        }
    }
    Ok(())
}

fn valid_chunk_elements(
    coords: &[u64],
    chunk_shape: &[u64],
    base_shape: &[u64],
    max_shape: Option<&[u64]>,
) -> Result<u64> {
    coords
        .iter()
        .zip(chunk_shape)
        .enumerate()
        .try_fold(1u64, |acc, (d, (&coord, &cd))| {
            let max_dim = max_shape.map_or(base_shape[d], |m| m[d]);
            let valid_dim = if max_dim == UNLIMITED {
                cd
            } else {
                let start = checked_mul_u64(coord, cd, "chunk start")?;
                max_dim.saturating_sub(start).min(cd)
            };
            checked_mul_u64(acc, valid_dim, "valid chunk element count")
        })
}

pub(crate) fn make_fill_buffer(
    byte_len: usize,
    fill_value: Option<&[u8]>,
    element_size: usize,
) -> Vec<u8> {
    let mut buf = vec![0u8; byte_len];
    if fill_value.is_some() {
        fill_slice_in_place(&mut buf, fill_value, element_size);
    }
    buf
}

pub(crate) fn fill_slice_in_place(buf: &mut [u8], fill_value: Option<&[u8]>, element_size: usize) {
    match fill_value {
        Some(fill)
            if !fill.is_empty() && fill.len() == element_size && buf.len() % fill.len() == 0 =>
        {
            if fill.len() == 1 {
                buf.fill(fill[0]);
                return;
            }
            if buf.is_empty() {
                return;
            }
            let plen = fill.len();
            buf[..plen].copy_from_slice(fill);
            let mut filled = plen;
            while filled < buf.len() {
                let step = filled.min(buf.len() - filled);
                buf.copy_within(..step, filled);
                filled += step;
            }
        }
        _ => buf.fill(0),
    }
}

struct StreamingHdf5FinalizeCtx<'a> {
    root_address: u64,
    cursor: u64,
    heap_address: u64,
    heap_collection_offsets: &'a [u64],
    datasets: &'a [StreamingDatasetState],
    file_space: FileSpaceStrategy,
    sb_extension: Option<&'a (u64, Vec<u8>)>,
    track_creation_order: bool,
    dense_storage: Option<DenseStorageConfig>,
    chunk_index_format: ChunkIndexFormat,
}

#[inline(never)]
fn finalize_streaming_hdf5_metadata(
    sink: &mut dyn WriteSeek,
    ctx: StreamingHdf5FinalizeCtx<'_>,
) -> Result<()> {
    let heap = HeapLayout {
        address: ctx.heap_address,
        collection_offsets: ctx.heap_collection_offsets,
        index_offset: 0,
    };
    let mut cursor = align_u64(ctx.cursor, 8);
    let mut patches: Vec<(u64, usize, Vec<u8>)> = Vec::with_capacity(ctx.datasets.len());

    for state in ctx.datasets {
        let mut single_filtered_size = None;
        let mut single_filter_mask = 0u32;
        let layout_address = if let Some(chunk_shape) = &state.chunk_shape {
            if state.chunks.is_empty() {
                if !state.filters.is_empty()
                    && matches!(
                        ctx.chunk_index_format,
                        ChunkIndexFormat::V4SingleChunk | ChunkIndexFormat::V5SingleChunk
                    )
                {
                    single_filtered_size = Some(0);
                }
                UNDEFINED_ADDRESS
            } else {
                let is_filtered = !state.filters.is_empty();
                let chunk_size_len = ctx.chunk_index_format.chunk_size_len();
                let indexed = || -> Vec<IndexedChunk> {
                    state
                        .chunks
                        .iter()
                        .map(|(coords, loc)| IndexedChunk {
                            address: loc.address,
                            size: loc.size,
                            filter_mask: loc.filter_mask,
                            scaled_offsets: coords.clone(),
                        })
                        .collect()
                };
                let nodes = match ctx.chunk_index_format {
                    ChunkIndexFormat::V3BTree => {
                        let entries: Vec<(Vec<u64>, ChunkLocation)> =
                            state.chunks.iter().map(|(k, &v)| (k.clone(), v)).collect();
                        Some(encode_btree_v1_chunk_index_abs(
                            chunk_shape,
                            &entries,
                            cursor,
                        )?)
                    }
                    ChunkIndexFormat::V4SingleChunk | ChunkIndexFormat::V5SingleChunk => {
                        if state.chunks.len() > 1 {
                            return Err(Error::UnsupportedFeature(format!(
                                "{:?} chunk index received {} chunks for dataset '{}'",
                                ctx.chunk_index_format,
                                state.chunks.len(),
                                state.def.name
                            )));
                        }
                        let Some(&loc) = state.chunks.values().next() else {
                            return Err(Error::InvalidDefinition(
                                "missing single-chunk location".into(),
                            ));
                        };
                        if is_filtered {
                            single_filtered_size = Some(loc.size);
                            single_filter_mask = loc.filter_mask;
                        }
                        None
                    }
                    ChunkIndexFormat::V4FixedArray | ChunkIndexFormat::V5FixedArray => {
                        Some(layout_v4::encode_fixed_array_index(
                            &indexed(),
                            &state.current_shape,
                            state.def.max_shape.as_deref(),
                            chunk_shape,
                            is_filtered,
                            chunk_size_len,
                            cursor,
                        )?)
                    }
                    ChunkIndexFormat::V4ExtensibleArray | ChunkIndexFormat::V5ExtensibleArray => {
                        let (eff, bytes) = layout_v4::encode_extensible_array_index(
                            &indexed(),
                            &state.current_shape,
                            state.def.max_shape.as_deref(),
                            chunk_shape,
                            is_filtered,
                            chunk_size_len,
                            &state.ext_params,
                            cursor,
                        )?;
                        if eff != state.ext_params {
                            return Err(Error::UnsupportedFeature(format!(
                                "{:?} chunk count grew past initial inline block capacity ({}) for dataset '{}'; use V4BTreeV2 for streaming unlimited growth",
                                ctx.chunk_index_format,
                                state.ext_params.idx_blk_elmts,
                                state.def.name
                            )));
                        }
                        Some(bytes)
                    }
                    ChunkIndexFormat::V4BTreeV2 | ChunkIndexFormat::V5BTreeV2 => {
                        Some(layout_v4::encode_btree_v2_chunk_index(
                            &indexed(),
                            is_filtered,
                            chunk_size_len,
                            cursor,
                        )?)
                    }
                    ChunkIndexFormat::V4Implicit | ChunkIndexFormat::V5Implicit => {
                        return Err(Error::UnsupportedFeature(format!(
                            "streaming writer does not support {:?} chunk index",
                            ctx.chunk_index_format
                        )));
                    }
                };
                if let Some(nodes) = nodes {
                    let index_addr = cursor;
                    sink.seek(SeekFrom::Start(index_addr))?;
                    sink.write_all(&nodes)?;
                    cursor = align_u64(
                        checked_add_u64(
                            index_addr,
                            u64::try_from(nodes.len()).map_err(|_| {
                                Error::InvalidDefinition("chunk index size overflow".into())
                            })?,
                            "chunk index end",
                        )?,
                        8,
                    );
                    index_addr
                } else {
                    state
                        .chunks
                        .values()
                        .next()
                        .map_or(UNDEFINED_ADDRESS, |c| c.address)
                }
            }
        } else {
            state.contiguous_address
        };

        let (updated_header, _) = encode_dataset_header_core(
            &state.def.datatype,
            None,
            &state.current_shape,
            state.def.max_shape.as_deref(),
            &state.def.layout,
            &state.filters,
            state.def.fill_value.as_deref(),
            state.fill_time,
            state.alloc_time,
            state.contiguous_bytes,
            &[],
            layout_address,
            None,
            &state.planned_attributes,
            heap,
            ctx.track_creation_order,
            1,
            ctx.chunk_index_format,
            single_filtered_size,
            single_filter_mask,
            &state.ext_params,
            ctx.dense_storage,
            state.dense_base_address,
        )?;
        patches.push((state.header_address, state.header_len, updated_header));
    }

    for (header_address, expected_len, header) in patches {
        if header.len() != expected_len {
            return Err(Error::InvalidDefinition(
                "dataset header size changed during finalization".into(),
            ));
        }
        sink.seek(SeekFrom::Start(header_address))?;
        sink.write_all(&header)?;
    }

    let physical_len = sink.seek(SeekFrom::End(0))?;
    let eof_address = align_eof_for_strategy(cursor.max(physical_len), ctx.file_space);
    if physical_len < eof_address {
        sink.seek(SeekFrom::Start(physical_len))?;
        let _ = pad_sink_to(sink, physical_len, eof_address)?;
    }
    let superblock = match ctx.sb_extension {
        Some((ext_addr, _)) => {
            encode_superblock_with_version(3, 0, *ext_addr, ctx.root_address, eof_address)
        }
        None => encode_superblock_v2(ctx.root_address, eof_address),
    };
    sink.seek(SeekFrom::Start(0))?;
    sink.write_all(&superblock)?;
    sink.flush()?;
    Ok(())
}

fn write_fill_region(
    sink: &mut dyn WriteSeek,
    address: u64,
    total_bytes: u64,
    fill_value: Option<&[u8]>,
    element_size: usize,
) -> Result<()> {
    const BLOCK_BYTES: usize = 64 * 1024;
    let unit = element_size.max(1);
    let block_elems = (BLOCK_BYTES / unit).max(1);
    let block_len = checked_mul_usize(block_elems, unit, "fill block length")?;
    let block = make_fill_buffer(block_len, fill_value, element_size);
    sink.seek(SeekFrom::Start(address))?;
    let mut remaining = total_bytes;
    while remaining > 0 {
        let step = checked_usize(
            remaining.min(u64::try_from(block.len()).unwrap_or(u64::MAX)),
            "fill write step",
        )?;
        sink.write_all(&block[..step])?;
        remaining -= u64::try_from(step)
            .map_err(|_| Error::InvalidDefinition("fill write step overflow".into()))?;
    }
    Ok(())
}

fn object_target_addresses_from_names(
    dataset_names: &[&str],
    header_addresses: &[u64],
    groups: &crate::GroupHierarchy,
    group_addresses: &[u64],
) -> BTreeMap<String, u64> {
    let mut targets: BTreeMap<String, u64> = groups
        .paths
        .iter()
        .zip(group_addresses.iter().copied())
        .map(|(path, addr)| (path.clone(), addr))
        .collect();
    for (&name, &addr) in dataset_names.iter().zip(header_addresses) {
        targets.insert(name.to_string(), addr);
    }
    targets
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn finite_max_shape_growth_across_slab_partial_chunk_and_set_shape() {
        let def = StreamingDatasetDef::typed::<f64>("grid", vec![4, 8])
            .chunked(vec![4, 8])
            .max_shape(vec![16, 8]);
        let mut writer = StreamingHdf5Writer::create(
            Cursor::new(Vec::new()),
            vec![def],
            vec![],
            vec![],
            WriteOptions::default(),
        )
        .unwrap();
        let id = writer.dataset_id("grid").unwrap();

        // Write initial [0..4, 0..8] and grow with partial writes into [4..8, 0..8].
        let slab0: Vec<f64> = (0..32).map(|i| i as f64).collect();
        let slab0_bytes: Vec<u8> = slab0.iter().flat_map(|v| v.to_le_bytes()).collect();
        writer
            .write_slab(id, &[0, 0], &[4, 8], &slab0_bytes)
            .unwrap();

        // Partial chunk write into rows 4..6 (must NOT flush prematurely as complete!).
        let slab1a: Vec<f64> = (32..48).map(|i| i as f64).collect();
        let slab1a_bytes: Vec<u8> = slab1a.iter().flat_map(|v| v.to_le_bytes()).collect();
        writer
            .write_slab(id, &[4, 0], &[2, 8], &slab1a_bytes)
            .unwrap();
        assert_eq!(writer.current_shape(id).unwrap(), &[6, 8]);

        // Remaining half of chunk (1, 0): rows 6..8.
        let slab1b: Vec<f64> = (48..64).map(|i| i as f64).collect();
        let slab1b_bytes: Vec<u8> = slab1b.iter().flat_map(|v| v.to_le_bytes()).collect();
        writer
            .write_slab(id, &[6, 0], &[2, 8], &slab1b_bytes)
            .unwrap();
        assert_eq!(writer.current_shape(id).unwrap(), &[8, 8]);

        // Raw chunk write at coords (2, 0) within finite max_shape [16, 8] must validate and grow.
        let chunk2: Vec<f64> = (64..96).map(|i| i as f64).collect();
        let chunk2_bytes: Vec<u8> = chunk2.iter().flat_map(|v| v.to_le_bytes()).collect();
        writer.write_chunk(id, &[2, 0], &chunk2_bytes).unwrap();
        assert_eq!(writer.current_shape(id).unwrap(), &[12, 8]);

        // Exceeding finite max_shape fails cleanly.
        assert!(writer.set_dataset_shape(id, &[17, 8]).is_err());
        assert!(writer.write_chunk(id, &[4, 0], &chunk2_bytes).is_err());

        // Valid set_dataset_shape within finite max_shape succeeds.
        writer.set_dataset_shape(id, &[10, 8]).unwrap();
        assert_eq!(writer.current_shape(id).unwrap(), &[10, 8]);
        writer.set_dataset_shape(id, &[12, 8]).unwrap();

        let bytes = writer.finish().unwrap().into_inner();
        let h5 = hdf5_reader::Hdf5File::from_bytes(&bytes).unwrap();
        let ds = h5.dataset("/grid").unwrap();
        assert_eq!(ds.shape(), &[12, 8]);
        let got: Vec<f64> = ds.read_array::<f64>().unwrap().iter().copied().collect();
        let expected: Vec<f64> = (0..96).map(|i| i as f64).collect();
        assert_eq!(got, expected);
    }
}
